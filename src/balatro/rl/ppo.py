"""PPO with action masking (CleanRL-style, single file, no SB3).

Use :func:`train` with a :class:`PPOConfig`, or ``scripts/train_rl.py``.
Outputs go to ``<out_dir>/<run_name>/``: ``config.json``, ``log.csv`` (one row
per update) and checkpoints ``ckpt_<update>.pt`` / ``latest.pt``.

Rollouts collect exactly ``num_steps`` steps per env per update into
``[num_steps, num_envs]`` buffers, so every env column is that env's own
contiguous trajectory and GAE is computed per env, bootstrapped from the env's
next observation. Three collection paths fill the same buffers:

* ``vec_env="sync"`` / ``"subproc"``: lockstep, every step waits for all envs.
* ``vec_env="async"`` (:class:`AsyncVecEnv`): the learner acts on whichever envs
  are ready (one batched forward over all ready envs); an env that has its
  ``num_steps`` steps waits for the update. Fast, but not bit-reproducible:
  which envs share a forward depends on timing, and a row's logits differ in
  the last float bits between batch sizes.
* ``vec_env="async"`` with ``async_deterministic=True``: each worker's env
  group is one fixed batch, acted on as soon as the whole group is ready, with
  its own sampling generator. Groups never wait for each other, and results
  depend only on the seed and ``num_workers``. With ``num_workers=1`` it is
  identical to the lockstep paths.

Actions are sampled with Gumbel-max noise from explicit ``torch.Generator``s
(group ``g`` uses ``SeedSequence([seed, g])``; lockstep paths use group 0), so
sampling does not depend on the global torch RNG or on the rollout device.

Rollout inference runs on ``rollout_device`` (default CPU: small batches are
faster there) and updates on ``device``; the rollout copy of the weights is
synced after every update.

``overlap_update=True`` runs update ``u`` (on ``device``, in a thread) while
rollout ``u+1`` is collected with the weights from before update ``u``. Rollout
``u+1`` is then one update behind the weights that train on it (log column
``policy_lag``). PPO ratios are always against the behaviour logprobs recorded
at collection, so the clipped objective stays consistent; only the size of the
starting ratio grows. Off by default.

Optional reference-policy KL: with ``ref_checkpoint`` set, the loss adds
``C(t) * KL(pi || pi_ref)`` over legal actions, averaged over the minibatch
states in scope (``ref_kl_scope="round"``: states whose mask has a card-play
slot; ``"all"``: every state). ``C(t) = ref_kl_coef * max(0, 1 - t /
ref_kl_anneal_steps)`` with ``t`` the env steps collected before the update's
rollout (constant if ``ref_kl_anneal_steps <= 0``).

Pausing and resuming: after each update ``train(cfg, should_stop=fn)`` checks
``fn()`` and whether ``cfg.stop_file`` exists; if either is true, the run saves a checkpoint (unless that update was
just saved) and returns with ``summary["stopped"] = True``. With
``resume=True``, a run whose ``latest.pt`` exists continues from it: weights,
optimizer, update count, step count, minibatch and torch random state, and the
log (rows written after that checkpoint are dropped). Games in progress are not
saved, so the envs start new games, seeded from the update resumed at. A run
with no ``latest.pt`` starts fresh, so the same command starts and resumes it.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from . import layout as L
from .env import EnvSpec
from .layout import ACTION_DIM
from .model import MASK_VALUE, BalatroPolicy, count_parameters
from .vec_env import AsyncVecEnv, SubprocVecEnv, SyncVecEnv


@dataclass
class PPOConfig:
    run_name: str = "ppo"
    out_dir: str = "runs"
    seed: int = 0
    device: str = "auto"  # update device; "auto" -> cuda, then mps, then cpu
    rollout_device: str = "cpu"  # policy inference while collecting rollouts
    num_envs: int = 8
    vec_env: str = "subproc"  # "subproc" | "sync" | "async"
    # Worker processes for "subproc"/"async" (None: one per env). Use fewer
    # workers than envs to pack several envs per process.
    num_workers: int | None = None
    # "async" only: fixed per-worker batches, reproducible for a given seed and
    # num_workers (see module docstring).
    async_deterministic: bool = False
    # "async" only (non-deterministic mode): act once this many envs are ready
    # (or every env that is still collecting, if fewer).
    async_min_batch: int = 1
    # torch CPU threads while collecting rollouts (None: leave torch's default).
    rollout_threads: int | None = None
    # Run each update in a thread while the next rollout is collected with the
    # previous weights (one update of policy lag; see module docstring).
    overlap_update: bool = False
    num_steps: int = 128  # rollout length per env
    total_timesteps: int = 1_000_000
    learning_rate: float = 2.5e-4
    anneal_lr: bool = True
    # With anneal_lr: "linear" (the original: straight down to lr_min) or
    # "cosine" (a smooth decay from learning_rate to lr_min).
    lr_schedule: str = "linear"
    lr_min: float = 0.0
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.01
    # Entropy bonus on strategic (non-card-play) states; None = ent_coef. Lets
    # the shop explore (rerolls, swaps) without making card play noisier.
    ent_coef_strategic: float | None = None
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None
    checkpoint_every: int = 25  # updates; the final update is always saved
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    ff_dim: int = 512
    # Start from a checkpoint's weights (strict=False; the vocab must match).
    init_checkpoint: str | None = None
    # Reference-policy KL (see module docstring).
    ref_checkpoint: str | None = None
    ref_kl_coef: float = 0.0
    ref_kl_anneal_steps: int = 0
    ref_kl_scope: str = "round"  # "round" | "all"
    # Continue from <out_dir>/<run_name>/latest.pt if it exists (see module docstring).
    resume: bool = False
    # Checkpoint and stop after the update during which this file appears.
    stop_file: str | None = None
    env: EnvSpec = field(default_factory=EnvSpec)

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.num_steps

    @property
    def minibatch_size(self) -> int:
        return max(1, self.batch_size // self.num_minibatches)

    @property
    def num_updates(self) -> int:
        return max(1, self.total_timesteps // self.batch_size)


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


TORCH_DTYPES = {np.dtype(np.int64): torch.int64, np.dtype(np.int8): torch.int8,
                np.dtype(np.float32): torch.float32}


def obs_to_tensors(obs: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(v, device=device) for k, v in obs.items()}


def make_vec_env(cfg: PPOConfig):
    fns = [cfg.env.build for _ in range(cfg.num_envs)]
    if cfg.vec_env == "subproc":
        return SubprocVecEnv(fns, num_workers=cfg.num_workers)
    if cfg.vec_env == "sync":
        return SyncVecEnv(fns)
    if cfg.vec_env == "async":
        return AsyncVecEnv(fns, num_workers=cfg.num_workers)
    raise ValueError(f"unknown vec_env {cfg.vec_env!r}")


def build_model(cfg: PPOConfig, vocab_size: int) -> BalatroPolicy:
    return BalatroPolicy(vocab_size, d_model=cfg.d_model, n_layers=cfg.n_layers,
                         n_heads=cfg.n_heads, ff_dim=cfg.ff_dim)


# Card-play slots (layout.CARD_GROUPS): used for the "round" KL scope and the
# card-play step fraction.
CARD_SLOTS = np.zeros(ACTION_DIM, dtype=bool)
for _g in L.CARD_GROUPS:
    CARD_SLOTS[L.OFFSETS[_g]:L.OFFSETS[_g] + dict(L.SLOT_GROUPS)[_g]] = True
del _g

ANTE_BUCKETS = (*(f"ep_ante_{a}" for a in range(1, 9)), "ep_ante_9plus")

LOG_FIELDS = ("update", "global_step", "elapsed_s", "env_steps_per_s", "rollout_s", "update_s",
              "lr", "episodes",
              "ep_return_mean", "ep_len_mean", "ep_blinds_mean", "ep_ante_mean", "win_rate",
              "policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac",
              "explained_variance",
              "rollout_steps_per_s", "episodes_won", *ANTE_BUCKETS, "card_play_frac",
              "ref_kl", "ref_kl_coef", "policy_lag",
              "ep_rerolls_mean", "ep_sells_mean", "ep_swaps_mean", "ep_shaping_mean")


# --------------------------------------------------------------------------- distributions


def masked_log_probs(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Log-probabilities of the masked categorical policy (masked slots get
    ~-1e8). Same distribution as ``BalatroPolicy.get_action_and_value``."""
    logits = torch.where(mask, logits, torch.full_like(logits, MASK_VALUE))
    return torch.log_softmax(logits, dim=-1)


def masked_entropy(logp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return -torch.where(mask, logp.exp() * logp, torch.zeros_like(logp)).sum(-1)


def masked_kl(logp: torch.Tensor, ref_logp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-row ``KL(pi || pi_ref)`` over legal actions."""
    return torch.where(mask, logp.exp() * (logp - ref_logp), torch.zeros_like(logp)).sum(-1)


def ref_kl_coef_at(cfg: PPOConfig, step: int) -> float:
    """``C(t)``: ``ref_kl_coef`` decayed linearly to 0 at ``ref_kl_anneal_steps``."""
    if cfg.ref_kl_anneal_steps <= 0:
        return float(cfg.ref_kl_coef)
    return float(cfg.ref_kl_coef) * max(0.0, 1.0 - step / cfg.ref_kl_anneal_steps)


def ref_kl_rows(masks: torch.Tensor, scope: str) -> torch.Tensor:
    """Bool [B]: the states the reference KL applies to."""
    if scope == "all":
        return torch.ones(masks.shape[0], dtype=torch.bool, device=masks.device)
    if scope == "round":
        card = torch.as_tensor(CARD_SLOTS, device=masks.device)
        return (masks & card).any(-1)
    raise ValueError(f"unknown ref_kl_scope {scope!r} (expected 'round' or 'all')")


def group_generator(seed: int, group: int) -> torch.Generator:
    """Sampling RNG for env group ``group`` (lockstep collection is group 0)."""
    s = int(np.random.SeedSequence([seed, group]).generate_state(1, dtype=np.uint64)[0])
    return torch.Generator().manual_seed(s & ((1 << 63) - 1))


class RolloutPolicy:
    """Batched action sampling on the rollout device.

    ``act`` draws Gumbel noise on the CPU from the given generator, so the
    sampled actions depend only on the batch contents and that generator."""

    def __init__(self, model: nn.Module, device: torch.device):
        self.model, self.device = model, device

    @torch.no_grad()
    def act(self, obs: dict[str, np.ndarray], mask: np.ndarray, gen: torch.Generator
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        logits, value = self.model(obs_to_tensors(obs, self.device))
        mask_t = torch.as_tensor(mask, device=self.device)
        logp = masked_log_probs(logits, mask_t)
        u = torch.rand(logp.shape, generator=gen).clamp_(1e-12, 1.0 - 1e-7)
        gumbel = -torch.log(-torch.log(u))
        action = (logp + gumbel.to(self.device)).argmax(-1)
        logprob = logp.gather(1, action[:, None]).squeeze(1)
        return (action.cpu().numpy(), logprob.float().cpu().numpy(),
                value.float().cpu().numpy())


def make_rollout_model(model: nn.Module, rollout_device: torch.device,
                       copy_always: bool = False) -> nn.Module:
    """``model`` itself if it already lives on ``rollout_device`` (and
    ``copy_always`` is false), else a copy there."""
    if next(model.parameters()).device == rollout_device and not copy_always:
        return model
    return copy.deepcopy(model).to(rollout_device)


def sync_weights(dst: nn.Module, src: nn.Module) -> None:
    if dst is not src:
        dst.load_state_dict(src.state_dict())


# --------------------------------------------------------------------------- rollouts


class RolloutBuffer:
    """``[T, N]`` numpy buffers. ``dones[t, i]`` is 1 when ``obs[t, i]`` starts
    a new episode (the previous step of env ``i`` ended one). ``next_obs`` /
    ``next_done`` (``[N, ...]``) are each env's state after the rollout, for
    bootstrapping."""

    def __init__(self, obs_space, num_steps: int, num_envs: int):
        T, N = num_steps, num_envs
        self.obs = {k: np.zeros((T, N, *sp.shape), dtype=sp.dtype)
                    for k, sp in obs_space.spaces.items()}
        self.masks = np.zeros((T, N, ACTION_DIM), dtype=bool)
        self.actions = np.zeros((T, N), dtype=np.int64)
        self.logprobs = np.zeros((T, N), dtype=np.float32)
        self.rewards = np.zeros((T, N), dtype=np.float32)
        self.dones = np.zeros((T, N), dtype=np.float32)
        self.values = np.zeros((T, N), dtype=np.float32)
        self.next_obs = {k: np.zeros((N, *sp.shape), dtype=sp.dtype)
                         for k, sp in obs_space.spaces.items()}
        self.next_done = np.zeros(N, dtype=np.float32)


class RolloutCollector:
    """Fills a :class:`RolloutBuffer` each call to :meth:`collect` (``buf`` by
    default), carrying each env's state (next obs/mask/done) across updates."""

    def __init__(self, envs, policy: RolloutPolicy, buf: RolloutBuffer, seed: int,
                 deterministic: bool = False, min_batch: int = 1):
        self.envs, self.policy, self.buf = envs, policy, buf
        self.T, self.N = buf.actions.shape
        self.is_async = isinstance(envs, AsyncVecEnv)
        self.deterministic = deterministic
        self.min_batch = max(1, int(min_batch))
        n_groups = len(envs.groups) if self.is_async and deterministic else 1
        self.gens = [group_generator(seed, g) for g in range(n_groups)]
        obs, mask = envs.reset(seed=seed)
        self.next_obs = {k: np.array(v) for k, v in obs.items()}
        self.next_mask = np.array(mask)
        self.next_done = np.zeros(self.N, dtype=np.float32)
        self.forward_batches: list[int] = []  # batch sizes of the last collect

    def collect(self, buf: RolloutBuffer | None = None) -> list[dict[str, Any]]:
        """One rollout of ``T`` steps per env. Returns the finished episodes'
        stats, ordered by (step index, env index)."""
        self.buf = buf if buf is not None else self.buf
        self.forward_batches = []
        if self.is_async:
            episodes = self._collect_async()
        else:
            episodes = self._collect_lockstep()
        for k, v in self.next_obs.items():
            self.buf.next_obs[k][:] = v
        self.buf.next_done[:] = self.next_done
        episodes.sort(key=lambda e: (e[0], e[1]))
        return [e[2] for e in episodes]

    def _act(self, t_idx, env_idx, gen) -> np.ndarray:
        buf = self.buf
        obs = {k: v[env_idx] for k, v in self.next_obs.items()}
        mask = self.next_mask[env_idx]
        for k, v in obs.items():
            buf.obs[k][t_idx, env_idx] = v
        buf.masks[t_idx, env_idx] = mask
        buf.dones[t_idx, env_idx] = self.next_done[env_idx]
        action, logprob, value = self.policy.act(obs, mask, gen)
        buf.actions[t_idx, env_idx] = action
        buf.logprobs[t_idx, env_idx] = logprob
        buf.values[t_idx, env_idx] = value
        self.forward_batches.append(len(action))
        return action

    def _collect_lockstep(self) -> list[tuple[int, int, dict]]:
        episodes = []
        every = np.arange(self.N)
        for t in range(self.T):
            action = self._act(t, every, self.gens[0])
            obs, rew, done, mask, infos = self.envs.step(action)
            self.buf.rewards[t] = rew
            for k, v in obs.items():
                self.next_obs[k][:] = v
            self.next_mask[:] = mask
            self.next_done[:] = done
            episodes.extend((t, i, info["episode"]) for i, info in enumerate(infos)
                            if "episode" in info)
        return episodes

    def _collect_async(self) -> list[tuple[int, int, dict]]:
        envs, T = self.envs, self.T
        t_env = np.zeros(self.N, dtype=np.int64)
        ready = np.ones(self.N, dtype=bool)  # obs available, no step in flight
        episodes = []
        groups = [np.asarray(g, dtype=np.int64) for g in envs.groups]
        while True:
            collecting = t_env < T
            if self.deterministic:
                batches = [(g, self.gens[k]) for k, g in enumerate(groups)
                           if ready[g].all() and collecting[g[0]]]
            else:
                ids = np.flatnonzero(ready & collecting)
                in_flight = int((~ready & collecting).sum())
                need = min(self.min_batch, len(ids) + in_flight)
                batches = [(ids, self.gens[0])] if len(ids) and (
                    len(ids) >= need or in_flight == 0) else []
            for ids, gen in batches:
                action = self._act(t_env[ids], ids, gen)
                ready[ids] = False
                envs.send(ids, action)
            if ready.all():
                break  # nothing in flight, so every env has its T steps
            results = envs.recv(1)
            ids = np.asarray([r.env_id for r in results], dtype=np.int64)
            obs, mask = envs.observe(ids)
            for k, v in obs.items():
                self.next_obs[k][ids] = v
            self.next_mask[ids] = mask
            for r in results:
                i, t = r.env_id, int(t_env[r.env_id])
                self.buf.rewards[t, i] = r.reward
                self.next_done[i] = float(r.done)
                if "episode" in r.info:
                    episodes.append((t, i, r.info["episode"]))
            t_env[ids] += 1
            ready[ids] = True
        assert (t_env == T).all()
        return episodes


# --------------------------------------------------------------------------- checkpoints


def _load_payload(path: str | Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def check_vocab(payload: dict[str, Any], vocab: list[str], what: str) -> None:
    ck = list(payload.get("vocab") or [])
    if ck == list(vocab):
        return
    diff = next((i for i, (a, b) in enumerate(zip(ck, vocab)) if a != b), min(len(ck), len(vocab)))
    a = ck[diff] if diff < len(ck) else "<end>"
    b = vocab[diff] if diff < len(vocab) else "<end>"
    raise ValueError(
        f"{what}: vocabulary mismatch (checkpoint has {len(ck)} tokens, env has {len(vocab)}; "
        f"first difference at index {diff}: checkpoint {a!r} vs env {b!r}). The checkpoint was "
        f"trained with different registered content and cannot be used with this env.")


def widen_inputs(state: dict[str, torch.Tensor], own: dict[str, torch.Tensor]) -> list[str]:
    """Adapt 2-D weights whose *input* dimension grew (new observation features
    appended at the end, e.g. strategy scalars): copy the old columns and zero
    the new ones, so the loaded model computes exactly what it did before until
    training uses the new inputs. Changes ``state`` in place; returns the keys."""
    widened = []
    for k, v in list(state.items()):
        if k not in own:
            continue
        o = own[k]
        if (v.dim() == 2 and o.dim() == 2 and v.shape[0] == o.shape[0]
                and v.shape[1] < o.shape[1]):
            w = torch.zeros_like(o)
            w[:, :v.shape[1]] = v
            state[k] = w
            widened.append(k)
    return widened


def init_from_checkpoint(model: nn.Module, path: str | Path, vocab: list[str]) -> dict[str, list]:
    """Load ``path``'s weights into ``model`` with ``strict=False``. Fails on a
    vocab mismatch or on tensors whose shapes differ (other than inputs widened
    by appended features, see :func:`widen_inputs`); returns the missing,
    unexpected and widened keys."""
    payload = _load_payload(path)
    check_vocab(payload, vocab, f"--init-checkpoint {path}")
    state = dict(payload["model"])
    own = model.state_dict()
    widened = widen_inputs(state, own)
    bad = [f"{k}: checkpoint {tuple(v.shape)} vs model {tuple(own[k].shape)}"
           for k, v in state.items() if k in own and tuple(v.shape) != tuple(own[k].shape)]
    if bad:
        c = payload.get("config", {})
        arch = {k: c.get(k) for k in ("d_model", "n_layers", "n_heads", "ff_dim")}
        raise ValueError(f"--init-checkpoint {path}: {len(bad)} tensor shape(s) differ "
                         f"(checkpoint architecture {arch}): " + "; ".join(bad[:5]))
    res = model.load_state_dict(state, strict=False)
    deepened = deepen_as_identity(model, res.missing_keys)
    return {"missing_keys": list(res.missing_keys), "unexpected_keys": list(res.unexpected_keys),
            "widened_keys": widened, "deepened_layers": deepened}


def deepen_as_identity(model: nn.Module, missing_keys: list[str]) -> list[int]:
    """Encoder layers the checkpoint did not have start as the identity: their
    attention and feed-forward output projections are zeroed, so in the
    pre-norm encoder each new layer adds nothing until training changes it, and
    the deeper model starts out computing exactly what the checkpoint did."""
    missing = set(missing_keys)
    layers = {int(k.split(".")[2]) for k in missing if k.startswith("encoder.layers.")}
    own = model.state_dict()
    # Only layers the checkpoint lacks entirely: a layer missing just a few
    # tensors is a damaged checkpoint, not a deeper model.
    new = sorted(i for i in layers
                 if all(k in missing for k in own if k.startswith(f"encoder.layers.{i}.")))
    with torch.no_grad():
        for i in new:
            layer = model.encoder.layers[i]
            for lin in (layer.self_attn.out_proj, layer.linear2):
                lin.weight.zero_()
                lin.bias.zero_()
    return new


def load_reference(path: str | Path, vocab: list[str], device: torch.device) -> BalatroPolicy:
    model, payload = load_policy(path, device="cpu")
    check_vocab(payload, vocab, f"--ref-checkpoint {path}")
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# --------------------------------------------------------------------------- logging


def episode_stats(episodes: list[dict[str, Any]]) -> dict[str, float]:
    """Means, ``episodes_won`` and the ante histogram (fractions of finished
    episodes; ante 9+ in one bucket, ante < 1 counted as 1)."""
    out = {
        "episodes": len(episodes),
        "ep_return_mean": _mean(e["r"] for e in episodes),
        "ep_len_mean": _mean(e["l"] for e in episodes),
        "ep_blinds_mean": _mean(e["blinds_cleared"] for e in episodes),
        "ep_ante_mean": _mean(e["ante"] for e in episodes),
        "win_rate": _mean(float(e["won"]) for e in episodes),
        "episodes_won": sum(1 for e in episodes if e["won"]),
        "ep_rerolls_mean": _mean(e.get("rerolls", float("nan")) for e in episodes),
        "ep_sells_mean": _mean(e.get("sells", float("nan")) for e in episodes),
        "ep_swaps_mean": _mean(e.get("swaps", float("nan")) for e in episodes),
        "ep_shaping_mean": _mean(e.get("shaping", float("nan")) for e in episodes),
    }
    counts = np.zeros(len(ANTE_BUCKETS))
    for e in episodes:
        counts[min(max(int(e["ante"]), 1), 9) - 1] += 1
    for name, c in zip(ANTE_BUCKETS, counts):
        out[name] = float(c / len(episodes)) if episodes else float("nan")
    return out


def card_play_fraction(actions: np.ndarray) -> float:
    """Fraction of rollout steps whose action was a card-play slot."""
    return float(CARD_SLOTS[np.asarray(actions).reshape(-1)].mean())


# --------------------------------------------------------------------------- training


# Config fields that may change when a run is resumed: where and how fast it runs,
# how long it runs and how often it saves. Everything else must match the
# checkpoint, so a resumed run keeps learning the same way.
RESUME_MUTABLE = frozenset({
    "out_dir", "device", "rollout_device", "num_workers", "rollout_threads", "vec_env",
    "async_deterministic", "async_min_batch", "overlap_update", "total_timesteps",
    "checkpoint_every", "resume", "stop_file", "init_checkpoint",
})
# Offset between the env seeds of a run's start and of each resume point.
RESUME_SEED_STRIDE = 7919


def resume_mismatches(saved: dict[str, Any], cfg: PPOConfig) -> list[str]:
    """Config fields (outside :data:`RESUME_MUTABLE`) where ``cfg`` differs
    from a checkpoint's saved config. A field the checkpoint predates counts
    as its default value."""
    defaults = asdict(PPOConfig())
    saved = {**defaults, **saved, "env": {**defaults["env"], **(saved.get("env") or {})}}
    now = asdict(cfg)
    return [f"{k}: checkpoint {saved.get(k)!r} vs now {v!r}" for k, v in now.items()
            if k not in RESUME_MUTABLE and saved.get(k) != v]


LR_SCHEDULES = ("linear", "cosine")


def lr_at(cfg: PPOConfig, update: int) -> float:
    """Learning rate for update ``update`` (1-based). Linear: ``lr_min`` plus
    ``(learning_rate - lr_min) * (1 - p)``; cosine: ``lr_min`` plus half of
    ``(learning_rate - lr_min) * (1 + cos(pi * p))``, with ``p`` the fraction of
    updates done before this one. Constant without ``anneal_lr``."""
    if not cfg.anneal_lr:
        return cfg.learning_rate
    p = (update - 1.0) / cfg.num_updates
    span = cfg.learning_rate - cfg.lr_min
    if cfg.lr_schedule == "linear":
        return cfg.lr_min + span * (1.0 - p)
    if cfg.lr_schedule == "cosine":
        return cfg.lr_min + 0.5 * span * (1.0 + math.cos(math.pi * p))
    raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r} (expected one of {LR_SCHEDULES})")


def load_resume_point(cfg: PPOConfig, vocab: list[str]) -> dict[str, Any] | None:
    """The payload of ``<out_dir>/<run_name>/latest.pt`` to resume from, or
    ``None`` when there is none (a fresh start). Fails if the checkpoint was
    made with a different config or vocabulary."""
    path = Path(cfg.out_dir) / cfg.run_name / "latest.pt"
    if not path.exists():
        return None
    payload = _load_payload(path)
    check_vocab(payload, vocab, f"resume from {path}")
    bad = resume_mismatches(payload.get("config", {}), cfg)
    if bad:
        raise ValueError(f"resume from {path}: config differs from the checkpoint's "
                         f"({len(bad)} field(s)): " + "; ".join(bad[:8]))
    return payload


def trim_log(path: Path, last_update: int) -> int:
    """Drop ``log.csv`` rows after ``last_update`` (written after the checkpoint
    being resumed). Returns the rows kept; 0 if there is no log."""
    if not path.exists():
        return 0
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(float(r["update"])) <= last_update]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in LOG_FIELDS} for r in rows)
    return len(rows)


def train(cfg: PPOConfig, should_stop: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Run PPO. Returns a summary (throughput, final log row, paths).

    ``should_stop`` is called after each update; when it returns true (or
    ``cfg.stop_file`` exists) the run checkpoints and returns early with ``summary["stopped"] = True`` (see the
    module docstring for resuming)."""
    torch.manual_seed(cfg.seed)
    mb_rng = np.random.default_rng(cfg.seed)  # minibatch shuffling
    device = pick_device(cfg.device)
    rollout_device = pick_device(cfg.rollout_device)
    if cfg.ref_kl_scope not in ("round", "all"):
        raise ValueError(f"unknown ref_kl_scope {cfg.ref_kl_scope!r} (expected 'round' or 'all')")
    run_dir = Path(cfg.out_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    probe = cfg.env.build()
    vocab = list(probe.vocab.tokens)
    obs_space = probe.observation_space
    del probe
    model = build_model(cfg, len(vocab))
    resume = load_resume_point(cfg, vocab) if cfg.resume else None
    start_update, global_step, elapsed_before = 0, 0, 0.0
    init_report = None
    if resume is not None:
        model.load_state_dict(resume["model"])
        start_update, global_step = int(resume["update"]), int(resume["global_step"])
        elapsed_before = float(resume.get("resume", {}).get("elapsed_s", 0.0))
        print(f"resuming {run_dir} at update {start_update} ({global_step} steps)")
    elif cfg.init_checkpoint:
        init_report = init_from_checkpoint(model, cfg.init_checkpoint, vocab)
        print(f"init from {cfg.init_checkpoint}: missing keys {init_report['missing_keys']}, "
              f"unexpected keys {init_report['unexpected_keys']}")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    if resume is not None:
        optimizer.load_state_dict(resume["optimizer"])
        state = resume.get("resume", {})
        if "mb_rng" in state:
            mb_rng.bit_generator.state = state["mb_rng"]
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"])
    if start_update >= cfg.num_updates:
        print(f"{run_dir} already has {start_update} of {cfg.num_updates} updates")
        return {"run_dir": str(run_dir), "device": str(device), "updates": cfg.num_updates,
                "start_update": start_update, "global_step": global_step, "stopped": False,
                "complete": True, "last": {}}
    ref_model = load_reference(cfg.ref_checkpoint, vocab, device) if cfg.ref_checkpoint else None
    # Overlap needs a separate rollout copy even on the same device: the
    # rollout reads it while the update thread writes the trained weights.
    rollout_model = make_rollout_model(model, rollout_device, copy_always=cfg.overlap_update)
    config_out = {**asdict(cfg), "device_resolved": str(device),
                  "rollout_device_resolved": str(rollout_device), "params": count_parameters(model),
                  "vocab_size": len(vocab), "init_report": init_report}
    if resume is not None:
        old = json.loads((run_dir / "config.json").read_text()) if (
            run_dir / "config.json").exists() else {}
        config_out["init_report"] = old.get("init_report")
        config_out["resumed_at"] = [*old.get("resumed_at", []), start_update]
    (run_dir / "config.json").write_text(json.dumps(config_out, indent=2))

    T, N = cfg.num_steps, cfg.num_envs
    # Overlap: the update of buffer u runs while rollout u+1 fills the other one.
    bufs = [RolloutBuffer(obs_space, T, N) for _ in range(2 if cfg.overlap_update else 1)]
    envs = make_vec_env(cfg)

    def rollout(buf: RolloutBuffer) -> tuple[list[dict[str, Any]], float]:
        t = time.time()
        prev_threads = torch.get_num_threads()
        if cfg.rollout_threads:
            torch.set_num_threads(cfg.rollout_threads)
        try:
            rollout_model.eval()
            episodes = collector.collect(buf)
        finally:
            if cfg.rollout_threads:
                torch.set_num_threads(prev_threads)
        return episodes, time.time() - t

    def update_on(buf: RolloutBuffer, kl_coef: float) -> tuple[dict[str, float], float]:
        t = time.time()
        stats = ppo_update(cfg, model, optimizer, buf, device, mb_rng, ref_model, kl_coef)
        return stats, time.time() - t

    def checkpoint(update: int) -> None:
        state = {"mb_rng": mb_rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                 "elapsed_s": elapsed_before + time.time() - t0}
        save_checkpoint(run_dir, model, optimizer, cfg, vocab, update, global_step,
                        resume_state=state)

    stop_path = Path(cfg.stop_file) if cfg.stop_file else None

    def stop_requested() -> bool:
        return bool((should_stop is not None and should_stop())
                    or (stop_path is not None and stop_path.exists()))

    log_path = run_dir / "log.csv"
    if resume is not None:
        trim_log(log_path, start_update)
    append = resume is not None and log_path.exists()
    with open(log_path, "a" if append else "w", newline="") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=LOG_FIELDS)
        if not append:
            writer.writeheader()

        t0 = time.time()
        start_step = global_step
        row: dict[str, Any] = {}
        stopped = False
        update = start_update
        executor = ThreadPoolExecutor(max_workers=1) if cfg.overlap_update else None
        try:
            collector = RolloutCollector(envs, RolloutPolicy(rollout_model, rollout_device),
                                         bufs[0], cfg.seed + RESUME_SEED_STRIDE * start_update,
                                         deterministic=cfg.async_deterministic,
                                         min_batch=cfg.async_min_batch)
            pending = None  # overlap: the rollout collected during the previous update
            for update in range(start_update + 1, cfg.num_updates + 1):
                buf = bufs[(update - 1) % len(bufs)]
                optimizer.param_groups[0]["lr"] = lr_at(cfg, update)
                kl_coef = ref_kl_coef_at(cfg, global_step)
                episodes, rollout_s = pending if pending is not None else rollout(buf)
                # Weights behind the policy that collected `buf`, in updates.
                policy_lag = 1 if pending is not None else 0
                global_step += N * T
                if executor is not None:
                    future = executor.submit(update_on, buf, kl_coef)
                    pending = (rollout(bufs[update % len(bufs)])
                               if update < cfg.num_updates else None)
                    stats, update_s = future.result()
                else:
                    stats, update_s = update_on(buf, kl_coef)
                sync_weights(rollout_model, model)
                session_s = time.time() - t0
                row = {
                    "update": update,
                    "global_step": global_step,
                    "elapsed_s": round(elapsed_before + session_s, 3),
                    "env_steps_per_s": round((global_step - start_step) / session_s, 2),
                    "rollout_s": round(rollout_s, 3),
                    "update_s": round(update_s, 3),
                    "lr": optimizer.param_groups[0]["lr"],
                    **episode_stats(episodes),
                    **stats,
                    "rollout_steps_per_s": round(N * T / max(rollout_s, 1e-9), 2),
                    "card_play_frac": card_play_fraction(buf.actions),
                    "ref_kl_coef": kl_coef,
                    "policy_lag": policy_lag,
                }
                writer.writerow(row)
                log_file.flush()
                saved = update % cfg.checkpoint_every == 0 or update == cfg.num_updates
                if saved:
                    checkpoint(update)
                if update < cfg.num_updates and stop_requested():
                    if not saved:
                        checkpoint(update)
                    stopped = True
                    print(f"stop requested: saved update {update} of {cfg.num_updates}")
                    break
        finally:
            if executor is not None:
                executor.shutdown(wait=True)
            envs.close()
    session_s = time.time() - t0
    done = update - start_update
    return {
        "run_dir": str(run_dir),
        "device": str(device),
        "rollout_device": str(rollout_device),
        "params": count_parameters(model),
        "updates": cfg.num_updates,
        "start_update": start_update,
        "last_update": update,
        "global_step": global_step,
        "elapsed_s": elapsed_before + session_s,
        "env_steps_per_s": (global_step - start_step) / session_s,
        "updates_per_s": done / session_s,
        "init_report": init_report,
        "stopped": stopped,
        "complete": not stopped and update == cfg.num_updates,
        "last": row,
    }


def ppo_update(cfg: PPOConfig, model: nn.Module, optimizer, buf: RolloutBuffer,
               device: torch.device, mb_rng: np.random.Generator,
               ref_model: nn.Module | None, kl_coef: float) -> dict[str, float]:
    """GAE over the buffer (bootstrapped from each env's next obs), then
    ``update_epochs`` epochs of clipped PPO on shuffled minibatches."""
    T, N = buf.actions.shape
    rewards = torch.as_tensor(buf.rewards, device=device)
    dones = torch.as_tensor(buf.dones, device=device)
    values = torch.as_tensor(buf.values, device=device)
    with torch.no_grad():
        model.eval()
        next_value = model(obs_to_tensors(buf.next_obs, device))[1]
        next_done = torch.as_tensor(buf.next_done, device=device)
        advantages = torch.zeros_like(rewards)
        lastgaelam = torch.zeros(N, device=device)
        for t in reversed(range(T)):
            if t == T - 1:
                nonterminal, nextvalues = 1.0 - next_done, next_value
            else:
                nonterminal, nextvalues = 1.0 - dones[t + 1], values[t + 1]
            delta = rewards[t] + cfg.gamma * nextvalues * nonterminal - values[t]
            lastgaelam = delta + cfg.gamma * cfg.gae_lambda * nonterminal * lastgaelam
            advantages[t] = lastgaelam
        returns = advantages + values

    b_obs = {k: torch.as_tensor(v.reshape(T * N, *v.shape[2:]), device=device)
             for k, v in buf.obs.items()}
    b_masks = torch.as_tensor(buf.masks.reshape(T * N, ACTION_DIM), device=device)
    b_actions = torch.as_tensor(buf.actions.reshape(-1), device=device)
    b_logprobs = torch.as_tensor(buf.logprobs.reshape(-1), device=device)
    b_adv = advantages.reshape(-1)
    b_returns = returns.reshape(-1)
    b_values = values.reshape(-1)
    b_kl_rows = ref_kl_rows(b_masks, cfg.ref_kl_scope) if ref_model is not None else None

    model.train()
    clipfracs: list[float] = []
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}
    kl_sum, kl_n = 0.0, 0
    batch = T * N
    idx = np.arange(batch)
    for _epoch in range(cfg.update_epochs):
        mb_rng.shuffle(idx)
        for start in range(0, batch, cfg.minibatch_size):
            mb = torch.as_tensor(idx[start:start + cfg.minibatch_size], device=device)
            mb_obs = {k: v[mb] for k, v in b_obs.items()}
            mb_mask = b_masks[mb]
            logits, newvalue = model(mb_obs)
            logp = masked_log_probs(logits, mb_mask)
            newlogprob = logp.gather(1, b_actions[mb][:, None]).squeeze(1)
            entropy = masked_entropy(logp, mb_mask)
            logratio = newlogprob - b_logprobs[mb]
            ratio = logratio.exp()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - logratio).mean()
                clipped = (ratio - 1.0).abs() > cfg.clip_coef
                clipfracs.append(clipped.float().mean().item())
            mb_adv = b_adv[mb]
            if cfg.norm_adv and len(mb) > 1:
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
            pg_loss = torch.max(
                -mb_adv * ratio,
                -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef),
            ).mean()
            if cfg.clip_vloss:
                v_unclipped = (newvalue - b_returns[mb]) ** 2
                v_clipped = b_values[mb] + torch.clamp(
                    newvalue - b_values[mb], -cfg.clip_coef, cfg.clip_coef)
                v_max = torch.max(v_unclipped, (v_clipped - b_returns[mb]) ** 2)
                v_loss = 0.5 * v_max.mean()
            else:
                v_loss = 0.5 * ((newvalue - b_returns[mb]) ** 2).mean()
            ent = entropy.mean()
            if cfg.ent_coef_strategic is None:
                ent_term = cfg.ent_coef * ent
            else:
                card = mb_mask[:, torch.as_tensor(CARD_SLOTS, device=mb_mask.device)].any(1)
                coef = torch.where(card, torch.full_like(entropy, cfg.ent_coef),
                                   torch.full_like(entropy, cfg.ent_coef_strategic))
                ent_term = (coef * entropy).mean()
            loss = pg_loss - ent_term + cfg.vf_coef * v_loss
            if ref_model is not None:
                rows = b_kl_rows[mb]
                n_rows = int(rows.sum().item())
                if n_rows:
                    with torch.no_grad():
                        ref_logits = ref_model({k: v[rows] for k, v in mb_obs.items()})[0]
                        ref_logp = masked_log_probs(ref_logits, mb_mask[rows])
                    kl = masked_kl(logp[rows], ref_logp, mb_mask[rows]).mean()
                    if kl_coef > 0:
                        loss = loss + kl_coef * kl
                    kl_sum += kl.item() * n_rows
                    kl_n += n_rows
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            stats = {"policy_loss": pg_loss.item(), "value_loss": v_loss.item(),
                     "entropy": ent.item(), "approx_kl": approx_kl.item()}
        if cfg.target_kl is not None and stats["approx_kl"] > cfg.target_kl:
            break

    y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
    var_y = np.var(y_true)
    explained = float("nan") if var_y == 0 else float(1 - np.var(y_true - y_pred) / var_y)
    return {
        **stats,
        "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
        "explained_variance": explained,
        # Mean over every in-scope state seen in this update's minibatches.
        "ref_kl": kl_sum / kl_n if kl_n else float("nan"),
    }


def _mean(xs) -> float:
    xs = list(xs)
    return float(np.mean(xs)) if xs else float("nan")


def save_checkpoint(run_dir: Path, model: nn.Module, optimizer, cfg: PPOConfig, vocab: list[str],
                    update: int, global_step: int,
                    resume_state: dict[str, Any] | None = None) -> Path:
    """Write ``ckpt_<update>.pt`` and ``latest.pt``. ``latest.pt`` is replaced
    atomically, so a run killed while saving still has the previous one."""
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "config": asdict(cfg), "vocab": vocab, "update": update,
               "global_step": global_step}
    if resume_state is not None:
        payload["resume"] = resume_state
    path = run_dir / f"ckpt_{update:06d}.pt"
    torch.save(payload, path)
    tmp = run_dir / "latest.pt.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, run_dir / "latest.pt")
    return path


def load_policy(path: str | Path, device: str = "cpu") -> tuple[BalatroPolicy, dict[str, Any]]:
    """Load a checkpoint. The checkpoint's vocabulary must match the env's
    (same registered content); compare ``payload["vocab"]`` with ``env.vocab.tokens``."""
    payload = torch.load(path, map_location=device, weights_only=False)
    c = payload["config"]
    model = BalatroPolicy(len(payload["vocab"]), d_model=c["d_model"], n_layers=c["n_layers"],
                          n_heads=c["n_heads"], ff_dim=c["ff_dim"])
    state = dict(payload["model"])
    widen_inputs(state, model.state_dict())
    # Checkpoints from before a head was added (e.g. the swap head) keep that
    # head's fresh initialisation; everything they do have must load.
    res = model.load_state_dict(state, strict=False)
    if res.unexpected_keys or any(not k.startswith("swap_") for k in res.missing_keys):
        raise RuntimeError(f"{path}: missing {res.missing_keys}, unexpected {res.unexpected_keys}")
    return model.to(device), payload
