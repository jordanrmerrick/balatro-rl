"""PPO with action masking (CleanRL-style, single file, no SB3).

Use :func:`train` with a :class:`PPOConfig`, or ``scripts/train_rl.py``.
Outputs go to ``<out_dir>/<run_name>/``: ``config.json``, ``log.csv`` (one row
per update) and checkpoints ``ckpt_<update>.pt`` / ``latest.pt``.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .env import EnvSpec
from .layout import ACTION_DIM
from .model import BalatroPolicy, count_parameters
from .vec_env import SubprocVecEnv, SyncVecEnv


@dataclass
class PPOConfig:
    run_name: str = "ppo"
    out_dir: str = "runs"
    seed: int = 0
    device: str = "auto"  # "auto" -> mps if available else cpu
    num_envs: int = 8
    vec_env: str = "subproc"  # "subproc" | "sync"
    # Worker processes for "subproc" (None: one per env). Use fewer workers
    # than envs to pack several envs per process (much higher throughput).
    num_workers: int | None = None
    num_steps: int = 128  # rollout length per env
    total_timesteps: int = 1_000_000
    learning_rate: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None
    checkpoint_every: int = 25  # updates; the final update is always saved
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    ff_dim: int = 512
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
    raise ValueError(f"unknown vec_env {cfg.vec_env!r}")


def build_model(cfg: PPOConfig, vocab_size: int) -> BalatroPolicy:
    return BalatroPolicy(vocab_size, d_model=cfg.d_model, n_layers=cfg.n_layers,
                         n_heads=cfg.n_heads, ff_dim=cfg.ff_dim)


LOG_FIELDS = ("update", "global_step", "elapsed_s", "env_steps_per_s", "rollout_s", "update_s",
              "lr", "episodes",
              "ep_return_mean", "ep_len_mean", "ep_blinds_mean", "ep_ante_mean", "win_rate",
              "policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac",
              "explained_variance")


def train(cfg: PPOConfig) -> dict[str, Any]:
    """Run PPO. Returns a summary (throughput, final log row, paths)."""
    torch.manual_seed(cfg.seed)
    mb_rng = np.random.default_rng(cfg.seed)  # minibatch shuffling
    device = pick_device(cfg.device)
    run_dir = Path(cfg.out_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    probe = cfg.env.build()
    vocab = list(probe.vocab.tokens)
    obs_space = probe.observation_space
    del probe
    model = build_model(cfg, len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    (run_dir / "config.json").write_text(json.dumps(
        {**asdict(cfg), "device_resolved": str(device), "params": count_parameters(model),
         "vocab_size": len(vocab)}, indent=2))

    envs = make_vec_env(cfg)
    T, N = cfg.num_steps, cfg.num_envs
    buf_obs = {k: torch.zeros((T, N, *sp.shape), dtype=TORCH_DTYPES[np.dtype(sp.dtype)],
                              device=device)
               for k, sp in obs_space.spaces.items()}
    buf_masks = torch.zeros((T, N, ACTION_DIM), dtype=torch.bool, device=device)
    buf_actions = torch.zeros((T, N), dtype=torch.long, device=device)
    buf_logprobs = torch.zeros((T, N), device=device)
    buf_rewards = torch.zeros((T, N), device=device)
    buf_dones = torch.zeros((T, N), device=device)
    buf_values = torch.zeros((T, N), device=device)

    with open(run_dir / "log.csv", "w", newline="") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=LOG_FIELDS)
        writer.writeheader()

        t0 = time.time()
        global_step = 0
        row: dict[str, Any] = {}
        try:
            next_obs_np, next_mask_np = envs.reset(seed=cfg.seed)
            next_obs = obs_to_tensors(next_obs_np, device)
            next_mask = torch.as_tensor(next_mask_np, device=device)
            next_done = torch.zeros(N, device=device)
            for update in range(1, cfg.num_updates + 1):
                if cfg.anneal_lr:
                    frac = 1.0 - (update - 1.0) / cfg.num_updates
                    optimizer.param_groups[0]["lr"] = frac * cfg.learning_rate
                episodes: list[dict[str, Any]] = []
                t_rollout = time.time()
                model.eval()
                for t in range(T):
                    global_step += N
                    for k, buf in buf_obs.items():
                        buf[t] = next_obs[k]
                    buf_masks[t] = next_mask
                    buf_dones[t] = next_done
                    with torch.no_grad():
                        action, logprob, _, value = model.get_action_and_value(next_obs, next_mask)
                    buf_values[t] = value
                    buf_actions[t] = action
                    buf_logprobs[t] = logprob
                    obs_np, rew_np, done_np, mask_np, infos = envs.step(action.cpu().numpy())
                    buf_rewards[t] = torch.as_tensor(rew_np, device=device)
                    next_obs = obs_to_tensors(obs_np, device)
                    next_mask = torch.as_tensor(mask_np, device=device)
                    next_done = torch.as_tensor(done_np, dtype=torch.float32, device=device)
                    episodes.extend(info["episode"] for info in infos if "episode" in info)

                rollout_s = time.time() - t_rollout
                t_update = time.time()
                with torch.no_grad():
                    next_value = model(next_obs)[1]
                    advantages = torch.zeros_like(buf_rewards)
                    lastgaelam = torch.zeros(N, device=device)
                    for t in reversed(range(T)):
                        if t == T - 1:
                            nonterminal, nextvalues = 1.0 - next_done, next_value
                        else:
                            nonterminal, nextvalues = 1.0 - buf_dones[t + 1], buf_values[t + 1]
                        delta = (buf_rewards[t] + cfg.gamma * nextvalues * nonterminal
                                 - buf_values[t])
                        lastgaelam = delta + cfg.gamma * cfg.gae_lambda * nonterminal * lastgaelam
                        advantages[t] = lastgaelam
                    returns = advantages + buf_values

                b_obs = {k: v.reshape(T * N, *v.shape[2:]) for k, v in buf_obs.items()}
                b_masks = buf_masks.reshape(T * N, ACTION_DIM)
                b_actions = buf_actions.reshape(-1)
                b_logprobs = buf_logprobs.reshape(-1)
                b_adv = advantages.reshape(-1)
                b_returns = returns.reshape(-1)
                b_values = buf_values.reshape(-1)

                model.train()
                clipfracs: list[float] = []
                stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}
                idx = np.arange(cfg.batch_size)
                for _epoch in range(cfg.update_epochs):
                    mb_rng.shuffle(idx)
                    for start in range(0, cfg.batch_size, cfg.minibatch_size):
                        mb = torch.as_tensor(idx[start:start + cfg.minibatch_size], device=device)
                        _, newlogprob, entropy, newvalue = model.get_action_and_value(
                            {k: v[mb] for k, v in b_obs.items()}, b_masks[mb], b_actions[mb])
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
                        loss = pg_loss - cfg.ent_coef * ent + cfg.vf_coef * v_loss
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
                explained = (float("nan") if var_y == 0
                             else float(1 - np.var(y_true - y_pred) / var_y))
                elapsed = time.time() - t0
                row = {
                    "update": update,
                    "global_step": global_step,
                    "elapsed_s": round(elapsed, 3),
                    "env_steps_per_s": round(global_step / elapsed, 2),
                    "rollout_s": round(rollout_s, 3),
                    "update_s": round(time.time() - t_update, 3),
                    "lr": optimizer.param_groups[0]["lr"],
                    "episodes": len(episodes),
                    "ep_return_mean": _mean(e["r"] for e in episodes),
                    "ep_len_mean": _mean(e["l"] for e in episodes),
                    "ep_blinds_mean": _mean(e["blinds_cleared"] for e in episodes),
                    "ep_ante_mean": _mean(e["ante"] for e in episodes),
                    "win_rate": _mean(float(e["won"]) for e in episodes),
                    **stats,
                    "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
                    "explained_variance": explained,
                }
                writer.writerow(row)
                log_file.flush()
                if update % cfg.checkpoint_every == 0 or update == cfg.num_updates:
                    save_checkpoint(run_dir, model, optimizer, cfg, vocab, update, global_step)
        finally:
            envs.close()
    elapsed = time.time() - t0
    return {
        "run_dir": str(run_dir),
        "device": str(device),
        "params": count_parameters(model),
        "updates": cfg.num_updates,
        "global_step": global_step,
        "elapsed_s": elapsed,
        "env_steps_per_s": global_step / elapsed,
        "updates_per_s": cfg.num_updates / elapsed,
        "last": row,
    }


def _mean(xs) -> float:
    xs = list(xs)
    return float(np.mean(xs)) if xs else float("nan")


def save_checkpoint(run_dir: Path, model: nn.Module, optimizer, cfg: PPOConfig, vocab: list[str],
                    update: int, global_step: int) -> Path:
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "config": asdict(cfg), "vocab": vocab, "update": update,
               "global_step": global_step}
    path = run_dir / f"ckpt_{update:06d}.pt"
    torch.save(payload, path)
    torch.save(payload, run_dir / "latest.pt")
    return path


def load_policy(path: str | Path, device: str = "cpu") -> tuple[BalatroPolicy, dict[str, Any]]:
    """Load a checkpoint. The checkpoint's vocabulary must match the env's
    (same registered content); compare ``payload["vocab"]`` with ``env.vocab.tokens``."""
    payload = torch.load(path, map_location=device, weights_only=False)
    c = payload["config"]
    model = BalatroPolicy(len(payload["vocab"]), d_model=c["d_model"], n_layers=c["n_layers"],
                          n_heads=c["n_heads"], ff_dim=c["ff_dim"])
    model.load_state_dict(payload["model"])
    return model.to(device), payload
