"""Behaviour cloning of the card-play head from teacher traces.

Pipeline (see ``docs/lanes/rl_imitation.md``):

1. :func:`build_dataset` replays traces (:mod:`balatro.rl.traces`) through the
   engine and encodes every teacher state with the *current*
   :func:`balatro.rl.obs.encode`, the legal mask and the teacher's slot.
   :func:`save_dataset` / :func:`load_dataset` cache the result as ``.npz``.
2. :func:`train_bc` fits :class:`~balatro.rl.model.BalatroPolicy` with masked
   cross-entropy (AdamW, warmup + cosine LR, validation split by game) and
   writes ``bc_log.csv`` plus checkpoints in the ``ppo.save_checkpoint`` format.
3. :func:`evaluate_round_play` plays the no-shop evaluation of
   :mod:`balatro.search.evaluate` with the model playing rounds greedily.

CLI (evaluation)::

    uv run --extra rl python -m balatro.rl.imitation --checkpoint runs/bc/best.pt --seeds 200
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import shutil
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .. import actions as A
from ..engine import legal_actions, new_run, step
from ..registry import load_all_content
from ..state import Phase, Run
from . import layout as L
from .obs import Vocab, encode, observation_shapes
from .traces import ReplayMismatch, load_traces, replay

# The searcher on the no-shop 200-seed setup (seeds 0..199, samples=32), as
# quoted in docs/RL_CARDPLAY_SPEC.md.
TEACHER_REFERENCE = {"blinds_cleared_mean": 3.38, "mean_ante": 1.81}


# ---------------------------------------------------------------- dataset

@dataclass
class BCDataset:
    """Encoded teacher states. ``obs[k]`` has shape ``[N, *shape_k]``;
    ``mask`` is ``[N, ACTION_DIM]`` bool; ``target`` the teacher's slot;
    ``game`` the trace seed of each state (for splitting by game)."""

    obs: dict[str, np.ndarray]
    mask: np.ndarray
    target: np.ndarray
    game: np.ndarray
    vocab: list[str]
    stats: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.target)

    def subset(self, idx: np.ndarray) -> BCDataset:
        return BCDataset({k: v[idx] for k, v in self.obs.items()}, self.mask[idx],
                         self.target[idx], self.game[idx], self.vocab, dict(self.stats))


def _stack(obs_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    shapes = observation_shapes()
    if not obs_list:
        return {k: np.zeros((0, *s), dtype=dt) for k, (s, dt) in shapes.items()}
    return {k: np.stack([o[k] for o in obs_list]) for k in shapes}


def build_dataset(trace_paths, vocab: Vocab | None = None, max_states: int | None = None,
                  clear_prob_fn: Callable[[Run], float] | None = None) -> BCDataset:
    """Replay traces and encode every teacher (``Phase.ROUND``) state.

    States are skipped (and counted) when the teacher's action has no slot
    (``skipped_no_slot``, e.g. a card at hand position 10+) or its slot is not
    in the legal mask (``skipped_masked``). A trace whose replay does not
    reproduce its stored final state is dropped whole (``replay_mismatches``).
    Stops after ``max_states`` states.
    """
    load_all_content()
    vocab = vocab or Vocab.from_registries()
    stats = {"games": 0, "states": 0, "strategic_actions": 0, "skipped_no_slot": 0,
             "skipped_masked": 0, "replay_mismatches": 0}
    chunks: list[tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]] = []
    for trace in load_traces(trace_paths):
        if max_states is not None and stats["states"] >= max_states:
            break
        obs_l, mask_l, tgt_l = [], [], []
        local = {"strategic_actions": 0, "skipped_no_slot": 0, "skipped_masked": 0}
        try:
            for run, action, is_teacher in replay(trace):
                if not is_teacher:
                    local["strategic_actions"] += 1
                    continue
                slot = L.slot_of(action)
                if slot is None:
                    local["skipped_no_slot"] += 1
                    continue
                mask, _ = L.build_mask(legal_actions(run))
                if not mask[slot]:
                    local["skipped_masked"] += 1
                    continue
                obs_l.append(encode(run, vocab, clear_prob_fn))
                mask_l.append(mask)
                tgt_l.append(slot)
        except ReplayMismatch:
            stats["replay_mismatches"] += 1
            continue
        if max_states is not None:
            keep = max_states - stats["states"]
            obs_l, mask_l, tgt_l = obs_l[:keep], mask_l[:keep], tgt_l[:keep]
        for k, v in local.items():
            stats[k] += v
        stats["games"] += 1
        stats["states"] += len(tgt_l)
        if tgt_l:
            chunks.append((_stack(obs_l), np.stack(mask_l), np.asarray(tgt_l, dtype=np.int64),
                           np.full(len(tgt_l), int(trace["seed"]), dtype=np.int64)))
    if chunks:
        obs = {k: np.concatenate([c[0][k] for c in chunks]) for k in chunks[0][0]}
        mask = np.concatenate([c[1] for c in chunks])
        target = np.concatenate([c[2] for c in chunks])
        game = np.concatenate([c[3] for c in chunks])
    else:
        obs = _stack([])
        mask = np.zeros((0, L.ACTION_DIM), dtype=bool)
        target = np.zeros(0, dtype=np.int64)
        game = np.zeros(0, dtype=np.int64)
    return BCDataset(obs, mask, target, game, list(vocab.tokens), stats)


def save_dataset(ds: BCDataset, path: str | Path, compress: bool = True) -> Path:
    """Write an ``.npz`` cache (masks bit-packed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"obs__{k}": v for k, v in ds.obs.items()}
    arrays.update(mask=np.packbits(ds.mask, axis=1), target=ds.target, game=ds.game,
                  vocab=np.asarray(ds.vocab), stats=np.asarray(json.dumps(ds.stats)))
    (np.savez_compressed if compress else np.savez)(path, **arrays)
    return path


def load_dataset(path: str | Path) -> BCDataset:
    """Load an ``.npz`` cache. Raises ``ValueError`` when its observation keys,
    shapes or dtypes differ from the current encoder (rebuild it from traces)."""
    with np.load(path, allow_pickle=False) as z:
        obs = {k[len("obs__"):]: z[k] for k in z.files if k.startswith("obs__")}
        want = observation_shapes()
        got = {k: (v.shape[1:], v.dtype) for k, v in obs.items()}
        if got != {k: (s, np.dtype(dt)) for k, (s, dt) in want.items()}:
            raise ValueError(f"{path}: cached observations do not match the current encoder; "
                             "rebuild the cache from the traces")
        mask = np.unpackbits(z["mask"], axis=1, count=L.ACTION_DIM).astype(bool)
        return BCDataset(obs, mask, z["target"], z["game"], [str(t) for t in z["vocab"]],
                         json.loads(str(z["stats"])))


def split_by_game(ds: BCDataset, val_frac: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Train / validation state indices; every game lands wholly on one side."""
    games = np.unique(ds.game)
    rng = np.random.default_rng(seed)
    n_val = round(len(games) * val_frac) if len(games) > 1 else 0
    n_val = min(max(n_val, 1 if val_frac > 0 and len(games) > 1 else 0), len(games) - 1)
    val_games = rng.permutation(games)[:n_val] if n_val else np.zeros(0, dtype=games.dtype)
    is_val = np.isin(ds.game, val_games)
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


# ---------------------------------------------------------------- training

@dataclass
class BCConfig:
    run_name: str = "bc"
    out_dir: str = "runs"
    seed: int = 0
    device: str = "auto"  # "auto" -> mps if available else cpu
    epochs: int = 10
    max_minutes: float = 30.0  # stop (after the current step) once exceeded
    batch_size: int = 256
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 200
    min_lr_frac: float = 0.05  # cosine floor, as a fraction of learning_rate
    max_grad_norm: float = 1.0
    val_frac: float = 0.1
    eval_batch_size: int = 1024
    # Model size: same defaults as PPOConfig / ppo.build_model.
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    ff_dim: int = 512


BC_LOG_FIELDS = ("epoch", "step", "elapsed_s", "lr", "train_loss", "train_acc", "val_loss",
                 "val_acc", "val_play_acc", "val_discard_acc", "val_kind_acc", "samples_per_s")


def lr_at(step: int, total: int, cfg: BCConfig) -> float:
    """Linear warmup then cosine decay to ``min_lr_frac * learning_rate``."""
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / cfg.warmup_steps
    span = max(1, total - cfg.warmup_steps)
    t = min(1.0, (step - cfg.warmup_steps) / span)
    floor = cfg.min_lr_frac * cfg.learning_rate
    return floor + (cfg.learning_rate - floor) * 0.5 * (1 + math.cos(math.pi * t))


def _torch_data(ds: BCDataset):
    import torch

    obs = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in ds.obs.items()}
    return obs, torch.from_numpy(ds.mask), torch.from_numpy(ds.target)


def masked_logits(model, obs, mask):
    import torch

    from .model import MASK_VALUE

    logits, _ = model(obs)
    return torch.where(mask, logits, torch.full_like(logits, MASK_VALUE))


def evaluate_bc(model, data, idx: np.ndarray, device, batch_size: int = 1024) -> dict[str, float]:
    """Mean masked cross-entropy and top-1 agreement with the teacher on ``idx``;
    accuracy also split by the teacher's kind (play / discard) and kind agreement."""
    import torch
    import torch.nn.functional as F

    obs, mask, target = data
    play_lo, disc_lo = L.OFFSETS["play_subset"], L.OFFSETS["discard_subset"]
    tot = {"loss": 0.0, "acc": 0, "n": 0, "play_ok": 0, "play_n": 0, "disc_ok": 0, "disc_n": 0,
           "kind_ok": 0}
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for s in range(0, len(idx), batch_size):
            b = torch.as_tensor(idx[s:s + batch_size])
            ob = {k: v[b].to(device) for k, v in obs.items()}
            tg = target[b].to(device)
            lg = masked_logits(model, ob, mask[b].to(device))
            tot["loss"] += F.cross_entropy(lg, tg, reduction="sum").item()
            pred = lg.argmax(-1)
            ok = pred == tg
            is_play = (tg >= play_lo) & (tg < disc_lo)
            is_disc = tg >= disc_lo
            pred_kind = (pred >= play_lo).long() + (pred >= disc_lo).long()
            tg_kind = is_play.long() + 2 * is_disc.long()
            tot["acc"] += ok.sum().item()
            tot["n"] += len(b)
            tot["play_ok"] += (ok & is_play).sum().item()
            tot["play_n"] += is_play.sum().item()
            tot["disc_ok"] += (ok & is_disc).sum().item()
            tot["disc_n"] += is_disc.sum().item()
            tot["kind_ok"] += (pred_kind == tg_kind).sum().item()
    model.train(was_training)
    n = max(tot["n"], 1)
    return {"loss": tot["loss"] / n, "acc": tot["acc"] / n,
            "play_acc": tot["play_ok"] / max(tot["play_n"], 1),
            "discard_acc": tot["disc_ok"] / max(tot["disc_n"], 1),
            "kind_acc": tot["kind_ok"] / n}


def ppo_config_for(cfg: BCConfig):
    """The ``PPOConfig`` stored in BC checkpoints (model size + run identity)."""
    from .ppo import PPOConfig

    return PPOConfig(run_name=cfg.run_name, out_dir=cfg.out_dir, seed=cfg.seed, device=cfg.device,
                     d_model=cfg.d_model, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                     ff_dim=cfg.ff_dim)


def train_bc(cfg: BCConfig, ds: BCDataset) -> dict[str, Any]:
    """Behaviour-clone ``ds`` into a fresh ``BalatroPolicy``.

    Writes ``<out_dir>/<run_name>/``: ``bc_config.json``, ``bc_log.csv`` (one
    row before training and one per epoch), ``ckpt_<epoch>.pt`` / ``latest.pt``
    via ``ppo.save_checkpoint``, ``best.pt`` (lowest validation loss; the
    calibrated one, for ``--ref-checkpoint``) and ``best_acc.pt`` (highest
    validation top-1 agreement; usually the stronger greedy player)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    from .model import count_parameters
    from .ppo import build_model, pick_device, save_checkpoint

    if len(ds) == 0:
        raise ValueError("empty dataset")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = pick_device(cfg.device)
    run_dir = Path(cfg.out_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ppo_cfg = ppo_config_for(cfg)
    model = build_model(ppo_cfg, len(ds.vocab)).to(device)
    # One parameter group, in model.parameters() order like PPO's Adam, so the
    # saved optimizer state is structurally loadable by a PPO resume.
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                  weight_decay=cfg.weight_decay)
    train_idx, val_idx = split_by_game(ds, cfg.val_frac, cfg.seed)
    data = _torch_data(ds)
    obs_all, mask_all, target_all = data
    steps_per_epoch = max(1, math.ceil(len(train_idx) / cfg.batch_size))
    total_steps = steps_per_epoch * cfg.epochs
    (run_dir / "bc_config.json").write_text(json.dumps({
        **asdict(cfg), "device_resolved": str(device), "params": count_parameters(model),
        "vocab_size": len(ds.vocab), "states": len(ds), "train_states": len(train_idx),
        "val_states": len(val_idx), "train_games": len(np.unique(ds.game[train_idx])),
        "val_games": len(np.unique(ds.game[val_idx])), "dataset_stats": ds.stats,
        "total_steps": total_steps}, indent=2))

    t0 = time.time()
    rows: list[dict[str, Any]] = []
    best_val = float("inf")
    best_acc = -1.0
    step_i = 0
    stopped_early = False

    def log_row(epoch: int, train_loss: float, train_acc: float, samples: int, secs: float):
        v = (evaluate_bc(model, data, val_idx, device, cfg.eval_batch_size) if len(val_idx)
             else {k: float("nan") for k in ("loss", "acc", "play_acc", "discard_acc",
                                             "kind_acc")})
        row = {"epoch": epoch, "step": step_i, "elapsed_s": round(time.time() - t0, 2),
               "lr": optimizer.param_groups[0]["lr"], "train_loss": train_loss,
               "train_acc": train_acc, "val_loss": v["loss"], "val_acc": v["acc"],
               "val_play_acc": v["play_acc"], "val_discard_acc": v["discard_acc"],
               "val_kind_acc": v["kind_acc"],
               "samples_per_s": round(samples / secs, 1) if secs > 0 else 0.0}
        writer.writerow(row)
        log_file.flush()
        rows.append(row)
        print(json.dumps(row), flush=True)
        return v["loss"], v["acc"]

    with open(run_dir / "bc_log.csv", "w", newline="") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=BC_LOG_FIELDS)
        writer.writeheader()
        init = evaluate_bc(model, data, train_idx[:cfg.eval_batch_size * 4], device,
                           cfg.eval_batch_size)
        log_row(0, init["loss"], init["acc"], 0, 0.0)
        model.train()
        for epoch in range(1, cfg.epochs + 1):
            perm = rng.permutation(train_idx)
            loss_sum = acc_sum = 0.0
            n_seen = 0
            t_ep = time.time()
            for s in range(0, len(perm), cfg.batch_size):
                for g in optimizer.param_groups:
                    g["lr"] = lr_at(step_i, total_steps, cfg)
                b = torch.as_tensor(perm[s:s + cfg.batch_size])
                ob = {k: v[b].to(device) for k, v in obs_all.items()}
                tg = target_all[b].to(device)
                lg = masked_logits(model, ob, mask_all[b].to(device))
                loss = F.cross_entropy(lg, tg)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
                step_i += 1
                loss_sum += loss.item() * len(b)
                acc_sum += (lg.argmax(-1) == tg).sum().item()
                n_seen += len(b)
                if time.time() - t0 > cfg.max_minutes * 60:
                    stopped_early = True
                    break
            val_loss, val_acc = log_row(epoch, loss_sum / max(n_seen, 1), acc_sum / max(n_seen, 1),
                               n_seen, time.time() - t_ep)
            path = save_checkpoint(run_dir, model, optimizer, ppo_cfg, ds.vocab, epoch, step_i)
            if not len(val_idx) or val_loss < best_val:
                best_val = val_loss
                shutil.copyfile(path, run_dir / "best.pt")
            if not len(val_idx) or val_acc > best_acc:
                best_acc = val_acc
                shutil.copyfile(path, run_dir / "best_acc.pt")
            if stopped_early:
                break
    return {"run_dir": str(run_dir), "device": str(device), "params": count_parameters(model),
            "steps": step_i, "elapsed_s": time.time() - t0, "stopped_early": stopped_early,
            "best_val_loss": best_val, "best_val_acc": best_acc, "first": rows[0], "last": rows[-1]}


# ---------------------------------------------------------------- evaluation

class _GreedyModelRoundPolicy:
    """Plays ``Phase.ROUND`` with a policy net: argmax of the masked logits over
    the legal slots (card slots and anytime actions), engine action via the
    slot's candidates (``default_target_chooser`` when several share a slot).
    Private stand-in for ``rl.policy_adapter.ModelRoundPolicy``."""

    def __init__(self, model, vocab: Vocab, device: str = "cpu"):
        self.model = model.eval()
        self.vocab = vocab
        self.device = device

    def act(self, run: Run) -> A.Action:
        import torch

        assert run.phase is Phase.ROUND
        legal = legal_actions(run)
        mask, cands = L.build_mask(legal)
        if not mask.any():
            return legal[0]
        obs = {k: torch.as_tensor(v, device=self.device)[None]
               for k, v in encode(run, self.vocab).items()}
        with torch.no_grad():
            logits = masked_logits(self.model, obs, torch.as_tensor(mask, device=self.device)[None])
        slot = int(logits[0].argmax())
        c = cands[slot]
        return c[0] if len(c) == 1 else L.default_target_chooser(run, c)


def load_round_policy(checkpoint: str | Path, device: str = "cpu") -> _GreedyModelRoundPolicy:
    from .ppo import load_policy

    model, payload = load_policy(checkpoint, device=device)
    return _GreedyModelRoundPolicy(model, Vocab(payload["vocab"]), device)


_EVAL_POLICY: _GreedyModelRoundPolicy | None = None


def _eval_init(checkpoint: str, device: str) -> None:
    import torch

    global _EVAL_POLICY
    torch.set_num_threads(1)
    load_all_content()
    _EVAL_POLICY = load_round_policy(checkpoint, device)


def _eval_run(seed: int, max_rounds: int = 100):
    """``search.evaluate.play_run`` with the model as round policy (same driver:
    always SelectBlind, LeaveShop, SkipPack; plain deck, stake 1)."""
    from ..search.evaluate import RunResult, drive_step, play_round

    policy = _EVAL_POLICY
    assert policy is not None
    run = new_run(seed=seed)
    cleared = decisions = rounds = 0
    seconds = 0.0
    while run.phase not in (Phase.WON, Phase.GAME_OVER) and rounds < max_rounds:
        if run.phase is Phase.ROUND:
            rounds += 1
            ok, d, s = play_round(run, policy)
            cleared += ok
            decisions += d
            seconds += s
        else:
            step(run, drive_step(run))
    return RunResult(seed, run.ante, run.won, cleared, decisions, seconds)


def evaluate_round_play(checkpoint: str | Path, seeds: int | Iterable[int] = 200,
                        workers: int = 4, seed_offset: int = 0, device: str = "cpu"
                        ) -> dict[str, Any]:
    """No-shop evaluation (``balatro.search.evaluate`` semantics) with the
    checkpoint playing every round greedily. ``seeds``: a count (seeds
    ``seed_offset..``) or explicit seeds. Workers are capped at 4. Returns
    ``search.evaluate.summarize`` output plus ``teacher_reference``."""
    from ..search.evaluate import MAX_WORKERS, summarize

    seed_list = (list(range(seed_offset, seed_offset + seeds)) if isinstance(seeds, int)
                 else list(seeds))
    workers = max(1, min(workers, MAX_WORKERS, len(seed_list)))
    t0 = time.perf_counter()
    if workers == 1:
        _eval_init(str(checkpoint), device)
        results = [_eval_run(s) for s in seed_list]
    else:
        with mp.get_context("spawn").Pool(workers, initializer=_eval_init,
                                          initargs=(str(checkpoint), device)) as pool:
            results = pool.map(_eval_run, seed_list,
                               chunksize=max(1, len(seed_list) // (workers * 8)))
    out = summarize(f"bc:{checkpoint}", results)
    out["wall_s"] = round(time.perf_counter() - t0, 2)
    out["teacher_reference"] = dict(TEACHER_REFERENCE)
    return out


def format_comparison(s: dict[str, Any]) -> str:
    from ..search.evaluate import format_summary

    t = s["teacher_reference"]
    return "\n".join([
        format_summary(s),
        f"  wall time: {s['wall_s']:.1f}s",
        (f"  vs teacher (search, samples=32): blinds cleared {s['blinds_cleared_mean']:.2f} "
         f"vs {t['blinds_cleared_mean']:.2f}, mean ante {s['mean_ante']:.2f} "
         f"vs {t['mean_ante']:.2f}"),
    ])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="No-shop round-play evaluation of a BC checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--seeds", type=int, default=200)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--json", default=None, help="also write the summary here")
    a = p.parse_args(argv)
    s = evaluate_round_play(a.checkpoint, a.seeds, a.workers, a.seed_offset)
    print(format_comparison(s))
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
