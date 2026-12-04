"""Teach the policy to play cards like its own look-ahead (one round of expert iteration).

``collect``: play games with a checkpoint plus look-ahead (``balatro.rl.lookahead``)
and save every card-play state where look-ahead ran, with the action it chose.
Use seeds away from the evaluation seeds (0-999).

``train``: fine-tune the checkpoint on those states and save a checkpoint in
the usual format, so ``eval_agent.py`` and ``train_rl.py --init-checkpoint``
take it as is. Two losses:

* ``--anchor ce`` (the plain one): cross-entropy toward look-ahead's choice on
  every state, with extra weight where it changed the policy's choice;
* ``--anchor kl``: cross-entropy only where look-ahead changed the choice, plus
  ``--kl-coef`` times the KL divergence from the original policy on every
  state, so the rest of its play stays as it was.

    uv run --extra rl python scripts/distill_lookahead.py collect runs/g_E_gamma/latest.pt \
        --seeds 1000 --seed-offset 100000 --workers 14 --out data/la_g_E.npz
    uv run --extra rl python scripts/distill_lookahead.py train runs/g_E_gamma/latest.pt \
        data/la_g_E.npz --name g_E_distill --epochs 3
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

_STATE: dict = {}


def _init(checkpoint: str, top_k: int, rollouts: int) -> None:
    import torch

    torch.set_num_threads(1)
    from balatro.rl.lookahead import Lookahead
    from balatro.rl.ppo import load_policy

    model, payload = load_policy(checkpoint, device="cpu")
    _STATE["model"] = model.eval()
    _STATE["vocab"] = payload["vocab"]
    _STATE["env_cfg"] = payload.get("config", {}).get("env", {})
    _STATE["la"] = Lookahead(
        _STATE["model"],
        payload["vocab"],
        top_k=top_k,
        rollouts=rollouts,
        strategy_features=bool(_STATE["env_cfg"].get("strategy_features", False)),
    )


def play(seed: int) -> dict:
    """One greedy game with look-ahead at card play. Returns the states where
    look-ahead ran (encoded obs, mask, chosen slot, whether it changed the
    policy's choice) and the game's result."""
    import torch

    from balatro.rl.env import BalatroMacroEnv
    from balatro.state import Phase

    ecfg, model, la = _STATE["env_cfg"], _STATE["model"], _STATE["la"]
    env = BalatroMacroEnv(
        round_mode="agent",
        deck="",
        allow_swap=bool(ecfg.get("allow_swap", False)),
        strategy_features=bool(ecfg.get("strategy_features", False)),
    )
    obs, info = env.reset(seed=seed)
    states, masks, targets, changed = [], [], [], []
    done = False
    while not done:
        mask = info["action_mask"]
        with torch.inference_mode():
            logits, _ = model({k: torch.as_tensor(v)[None] for k, v in obs.items()})
        logits = logits[0].masked_fill(~torch.as_tensor(mask), -1e9)
        if env.run.phase is Phase.ROUND:
            choice = la.choose(env.run, logits, mask, f"{seed}/{env.steps}")
            if choice.clear_rates:
                states.append(obs)
                masks.append(mask.copy())
                targets.append(choice.slot)
                changed.append(choice.changed)
            a = choice.slot
        else:
            a = int(logits.argmax())
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    return {
        "seed": seed,
        "won": bool(env.run.won),
        "ante": env.run.ante,
        "obs": states,
        "mask": masks,
        "target": targets,
        "changed": changed,
    }


def cmd_collect(a) -> None:
    from balatro.rl.imitation import BCDataset, _stack, save_dataset

    t0 = time.time()
    seeds = list(range(a.seed_offset, a.seed_offset + a.seeds))
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        a.workers, initializer=_init, initargs=(a.checkpoint, a.top_k, a.rollouts)
    ) as pool:
        games = pool.map(play, seeds, chunksize=2)
    obs = [o for g in games for o in g["obs"]]
    ds = BCDataset(
        obs=_stack(obs),
        mask=np.stack([m for g in games for m in g["mask"]]),
        target=np.array([t for g in games for t in g["target"]], dtype=np.int64),
        game=np.array([g["seed"] for g in games for _ in g["target"]], dtype=np.int64),
        vocab=list(_STATE.get("vocab") or _vocab_of(a.checkpoint)),
        stats={
            "changed": int(sum(sum(g["changed"]) for g in games)),
            "games": len(games),
            "win_rate": sum(g["won"] for g in games) / len(games),
            "mean_ante": sum(min(g["ante"], 9) for g in games) / len(games),
            "top_k": a.top_k,
            "rollouts": a.rollouts,
            "checkpoint": a.checkpoint,
        },
    )
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(
        out.with_suffix(".changed.npy"),
        np.array([c for g in games for c in g["changed"]], dtype=bool),
    )
    save_dataset(ds, out)
    print(json.dumps({**ds.stats, "states": len(ds.target), "wall_s": round(time.time() - t0)}))
    print(out)


def _vocab_of(checkpoint: str) -> list[str]:
    import torch

    return torch.load(checkpoint, map_location="cpu", weights_only=False)["vocab"]


def cmd_train(a) -> None:
    import torch
    import torch.nn.functional as F

    from balatro.rl.imitation import load_dataset, masked_logits, split_by_game
    from balatro.rl.ppo import load_policy, pick_device, save_checkpoint

    device = pick_device(a.device)
    model, payload = load_policy(a.checkpoint, device="cpu")
    model = model.to(device)
    ds = load_dataset(a.dataset)
    if list(ds.vocab) != list(payload["vocab"]):
        raise SystemExit("dataset and checkpoint vocabularies differ")
    changed = np.load(Path(a.dataset).with_suffix(".changed.npy"))
    weight = np.where(changed, a.changed_weight, 1.0).astype(np.float32)
    tr, va = split_by_game(ds, a.val_frac, seed=0)
    obs = {k: torch.as_tensor(v) for k, v in ds.obs.items()}
    mask = torch.as_tensor(ds.mask)
    target = torch.as_tensor(ds.target)
    w = torch.as_tensor(weight)
    changed_t = torch.as_tensor(changed)

    def batch(idx):
        i = torch.as_tensor(idx)
        return (
            {k: v[i].to(device) for k, v in obs.items()},
            mask[i].to(device),
            target[i].to(device),
            w[i].to(device),
        )

    def evaluate(idx) -> dict:
        model.eval()
        hit = hit_c = n_c = 0
        loss = 0.0
        with torch.no_grad():
            for s in range(0, len(idx), 1024):
                o, m, t, _ww = batch(idx[s : s + 1024])
                lg = masked_logits(model, o, m)
                loss += float(F.cross_entropy(lg, t, reduction="sum"))
                pred = lg.argmax(-1)
                hit += int((pred == t).sum())
                c = changed_t[torch.as_tensor(idx[s : s + 1024])].to(device)
                hit_c += int(((pred == t) & c).sum())
                n_c += int(c.sum())
        return {
            "loss": loss / max(len(idx), 1),
            "acc": hit / max(len(idx), 1),
            "changed_acc": hit_c / max(n_c, 1),
            "changed": n_c,
        }

    import copy

    from balatro.rl.ppo import masked_kl, masked_log_probs

    original = copy.deepcopy(model).eval()
    for prm in original.parameters():
        prm.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    rng = np.random.default_rng(0)
    print("before:", json.dumps(evaluate(va)))
    for epoch in range(1, a.epochs + 1):
        model.train()
        order = rng.permutation(tr)
        for s in range(0, len(order), a.batch_size):
            idx = order[s : s + a.batch_size]
            o, m, t, ww = batch(idx)
            lg = masked_logits(model, o, m)
            ce = F.cross_entropy(lg, t, reduction="none")
            if a.anchor == "ce":
                loss = (ce * ww).mean()
            else:
                c = changed_t[torch.as_tensor(idx)].to(device).float()
                with torch.no_grad():
                    ref = masked_log_probs(original(o)[0], m)
                kl = masked_kl(ref, masked_log_probs(lg, m), m)  # KL(original || new)
                loss = (ce * c).sum() / c.sum().clamp(min=1.0) + a.kl_coef * kl.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        print(f"epoch {epoch}:", json.dumps(evaluate(va)))
    from balatro.rl.env import EnvSpec
    from balatro.rl.ppo import PPOConfig

    c = dict(payload["config"])
    env = EnvSpec(**{k: v for k, v in c.pop("env").items() if k in EnvSpec.__dataclass_fields__})
    cfg = PPOConfig(**{k: v for k, v in c.items() if k in PPOConfig.__dataclass_fields__}, env=env)
    cfg.run_name, cfg.out_dir, cfg.init_checkpoint = a.name, a.out_dir, a.checkpoint
    run_dir = Path(a.out_dir) / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    opt_fresh = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    save_checkpoint(run_dir, model.cpu(), opt_fresh, cfg, list(payload["vocab"]), 0, 0)
    (run_dir / "distill.json").write_text(json.dumps(vars(a), indent=1, default=str))
    print(run_dir / "latest.pt")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("checkpoint")
    c.add_argument("--seeds", type=int, default=1000)
    c.add_argument("--seed-offset", type=int, default=100000)
    c.add_argument("--top-k", type=int, default=3)
    c.add_argument("--rollouts", type=int, default=4)
    c.add_argument("--workers", type=int, default=12)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_collect)
    t = sub.add_parser("train")
    t.add_argument("checkpoint")
    t.add_argument("dataset")
    t.add_argument("--name", required=True)
    t.add_argument("--out-dir", default="runs")
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument(
        "--changed-weight",
        type=float,
        default=4.0,
        help="--anchor ce: loss weight of states where look-ahead changed the choice",
    )
    t.add_argument(
        "--anchor",
        choices=("ce", "kl"),
        default="kl",
        help="kl: learn only the changed choices and stay close to the original policy "
        "elsewhere; ce: cross-entropy toward look-ahead everywhere",
    )
    t.add_argument("--kl-coef", type=float, default=1.0)
    t.add_argument("--val-frac", type=float, default=0.1)
    t.add_argument("--device", default="auto")
    t.set_defaults(func=cmd_train)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
