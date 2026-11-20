"""Behaviour-clone the policy's card play from teacher traces.

Builds (or loads) the encoded dataset, trains ``BalatroPolicy`` with masked
cross-entropy and optionally runs the no-shop round-play evaluation.

Examples::

    uv run --extra rl python scripts/train_bc.py --traces data/traces_v1 \
        --cache data/bc_v1.npz --name bc_v1 --epochs 8 --max-minutes 30 --eval-seeds 200
    uv run --extra rl python scripts/train_bc.py --cache data/bc_v1.npz --name bc_small \
        --d-model 64 --n-layers 2 --ff-dim 256

Outputs go to ``<out-dir>/<name>/``: ``bc_config.json``, ``bc_log.csv``,
``ckpt_<epoch>.pt``, ``latest.pt``, ``best.pt`` (lowest validation loss) and
``best_acc.pt`` (highest validation accuracy), all in the ``ppo.save_checkpoint``
format (loadable by ``ppo.load_policy`` / ``--init-checkpoint`` /
``--ref-checkpoint``), and ``eval_best.json`` / ``eval_best_acc.json`` when
``--eval-seeds`` is set.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from balatro.rl.imitation import (
    BCConfig,
    build_dataset,
    evaluate_round_play,
    format_comparison,
    load_dataset,
    save_dataset,
    train_bc,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--traces", nargs="*", default=[], help="trace shards or directories")
    p.add_argument("--cache", default=None,
                   help=".npz dataset cache: loaded if it exists, else built from --traces "
                        "and written")
    p.add_argument("--max-states", type=int, default=None)
    p.add_argument("--name", default="bc")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto (cuda, then mps, then cpu), cuda, mps, cpu")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-minutes", type=float, default=30.0)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--ff-dim", type=int, default=512)
    p.add_argument("--eval-seeds", type=int, default=0,
                   help="after training, evaluate best.pt and best_acc.pt on this many "
                        "no-shop seeds (0 = skip)")
    p.add_argument("--eval-workers", type=int, default=4)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    t0 = time.time()
    if a.cache and Path(a.cache).exists():
        ds = load_dataset(a.cache)
        print(f"loaded {len(ds)} states from {a.cache} in {time.time() - t0:.1f}s")
    else:
        if not a.traces:
            raise SystemExit("need --traces (or an existing --cache)")
        ds = build_dataset(a.traces, max_states=a.max_states)
        print(f"built {len(ds)} states in {time.time() - t0:.1f}s: {json.dumps(ds.stats)}")
        if a.cache:
            save_dataset(ds, a.cache)
            print(f"wrote {a.cache}")
    if a.max_states is not None and len(ds) > a.max_states:
        import numpy as np

        ds = ds.subset(np.arange(a.max_states))
    cfg = BCConfig(run_name=a.name, out_dir=a.out_dir, seed=a.seed, device=a.device,
                   epochs=a.epochs, max_minutes=a.max_minutes, batch_size=a.batch_size,
                   learning_rate=a.lr, weight_decay=a.weight_decay, warmup_steps=a.warmup_steps,
                   val_frac=a.val_frac, d_model=a.d_model, n_layers=a.n_layers,
                   n_heads=a.n_heads, ff_dim=a.ff_dim)
    summary = train_bc(cfg, ds)
    print(json.dumps(summary, indent=2, default=str))
    if a.eval_seeds:
        for name in ("best", "best_acc"):
            s = evaluate_round_play(Path(summary["run_dir"]) / f"{name}.pt", a.eval_seeds,
                                    a.eval_workers)
            print(format_comparison(s))
            (Path(summary["run_dir"]) / f"eval_{name}.json").write_text(json.dumps(s, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
