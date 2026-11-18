"""Generate teacher game traces for behaviour cloning.

Rounds are played by ``SearchRoundPolicy(samples=K)``; blind/shop/pack decisions
by ``balatro.rl.traces.HeuristicStrategyPolicy``. Each worker writes its own
gzip JSON-lines shard into ``--out``; ``manifest.json`` records the settings and
the measured throughput.

Example::

    uv run --extra rl python scripts/gen_teacher_traces.py --games 2000 --workers 4 \
        --out data/traces_v1/ --samples 32

Seeds are ``seed_offset .. seed_offset + games - 1``. The default offset keeps
them away from the evaluation seeds 0..199.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

from balatro.rl.traces import generate_shard


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="data/traces_v1")
    p.add_argument("--samples", type=int, default=32, help="search samples per candidate")
    p.add_argument("--seed-offset", type=int, default=100_000, help="first game seed")
    p.add_argument("--deck", default="", help="deck key ('' = plain 52-card deck)")
    p.add_argument("--stake", type=int, default=1)
    p.add_argument("--epsilon", type=float, default=0.05, help="strategic exploration rate")
    p.add_argument("--max-actions", type=int, default=5000,
                   help="truncate a game after this many actions")
    p.add_argument("--progress-every", type=int, default=50, help="games between progress lines")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(a.workers, a.games))
    seeds = list(range(a.seed_offset, a.seed_offset + a.games))
    game_kwargs = {"deck": a.deck, "stake": a.stake, "samples": a.samples, "epsilon": a.epsilon,
                   "max_actions": a.max_actions}
    jobs = [(str(out / f"traces_s{a.seed_offset}_w{k:02d}.jsonl.gz"), seeds[k::workers])
            for k in range(workers)]
    t0 = time.perf_counter()
    if workers == 1:
        stats = [generate_shard(path, s, progress_every=a.progress_every, **game_kwargs)
                 for path, s in jobs]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            pending = [pool.apply_async(generate_shard, (path, s),
                                        {"progress_every": a.progress_every, **game_kwargs})
                       for path, s in jobs]
            stats = [r.get() for r in pending]
    wall = time.perf_counter() - t0
    games = sum(s["games"] for s in stats)
    states = sum(s["teacher_states"] for s in stats)
    per_worker = [s["games_per_hour"] for s in stats]
    summary = {
        "games": games, "workers": workers, "teacher_states": states, "wall_s": round(wall, 2),
        "games_per_hour_total": round(games / wall * 3600, 1),
        "games_per_hour_per_worker": round(sum(per_worker) / len(per_worker), 1),
        "settings": {**game_kwargs, "seed_offset": a.seed_offset},
        "shards": stats,
    }
    (out / f"manifest_s{a.seed_offset}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "shards"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
