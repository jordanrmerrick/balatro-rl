"""Evaluation harness: play full runs with a fixed no-shop driver.

The driver always selects the blind, always leaves the shop (skips packs) and
asks the round policy for every action inside a blind.

Usage::

    uv run python -m balatro.search.evaluate --policy search --seeds 200 --workers 4

Prints the ante-reached distribution, blinds cleared, win rate and the mean
seconds per round decision. Workers are capped at 4.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from collections import Counter
from dataclasses import dataclass
from functools import partial

from .. import actions as A
from ..engine import legal_actions, new_run, step
from ..state import Phase, Run
from .baselines import GreedyDiscardPolicy, GreedyRoundPolicy, RandomRoundPolicy
from .searcher import SearchRoundPolicy

POLICY_NAMES = ("greedy", "greedy_discard", "search", "random")
MAX_WORKERS = 4


def make_policy(name: str, seed: int = 0, samples: int = 32):
    if name == "greedy":
        return GreedyRoundPolicy()
    if name == "greedy_discard":
        return GreedyDiscardPolicy(seed=seed)
    if name == "search":
        return SearchRoundPolicy(samples=samples, seed=seed)
    if name == "random":
        return RandomRoundPolicy(seed=seed)
    raise ValueError(f"unknown policy {name!r}; choose from {POLICY_NAMES}")


@dataclass
class RunResult:
    seed: int
    ante: int  # ante reached (win_ante + 1 when won)
    won: bool
    blinds_cleared: int
    decisions: int
    decision_seconds: float


def drive_step(run: Run) -> A.Action:
    """The fixed no-shop driver's action outside rounds."""
    if run.phase is Phase.BLIND_SELECT:
        return A.SelectBlind()
    if run.phase is Phase.SHOP:
        return A.LeaveShop()
    acts = legal_actions(run)
    skip = [a for a in acts if isinstance(a, A.SkipPack)]
    return skip[0] if skip else acts[0]


def play_round(run: Run, policy, max_steps: int = 500) -> tuple[bool, int, float]:
    """Play the current round with ``policy``. Returns (cleared, decisions,
    seconds spent in ``policy.act``)."""
    decisions, seconds = 0, 0.0
    while run.phase is Phase.ROUND and decisions < max_steps:
        t0 = time.perf_counter()
        a = policy.act(run)
        seconds += time.perf_counter() - t0
        decisions += 1
        step(run, a)
    return run.phase not in (Phase.ROUND, Phase.GAME_OVER), decisions, seconds


def play_run(seed: int, policy_name: str, samples: int = 32, max_rounds: int = 100) -> RunResult:
    run = new_run(seed=seed)
    policy = make_policy(policy_name, seed=seed, samples=samples)
    cleared = decisions = 0
    seconds = 0.0
    rounds = 0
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


def evaluate(policy_name: str, seeds: list[int], workers: int = 1, samples: int = 32
             ) -> list[RunResult]:
    workers = max(1, min(workers, MAX_WORKERS))
    fn = partial(play_run, policy_name=policy_name, samples=samples)
    if workers == 1:
        return [fn(s) for s in seeds]
    with mp.get_context("spawn").Pool(workers) as pool:
        return pool.map(fn, seeds, chunksize=max(1, len(seeds) // (workers * 8)))


def summarize(policy_name: str, results: list[RunResult]) -> dict:
    n = len(results)
    decisions = sum(r.decisions for r in results)
    return {
        "policy": policy_name,
        "runs": n,
        "ante_reached": dict(sorted(Counter(r.ante for r in results).items())),
        "mean_ante": sum(r.ante for r in results) / n,
        "blinds_cleared_total": sum(r.blinds_cleared for r in results),
        "blinds_cleared_mean": sum(r.blinds_cleared for r in results) / n,
        "win_rate": sum(r.won for r in results) / n,
        "decisions": decisions,
        "mean_decision_seconds": (sum(r.decision_seconds for r in results) / decisions
                                  if decisions else 0.0),
    }


def format_summary(s: dict) -> str:
    dist = ", ".join(f"ante {a}: {c}" for a, c in s["ante_reached"].items())
    return "\n".join([
        f"policy: {s['policy']}  runs: {s['runs']}",
        f"  ante reached: {dist}",
        f"  mean ante: {s['mean_ante']:.2f}",
        (f"  blinds cleared: total {s['blinds_cleared_total']}, "
         f"mean {s['blinds_cleared_mean']:.2f} per run"),
        f"  win rate: {s['win_rate']:.3f}",
        f"  decisions: {s['decisions']}, mean {s['mean_decision_seconds'] * 1000:.2f} ms/decision",
    ])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--policy", choices=POLICY_NAMES + ("all",), default="greedy")
    p.add_argument("--seeds", type=int, default=200, help="number of seeds")
    p.add_argument("--seed-offset", type=int, default=0, help="first seed")
    p.add_argument("--workers", type=int, default=4, help=f"processes (max {MAX_WORKERS})")
    p.add_argument("--samples", type=int, default=32, help="search samples per candidate")
    args = p.parse_args(argv)
    seeds = list(range(args.seed_offset, args.seed_offset + args.seeds))
    names = POLICY_NAMES if args.policy == "all" else (args.policy,)
    for name in names:
        t0 = time.perf_counter()
        results = evaluate(name, seeds, workers=args.workers, samples=args.samples)
        print(format_summary(summarize(name, results)))
        print(f"  wall time: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
