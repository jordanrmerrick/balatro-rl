"""Evaluate a PPO checkpoint on full games with fixed seeds, plus strategy diagnostics.

The agent plays every decision (``round_mode="agent"``), greedily (argmax over
legal actions) by default, so a seed always replays the same game. Besides the
final ante and win rate it records, at every shop visit, the money held and the
mix of jokers by category (see ``balatro.rl.strategy``), and per game the
interest earned and gold cards in the deck. These show whether the agent
snowballs its economy and moves from chips/+mult to xMult as antes grow.

    uv run --extra rl python scripts/eval_agent.py runs/v3_agent_bc/latest.pt \
        --seeds 1000 --deck "" --deck b_red --workers 12
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_STATE: dict = {}


def _init(checkpoint: str) -> None:
    import torch

    torch.set_num_threads(1)
    from balatro.rl.ppo import load_policy

    model, payload = load_policy(checkpoint, device="cpu")
    _STATE["model"] = model.eval()
    _STATE["vocab"] = payload["vocab"]


def play(args: tuple[int, str, bool, int]) -> dict:
    import torch

    from balatro.cards import Enhancement
    from balatro.rl.env import BalatroMacroEnv
    from balatro.rl.strategy import CATEGORIES, joker_category
    from balatro.state import Phase

    seed, deck, greedy, max_steps = args
    env = BalatroMacroEnv(round_mode="agent", deck=deck, max_episode_steps=max_steps)
    if env.vocab.tokens != _STATE["vocab"]:
        raise SystemExit("checkpoint vocabulary does not match the registered content")
    gen = torch.Generator().manual_seed(seed)
    obs, info = env.reset(seed=seed)
    model = _STATE["model"]
    shops: list[dict] = []
    interest = 0
    seen_cashouts = 0
    prev_phase = None
    done = False
    while not done:
        run = env.run
        if run.phase is Phase.SHOP and prev_phase is not Phase.SHOP:
            cats = Counter(joker_category(j.key) for j in run.jokers)
            shops.append({"ante": run.ante, "money": run.money,
                          "jokers": {c: cats.get(c, 0) for c in CATEGORIES}})
            co = run.flags.get("last_cashout")
            if co is not None and run.round_num != seen_cashouts:
                interest += co.get("interest", 0)
                seen_cashouts = run.round_num
        prev_phase = run.phase
        t = {k: torch.as_tensor(v)[None] for k, v in obs.items()}
        mask = torch.as_tensor(info["action_mask"])[None]
        with torch.no_grad():
            logits, _ = model(t)
        logits = logits.masked_fill(~mask, -1e9)
        a = int(logits.argmax(-1)) if greedy else int(
            torch.multinomial(torch.softmax(logits, -1), 1, generator=gen))
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    run = env.run
    ep = info.get("episode", {})
    gold = sum(1 for c in run.deck if c.enhancement is Enhancement.GOLD)
    final = Counter(joker_category(j.key) for j in run.jokers)
    return {"seed": seed, "deck": deck, "ante": run.ante, "won": bool(run.won),
            "truncated": bool(trunc and not term), "blinds": ep.get("blinds_cleared"),
            "steps": ep.get("l"), "money_end": run.money, "interest": interest,
            "gold_cards": gold, "shops": shops,
            "final_jokers": [j.key for j in run.jokers],
            "final_categories": {c: final.get(c, 0) for c in CATEGORIES}}


def summarize(games: list[dict]) -> dict:
    from balatro.rl.strategy import CATEGORIES

    n = len(games)
    ante_dist = Counter(min(g["ante"], 9) for g in games)
    by_ante_money: dict[int, list[int]] = defaultdict(list)
    by_ante_cat: dict[int, Counter] = defaultdict(Counter)
    by_ante_n: Counter = Counter()
    for g in games:
        firsts = {}
        for s in g["shops"]:
            firsts.setdefault(s["ante"], s)  # first shop of each ante
        for a, s in firsts.items():
            by_ante_money[a].append(s["money"])
            by_ante_cat[a].update(s["jokers"])
            by_ante_n[a] += 1
    won = [g for g in games if g["won"]]
    lost = [g for g in games if not g["won"]]

    def mean(xs):
        return round(sum(xs) / len(xs), 2) if xs else None

    return {
        "games": n,
        "win_rate": round(len(won) / n, 4),
        "mean_ante": mean([min(g["ante"], 9) for g in games]),
        "truncated": sum(g["truncated"] for g in games),
        "ante_reached": {a: ante_dist.get(a, 0) for a in range(1, 10)},
        "reach_ante_5plus": round(sum(1 for g in games if g["ante"] >= 5) / n, 3),
        "reach_ante_8plus": round(sum(1 for g in games if g["ante"] >= 8) / n, 3),
        "interest_per_game": mean([g["interest"] for g in games]),
        "interest_won_vs_lost": (mean([g["interest"] for g in won]),
                                 mean([g["interest"] for g in lost])),
        "gold_cards_end": mean([g["gold_cards"] for g in games]),
        "by_ante": {
            a: {"games": by_ante_n[a], "mean_money_at_shop": mean(by_ante_money[a]),
                "jokers_per_game": {c: round(by_ante_cat[a][c] / by_ante_n[a], 2)
                                    for c in CATEGORIES}}
            for a in sorted(by_ante_n)},
        "final_categories_won": {c: mean([g["final_categories"][c] for g in won])
                                 for c in CATEGORIES},
        "final_categories_lost": {c: mean([g["final_categories"][c] for g in lost])
                                  for c in CATEGORIES},
        "top_final_jokers_won": Counter(k for g in won for k in g["final_jokers"]).most_common(12),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--seeds", type=int, default=1000)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--deck", action="append", default=None,
                    help="deck key ('' = plain); repeat for several")
    ap.add_argument("--sample", action="store_true", help="sample instead of argmax")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--out", default=None, help="JSON output (default: next to checkpoint)")
    a = ap.parse_args()
    decks = a.deck if a.deck is not None else [""]
    out = Path(a.out) if a.out else Path(a.checkpoint).with_name(
        f"eval_{'sample' if a.sample else 'greedy'}_{a.seeds}.json")
    results = {}
    ctx = mp.get_context("spawn")
    for deck in decks:
        t0 = time.time()
        jobs = [(a.seed_offset + i, deck, not a.sample, a.max_steps) for i in range(a.seeds)]
        with ctx.Pool(a.workers, initializer=_init, initargs=(a.checkpoint,)) as pool:
            games = pool.map(play, jobs, chunksize=4)
        s = summarize(games)
        s["wall_s"] = round(time.time() - t0, 1)
        results[deck or "plain"] = {"summary": s, "games": games}
        print(f"deck {deck or 'plain'}: " + json.dumps({k: s[k] for k in (
            "games", "win_rate", "mean_ante", "reach_ante_5plus", "reach_ante_8plus",
            "truncated", "wall_s")}))
    out.write_text(json.dumps(results, indent=1, default=str))
    print(out)


if __name__ == "__main__":
    main()
