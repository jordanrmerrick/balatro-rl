"""Evaluate a PPO checkpoint on full games with fixed seeds, plus strategy diagnostics.

The agent plays every decision (``round_mode="agent"``), greedily (argmax over
legal actions) by default, so a seed always replays the same game. Besides the
final ante and win rate it records, at every shop visit, the money held and the
mix of jokers by category (see ``balatro.rl.strategy``), and per game the
interest earned and gold cards in the deck. These show whether the agent
snowballs its economy and moves from chips/+mult to xMult as antes grow.

For every lost game it also records where the game died: the ante, the blind
(small, big or which boss), the score against the target, and the hands and
discards left. The summary's ``deaths`` section adds these up.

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


def _init(checkpoint: str, lookahead: tuple[int, int] = (0, 0)) -> None:
    import torch

    torch.set_num_threads(1)
    from balatro.rl.ppo import load_policy

    model, payload = load_policy(checkpoint, device="cpu")
    _STATE["model"] = model.eval()
    _STATE["vocab"] = payload["vocab"]
    _STATE["env_cfg"] = payload.get("config", {}).get("env", {})
    _STATE["lookahead"] = None
    if lookahead[0] > 0:
        from balatro.rl.lookahead import Lookahead

        _STATE["lookahead"] = Lookahead(
            _STATE["model"], payload["vocab"], top_k=lookahead[0], rollouts=lookahead[1],
            strategy_features=bool(_STATE["env_cfg"].get("strategy_features", False)))


def play(args: tuple[int, str, bool, int]) -> dict:
    import torch

    from balatro import actions as A
    from balatro.cards import Enhancement
    from balatro.rl.env import BalatroMacroEnv
    from balatro.rl.strategy import CATEGORIES, joker_category
    from balatro.state import Phase

    seed, deck, greedy, max_steps = args
    ecfg = _STATE["env_cfg"]
    env = BalatroMacroEnv(round_mode="agent", deck=deck, max_episode_steps=max_steps,
                          allow_swap=bool(ecfg.get("allow_swap", False)),
                          strategy_features=bool(ecfg.get("strategy_features", False)))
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
    looked = changed = 0
    while not done:
        run = env.run
        if run.phase is Phase.SHOP and prev_phase not in (Phase.SHOP, Phase.PACK):
            cats = Counter(joker_category(j.key) for j in run.jokers)
            shops.append({"ante": run.ante, "money": run.money,
                          "jokers": {c: cats.get(c, 0) for c in CATEGORIES},
                          "rerolls": 0, "free_rerolls_left": 0, "bought": [],
                          "sold": [], "packs": 0, "money_leave": None,
                          "reroll_spend": 0, "after_reroll_buys": 0,
                          "slots_full": len(run.jokers) >= run.joker_slots})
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
        la = _STATE.get("lookahead")
        if la is not None and greedy and run.phase is Phase.ROUND:
            choice = la.choose(run, logits[0], info["action_mask"], f"{seed}/{env.steps}")
            a = choice.slot
            looked += 1 if choice.clear_rates else 0
            changed += choice.changed
        else:
            a = int(logits.argmax(-1)) if greedy else int(
                torch.multinomial(torch.softmax(logits, -1), 1, generator=gen))
        action = env.engine_action(a)
        cur = shops[-1] if shops and run.phase in (Phase.SHOP, Phase.PACK) else None
        swap = env._swaps.get(a)
        if cur is not None and swap is not None:
            cur.setdefault("swaps", []).append(
                (run.jokers[swap[1]].key, run.shop.cards[swap[0]].key))
            cur["sold"].append(run.jokers[swap[1]].key)
            cur["bought"].append(run.shop.cards[swap[0]].key)
        elif cur is not None:
            if isinstance(action, A.Reroll):
                cur["rerolls"] += 1
                if run.shop.free_rerolls <= 0:
                    cur["reroll_spend"] += run.shop.reroll_cost
            elif isinstance(action, (A.BuyCard, A.BuyAndUse)):
                it = run.shop.cards[action.index]
                cur["bought"].append(it.key or "card")
                if cur["rerolls"] > 0:
                    cur["after_reroll_buys"] += 1
            elif isinstance(action, A.BuyPack):
                cur["packs"] += 1
            elif isinstance(action, A.BuyVoucher):
                cur.setdefault("vouchers", []).append(run.shop.vouchers[action.index])
            elif isinstance(action, A.SellJoker):
                cur["sold"].append(run.jokers[action.index].key)
            elif isinstance(action, A.LeaveShop):
                cur["money_leave"] = run.money
                cur["free_rerolls_left"] = run.shop.free_rerolls
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    run = env.run
    ep = info.get("episode", {})
    gold = sum(1 for c in run.deck if c.enhancement is Enhancement.GOLD)
    final = Counter(joker_category(j.key) for j in run.jokers)
    death = None
    if run.phase is Phase.GAME_OVER and run.round is not None:
        r = run.round
        death = {"ante": run.ante, "blind": r.blind.kind, "boss": r.blind.boss_key,
                 "target": r.target, "score": r.score,
                 "short_frac": round(1.0 - r.score / max(r.target, 1), 4),
                 "hands_left": r.hands_left, "discards_left": r.discards_left,
                 "hands_played": r.hands_played, "money": run.money,
                 "jokers": [j.key for j in run.jokers]}
    return {"seed": seed, "deck": deck, "ante": run.ante, "won": bool(run.won),
            "death": death, "lookahead": {"decisions": looked, "changed": changed},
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
    shop_rows = [(g["won"], s) for g in games for s in g["shops"]]
    reroll_by_ante: dict[int, list] = defaultdict(list)
    for _, s in shop_rows:
        reroll_by_ante[s["ante"]].append(s)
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
        "shop_by_ante": {
            a: {"shops": len(v),
                "rerolls_per_shop": mean([s["rerolls"] for s in v]),
                "share_shops_with_reroll": mean([float(s["rerolls"] > 0) for s in v]),
                "reroll_spend_per_shop": mean([s["reroll_spend"] for s in v]),
                "buys_per_shop": mean([len(s["bought"]) for s in v]),
                "packs_per_shop": mean([s["packs"] for s in v]),
                "sells_per_shop": mean([len(s["sold"]) for s in v]),
                "swaps_per_shop": mean([len(s.get("swaps", [])) for s in v]),
                "money_enter": mean([s["money"] for s in v]),
                "money_leave": mean([s["money_leave"] for s in v if s["money_leave"] is not None]),
                "share_slots_full": mean([float(s["slots_full"]) for s in v]),
                "unused_free_rerolls": mean([s["free_rerolls_left"] for s in v])}
            for a, v in sorted(reroll_by_ante.items())},
        "rerolls_per_shop_won_vs_lost": (mean([s["rerolls"] for w, s in shop_rows if w]),
                                         mean([s["rerolls"] for w, s in shop_rows if not w])),
        "final_categories_won": {c: mean([g["final_categories"][c] for g in won])
                                 for c in CATEGORIES},
        "final_categories_lost": {c: mean([g["final_categories"][c] for g in lost])
                                  for c in CATEGORIES},
        "top_final_jokers_won": Counter(k for g in won for k in g["final_jokers"]).most_common(12),
        "vouchers_per_game": mean([sum(len(s.get("vouchers", [])) for s in g["shops"])
                                   for g in games]),
        "deaths": death_summary([g["death"] for g in lost if g.get("death")]),
        "lookahead_changed_per_game": mean([g.get("lookahead", {}).get("changed", 0)
                                            for g in games]),
    }


def death_summary(deaths: list[dict]) -> dict:
    """Where lost games ended: by blind and ante, the bosses that end the most
    runs, and how close the last round came (``short_frac`` = share of the
    target missing)."""
    n = len(deaths)
    if not n:
        return {"games": 0}
    by_blind = Counter(d["blind"] for d in deaths)
    by_ante_blind = Counter(f"{d['ante']}/{d['blind']}" for d in deaths)
    short = sorted(d["short_frac"] for d in deaths)
    return {
        "games": n,
        "by_blind": {k: round(v / n, 3) for k, v in by_blind.most_common()},
        "by_ante_blind": dict(sorted(by_ante_blind.items(),
                                     key=lambda kv: (int(kv[0].split("/")[0]), kv[0]))),
        "top_bosses": Counter(d["boss"] for d in deaths if d["boss"]).most_common(10),
        "short_frac_median": short[n // 2],
        "share_within_10pct": round(sum(1 for x in short if x <= 0.10) / n, 3),
        "share_within_25pct": round(sum(1 for x in short if x <= 0.25) / n, 3),
        "share_under_half": round(sum(1 for x in short if x > 0.5) / n, 3),
        "discards_left_mean": round(sum(d["discards_left"] for d in deaths) / n, 2),
        "money_mean": round(sum(d["money"] for d in deaths) / n, 1),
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
    ap.add_argument("--lookahead", type=int, nargs=2, default=(0, 0), metavar=("TOP_K", "ROLLOUTS"),
                    help="at card-play decisions, try the policy's TOP_K card actions in ROLLOUTS "
                         "reshuffled copies each and keep the one that clears most (greedy only)")
    a = ap.parse_args()
    decks = a.deck if a.deck is not None else [""]
    out = Path(a.out) if a.out else Path(a.checkpoint).with_name(
        f"eval_{'sample' if a.sample else 'greedy'}_{a.seeds}.json")
    results = {}
    ctx = mp.get_context("spawn")
    for deck in decks:
        t0 = time.time()
        jobs = [(a.seed_offset + i, deck, not a.sample, a.max_steps) for i in range(a.seeds)]
        with ctx.Pool(a.workers, initializer=_init,
                      initargs=(a.checkpoint, tuple(a.lookahead))) as pool:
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
