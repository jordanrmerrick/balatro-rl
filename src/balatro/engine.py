"""The run state machine: ``new_run``, ``legal_actions`` and ``step``.

Phases: BLIND_SELECT -> ROUND -> (SHOP <-> PACK) -> BLIND_SELECT ... -> WON / GAME_OVER.
SHOP and PACK actions are delegated to :mod:`balatro.shop`.
"""

from __future__ import annotations

import functools
import itertools
from typing import Any

from . import actions as A
from . import pools
from .blinds import BIG_MULT, SMALL_MULT, blind_target
from .cards import Card, Enhancement, Seal
from .hands import evaluate_hand
from .registry import DECKS, STAKES, ConsumableKind, load_all_content
from .scoring import score_hand
from .state import BlindInfo, Phase, RoundState, Run, TagInstance


class IllegalAction(Exception):
    pass


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def new_run(
    seed: int | str = 0,
    deck: str | None = None,
    stake: int = 1,
    *,
    jokers: list[str] | None = None,
    load_content: bool = True,
) -> Run:
    if load_content:
        load_all_content()
    run = Run(seed)
    # deck=None is a plain 52-card baseline with no deck effects (used by tests
    # and simple experiments); pass e.g. "b_red" for a real deck.
    run.deck_key = deck or ""
    run.stake = stake
    d = DECKS.get(deck) if deck else None
    if d is not None:
        run.deck = d.build_cards(run)
    else:
        from .cards import standard_deck

        run.deck = standard_deck()
    for s in sorted(STAKES.values(), key=lambda s: s.level):
        if s.level <= stake:
            s.apply(run)
    if d is not None:
        d.apply(run)
    run.flags["starting_deck_size"] = len(run.deck)
    for k in jokers or []:
        run.add_joker(k, force=True)
    setup_ante(run)
    return run


def setup_ante(run: Run) -> None:
    run.blinds = [
        BlindInfo("small", tag_key=pools.pick_tag(run, run.ante)),
        BlindInfo("big", tag_key=pools.pick_tag(run, run.ante)),
        BlindInfo("boss", boss_key=pools.pick_boss(run, run.ante)),
    ]
    run.blind_index = 0
    run.flags["boss_rerolls_used"] = 0
    run.phase = Phase.BLIND_SELECT


# ---------------------------------------------------------------------------
# Legal actions
# ---------------------------------------------------------------------------


def _subsets(n: int, forced: int | None) -> list[tuple[int, ...]]:
    out = []
    for k in range(1, min(5, n) + 1):
        for combo in itertools.combinations(range(n), k):
            if forced is None or forced in combo:
                out.append(combo)
    return out


@functools.lru_cache(maxsize=256)
def _card_actions(n: int, forced: int | None, can_discard: bool) -> tuple[A.Action, ...]:
    """Every play (and discard) of a hand of ``n`` cards. Actions are frozen,
    so the same objects are shared between calls; rounds rebuild these lists on
    every step otherwise."""
    subs = _subsets(n, forced)
    plays = tuple(A.PlayHand(s) for s in subs)
    return plays + tuple(A.Discard(s) for s in subs) if can_discard else plays


def _forced_index(run: Run) -> int | None:
    r = run.round
    if r is None or r.forced_card_uid is None:
        return None
    for i, c in enumerate(r.hand):
        if c.uid == r.forced_card_uid:
            return i
    return None


def anytime_actions(run: Run) -> list[A.Action]:
    out: list[A.Action] = []
    for i, j in enumerate(run.jokers):
        if not j.eternal:
            out.append(A.SellJoker(i))
    for i in range(len(run.jokers) - 1):
        out.append(A.MoveJoker(i, i + 1))
    for i in range(len(run.consumables)):
        out.append(A.SellConsumable(i))
    hand = run.round.hand if (run.round is not None and run.phase is Phase.ROUND) else []
    for i, c in enumerate(run.consumables):
        lo, hi = c.defn.targets
        for k in range(lo, min(hi, len(hand)) + 1):
            for combo in itertools.combinations(range(len(hand)), k):
                if c.defn.can_use(run, [hand[x] for x in combo]):
                    out.append(A.UseConsumable(i, combo))
    return out


def legal_actions(run: Run) -> list[A.Action]:
    p = run.phase
    if p in (Phase.GAME_OVER, Phase.WON):
        return []
    if p is Phase.BLIND_SELECT:
        out: list[A.Action] = [A.SelectBlind()]
        b = run.current_blind
        if b is not None and b.kind != "boss":
            out.append(A.SkipBlind())
        if (b is not None and b.kind == "boss" and run.can_afford(10)
                and (run.boss_rerolls < 0 or run.flags.get("boss_rerolls_used", 0) < run.boss_rerolls)):
            out.append(A.RerollBoss())
        return out + anytime_actions(run)
    if p is Phase.ROUND:
        r = run.round
        assert r is not None
        out = list(_card_actions(len(r.hand), _forced_index(run), r.discards_left > 0))
        return out + anytime_actions(run)
    from . import shop

    if p is Phase.SHOP:
        return shop.shop_actions(run) + anytime_actions(run)
    if p is Phase.PACK:
        return shop.pack_actions(run)
    raise AssertionError(p)


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------


def step(run: Run, action: A.Action, *, validate: bool = True) -> dict[str, Any]:
    """Apply ``action``. Returns an info dict (keys depend on the action)."""
    if validate and action not in legal_actions(run):
        raise IllegalAction(f"{action!r} not legal in phase {run.phase}")
    info: dict[str, Any] = {}
    match action:
        case A.SelectBlind():
            start_round(run)
        case A.SkipBlind():
            skip_blind(run)
        case A.RerollBoss():
            run.money -= 10
            run.flags["boss_rerolls_used"] = run.flags.get("boss_rerolls_used", 0) + 1
            run.blinds[2].boss_key = pools.pick_boss(run, run.ante)
        case A.PlayHand(cards=idx):
            info = play_hand(run, idx)
        case A.Discard(cards=idx):
            info = discard(run, idx)
        case A.SellJoker(index=i):
            sell_joker(run, i)
        case A.SellConsumable(index=i):
            c = run.consumables.pop(i)
            run.money += max(1, run.item_cost(c.defn.cost) // 2) + c.extra_sell_value
            run.emit("consumable_sold", cons=c)
        case A.MoveJoker(src=s, dst=d):
            j = run.jokers.pop(s)
            run.jokers.insert(d, j)
        case A.UseConsumable(index=i, targets=t):
            use_consumable(run, i, t)
        case _:
            from . import shop

            if run.phase is Phase.SHOP:
                info = shop.apply_shop_action(run, action) or {}
            elif run.phase is Phase.PACK:
                info = shop.apply_pack_action(run, action) or {}
            else:
                raise IllegalAction(repr(action))
    return info


# ---------------------------------------------------------------------------
# Blind select
# ---------------------------------------------------------------------------


def skip_blind(run: Run) -> None:
    b = run.current_blind
    assert b is not None and b.kind != "boss"
    b.state = "skipped"
    run.flags["blinds_skipped"] = run.flags.get("blinds_skipped", 0) + 1
    if b.tag_key is not None:
        add_tag(run, b.tag_key)
    run.emit("blind_skipped")
    run.blind_index += 1


def add_tag(run: Run, key: str) -> None:
    t = TagInstance(key)
    run.tags.append(t)
    if t.defn.on_acquire(run, t) and t in run.tags:
        run.tags.remove(t)


def start_round(run: Run) -> None:
    b = run.current_blind
    assert b is not None
    b.state = "current"
    boss = b.boss
    if b.kind == "small":
        size = SMALL_MULT
    elif b.kind == "big":
        size = BIG_MULT
    else:
        size = boss.size if boss is not None else 2.0
        if boss is not None and "chicot" in run.flag_set() and size > 2.0:
            size = 2.0  # a disabled Wall / Violet Vessel is a normal-size boss
    target = blind_target(run.ante, size, run.scaling, run.blind_size_mult)
    for c in run.deck:
        c.debuffed = False
        c.face_down = False
    pile = list(run.deck)
    run.rng.shuffle("shuffle", pile)
    run.round = RoundState(
        target=target,
        blind=b,
        draw_pile=pile,
        hands_left=run.hands_per_round,
        discards_left=run.discards_per_round,
        hand_size=run.hand_size,
        boss_active=boss is not None and "chicot" not in run.flag_set(),
    )
    run.round_num += 1
    run.phase = Phase.ROUND
    # Boss setup runs before jokers react, as in the game (Burglar's +3 hands
    # apply on top of The Needle's 1 hand).
    if run.round.boss_active and boss is not None:
        boss.on_blind_start(run)
    run.emit("blind_selected", blind=b)
    draw_to_hand(run)
    run.emit("round_start")
    _check_out_of_cards(run, {})


def refresh_debuffs(run: Run) -> None:
    r = run.round
    if r is None:
        return
    boss = r.blind.boss
    for c in r.hand + r.draw_pile + r.discard_pile:
        c.debuffed = bool(r.boss_active and boss is not None and boss.debuffs_card(run, c))


def draw_to_hand(run: Run, n: int | None = None) -> list[Card]:
    """Draw up to the hand size (or exactly ``n`` extra cards)."""
    r = run.round
    assert r is not None
    boss = r.blind.boss
    want = n if n is not None else max(0, run.hand_size + r.state.get("hand_size_mod", 0) - len(r.hand))
    drawn = []
    for _ in range(want):
        if not r.draw_pile:
            break
        c = r.draw_pile.pop()
        c.face_down = bool(r.boss_active and boss is not None and boss.draws_face_down(run, c))
        r.hand.append(c)
        drawn.append(c)
    refresh_debuffs(run)
    return drawn


# ---------------------------------------------------------------------------
# Round actions
# ---------------------------------------------------------------------------


def _take(run: Run, idx: tuple[int, ...]) -> list[Card]:
    r = run.round
    assert r is not None
    if not 1 <= len(idx) <= 5 or len(set(idx)) != len(idx):
        raise IllegalAction(f"bad card selection {idx}")
    if any(not 0 <= i < len(r.hand) for i in idx):
        raise IllegalAction(f"card index out of range {idx}")
    chosen = [r.hand[i] for i in idx]
    ids = {c.uid for c in chosen}
    r.hand = [c for c in r.hand if c.uid not in ids]
    return chosen


def play_hand(run: Run, idx: tuple[int, ...]) -> dict[str, Any]:
    r = run.round
    assert r is not None and r.hands_left > 0
    played = _take(run, idx)
    r.hands_left -= 1
    pta = run.flags.get("played_this_ante")
    if pta is None or pta["ante"] != run.ante:
        pta = run.flags["played_this_ante"] = {"ante": run.ante, "uids": set()}
    boss = r.blind.boss
    r.boss_triggered = False
    if r.boss_active and boss is not None:
        boss.on_hand_played(run, played)
    # Recorded after on_hand_played so The Pillar sees only earlier hands.
    pta["uids"].update(c.uid for c in played)
    pre = evaluate_hand(played, run.rule_flags())
    run.hand_play_counts[pre.hand] += 1
    run.flags["hands_played_total"] = run.flags.get("hands_played_total", 0) + 1
    ctx = score_hand(run, played, list(r.hand))
    run.last_hand_played = ctx.hand
    r.hand_types_played.append(ctx.hand)
    r.hands_played += 1
    r.score += ctx.total
    run.money += ctx.money
    for fn in ctx.deferred:
        fn(run)
    destroyed = {c.uid for c in ctx.destroyed}
    r.discard_pile.extend(c for c in played if c.uid not in destroyed)
    if ctx.destroyed:
        run.destroy_cards(ctx.destroyed)
    run.emit("hand_played", ctx=ctx)
    if r.boss_active and boss is not None:
        boss.after_hand(run)
    info = {"hand": ctx.hand, "score": ctx.total, "blocked": ctx.blocked, "round_score": r.score}
    if r.score >= r.target:
        win_round(run)
        info["round_won"] = True
    elif r.hands_left <= 0:
        for j in list(run.active_jokers()):
            if j.defn.prevents_death(run, j):
                win_round(run, saved=True)
                info["round_won"] = True
                info["saved"] = True
                break
        else:
            run.phase = Phase.GAME_OVER
            info["game_over"] = True
    else:
        draw_to_hand(run)
        _check_out_of_cards(run, info)
    return info


def _check_out_of_cards(run: Run, info: dict[str, Any]) -> None:
    """End the round if the hand is empty after drawing: the deck ran out
    (extra hands/discards) or the hand size fell to 0 (Ectoplasm, Ouija,
    The Manacle). Mr. Bones-style jokers still get their chance."""
    r = run.round
    if r is None or r.hand or r.score >= r.target:
        return
    for j in list(run.active_jokers()):
        if j.defn.prevents_death(run, j):
            win_round(run, saved=True)
            info["round_won"] = True
            info["saved"] = True
            return
    run.phase = Phase.GAME_OVER
    info["game_over"] = True


def disable_boss(run: Run) -> None:
    """Disable the current boss mid-round (Luchador, Chicot obtained mid-blind):
    undo its setup via ``BossDef.on_disable``, reset an unusual blind size to
    the standard 2x, and clear debuffs and face-down cards."""
    r = run.round
    if r is None or not r.boss_active or r.blind.kind != "boss":
        return
    boss = r.blind.boss
    r.boss_active = False
    if boss is not None:
        if boss.size > 2.0:  # The Wall / Violet Vessel shrink; The Needle keeps 1x
            r.target = blind_target(run.ante, 2.0, run.scaling, run.blind_size_mult)
        boss.on_disable(run)
    r.forced_card_uid = None
    for c in r.hand + r.draw_pile + r.discard_pile:
        c.face_down = False
    refresh_debuffs(run)
    if r.score >= r.target and run.phase is Phase.ROUND:
        win_round(run)


def discard(run: Run, idx: tuple[int, ...]) -> dict[str, Any]:
    r = run.round
    assert r is not None
    if r.discards_left <= 0:
        raise IllegalAction("no discards left")
    cards_ = _take(run, idx)
    r.discards_left -= 1
    first = r.discards_used == 0
    r.discards_used += 1
    r.discard_pile.extend(cards_)
    run.emit("discard", cards=list(cards_), first=first)
    for c in cards_:
        if c.seal is Seal.PURPLE and not c.debuffed:
            key = pools.random_consumable_key(run, ConsumableKind.TAROT, "purple_seal")
            if key:
                run.add_consumable(key)
    boss = r.blind.boss
    if r.boss_active and boss is not None:
        boss.on_discard(run, cards_)
    draw_to_hand(run)
    info: dict[str, Any] = {"discarded": len(cards_)}
    _check_out_of_cards(run, info)
    return info


def interest(run: Run) -> int:
    if run.no_interest:
        return 0
    return (min(max(run.money, 0), run.interest_cap) // 5) * run.interest_per_5


def win_round(run: Run, *, saved: bool = False) -> None:
    r = run.round
    assert r is not None
    b = r.blind
    b.state = "defeated"
    is_boss = b.kind == "boss"
    run.emit("round_end", boss=is_boss)
    # Held-in-hand end-of-round card effects
    planet_key = pools.planet_for(run.last_hand_played) if run.last_hand_played else None
    gold_money = 0
    for c in r.hand:
        if c.debuffed:
            continue
        reps = 1 + (1 if c.seal is Seal.RED else 0)
        if c.enhancement is Enhancement.GOLD:
            gold_money += 3 * reps
        if c.seal is Seal.BLUE and planet_key:
            run.add_consumable(planet_key)
    run.money += gold_money
    # Stickers
    for j in run.jokers:
        if j.perishable is not None and j.perishable > 0:
            j.perishable -= 1
            if j.perishable == 0:
                j.debuffed = True
        if j.rental:
            run.money -= 3
    # Cash out
    if saved:
        reward = 0
    elif is_boss:
        reward = b.boss.reward if b.boss is not None else 5
    elif b.kind == "big":
        reward = run.big_blind_reward
    else:
        reward = run.small_blind_reward
    breakdown = {
        "blind": reward,
        "hands": r.hands_left * run.money_per_hand,
        "discards": r.discards_left * run.money_per_discard,
        "interest": interest(run),
        "jokers": sum(j.defn.end_of_round_money(run, j) for j in run.active_jokers()),
        "gold_cards": gold_money,
    }
    run.money += sum(v for k, v in breakdown.items() if k != "gold_cards")
    run.flags["last_cashout"] = breakdown
    run.flags["unused_discards_total"] = run.flags.get("unused_discards_total", 0) + r.discards_left
    for c in run.deck:
        c.debuffed = False
        c.face_down = False
    run.round = None
    if is_boss:
        if b.boss is not None:
            b.boss.on_defeat(run)
        run.flags["bosses_defeated"] = run.flags.get("bosses_defeated", 0) + 1
        run.ante += 1
        if run.ante > run.win_ante and not run.endless:
            run.won = True
            run.phase = Phase.WON
            return
        setup_ante(run)
    else:
        run.blind_index += 1
    from . import shop

    run.phase = Phase.SHOP
    shop.enter_shop(run)


def leave_shop(run: Run) -> None:
    """Called by the shop module when the player leaves."""
    run.emit("shop_exit")
    run.shop = None
    run.phase = Phase.BLIND_SELECT


# ---------------------------------------------------------------------------
# Anytime actions
# ---------------------------------------------------------------------------


def sell_joker(run: Run, i: int) -> None:
    j = run.jokers[i]
    if j.eternal:
        raise IllegalAction("eternal jokers cannot be sold")
    run.money += run.joker_sell_value(j)
    fn = getattr(j.defn, "sold", None)
    if fn is not None and not j.debuffed:
        fn(run, j)
    run.remove_joker(j, destroyed=False)
    run.flags["jokers_sold_total"] = run.flags.get("jokers_sold_total", 0) + 1
    run.emit("joker_sold", other=j)
    if run.round is not None:
        refresh_debuffs(run)


def use_consumable(run: Run, i: int, targets: tuple[int, ...]) -> None:
    c = run.consumables[i]
    hand = run.round.hand if run.round is not None else []
    if any(not 0 <= t < len(hand) for t in targets):
        raise IllegalAction("bad consumable target")
    cards_ = [hand[t] for t in targets]
    if not c.defn.can_use(run, cards_):
        raise IllegalAction(f"cannot use {c.key}")
    run.consumables.pop(i)
    c.defn.use(run, cards_)
    if c.defn.kind in (ConsumableKind.TAROT, ConsumableKind.PLANET) and c.key != "c_fool":
        run.flags["last_tarot_or_planet"] = c.key
    run.flags.setdefault("consumable_keys_used", set()).add(c.key)
    counts = run.flags.setdefault("consumables_used", {})
    counts[c.defn.kind.value] = counts.get(c.defn.kind.value, 0) + 1
    run.emit("consumable_used", cons=c)
    if run.phase is Phase.ROUND and run.round is not None and not run.round.hand:
        draw_to_hand(run)  # e.g. Immolate destroyed the whole hand
        _check_out_of_cards(run, {})
