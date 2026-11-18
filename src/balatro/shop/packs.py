"""Booster packs: contents, the temporary hand for Arcana/Spectral packs,
picking and closing.

Arcana and Spectral packs deal ``run.hand_size`` cards from a shuffled copy of
the deck into a temporary ``run.round`` (a ``RoundState`` whose blind kind is
``"pack"``) so tarots and spectrals that target cards can be used through
``engine.use_consumable``. The previous ``run.round`` is restored on close.
"""

from __future__ import annotations

import itertools

from .. import actions as A
from .. import pools
from ..cards import Edition, Seal
from ..hands import HAND_ORDER
from ..registry import CONSUMABLES, ConsumableKind
from ..state import BlindInfo, PackItem, PackState, Phase, RoundState, Run, ShopItem
from . import items as I

HAND_PACKS = frozenset({"arcana", "spectral"})
SOUL_KEY = "c_soul"
BLACK_HOLE_KEY = "c_black_hole"
SOUL_ODDS = 0.003  # per card, The Soul and Black Hole


# ---------------------------------------------------------------------------
# Contents
# ---------------------------------------------------------------------------


def most_played_planet(run: Run) -> str | None:
    """Telescope: the planet of the most played hand (ties go to the stronger
    hand, like the game's hand list order). None if nothing was played."""
    best, tally = None, 0
    for hand in reversed(HAND_ORDER):
        n = run.hand_play_counts.get(hand, 0)
        if n > tally:
            best, tally = hand, n
    return pools.planet_for(best) if best is not None else None


def _hidden_roll(run: Run, kind: ConsumableKind, exclude: list[str]) -> str | None:
    """The Soul (Tarot/Spectral) and Black Hole (Planet/Spectral) rare spawns
    in packs; Black Hole's roll comes second and wins, as in the game."""
    # RULE-UNSURE: The Soul / Black Hole follow the in-play duplicate rule (one
    # at a time unless Showman), reading the game's ``used_jokers`` that way.
    blocked = pools.blocked_keys(run, exclude)
    forced = None
    stream = "soul_" + kind.value
    if (kind in (ConsumableKind.TAROT, ConsumableKind.SPECTRAL)
            and SOUL_KEY in CONSUMABLES and SOUL_KEY not in blocked
            and run.rng.random(stream) > 1 - SOUL_ODDS):
        forced = SOUL_KEY
    if (kind in (ConsumableKind.PLANET, ConsumableKind.SPECTRAL)
            and BLACK_HOLE_KEY in CONSUMABLES and BLACK_HOLE_KEY not in blocked
            and run.rng.random(stream) > 1 - SOUL_ODDS):
        forced = BLACK_HOLE_KEY
    return forced


def _pack_consumable(run: Run, kind: ConsumableKind, stream: str,
                     exclude: list[str]) -> ShopItem | None:
    key = _hidden_roll(run, kind, exclude)
    if key is None:
        key = pools.pick_consumable_key(run, kind, stream, exclude)
    return ShopItem(kind="consumable", key=key) if key is not None else None


def standard_card_item(run: Run) -> ShopItem:
    """Standard pack card: 40% enhanced, edition at double odds (no negative),
    20% sealed (red / blue / gold / purple 5% each)."""
    enhanced = run.rng.random("standard_enhanced") > 0.6
    card = I.random_playing_card(run, "standard", enhanced=enhanced)
    card.edition = I.poll_edition(run, "standard_edition", 2.0, no_negative=True)
    if run.rng.random("standard_seal") > 0.8:
        x = run.rng.random("standard_seal_type")
        if x > 0.75:
            card.seal = Seal.RED
        elif x > 0.5:
            card.seal = Seal.BLUE
        elif x > 0.25:
            card.seal = Seal.GOLD
        else:
            card.seal = Seal.PURPLE
    return ShopItem(kind="card", card=card)


def pack_card(run: Run, kind: str, index: int, exclude: list[str]) -> ShopItem | None:
    if kind == "arcana":
        # Omen Globe: each card has a 20% chance to be a Spectral instead.
        if run.has_voucher("v_omen_globe") and run.rng.random("omen_globe") > 0.8:
            return _pack_consumable(run, ConsumableKind.SPECTRAL, "arcana_spectral", exclude)
        return _pack_consumable(run, ConsumableKind.TAROT, "arcana", exclude)
    if kind == "celestial":
        # Telescope fixes the first card; with no hand played yet it is random.
        if index == 0 and run.has_voucher("v_telescope"):
            key = most_played_planet(run)
            if key is not None:
                return ShopItem(kind="consumable", key=key)
        return _pack_consumable(run, ConsumableKind.PLANET, "celestial", exclude)
    if kind == "spectral":
        return _pack_consumable(run, ConsumableKind.SPECTRAL, "spectral_pack", exclude)
    if kind == "standard":
        return standard_card_item(run)
    if kind == "buffoon":
        item = I.joker_item(run, "buffoon", exclude)
        if item is not None:
            item.cost = 0
        return item
    raise ValueError(f"unknown pack kind {kind!r}")


def pack_choices(run: Run, pack: PackItem) -> list[ShopItem]:
    count, _ = I.PACK_SIZES[pack.kind][pack.size]
    out: list[ShopItem] = []
    for i in range(count):
        item = pack_card(run, pack.kind, i, [x.key for x in out if x.key])
        if item is not None:
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# Open / close
# ---------------------------------------------------------------------------


def _deal_pack_hand(run: Run) -> RoundState:
    # RULE-UNSURE: the pack hand is ``run.hand_size`` cards (joker deltas
    # included) from a fresh shuffle of the whole deck.
    pile = list(run.deck)
    run.rng.shuffle("pack_hand", pile)
    hand = []
    for _ in range(min(max(run.hand_size, 0), len(pile))):
        c = pile.pop()
        c.debuffed = False
        c.face_down = False
        hand.append(c)
    return RoundState(target=0, blind=BlindInfo("pack", state="current"), draw_pile=pile,
                      hand=hand, hands_left=0, discards_left=0, hand_size=run.hand_size)


def open_pack(run: Run, pack: PackItem, return_phase: Phase = Phase.SHOP) -> None:
    if run.pack is not None:
        # A second pack (e.g. two pack tags at once) opens after this one.
        run.pack.state.setdefault("queued", []).append((pack, return_phase))
        return
    _, picks = I.PACK_SIZES[pack.kind][pack.size]
    state: dict = {"pack_hand": pack.kind in HAND_PACKS}
    choices = pack_choices(run, pack)
    if state["pack_hand"]:
        state["saved_round"] = run.round
        run.round = _deal_pack_hand(run)
    run.pack = PackState(pack=pack, choices=choices, picks_left=picks,
                         return_phase=return_phase, state=state)
    run.phase = Phase.PACK
    run.emit("pack_opened", pack=pack)


def close_pack(run: Run) -> None:
    ps = run.pack
    assert ps is not None
    run.pack = None
    if ps.state.get("pack_hand"):
        run.round = ps.state.get("saved_round")
    run.phase = ps.return_phase
    queued = ps.state.get("queued", [])
    if queued:
        nxt, rp = queued[0]
        open_pack(run, nxt, rp)
        if run.pack is not None:
            run.pack.state.setdefault("queued", []).extend(queued[1:])


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


def joker_room(run: Run, item: ShopItem) -> bool:
    return item.edition is Edition.NEGATIVE or len(run.jokers) < run.joker_slots


def consumable_target_options(run: Run, key: str) -> list[tuple[int, ...]]:
    """Hand-index tuples the consumable can be used on right now (``()`` for
    untargeted cards). Evaluated with the card already in the consumable
    area, matching how ``engine.use_consumable`` checks ``can_use``."""
    defn = CONSUMABLES[key]
    hand = run.round.hand if run.round is not None else []
    lo, hi = defn.targets
    inst = run.add_consumable(key, force=True)
    try:
        out = []
        for k in range(lo, min(hi, len(hand)) + 1):
            for combo in itertools.combinations(range(len(hand)), k):
                if defn.can_use(run, [hand[x] for x in combo]):
                    out.append(combo)
        return out
    finally:
        run.consumables.remove(inst)


def use_now(run: Run, key: str, targets: tuple[int, ...]) -> None:
    """Use a consumable that is not in the consumable area (pack pick,
    Buy and Use) through the engine's normal path."""
    from ..engine import use_consumable

    run.add_consumable(key, force=True)
    use_consumable(run, len(run.consumables) - 1, targets)


def pack_actions(run: Run) -> list[A.Action]:
    ps = run.pack
    assert ps is not None
    out: list[A.Action] = []
    for i, item in enumerate(ps.choices):
        if item.kind == "joker":
            if joker_room(run, item):
                out.append(A.PickPackCard(i))
        elif item.kind == "card":
            out.append(A.PickPackCard(i))
        else:
            out += [A.PickPackCard(i, t) for t in consumable_target_options(run, item.key)]
    out.append(A.SkipPack())
    return out


def apply_pack_action(run: Run, action: A.Action) -> dict:
    from ..engine import IllegalAction

    ps = run.pack
    if ps is None:
        raise IllegalAction("no pack is open")
    if isinstance(action, A.SkipPack):
        run.emit("pack_skipped", pack=ps.pack)
        close_pack(run)
        return {"skipped": True}
    if not isinstance(action, A.PickPackCard):
        raise IllegalAction(repr(action))
    if not 0 <= action.index < len(ps.choices):
        raise IllegalAction(f"bad pack index {action.index}")
    item = ps.choices[action.index]
    if item.kind == "joker":
        if not joker_room(run, item):
            raise IllegalAction("no joker slot")
        ps.choices.pop(action.index)
        run.add_joker(item.key, item.edition, eternal=item.eternal,
                      perishable=item.perishable, rental=item.rental)
    elif item.kind == "card":
        ps.choices.pop(action.index)
        run.add_cards_to_deck([item.card])
    else:
        if action.targets not in consumable_target_options(run, item.key):
            raise IllegalAction(f"cannot use {item.key} on {action.targets}")
        ps.choices.pop(action.index)
        use_now(run, item.key, action.targets)
    ps.picks_left -= 1
    info = {"picked": item}
    if ps.picks_left <= 0 or not ps.choices:
        close_pack(run)
        info["closed"] = True
    return info
