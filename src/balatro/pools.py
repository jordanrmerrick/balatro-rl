"""Random selection of content (bosses, tags, jokers, consumables, vouchers).

Owned by the shop lane after Wave 0; the signatures of ``pick_boss``,
``pick_tag``, ``roll_rarity``, ``random_joker_key``, ``random_consumable_key``
and ``planet_for`` are a frozen contract other lanes call.

Pool rules (Balatro 1.0.1):

* A card that is "in play" (owned joker or consumable, in the shop's main row,
  or in the open booster pack) is not offered again unless Showman is active.
* Every def's ``in_pool(run)`` must agree. Gros Michel leaves the pool once
  ``gros_michel_extinct`` is set; Cavendish joins it only then.
* Steel Joker, Stone Joker, Glass Joker, Lucky Cat and Golden Ticket need a
  card with their enhancement in the deck.
* Legendary jokers come only from an explicit ``Rarity.LEGENDARY`` request
  (The Soul); ``roll_rarity`` never returns it.
* Planets for secret hands (Five of a Kind, Flush House, Flush Five) appear
  only after that hand has been played.
* Hidden consumables (The Soul, Black Hole) only via ``allow_hidden``.
* An empty pool falls back to the game's default card (Joker, Strength,
  Pluto, Incantation) when it is registered.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from .cards import Enhancement
from .hands import SECRET_HANDS
from .registry import BOSSES, CONSUMABLES, JOKERS, TAGS, VOUCHERS, ConsumableKind, Rarity

if TYPE_CHECKING:  # pragma: no cover
    from .state import Run

RARITY_WEIGHTS = {Rarity.COMMON: 0.70, Rarity.UNCOMMON: 0.25, Rarity.RARE: 0.05}

# Jokers that only appear when the deck holds a card with this enhancement.
# Keys follow the SPEC naming rules; the jokers lanes define the jokers.
ENHANCEMENT_GATES: dict[str, Enhancement] = {
    "j_steel_joker": Enhancement.STEEL,
    "j_stone_joker": Enhancement.STONE,
    "j_glass_joker": Enhancement.GLASS,
    "j_lucky_cat": Enhancement.LUCKY,
    "j_golden_ticket": Enhancement.GOLD,
}

# What the game hands out when a pool is empty.
FALLBACK_CONSUMABLE = {
    ConsumableKind.TAROT: "c_strength",
    ConsumableKind.PLANET: "c_pluto",
    ConsumableKind.SPECTRAL: "c_incantation",
}


def pick_boss(run: Run, ante: int) -> str | None:
    showdown = ante % 8 == 0 and ante > 0
    pool = [
        k for k, b in BOSSES.items()
        if b.showdown == showdown and (showdown or b.min_ante <= ante)
    ]
    if not pool:
        pool = [k for k, b in BOSSES.items() if not b.showdown]
    if not pool:
        return None
    fresh = [k for k in pool if k not in run.used_bosses]
    if not fresh:
        for k in pool:
            run.used_bosses.discard(k)
        fresh = pool
    key = run.rng.choice("boss", sorted(fresh))
    run.used_bosses.add(key)
    return key


def pick_tag(run: Run, ante: int) -> str | None:
    pool = sorted(k for k, t in TAGS.items() if t.min_ante <= ante)
    if not pool:
        return None
    return run.rng.choice("tag", pool)


def roll_rarity(run: Run, stream: str = "rarity") -> Rarity:
    x = run.rng.random(stream)
    if x < RARITY_WEIGHTS[Rarity.COMMON]:
        return Rarity.COMMON
    if x < RARITY_WEIGHTS[Rarity.COMMON] + RARITY_WEIGHTS[Rarity.UNCOMMON]:
        return Rarity.UNCOMMON
    return Rarity.RARE


# ---------------------------------------------------------------------------
# Pool membership
# ---------------------------------------------------------------------------


def in_play_keys(run: Run) -> set[str]:
    """Keys of cards that currently exist: owned jokers and consumables, the
    shop's main row and the open pack's choices."""
    keys = {j.key for j in run.jokers} | {c.key for c in run.consumables}
    if run.shop is not None:
        keys |= {i.key for i in run.shop.cards if i.key}
    if run.pack is not None:
        keys |= {i.key for i in run.pack.choices if i.key}
    return keys


def blocked_keys(run: Run, exclude: Iterable[str] = ()) -> set[str]:
    """Keys a pool must skip: in-play cards plus ``exclude``; none under Showman."""
    if "showman" in run.flag_set():
        return set()
    return in_play_keys(run) | set(exclude)


def joker_in_pool(run: Run, key: str) -> bool:
    """Pool rules for a single joker, ignoring duplicates."""
    gate = ENHANCEMENT_GATES.get(key)
    if gate is not None and not any(c.enhancement is gate for c in run.deck):
        return False
    extinct = bool(run.flags.get("gros_michel_extinct"))
    if key == "j_gros_michel" and extinct:
        return False
    if key == "j_cavendish" and not extinct:
        return False
    return JOKERS[key].in_pool(run)


def joker_pool(run: Run, rarity: Rarity, exclude: Iterable[str] = ()) -> list[str]:
    blocked = blocked_keys(run, exclude)
    return sorted(
        k for k, d in JOKERS.items()
        if d.rarity is rarity and k not in blocked and joker_in_pool(run, k)
    )


def pick_joker_key(run: Run, rarity: Rarity | None, stream: str,
                   exclude: Iterable[str] = ()) -> str | None:
    """``random_joker_key`` that also skips ``exclude`` (cards being generated
    alongside, e.g. the rest of a booster pack)."""
    if rarity is None:
        rarity = roll_rarity(run, stream + "_rarity")
    pool = joker_pool(run, rarity, exclude)
    if not pool:
        return "j_joker" if "j_joker" in JOKERS else None
    return run.rng.choice(stream, pool)


def random_joker_key(run: Run, rarity: Rarity | None = None, stream: str = "joker") -> str | None:
    """A joker key from the pool: excludes in-play jokers unless Showman, and
    legendaries unless ``rarity`` is LEGENDARY."""
    return pick_joker_key(run, rarity, stream)


def consumable_in_pool(run: Run, key: str, *, allow_hidden: bool = False) -> bool:
    d = CONSUMABLES[key]
    if d.hidden and not allow_hidden:
        return False
    if (d.kind is ConsumableKind.PLANET and d.hand_type in SECRET_HANDS
            and run.hand_play_counts.get(d.hand_type, 0) <= 0):
        return False
    return d.in_pool(run)


def consumable_pool(run: Run, kind: ConsumableKind, exclude: Iterable[str] = (), *,
                    allow_hidden: bool = False) -> list[str]:
    blocked = blocked_keys(run, exclude)
    return sorted(
        k for k, d in CONSUMABLES.items()
        if d.kind is kind and k not in blocked
        and consumable_in_pool(run, k, allow_hidden=allow_hidden)
    )


def pick_consumable_key(run: Run, kind: ConsumableKind, stream: str | None = None,
                        exclude: Iterable[str] = (), *, allow_hidden: bool = False) -> str | None:
    pool = consumable_pool(run, kind, exclude, allow_hidden=allow_hidden)
    if not pool:
        fallback = FALLBACK_CONSUMABLE[kind]
        return fallback if fallback in CONSUMABLES else None
    return run.rng.choice(stream or kind.value, pool)


def random_consumable_key(
    run: Run, kind: ConsumableKind, stream: str | None = None, *, allow_hidden: bool = False
) -> str | None:
    return pick_consumable_key(run, kind, stream, allow_hidden=allow_hidden)


def planet_for(hand) -> str | None:
    for k, d in CONSUMABLES.items():
        if d.kind is ConsumableKind.PLANET and d.hand_type is hand:
            return k
    return None


# ---------------------------------------------------------------------------
# Vouchers
# ---------------------------------------------------------------------------


def voucher_pool(run: Run, exclude: Iterable[str] = ()) -> list[str]:
    """Unowned vouchers whose ``requires`` voucher is owned, minus ``exclude``
    and the vouchers currently on sale."""
    blocked = set(run.vouchers) | set(exclude)
    if run.shop is not None:
        blocked |= set(run.shop.vouchers)
    return sorted(
        k for k, v in VOUCHERS.items()
        if k not in blocked and (v.requires is None or v.requires in run.vouchers)
    )


def random_voucher_key(run: Run, stream: str = "voucher",
                       exclude: Iterable[str] = ()) -> str | None:
    pool = voucher_pool(run, exclude)
    if not pool:
        return None
    return run.rng.choice(stream, pool)
