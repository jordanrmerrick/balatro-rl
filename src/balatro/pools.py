"""Random selection of content (bosses, tags, jokers, consumables).

Owned by the shop lane after Wave 0; the function signatures are a frozen
contract other lanes call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .registry import BOSSES, CONSUMABLES, JOKERS, TAGS, ConsumableKind, Rarity

if TYPE_CHECKING:  # pragma: no cover
    from .state import Run

RARITY_WEIGHTS = {Rarity.COMMON: 0.70, Rarity.UNCOMMON: 0.25, Rarity.RARE: 0.05}


def pick_boss(run: "Run", ante: int) -> str | None:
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


def pick_tag(run: "Run", ante: int) -> str | None:
    pool = sorted(k for k, t in TAGS.items() if t.min_ante <= ante)
    if not pool:
        return None
    return run.rng.choice("tag", pool)


def roll_rarity(run: "Run", stream: str = "rarity") -> Rarity:
    x = run.rng.random(stream)
    if x < RARITY_WEIGHTS[Rarity.COMMON]:
        return Rarity.COMMON
    if x < RARITY_WEIGHTS[Rarity.COMMON] + RARITY_WEIGHTS[Rarity.UNCOMMON]:
        return Rarity.UNCOMMON
    return Rarity.RARE


def random_joker_key(run: "Run", rarity: Rarity | None = None, stream: str = "joker") -> str | None:
    """A joker key from the pool: excludes owned jokers unless Showman, and
    legendaries unless ``rarity`` is LEGENDARY."""
    if rarity is None:
        rarity = roll_rarity(run, stream + "_rarity")
    owned = {j.key for j in run.jokers}
    showman = "showman" in run.flag_set()
    pool = sorted(
        k for k, d in JOKERS.items()
        if d.rarity is rarity and (showman or k not in owned) and d.in_pool(run)
    )
    if not pool:
        return "j_joker" if "j_joker" in JOKERS else None
    return run.rng.choice(stream, pool)


def random_consumable_key(
    run: "Run", kind: ConsumableKind, stream: str | None = None, *, allow_hidden: bool = False
) -> str | None:
    owned = {c.key for c in run.consumables}
    showman = "showman" in run.flag_set()
    pool = sorted(
        k for k, d in CONSUMABLES.items()
        if d.kind is kind and (allow_hidden or not d.hidden)
        and (showman or k not in owned) and d.in_pool(run)
    )
    if not pool:
        return None
    return run.rng.choice(stream or kind.value, pool)


def planet_for(hand) -> str | None:
    for k, d in CONSUMABLES.items():
        if d.kind is ConsumableKind.PLANET and d.hand_type is hand:
            return k
    return None
