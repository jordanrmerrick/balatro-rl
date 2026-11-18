"""Blind sizes."""

from __future__ import annotations

import math

# Base chip requirement for the Small Blind, by ante, for each scaling level.
# Index 0 is ante 0 (only reachable with Hieroglyph-style ante decreases).
ANTE_BASE = {
    1: [100, 300, 800, 2000, 5000, 11000, 20000, 35000, 50000],
    2: [100, 300, 900, 2600, 8000, 20000, 36000, 60000, 100000],
    3: [100, 300, 1000, 3200, 9000, 25000, 60000, 110000, 200000],
}

SMALL_MULT = 1.0
BIG_MULT = 1.5


def ante_base(ante: int, scaling: int = 1) -> int:
    table = ANTE_BASE[scaling]
    if ante < 1:
        return table[0]
    if ante <= 8:
        return table[ante]
    # Endless mode formula from the game.
    a, b, k = table[8], 1.6, 0.75
    c = ante - 8
    d = 1 + 0.2 * c
    amount = math.floor(a * (b + (k * c) ** d) ** c)
    mag = 10 ** math.floor(math.log10(amount) - 1)
    return int(amount - amount % mag)


def blind_target(ante: int, size_mult: float, scaling: int = 1, deck_mult: float = 1.0) -> int:
    return int(ante_base(ante, scaling) * size_mult * deck_mult)
