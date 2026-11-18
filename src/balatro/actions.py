"""Actions an agent can take. All are small frozen dataclasses.

Card indices refer to positions in ``run.round.hand``; joker / consumable /
shop indices refer to positions in their lists. For ``PlayHand`` the order of
``cards`` is the left-to-right play order (it matters for scoring order).
"""

from __future__ import annotations

from dataclasses import dataclass


class Action:
    pass


# Blind select ---------------------------------------------------------------
@dataclass(frozen=True)
class SelectBlind(Action):
    pass


@dataclass(frozen=True)
class SkipBlind(Action):
    pass


@dataclass(frozen=True)
class RerollBoss(Action):
    """Director's Cut / Retcon."""


# Round ----------------------------------------------------------------------
@dataclass(frozen=True)
class PlayHand(Action):
    cards: tuple[int, ...]


@dataclass(frozen=True)
class Discard(Action):
    cards: tuple[int, ...]


# Anytime (outside terminal phases) ---------------------------------------------
@dataclass(frozen=True)
class UseConsumable(Action):
    index: int
    targets: tuple[int, ...] = ()  # hand indices


@dataclass(frozen=True)
class SellConsumable(Action):
    index: int


@dataclass(frozen=True)
class SellJoker(Action):
    index: int


@dataclass(frozen=True)
class MoveJoker(Action):
    src: int
    dst: int


# Shop -----------------------------------------------------------------------
@dataclass(frozen=True)
class BuyCard(Action):
    """Buy a card from the main shop row (joker, consumable or playing card)."""

    index: int


@dataclass(frozen=True)
class BuyAndUse(Action):
    """Buy a consumable from the shop row and use it immediately."""

    index: int


@dataclass(frozen=True)
class BuyVoucher(Action):
    index: int


@dataclass(frozen=True)
class BuyPack(Action):
    index: int


@dataclass(frozen=True)
class Reroll(Action):
    pass


@dataclass(frozen=True)
class LeaveShop(Action):
    pass


# Booster pack ---------------------------------------------------------------
@dataclass(frozen=True)
class PickPackCard(Action):
    index: int
    targets: tuple[int, ...] = ()  # hand indices, for tarot/spectral picks


@dataclass(frozen=True)
class SkipPack(Action):
    pass
