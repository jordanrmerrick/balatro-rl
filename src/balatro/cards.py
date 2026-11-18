"""Playing cards."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from enum import Enum, IntEnum


class Suit(Enum):
    SPADES = "S"
    HEARTS = "H"
    CLUBS = "C"
    DIAMONDS = "D"


class Rank(IntEnum):
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13
    ACE = 14


RANK_CHIPS = {r: (10 if Rank.TEN <= r <= Rank.KING else (11 if r == Rank.ACE else int(r))) for r in Rank}
FACE_RANKS = frozenset({Rank.JACK, Rank.QUEEN, Rank.KING})


class Enhancement(Enum):
    BONUS = "bonus"  # +30 chips
    MULT = "mult"  # +4 mult
    WILD = "wild"  # counts as every suit
    GLASS = "glass"  # x2 mult, 1 in 4 to shatter after scoring
    STEEL = "steel"  # x1.5 mult while held in hand
    STONE = "stone"  # +50 chips, no rank/suit, always scores
    GOLD = "gold"  # $3 if held in hand at end of round
    LUCKY = "lucky"  # 1/5: +20 mult, 1/15: $20


class Edition(Enum):
    FOIL = "foil"  # +50 chips
    HOLO = "holo"  # +10 mult
    POLYCHROME = "polychrome"  # x1.5 mult
    NEGATIVE = "negative"  # +1 slot (jokers / consumables only)


class Seal(Enum):
    GOLD = "gold"  # $3 when scored
    RED = "red"  # retrigger once
    BLUE = "blue"  # planet for final played hand if held at end of round
    PURPLE = "purple"  # tarot when discarded


_uid = itertools.count(1)


def next_uid() -> int:
    return next(_uid)


@dataclass(eq=False)
class Card:
    """A playing card. Identity (``uid``) matters: the same object lives in the
    run's deck and moves between draw pile / hand / discard during a round, so
    permanent changes (Hiker bonus, enhancements) persist."""

    rank: Rank
    suit: Suit
    enhancement: Enhancement | None = None
    edition: Edition | None = None
    seal: Seal | None = None
    perma_bonus: int = 0  # permanent extra chips (Hiker)
    # Transient per-round state (reset by the round engine)
    debuffed: bool = False
    face_down: bool = False
    uid: int = field(default_factory=next_uid)

    # --- rules helpers -------------------------------------------------------
    @property
    def is_stone(self) -> bool:
        return self.enhancement is Enhancement.STONE

    @property
    def is_wild(self) -> bool:
        return self.enhancement is Enhancement.WILD and not self.debuffed

    def base_chips(self) -> int:
        """Chips this card adds when it scores (before editions)."""
        if self.is_stone:
            c = 50
        else:
            c = RANK_CHIPS[self.rank]
        if self.enhancement is Enhancement.BONUS:
            c += 30
        return c + self.perma_bonus

    def is_face(self, pareidolia: bool = False) -> bool:
        if self.is_stone:
            return False
        return pareidolia or self.rank in FACE_RANKS

    def is_suit(self, suit: Suit, smeared: bool = False) -> bool:
        """Suit test used by jokers and flush detection.

        Stone cards have no suit; Wild cards are every suit; Smeared Joker
        merges Hearts/Diamonds and Spades/Clubs."""
        if self.is_stone:
            return False
        if self.is_wild:
            return True
        if self.suit is suit:
            return True
        if smeared:
            red = {Suit.HEARTS, Suit.DIAMONDS}
            return (self.suit in red) == (suit in red)
        return False

    def copy(self, new_uid: bool = True) -> "Card":
        c = Card(self.rank, self.suit, self.enhancement, self.edition, self.seal, self.perma_bonus)
        if not new_uid:
            # Same card (dry-run clone): keep its per-round state too.
            c.uid = self.uid
            c.debuffed = self.debuffed
            c.face_down = self.face_down
        return c

    def __repr__(self) -> str:
        r = {11: "J", 12: "Q", 13: "K", 14: "A"}.get(int(self.rank), str(int(self.rank)))
        extra = "".join(
            f"[{x.value}]" for x in (self.enhancement, self.edition, self.seal) if x is not None
        )
        return f"{r}{self.suit.value}{extra}"


def parse_card(s: str) -> Card:
    """Parse ``"AS"``, ``"10H"``, ``"KD"`` etc. Handy in tests."""
    s = s.strip().upper()
    rank_s, suit_s = s[:-1], s[-1]
    ranks = {"J": 11, "Q": 12, "K": 13, "A": 14, "T": 10}
    rank = Rank(ranks[rank_s] if rank_s in ranks else int(rank_s))
    return Card(rank, Suit(suit_s))


def cards(spec: str) -> list[Card]:
    """``cards("AS KS QS")`` -> list of Cards."""
    return [parse_card(x) for x in spec.split()]


def standard_deck() -> list[Card]:
    return [Card(r, s) for s in Suit for r in Rank]
