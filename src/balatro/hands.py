"""Poker hand detection and base hand values."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum

from .cards import Card, Rank, Suit


class HandType(Enum):
    HIGH_CARD = "High Card"
    PAIR = "Pair"
    TWO_PAIR = "Two Pair"
    THREE_OF_A_KIND = "Three of a Kind"
    STRAIGHT = "Straight"
    FLUSH = "Flush"
    FULL_HOUSE = "Full House"
    FOUR_OF_A_KIND = "Four of a Kind"
    STRAIGHT_FLUSH = "Straight Flush"
    FIVE_OF_A_KIND = "Five of a Kind"
    FLUSH_HOUSE = "Flush House"
    FLUSH_FIVE = "Flush Five"


# Ordered weakest -> strongest (also the order of hand-level tables).
HAND_ORDER = list(HandType)
SECRET_HANDS = frozenset({HandType.FIVE_OF_A_KIND, HandType.FLUSH_HOUSE, HandType.FLUSH_FIVE})

# (base chips, base mult, chips per level, mult per level)
HAND_BASE: dict[HandType, tuple[int, int, int, int]] = {
    HandType.HIGH_CARD: (5, 1, 10, 1),
    HandType.PAIR: (10, 2, 15, 1),
    HandType.TWO_PAIR: (20, 2, 20, 1),
    HandType.THREE_OF_A_KIND: (30, 3, 20, 2),
    HandType.STRAIGHT: (30, 4, 30, 3),
    HandType.FLUSH: (35, 4, 15, 2),
    HandType.FULL_HOUSE: (40, 4, 25, 2),
    HandType.FOUR_OF_A_KIND: (60, 7, 30, 3),
    HandType.STRAIGHT_FLUSH: (100, 8, 40, 4),
    HandType.FIVE_OF_A_KIND: (120, 12, 35, 3),
    HandType.FLUSH_HOUSE: (140, 14, 40, 4),
    HandType.FLUSH_FIVE: (160, 16, 50, 3),
}


def hand_chips_mult(hand: HandType, level: int) -> tuple[int, int]:
    c, m, dc, dm = HAND_BASE[hand]
    lv = max(level, 1)
    return c + dc * (lv - 1), max(m + dm * (lv - 1), 1)


@dataclass(frozen=True)
class RuleFlags:
    """Joker-provided rule changes that affect hand detection."""

    four_fingers: bool = False  # flushes/straights with 4 cards
    shortcut: bool = False  # straights may skip one rank between cards
    smeared: bool = False  # hearts=diamonds, spades=clubs
    splash: bool = False  # every played card scores


@dataclass
class HandResult:
    hand: HandType
    scoring: list[Card]  # cards that score, in played order
    played: list[Card] = field(default_factory=list)  # every played card, in order
    contains: dict[HandType, list[Card]] = field(default_factory=dict)

    def has(self, h: HandType) -> bool:
        return h in self.contains


def _flush_cards(played: list[Card], need: int, smeared: bool) -> list[Card] | None:
    best: list[Card] | None = None
    for suit in Suit:
        matching = [c for c in played if c.is_suit(suit, smeared)]
        if len(matching) >= need and (best is None or len(matching) > len(best)):
            best = matching
    return best


def _straight_cards(played: list[Card], need: int, shortcut: bool) -> list[Card] | None:
    by_rank: dict[int, list[Card]] = defaultdict(list)
    for c in played:
        if c.is_stone:
            continue
        by_rank[int(c.rank)].append(c)
        if c.rank is Rank.ACE:
            by_rank[1].append(c)
    ranks = sorted(by_rank)
    if not ranks:
        return None
    max_gap = 2 if shortcut else 1
    best: list[int] | None = None
    # Longest chain of ranks where consecutive ranks differ by <= max_gap.
    for start_i in range(len(ranks)):
        chain = [ranks[start_i]]
        for r in ranks[start_i + 1 :]:
            if r - chain[-1] <= max_gap:
                chain.append(r)
            else:
                break
        if len(chain) >= need and (best is None or len(chain) > len(best)):
            best = chain
    if best is None:
        return None
    out: list[Card] = []
    seen: set[int] = set()
    for r in best:
        for c in by_rank[r]:
            if c.uid not in seen:
                seen.add(c.uid)
                out.append(c)
    # Keep played order
    order = {c.uid: i for i, c in enumerate(played)}
    return sorted(out, key=lambda c: order[c.uid])


def evaluate_hand(played: list[Card], flags: RuleFlags = RuleFlags()) -> HandResult:
    """Classify a played hand (1-5 cards) and pick its scoring cards.

    Debuffed cards still count toward the hand type (as in the game); the
    scoring pipeline skips their effects."""
    if not played:
        raise ValueError("cannot evaluate an empty hand")
    need = 4 if flags.four_fingers else 5
    order = {c.uid: i for i, c in enumerate(played)}

    def ordered(cs) -> list[Card]:
        return sorted(cs, key=lambda c: order[c.uid])

    groups: dict[Rank, list[Card]] = defaultdict(list)
    for c in played:
        if not c.is_stone:
            groups[c.rank].append(c)
    gs = sorted(groups.values(), key=lambda g: (len(g), g[0].rank), reverse=True)
    sizes = [len(g) for g in gs]

    flush = _flush_cards(played, need, flags.smeared) if len(played) >= need else None
    straight = _straight_cards(played, need, flags.shortcut) if len(played) >= need else None

    contains: dict[HandType, list[Card]] = {}
    non_stone = [c for c in played if not c.is_stone]
    if non_stone:
        top = max(non_stone, key=lambda c: (c.rank, -order[c.uid]))
        contains[HandType.HIGH_CARD] = [top]
    pairs = [g for g in gs if len(g) >= 2]
    if pairs:
        contains[HandType.PAIR] = ordered(pairs[0])
    if len(pairs) >= 2:
        contains[HandType.TWO_PAIR] = ordered(pairs[0] + pairs[1])
    if sizes and sizes[0] >= 3:
        contains[HandType.THREE_OF_A_KIND] = ordered(gs[0])
    if straight:
        contains[HandType.STRAIGHT] = straight
    if flush:
        contains[HandType.FLUSH] = flush
    if len(sizes) >= 2 and sizes[0] >= 3 and sizes[1] >= 2:
        contains[HandType.FULL_HOUSE] = ordered(gs[0] + gs[1])
    if sizes and sizes[0] >= 4:
        contains[HandType.FOUR_OF_A_KIND] = ordered(gs[0])
    if straight and flush:
        contains[HandType.STRAIGHT_FLUSH] = ordered({c.uid: c for c in straight + flush}.values())
    if sizes and sizes[0] >= 5:
        contains[HandType.FIVE_OF_A_KIND] = ordered(gs[0])
    if flush and HandType.FULL_HOUSE in contains:
        contains[HandType.FLUSH_HOUSE] = ordered(
            {c.uid: c for c in contains[HandType.FULL_HOUSE] + flush}.values()
        )
    if flush and HandType.FIVE_OF_A_KIND in contains:
        contains[HandType.FLUSH_FIVE] = ordered(
            {c.uid: c for c in contains[HandType.FIVE_OF_A_KIND] + flush}.values()
        )

    if not contains:  # only stone cards played
        hand = HandType.HIGH_CARD
        base_scoring: list[Card] = []
        contains[HandType.HIGH_CARD] = []
    else:
        hand = max(contains, key=HAND_ORDER.index)
        base_scoring = contains[hand]

    if flags.splash:
        scoring = list(played)
    else:
        ids = {c.uid for c in base_scoring}
        scoring = [c for c in played if c.uid in ids or c.is_stone]
    return HandResult(hand=hand, scoring=scoring, played=list(played), contains=contains)
