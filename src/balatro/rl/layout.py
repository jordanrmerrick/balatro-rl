"""Fixed-size macro action space for the RL agent.

Every strategic engine action (outside ``Phase.ROUND``) maps to one slot of a
flat ``Discrete(ACTION_DIM)`` space. Slot groups are laid out in
``SLOT_GROUPS`` order; the model builds its logits in the same order.

Several engine actions can share a slot when they differ only in card targets
(``PickPackCard(i, targets)``, ``UseConsumable(i, targets)``). The env then
picks one of them with a target chooser (see :func:`default_target_chooser`).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np

from .. import actions as A
from ..state import Run

MAX_JOKERS = 10
MAX_CONSUMABLES = 6
MAX_SHOP_CARDS = 6
MAX_SHOP_VOUCHERS = 3
MAX_SHOP_PACKS = 4
MAX_PACK_CHOICES = 6
# Card play: hand positions 0..MAX_HAND-1 are addressable. Cards beyond that
# (hand sizes over 10 are rare) cannot be selected by the agent.
MAX_HAND = 10
MAX_SELECT = 5
# Every subset of hand positions of size 1..5, in a fixed order (sizes
# ascending, then lexicographic). Subset k is slot ``play_subset[k]`` /
# ``discard_subset[k]``; its cards are played in ascending position order.
SUBSETS: tuple[tuple[int, ...], ...] = tuple(
    c for k in range(1, MAX_SELECT + 1) for c in itertools.combinations(range(MAX_HAND), k))
SUBSET_INDEX: dict[tuple[int, ...], int] = {s: i for i, s in enumerate(SUBSETS)}

# (group name, slot count). Global groups are single slots predicted from the
# CLS token; the rest are predicted from the matching entity tokens.
SLOT_GROUPS: tuple[tuple[str, int], ...] = (
    ("select_blind", 1),
    ("skip_blind", 1),
    ("reroll_boss", 1),
    ("reroll", 1),
    ("leave_shop", 1),
    ("skip_pack", 1),
    ("buy_card", MAX_SHOP_CARDS),
    ("buy_and_use", MAX_SHOP_CARDS),
    ("buy_voucher", MAX_SHOP_VOUCHERS),
    ("buy_pack", MAX_SHOP_PACKS),
    ("pick_pack_card", MAX_PACK_CHOICES),
    ("sell_joker", MAX_JOKERS),
    ("move_joker_right", MAX_JOKERS - 1),
    ("sell_consumable", MAX_CONSUMABLES),
    ("use_consumable", MAX_CONSUMABLES),
    # Card play (Phase.ROUND, when the agent plays rounds itself). Kept last so
    # the strategic slot indices above stay stable.
    ("play_subset", len(SUBSETS)),
    ("discard_subset", len(SUBSETS)),
    # Swap (env macro, not an engine action): sell owned joker j, then buy shop
    # card i, as one decision. Slot index i * MAX_JOKERS + j. Only unmasked when
    # the env allows swaps (BalatroMacroEnv(allow_swap=True)).
    ("swap_joker", MAX_SHOP_CARDS * MAX_JOKERS),
)
CARD_GROUPS = ("play_subset", "discard_subset")
PAIR_GROUPS = ("swap_joker",)
GLOBAL_GROUPS = ("select_blind", "skip_blind", "reroll_boss", "reroll", "leave_shop", "skip_pack")

OFFSETS: dict[str, int] = {}
_o = 0
for _name, _n in SLOT_GROUPS:
    OFFSETS[_name] = _o
    _o += _n
ACTION_DIM = _o
del _o, _name, _n

TargetChooser = Callable[[Run, list[A.Action]], A.Action]


def _indexed(group: str, i: int) -> int | None:
    n = dict(SLOT_GROUPS)[group]
    return OFFSETS[group] + i if 0 <= i < n else None


def _subset_index(cards: tuple[int, ...]) -> int | None:
    k = SUBSET_INDEX.get(cards)  # the engine lists cards in ascending order
    return k if k is not None else SUBSET_INDEX.get(tuple(sorted(cards)))


def slot_of(action: A.Action) -> int | None:
    """The slot an engine action maps to, or None if it has no slot (e.g. a
    shop index beyond the padding, a non-adjacent joker move, a card at hand
    position 10+)."""
    match action:
        # Card actions first: they are most of the legal actions in a round.
        case A.PlayHand(cards=c):
            k = _subset_index(c)
            return None if k is None else OFFSETS["play_subset"] + k
        case A.Discard(cards=c):
            k = _subset_index(c)
            return None if k is None else OFFSETS["discard_subset"] + k
        case A.SelectBlind():
            return OFFSETS["select_blind"]
        case A.SkipBlind():
            return OFFSETS["skip_blind"]
        case A.RerollBoss():
            return OFFSETS["reroll_boss"]
        case A.Reroll():
            return OFFSETS["reroll"]
        case A.LeaveShop():
            return OFFSETS["leave_shop"]
        case A.SkipPack():
            return OFFSETS["skip_pack"]
        case A.BuyCard(index=i):
            return _indexed("buy_card", i)
        case A.BuyAndUse(index=i):
            return _indexed("buy_and_use", i)
        case A.BuyVoucher(index=i):
            return _indexed("buy_voucher", i)
        case A.BuyPack(index=i):
            return _indexed("buy_pack", i)
        case A.PickPackCard(index=i):
            return _indexed("pick_pack_card", i)
        case A.SellJoker(index=i):
            return _indexed("sell_joker", i)
        case A.MoveJoker(src=s, dst=d):
            return _indexed("move_joker_right", s) if d == s + 1 else None
        case A.SellConsumable(index=i):
            return _indexed("sell_consumable", i)
        case A.UseConsumable(index=i):
            return _indexed("use_consumable", i)
    return None


def swap_slot(shop_index: int, joker_index: int) -> int | None:
    if 0 <= shop_index < MAX_SHOP_CARDS and 0 <= joker_index < MAX_JOKERS:
        return OFFSETS["swap_joker"] + shop_index * MAX_JOKERS + joker_index
    return None


def swap_of(slot: int) -> tuple[int, int] | None:
    """(shop index, joker index) of a swap slot, or None for other slots."""
    k = slot - OFFSETS["swap_joker"]
    if 0 <= k < MAX_SHOP_CARDS * MAX_JOKERS:
        return divmod(k, MAX_JOKERS)
    return None


def subset_membership() -> np.ndarray:
    """[len(SUBSETS), MAX_HAND] 0/1 matrix: which hand positions each subset uses."""
    m = np.zeros((len(SUBSETS), MAX_HAND), dtype=np.float32)
    for i, s in enumerate(SUBSETS):
        m[i, list(s)] = 1.0
    return m


def slot_name(slot: int) -> str:
    for name, n in SLOT_GROUPS:
        o = OFFSETS[name]
        if o <= slot < o + n:
            return name if n == 1 else f"{name}[{slot - o}]"
    raise ValueError(slot)


_PLAY, _DISCARD = A.PlayHand, A.Discard


def build_mask(legal: list[A.Action]) -> tuple[np.ndarray, dict[int, list[A.Action]]]:
    """Mask over slots plus, for each unmasked slot, the legal engine actions
    that map to it (in engine order).

    Plays and discards (most of a round's legal actions) take a fast path: an
    exact type check and one subset lookup instead of :func:`slot_of`'s match;
    the mask is written once at the end."""
    slots: list[int] = []
    cands: dict[int, list[A.Action]] = {}
    subset = SUBSET_INDEX.get
    play_offset, discard_offset = OFFSETS["play_subset"], OFFSETS["discard_subset"]
    for a in legal:
        kind = type(a)
        if kind is _PLAY or kind is _DISCARD:
            k = subset(a.cards)
            if k is None:
                k = _subset_index(a.cards)
                if k is None:
                    continue
            s = (play_offset if kind is _PLAY else discard_offset) + k
        else:
            s = slot_of(a)
            if s is None:
                continue
        same = cands.get(s)
        if same is None:
            cands[s] = [a]
            slots.append(s)
        else:
            same.append(a)
    mask = np.zeros(ACTION_DIM, dtype=bool)
    mask[slots] = True
    return mask, cands


def _targets(a: A.Action) -> tuple[int, ...]:
    return getattr(a, "targets", ())


def default_target_chooser(run: Run, candidates: list[A.Action]) -> A.Action:
    """Pick among actions that share a slot and differ only in card targets.

    Heuristic: use as many targets as the card allows (most tarots/spectrals
    are worth more on more cards), ties broken by engine order (the first
    combination of hand indices). Pass ``target_chooser=`` to the env to swap
    in something smarter."""
    return max(candidates, key=lambda a: len(_targets(a)))
