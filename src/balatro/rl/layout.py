"""Fixed-size macro action space for the RL agent.

Every strategic engine action (outside ``Phase.ROUND``) maps to one slot of a
flat ``Discrete(ACTION_DIM)`` space. Slot groups are laid out in
``SLOT_GROUPS`` order; the model builds its logits in the same order.

Several engine actions can share a slot when they differ only in card targets
(``PickPackCard(i, targets)``, ``UseConsumable(i, targets)``). The env then
picks one of them with a target chooser (see :func:`default_target_chooser`).
"""

from __future__ import annotations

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
)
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


def slot_of(action: A.Action) -> int | None:
    """The slot an engine action maps to, or None if it has no slot (e.g. a
    shop index beyond the padding, a non-adjacent joker move, round actions)."""
    match action:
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


def slot_name(slot: int) -> str:
    for name, n in SLOT_GROUPS:
        o = OFFSETS[name]
        if o <= slot < o + n:
            return name if n == 1 else f"{name}[{slot - o}]"
    raise ValueError(slot)


def build_mask(legal: list[A.Action]) -> tuple[np.ndarray, dict[int, list[A.Action]]]:
    """Mask over slots plus, for each unmasked slot, the legal engine actions
    that map to it (in engine order)."""
    mask = np.zeros(ACTION_DIM, dtype=bool)
    cands: dict[int, list[A.Action]] = {}
    for a in legal:
        s = slot_of(a)
        if s is None:
            continue
        mask[s] = True
        cands.setdefault(s, []).append(a)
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
