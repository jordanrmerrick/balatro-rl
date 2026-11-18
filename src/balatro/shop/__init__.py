"""Shop and booster packs (Wave 1 lane G replaces this stub).

Frozen contract used by the engine:

* ``enter_shop(run)``                 -- build ``run.shop`` when the shop opens
* ``shop_actions(run) -> list[Action]``  -- shop-only legal actions
* ``apply_shop_action(run, action) -> dict | None``
* ``pack_actions(run) -> list[Action]``  -- legal actions while a pack is open
* ``apply_pack_action(run, action) -> dict | None``

* ``open_pack(run, pack: PackItem, return_phase: Phase)`` -- open a pack now
  (used when buying one, and by pack-granting tags outside the shop)

``LeaveShop`` must end with ``engine.leave_shop(run)``.
"""

from __future__ import annotations

from .. import actions as A
from ..state import PackItem, Phase, Run, ShopState


def enter_shop(run: Run) -> None:
    run.shop = ShopState(reroll_cost=run.reroll_base)
    run.emit("shop_enter")


def shop_actions(run: Run) -> list[A.Action]:
    return [A.LeaveShop()]


def apply_shop_action(run: Run, action: A.Action):
    from ..engine import leave_shop

    if isinstance(action, A.LeaveShop):
        leave_shop(run)
        return {}
    raise NotImplementedError(f"shop stub cannot handle {action!r}")


def pack_actions(run: Run) -> list[A.Action]:
    return [A.SkipPack()]


def apply_pack_action(run: Run, action: A.Action):
    raise NotImplementedError("pack stub")


def open_pack(run: Run, pack: PackItem, return_phase: Phase = Phase.SHOP) -> None:
    """Stub: packs do nothing until the shop lane implements them."""
    run.emit("pack_skipped", pack=pack)
