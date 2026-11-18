"""Shop and booster packs.

Frozen contract used by the engine:

* ``enter_shop(run)``                 -- build ``run.shop`` when the shop opens
* ``shop_actions(run) -> list[Action]``  -- shop-only legal actions
* ``apply_shop_action(run, action) -> dict | None``
* ``pack_actions(run) -> list[Action]``  -- legal actions while a pack is open
* ``apply_pack_action(run, action) -> dict | None``

* ``open_pack(run, pack: PackItem, return_phase: Phase)`` -- open a pack now
  (used when buying one, and by pack-granting tags outside the shop)

``LeaveShop`` must end with ``engine.leave_shop(run)``.

The shop has ``run.shop_slots`` main-row items (see :mod:`.items`), the
voucher(s) of the ante and ``run.booster_slots`` packs. ``shop_enter`` is
emitted after the shop is built so tags and Chaos the Clown can edit it.
Rerolls spend ``free_rerolls`` first; otherwise they cost ``reroll_cost``,
which then goes up by 1.
"""

from __future__ import annotations

from .. import actions as A
from ..cards import Edition
from ..state import Phase, Run, ShopState
from . import items as I
from .packs import (
    apply_pack_action,
    consumable_target_options,
    joker_room,
    open_pack,
    pack_actions,
    use_now,
)

__all__ = [
    "apply_pack_action",
    "apply_shop_action",
    "enter_shop",
    "open_pack",
    "pack_actions",
    "shop_actions",
]


def enter_shop(run: Run) -> None:
    shop = ShopState(reroll_cost=max(0, run.reroll_base - run.reroll_discount))
    run.shop = shop
    shop.cards = I.main_row(run)
    shop.vouchers = list(I.ante_vouchers(run))
    shop.packs = I.shop_packs(run)
    run.emit("shop_enter")


def _has_room(run: Run, item) -> bool:
    if item.kind == "joker":
        return joker_room(run, item)
    if item.kind == "consumable":
        return item.edition is Edition.NEGATIVE or len(run.consumables) < run.consumable_slots
    return True


def _usable_now(run: Run, item) -> bool:
    return item.kind == "consumable" and () in consumable_target_options(run, item.key)


def shop_actions(run: Run) -> list[A.Action]:
    shop = run.shop
    assert shop is not None
    out: list[A.Action] = []
    for i, item in enumerate(shop.cards):
        if not run.can_afford(I.price(run, item)):
            continue
        if _has_room(run, item):
            out.append(A.BuyCard(i))
        if _usable_now(run, item):
            out.append(A.BuyAndUse(i))
    for i, key in enumerate(shop.vouchers):
        if run.can_afford(I.voucher_price(run, key)):
            out.append(A.BuyVoucher(i))
    for i, pack in enumerate(shop.packs):
        if run.can_afford(I.pack_price(run, pack)):
            out.append(A.BuyPack(i))
    if shop.free_rerolls > 0 or run.can_afford(shop.reroll_cost):
        out.append(A.Reroll())
    out.append(A.LeaveShop())
    return out


def _index(seq: list, i: int):
    from ..engine import IllegalAction

    if not 0 <= i < len(seq):
        raise IllegalAction(f"shop index {i} out of range")
    return seq[i]


def _pay(run: Run, cost: int) -> None:
    from ..engine import IllegalAction

    if not run.can_afford(cost):
        raise IllegalAction(f"cannot afford ${cost}")
    run.money -= cost


def buy_card(run: Run, i: int) -> dict:
    from ..engine import IllegalAction

    shop = run.shop
    item = _index(shop.cards, i)
    if not _has_room(run, item):
        raise IllegalAction("no room for this card")
    cost = I.price(run, item)
    _pay(run, cost)
    shop.cards.pop(i)
    if item.kind == "joker":
        run.add_joker(item.key, item.edition, eternal=item.eternal,
                      perishable=item.perishable, rental=item.rental)
    elif item.kind == "consumable":
        run.add_consumable(item.key, item.edition)
    else:
        run.add_cards_to_deck([item.card])
    run.emit("card_bought", item=item)
    return {"bought": item, "cost": cost}


def buy_and_use(run: Run, i: int) -> dict:
    from ..engine import IllegalAction

    shop = run.shop
    item = _index(shop.cards, i)
    if not _usable_now(run, item):
        raise IllegalAction("cannot use this card now")
    cost = I.price(run, item)
    _pay(run, cost)
    shop.cards.pop(i)
    run.emit("card_bought", item=item)
    use_now(run, item.key, ())
    return {"bought": item, "cost": cost, "used": True}


def buy_voucher(run: Run, i: int) -> dict:
    shop = run.shop
    key = _index(shop.vouchers, i)
    cost = I.voucher_price(run, key)
    _pay(run, cost)
    shop.vouchers.pop(i)
    live = run.flags.get(I.VOUCHERS_FLAG, [])
    if key in live:
        live.remove(key)
    # Discount vouchers re-price what is on display; prices a tag changed
    # (e.g. Coupon Tag's $0) are left alone.
    listed_cards = [i for i in shop.cards if i.cost == I.list_price(run, i)]
    listed_packs = [p for p in shop.packs if p.cost == I.make_pack(run, p.kind, p.size).cost]
    run.redeem_voucher(key)
    for item in listed_cards:
        item.cost = I.list_price(run, item)
    for pack in listed_packs:
        pack.cost = I.make_pack(run, pack.kind, pack.size).cost
    # Overstock / Overstock Plus restock the open shop's main row at once.
    while len(shop.cards) < run.shop_slots:
        item = I.main_row_item(run, exclude=[c.key for c in shop.cards if c.key])
        if item is None:
            break
        shop.cards.append(item)
    return {"voucher": key, "cost": cost}


def buy_pack(run: Run, i: int) -> dict:
    shop = run.shop
    pack = _index(shop.packs, i)
    cost = I.pack_price(run, pack)
    _pay(run, cost)
    shop.packs.pop(i)
    open_pack(run, pack, Phase.SHOP)
    return {"pack": pack, "cost": cost}


def reroll(run: Run) -> dict:
    shop = run.shop
    if shop.free_rerolls > 0:
        shop.free_rerolls -= 1
        cost = 0
    else:
        cost = shop.reroll_cost
        _pay(run, cost)
        shop.reroll_cost += 1
    shop.cards = []
    shop.cards = I.main_row(run)
    run.emit("shop_reroll")
    return {"reroll_cost": cost}


def apply_shop_action(run: Run, action: A.Action):
    from ..engine import IllegalAction, leave_shop

    if run.shop is None:
        raise IllegalAction("no shop")
    match action:
        case A.BuyCard(index=i):
            return buy_card(run, i)
        case A.BuyAndUse(index=i):
            return buy_and_use(run, i)
        case A.BuyVoucher(index=i):
            return buy_voucher(run, i)
        case A.BuyPack(index=i):
            return buy_pack(run, i)
        case A.Reroll():
            return reroll(run)
        case A.LeaveShop():
            leave_shop(run)
            return {}
    raise IllegalAction(f"not a shop action: {action!r}")

