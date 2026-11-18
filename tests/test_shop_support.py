"""Throwaway content and fixtures shared by the shop tests (no tests here).

``isolate_content`` (wrapped by a ``content`` fixture in each module) empties the joker / consumable / voucher / tag registries for the
test (monkeypatch restores them) and registers small stand-ins, so shop
numbers do not depend on what other lanes register.
"""

from __future__ import annotations

from balatro.cards import Enhancement, Seal
from balatro.engine import new_run
from balatro.hands import HandType
from balatro.registry import (
    CONSUMABLES,
    JOKERS,
    TAGS,
    VOUCHERS,
    ConsumableDef,
    ConsumableKind,
    JokerDef,
    Rarity,
    VoucherDef,
)
from balatro.shop import enter_shop
from balatro.state import Phase


def _joker(key, rarity=Rarity.COMMON, cost=4, **attrs):
    cls = type(key, (JokerDef,), {"key": key, "name": key, "rarity": rarity, "cost": cost, **attrs})
    return cls()


class Recorder(JokerDef):
    """Owned joker that records shop events; never offered by pools."""

    key = "j_t_recorder"
    name = "Recorder"

    def init_state(self):
        return {"events": []}

    def in_pool(self, run):
        return False

    def shop_enter(self, run, inst):
        inst.state["events"].append(("shop_enter", len(run.shop.cards)))

    def shop_reroll(self, run, inst):
        inst.state["events"].append(("shop_reroll",))

    def card_bought(self, run, inst, item):
        inst.state["events"].append(("card_bought", item.key))

    def pack_opened(self, run, inst, pack):
        inst.state["events"].append(("pack_opened", pack.kind, pack.size))

    def pack_skipped(self, run, inst, pack):
        inst.state["events"].append(("pack_skipped", pack.kind))


class Cash(ConsumableDef):
    key = "c_t_cash"
    name = "Cash"
    kind = ConsumableKind.TAROT
    cost = 3

    def use(self, run, targets):
        run.earn(5)


class Gild(ConsumableDef):
    key = "c_t_gild"
    name = "Gild"
    kind = ConsumableKind.TAROT
    cost = 3
    targets = (1, 2)

    def use(self, run, targets):
        for c in targets:
            c.enhancement = Enhancement.GOLD


class Seal1(ConsumableDef):
    key = "c_t_seal"
    name = "Seal"
    kind = ConsumableKind.SPECTRAL
    cost = 4
    targets = (1, 1)

    def use(self, run, targets):
        targets[0].seal = Seal.RED


def _planet(key, hand):
    def use(self, run, targets):
        run.level_up(self.hand_type)

    cls = type(key, (ConsumableDef,), {
        "key": key, "name": key, "kind": ConsumableKind.PLANET, "cost": 3,
        "hand_type": hand, "use": use,
    })
    return cls()


class Soul(ConsumableDef):
    key = "c_soul"
    name = "The Soul"
    kind = ConsumableKind.SPECTRAL
    cost = 4
    hidden = True

    def use(self, run, targets):
        from balatro import pools

        run.add_joker(pools.random_joker_key(run, Rarity.LEGENDARY, "soul"))


class BlackHole(ConsumableDef):
    key = "c_black_hole"
    name = "Black Hole"
    kind = ConsumableKind.SPECTRAL
    cost = 4
    hidden = True

    def use(self, run, targets):
        for h in list(run.hand_levels):
            run.level_up(h)


def _voucher(key, cost=10, requires=None, apply=None):
    attrs = {"key": key, "name": key, "cost": cost, "requires": requires}
    if apply is not None:
        attrs["apply"] = apply
    return type(key, (VoucherDef,), attrs)()


def _clearance(self, run):
    run.discount = 0.25


TEST_JOKERS = [
    _joker("j_t_common_a", cost=4),
    _joker("j_t_common_b", cost=5),
    _joker("j_t_uncommon", Rarity.UNCOMMON, cost=6),
    _joker("j_t_rare", Rarity.RARE, cost=8),
    _joker("j_t_legend", Rarity.LEGENDARY, cost=20),
    Recorder(),
]
TEST_CONSUMABLES = [
    Cash(), Gild(), Seal1(), Soul(), BlackHole(),
    _planet("c_t_pluto", HandType.HIGH_CARD),
    _planet("c_t_mercury", HandType.PAIR),
    _planet("c_t_eris", HandType.FLUSH_FIVE),
]
TEST_VOUCHERS = [
    _voucher("v_t_clearance", apply=_clearance),
    _voucher("v_t_clearance_plus", requires="v_t_clearance"),
    _voucher("v_t_other", cost=10),
]


def isolate_content(monkeypatch):
    """Body of each shop test module's ``content`` fixture."""
    for table in (JOKERS, CONSUMABLES, VOUCHERS, TAGS):
        for k in list(table):
            monkeypatch.delitem(table, k)
    for d in TEST_JOKERS:
        monkeypatch.setitem(JOKERS, d.key, d)
    for d in TEST_CONSUMABLES:
        monkeypatch.setitem(CONSUMABLES, d.key, d)
    for d in TEST_VOUCHERS:
        monkeypatch.setitem(VOUCHERS, d.key, d)
    return monkeypatch


def add_joker_def(monkeypatch, key, **attrs):
    d = _joker(key, **attrs)
    monkeypatch.setitem(JOKERS, key, d)
    return d


def add_voucher_def(monkeypatch, key, **kw):
    d = _voucher(key, **kw)
    monkeypatch.setitem(VOUCHERS, key, d)
    return d


def shop_run(seed=1, jokers=(), money=100, **attrs):
    """A run sitting in a freshly built shop."""
    run = new_run(seed=seed, jokers=list(jokers))
    run.money = money
    for k, v in attrs.items():
        setattr(run, k, v)
    run.phase = Phase.SHOP
    enter_shop(run)
    return run


def events(run):
    rec = next(j for j in run.jokers if j.key == "j_t_recorder")
    return rec.state["events"]
