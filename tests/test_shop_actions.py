import pytest
from test_shop_support import events, isolate_content, shop_run

from balatro import actions as A
from balatro.cards import Card, Edition, Rank, Suit
from balatro.engine import IllegalAction, legal_actions, new_run, step
from balatro.shop import enter_shop
from balatro.state import Phase, ShopItem


@pytest.fixture
def content(monkeypatch):
    return isolate_content(monkeypatch)


def _set_row(run, *items):
    run.shop.cards = list(items)


def test_buy_joker_pays_adds_and_emits(content):
    run = shop_run(seed=1, jokers=["j_t_recorder"], money=10)
    _set_row(run, ShopItem(kind="joker", key="j_t_uncommon", edition=Edition.FOIL, cost=8,
                           perishable=True))
    assert A.BuyCard(0) in legal_actions(run)
    info = step(run, A.BuyCard(0))
    assert info["cost"] == 8 and run.money == 2
    j = run.jokers[-1]
    assert (j.key, j.edition, j.perishable) == ("j_t_uncommon", Edition.FOIL, 5)
    assert run.shop.cards == []
    assert events(run)[-1] == ("card_bought", "j_t_uncommon")


def test_buy_joker_needs_slot_unless_negative(content):
    run = shop_run(seed=1, jokers=["j_t_common_a"] * 5)
    _set_row(run, ShopItem(kind="joker", key="j_t_rare", cost=8),
             ShopItem(kind="joker", key="j_t_uncommon", edition=Edition.NEGATIVE, cost=11))
    acts = legal_actions(run)
    assert A.BuyCard(0) not in acts and A.BuyCard(1) in acts
    with pytest.raises(IllegalAction):
        step(run, A.BuyCard(0), validate=False)
    step(run, A.BuyCard(1))
    assert len(run.jokers) == 6 and run.joker_slots == 6 and run.money == 89


def test_buy_needs_money_and_credit_card(content):
    from test_shop_support import add_joker_def

    add_joker_def(content, "j_t_credit", flags=frozenset({"credit_card"}))
    run = shop_run(seed=1, money=3)
    _set_row(run, ShopItem(kind="joker", key="j_t_rare", cost=8))
    assert A.BuyCard(0) not in legal_actions(run)
    run.add_joker("j_t_credit")
    step(run, A.BuyCard(0))
    assert run.money == -5


def test_buy_consumable_and_playing_card(content):
    run = shop_run(seed=1, money=20)
    card = Card(Rank.ACE, Suit.SPADES, edition=Edition.HOLO)
    _set_row(run, ShopItem(kind="consumable", key="c_t_gild", cost=3),
             ShopItem(kind="card", card=card, cost=4))
    step(run, A.BuyCard(0))
    assert [c.key for c in run.consumables] == ["c_t_gild"] and run.money == 17
    step(run, A.BuyCard(0))
    assert len(run.deck) == 53 and run.deck[-1] is card and run.money == 13


def test_consumable_slot_limit(content):
    run = shop_run(seed=1)
    run.add_consumable("c_t_gild")
    run.add_consumable("c_t_gild")
    _set_row(run, ShopItem(kind="consumable", key="c_t_cash", cost=3),
             ShopItem(kind="consumable", key="c_t_gild", cost=3))
    acts = legal_actions(run)
    # Full slots: no plain buy, but an untargeted card can be bought and used.
    assert A.BuyCard(0) not in acts and A.BuyCard(1) not in acts
    assert A.BuyAndUse(0) in acts and A.BuyAndUse(1) not in acts


def test_buy_and_use(content):
    run = shop_run(seed=1, jokers=["j_t_recorder"], money=10)
    _set_row(run, ShopItem(kind="consumable", key="c_t_cash", cost=3),
             ShopItem(kind="consumable", key="c_t_pluto", cost=3))
    step(run, A.BuyAndUse(0))
    assert run.money == 10 - 3 + 5 and run.consumables == []
    assert run.flags["consumables_used"] == {"tarot": 1}
    assert run.flags["last_tarot_or_planet"] == "c_t_cash"
    step(run, A.BuyAndUse(0))
    from balatro.hands import HandType

    assert run.hand_levels[HandType.HIGH_CARD] == 2 and run.money == 9
    assert [e for e in events(run) if e[0] == "card_bought"] == [
        ("card_bought", "c_t_cash"), ("card_bought", "c_t_pluto")]


def test_buy_and_use_not_offered_for_jokers_or_targeted(content):
    run = shop_run(seed=1)
    _set_row(run, ShopItem(kind="joker", key="j_t_rare", cost=8),
             ShopItem(kind="consumable", key="c_t_gild", cost=3))
    acts = legal_actions(run)
    assert A.BuyAndUse(0) not in acts and A.BuyAndUse(1) not in acts


def test_buy_voucher_redeems_and_is_gone_for_the_ante(content):
    run = shop_run(seed=1, money=20)
    run.flags["shop_vouchers"] = ["v_t_clearance"]
    run.shop.vouchers = ["v_t_clearance"]
    step(run, A.BuyVoucher(0))
    assert run.vouchers == ["v_t_clearance"] and run.discount == 0.25 and run.money == 10
    assert run.shop.vouchers == []
    enter_shop(run)
    assert run.shop.vouchers == []  # still ante 1
    run.ante = 2
    run.flags["bosses_defeated"] = 1  # the voucher changes when a boss is beaten
    enter_shop(run)
    assert len(run.shop.vouchers) == 1
    # Discounted voucher price, game formula: floor((10 + 0.5) * 0.75) = 7
    assert A.BuyVoucher(0) in legal_actions(run) and run.money == 10
    step(run, A.BuyVoucher(0))
    assert run.money == 3


def test_buy_pack_opens_it(content):
    run = shop_run(seed=1, jokers=["j_t_recorder"], money=10)
    pack = run.shop.packs[0]
    step(run, A.BuyPack(0))
    assert run.phase is Phase.PACK and run.pack.pack is pack and run.money == 6
    assert len(run.shop.packs) == 1
    assert events(run)[-1] == ("pack_opened", "buffoon", "normal")
    step(run, A.SkipPack())
    assert run.phase is Phase.SHOP and run.pack is None
    assert events(run)[-1] == ("pack_skipped", "buffoon")


def test_reroll_costs(content):
    run = shop_run(seed=1, jokers=["j_t_recorder"], money=20)
    before = [i.uid for i in run.shop.cards]
    step(run, A.Reroll())
    assert run.money == 15 and run.shop.reroll_cost == 6
    assert len(run.shop.cards) == 2 and not set(before) & {i.uid for i in run.shop.cards}
    step(run, A.Reroll())
    assert run.money == 9 and run.shop.reroll_cost == 7
    assert events(run)[-2:] == [("shop_reroll",), ("shop_reroll",)]
    run.money = 6
    assert A.Reroll() not in legal_actions(run)
    # Resets in the next shop.
    enter_shop(run)
    assert run.shop.reroll_cost == 5


def test_free_rerolls_spent_first(content):
    run = shop_run(seed=1, money=5)
    run.shop.free_rerolls = 2  # e.g. Chaos the Clown + a tag
    step(run, A.Reroll())
    step(run, A.Reroll())
    assert run.money == 5 and run.shop.reroll_cost == 5 and run.shop.free_rerolls == 0
    step(run, A.Reroll())
    assert run.money == 0 and run.shop.reroll_cost == 6


def test_d6_style_zero_reroll_then_increments(content):
    run = shop_run(seed=1, money=3)
    run.shop.reroll_cost = 0
    step(run, A.Reroll())
    assert run.money == 3 and run.shop.reroll_cost == 1
    step(run, A.Reroll())
    step(run, A.Reroll())
    assert run.money == 0 and run.shop.reroll_cost == 3


def test_reroll_keeps_vouchers_and_packs(content):
    run = shop_run(seed=1)
    v, p = list(run.shop.vouchers), [x.uid for x in run.shop.packs]
    step(run, A.Reroll())
    assert run.shop.vouchers == v and [x.uid for x in run.shop.packs] == p


def test_leave_shop(content):
    run = new_run(seed=0)
    step(run, A.SelectBlind())
    run.round.target = 1
    step(run, A.PlayHand((0,)))
    assert run.phase is Phase.SHOP and run.shop is not None
    step(run, A.LeaveShop())
    assert run.phase is Phase.BLIND_SELECT and run.shop is None


def test_sell_value_matches_core(content):
    run = shop_run(seed=1, money=20)
    _set_row(run, ShopItem(kind="joker", key="j_t_uncommon", cost=6))
    step(run, A.BuyCard(0))
    j = run.jokers[-1]
    assert run.joker_sell_value(j) == 3


def test_shop_enter_hooks_edit_built_shop(content):
    """Tags (Coupon) and Chaos the Clown edit the shop in shop_enter."""
    from test_shop_support import add_joker_def

    from balatro.registry import TAGS, TagDef
    from balatro.state import TagInstance

    class CouponLike(TagDef):
        key = "tag_t_coupon"
        name = "Coupon"

        def shop_enter(self, run, tag):
            for item in run.shop.cards:
                item.cost = 0
            for pack in run.shop.packs:
                pack.cost = 0
            return True

    def chaos_enter(self, run, inst):
        run.shop.free_rerolls += 1

    content.setitem(TAGS, "tag_t_coupon", CouponLike())
    add_joker_def(content, "j_t_chaos", shop_enter=chaos_enter)
    run = new_run(seed=1, jokers=["j_t_chaos"])
    run.tags.append(TagInstance("tag_t_coupon"))
    run.money = 0
    run.phase = Phase.SHOP
    enter_shop(run)
    assert run.tags == [] and run.shop.free_rerolls == 1
    acts = legal_actions(run)
    assert A.BuyCard(0) in acts and A.BuyPack(0) in acts and A.Reroll() in acts
    step(run, A.BuyCard(0))
    assert run.money == 0
    step(run, A.Reroll())
    assert run.money == 0 and run.shop.reroll_cost == 5
    # Rerolled cards are full price again.
    assert all(i.cost > 0 for i in run.shop.cards)


def test_astronomer_buys(content):
    from test_shop_support import add_joker_def

    from balatro.shop import items as I

    add_joker_def(content, "j_t_astronomer", flags=frozenset({"astronomer"}))
    run = shop_run(seed=1, jokers=["j_t_astronomer"], money=0)
    _set_row(run, ShopItem(kind="consumable", key="c_t_mercury", cost=3))
    run.shop.packs = [I.make_pack(run, "celestial", "mega")]
    step(run, A.BuyCard(0))
    assert run.money == 0 and [c.key for c in run.consumables] == ["c_t_mercury"]
    step(run, A.BuyPack(0))
    assert run.money == 0 and run.phase is Phase.PACK and run.pack.pack.kind == "celestial"


def test_discount_voucher_reprices_shop(content):
    run = shop_run(seed=1, money=50)
    run.shop.vouchers = ["v_t_clearance"]
    _set_row(run, ShopItem(kind="joker", key="j_t_rare", cost=8),
             ShopItem(kind="joker", key="j_t_uncommon", cost=0))  # couponed
    from balatro.shop import items as I

    run.shop.packs = [I.make_pack(run, "arcana", "jumbo")]
    step(run, A.BuyVoucher(0))
    assert [i.cost for i in run.shop.cards] == [6, 0]  # 8 * 0.75
    assert run.shop.packs[0].cost == 4  # floor((6 + 0.5) * 0.75) = 4
