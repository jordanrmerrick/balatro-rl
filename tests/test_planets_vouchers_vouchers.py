import pytest
from helpers import make_run as _make_run
from helpers import score

from balatro import actions as A
from balatro.cards import Edition, cards
from balatro.engine import interest, legal_actions, step
from balatro.hands import HandType
from balatro.registry import VOUCHERS
from balatro.scoring import score_hand
from balatro.state import Phase, ShopState

# An unregistered deck key: new_run falls back to a plain 52-card deck with no
# deck modifiers, so the numbers below do not depend on the decks lane (Red
# Deck's +1 discard).
PLAIN_DECK = "b_pv_plain"


def make_run(jokers=(), **kw):
    return _make_run(jokers, deck=PLAIN_DECK, **kw)

PAIRS = {
    "v_overstock": "v_overstock_plus",
    "v_clearance_sale": "v_liquidation",
    "v_hone": "v_glow_up",
    "v_reroll_surplus": "v_reroll_glut",
    "v_crystal_ball": "v_omen_globe",
    "v_telescope": "v_observatory",
    "v_grabber": "v_nacho_tong",
    "v_wasteful": "v_recyclomancy",
    "v_tarot_merchant": "v_tarot_tycoon",
    "v_planet_merchant": "v_planet_tycoon",
    "v_seed_money": "v_money_tree",
    "v_blank": "v_antimatter",
    "v_magic_trick": "v_illusion",
    "v_hieroglyph": "v_petroglyph",
    "v_directors_cut": "v_retcon",
    "v_paint_brush": "v_palette",
}

KNOBS = (
    "shop_slots", "discount", "edition_rate", "reroll_discount", "base_consumable_slots",
    "base_hands", "base_discards", "tarot_rate", "planet_rate", "interest_cap",
    "base_joker_slots", "playing_card_rate", "playing_card_editions", "boss_rerolls",
    "base_hand_size", "ante", "booster_slots", "voucher_slots", "spectral_rate", "money",
)


def knobs(run):
    return {k: getattr(run, k) for k in KNOBS}


def redeem_changes(*keys):
    """Redeem ``keys`` in order; return {knob: (before, after)} for changed knobs."""
    run = make_run()
    before = knobs(run)
    for k in keys:
        run.redeem_voucher(k)
    after = knobs(run)
    return run, {k: (before[k], after[k]) for k in KNOBS if before[k] != after[k]}


def test_all_32_vouchers_registered_with_tiers():
    assert len(VOUCHERS) == 32
    assert set(VOUCHERS) == set(PAIRS) | set(PAIRS.values())
    for base, upgrade in PAIRS.items():
        assert VOUCHERS[base].requires is None
        assert VOUCHERS[upgrade].requires == base
    assert all(v.cost == 10 for v in VOUCHERS.values())


EXPECTED = [
    (("v_overstock",), {"shop_slots": (2, 3)}),
    (("v_overstock", "v_overstock_plus"), {"shop_slots": (2, 4)}),
    (("v_clearance_sale",), {"discount": (0.0, 0.25)}),
    (("v_clearance_sale", "v_liquidation"), {"discount": (0.0, 0.5)}),
    (("v_hone",), {"edition_rate": (1.0, 2.0)}),
    (("v_hone", "v_glow_up"), {"edition_rate": (1.0, 4.0)}),
    (("v_reroll_surplus",), {"reroll_discount": (0, 2)}),
    (("v_reroll_surplus", "v_reroll_glut"), {"reroll_discount": (0, 4)}),
    (("v_crystal_ball",), {"base_consumable_slots": (2, 3)}),
    (("v_crystal_ball", "v_omen_globe"), {"base_consumable_slots": (2, 3)}),
    (("v_telescope",), {}),
    (("v_telescope", "v_observatory"), {}),
    (("v_grabber",), {"base_hands": (4, 5)}),
    (("v_grabber", "v_nacho_tong"), {"base_hands": (4, 6)}),
    (("v_wasteful",), {"base_discards": (3, 4)}),
    (("v_wasteful", "v_recyclomancy"), {"base_discards": (3, 5)}),
    (("v_tarot_merchant",), {"tarot_rate": (4.0, 9.6)}),
    (("v_tarot_merchant", "v_tarot_tycoon"), {"tarot_rate": (4.0, 32.0)}),
    (("v_planet_merchant",), {"planet_rate": (4.0, 9.6)}),
    (("v_planet_merchant", "v_planet_tycoon"), {"planet_rate": (4.0, 32.0)}),
    (("v_seed_money",), {"interest_cap": (25, 50)}),
    (("v_seed_money", "v_money_tree"), {"interest_cap": (25, 100)}),
    (("v_blank",), {}),
    (("v_blank", "v_antimatter"), {"base_joker_slots": (5, 6)}),
    (("v_magic_trick",), {"playing_card_rate": (0.0, 4.0)}),
    (("v_magic_trick", "v_illusion"), {"playing_card_rate": (0.0, 4.0),
                                        "playing_card_editions": (False, True)}),
    (("v_hieroglyph",), {"ante": (1, 0), "base_hands": (4, 3)}),
    (("v_hieroglyph", "v_petroglyph"), {"ante": (1, -1), "base_hands": (4, 3),
                                         "base_discards": (3, 2)}),
    (("v_directors_cut",), {"boss_rerolls": (0, 1)}),
    (("v_directors_cut", "v_retcon"), {"boss_rerolls": (0, -1)}),
    (("v_paint_brush",), {"base_hand_size": (8, 9)}),
    (("v_paint_brush", "v_palette"), {"base_hand_size": (8, 10)}),
]


@pytest.mark.parametrize("keys,changes", EXPECTED, ids=["+".join(e[0]) for e in EXPECTED])
def test_voucher_attribute_changes(keys, changes):
    run, got = redeem_changes(*keys)
    assert got == changes
    assert all(run.has_voucher(k) for k in keys)


def test_every_voucher_has_an_attribute_test():
    covered = {k for keys, _ in EXPECTED for k in keys}
    assert covered == set(VOUCHERS)


def test_redeem_twice_applies_once():
    run, _ = redeem_changes("v_grabber", "v_grabber")
    assert run.base_hands == 5 and run.vouchers == ["v_grabber"]


# ---------------------------------------------------------------- derived values


def test_discount_vouchers_change_prices_and_sell_values():
    run = make_run(["j_joker"])
    assert run.item_cost(10) == 10 and run.joker_sell_value(run.jokers[0]) == 1
    run.redeem_voucher("v_clearance_sale")
    # Values chosen where core rounding agrees with the game's
    # floor((cost + 0.5) * (1 - discount)); see Core requests in the handoff.
    assert run.item_cost(8) == 6 and run.item_cost(4) == 3
    run.redeem_voucher("v_liquidation")
    assert run.item_cost(10) == 5 and run.item_cost(6) == 3


def test_reroll_vouchers_lower_open_shop_reroll_cost():
    run = make_run()
    run.shop = ShopState(reroll_cost=5)
    run.redeem_voucher("v_reroll_surplus")
    assert run.shop.reroll_cost == 3
    run.redeem_voucher("v_reroll_glut")
    assert run.shop.reroll_cost == 1 and run.reroll_discount == 4


def test_reroll_discount_never_makes_open_shop_cost_negative():
    run = make_run()
    run.shop = ShopState(reroll_cost=1)
    run.redeem_voucher("v_reroll_surplus")
    assert run.shop.reroll_cost == 0


def test_interest_cap_vouchers():
    run = make_run()
    run.money = 200
    assert interest(run) == 5
    run.redeem_voucher("v_seed_money")
    assert interest(run) == 10
    run.redeem_voucher("v_money_tree")
    assert interest(run) == 20


def test_slot_vouchers_change_derived_slots():
    run = make_run()
    for k in ("v_crystal_ball", "v_blank", "v_antimatter", "v_paint_brush", "v_palette"):
        run.redeem_voucher(k)
    assert run.consumable_slots == 3
    assert run.joker_slots == 6
    assert run.hand_size == 10


def test_hands_discards_and_hand_size_apply_to_next_round():
    run = make_run()
    for k in ("v_grabber", "v_nacho_tong", "v_wasteful", "v_recyclomancy", "v_paint_brush"):
        run.redeem_voucher(k)
    step(run, A.SelectBlind())
    r = run.round
    assert (r.hands_left, r.discards_left, len(r.hand)) == (6, 5, 9)


def test_hieroglyph_petroglyph_round_setup_at_ante_zero():
    run = make_run()
    run.redeem_voucher("v_hieroglyph")
    step(run, A.SelectBlind())
    r = run.round
    assert run.ante == 0
    assert r.target == 100  # ante-0 small blind
    assert (r.hands_left, r.discards_left) == (3, 3)


def test_petroglyph_reduces_discards_and_ante():
    run = make_run()
    run.ante = 3
    run.redeem_voucher("v_hieroglyph")
    run.redeem_voucher("v_petroglyph")
    step(run, A.SelectBlind())
    r = run.round
    assert run.ante == 1 and r.target == 300
    assert (r.hands_left, r.discards_left) == (3, 2)


def test_hieroglyph_keeps_at_least_one_hand():
    run = make_run()
    run.base_hands = 1
    run.redeem_voucher("v_hieroglyph")
    assert run.base_hands == 1


def _at_boss_select(run):
    run.blind_index = 2
    run.phase = Phase.BLIND_SELECT
    run.money = 100


def test_directors_cut_allows_one_boss_reroll_per_ante():
    run = make_run()
    _at_boss_select(run)
    assert A.RerollBoss() not in legal_actions(run)
    run.redeem_voucher("v_directors_cut")
    assert A.RerollBoss() in legal_actions(run)
    step(run, A.RerollBoss())
    assert run.money == 90
    assert A.RerollBoss() not in legal_actions(run)


def test_retcon_allows_unlimited_boss_rerolls():
    run = make_run()
    _at_boss_select(run)
    run.redeem_voucher("v_directors_cut")
    run.redeem_voucher("v_retcon")
    for _ in range(5):
        step(run, A.RerollBoss())
    assert run.money == 50
    assert A.RerollBoss() in legal_actions(run)


def test_flag_only_vouchers_exist_and_are_checkable():
    run = make_run()
    for k in ("v_telescope", "v_omen_globe", "v_magic_trick"):
        assert not run.has_voucher(k)
        run.redeem_voucher(k)
        assert run.has_voucher(k)


# ---------------------------------------------------------------- Observatory


def test_observatory_x1_5_per_matching_planet():
    run = make_run()
    run.redeem_voucher("v_telescope")
    run.redeem_voucher("v_observatory")
    run.add_consumable("c_mercury")
    run.add_consumable("c_mercury", Edition.NEGATIVE)
    run.add_consumable("c_pluto", Edition.NEGATIVE)
    # Pair: 32 chips x 2 mult, then x1.5 x1.5 for two Mercurys; Pluto ignored.
    assert score("AS AD", run=run).total == int(32 * 2 * 1.5 * 1.5)
    # High Card: (5 + 11) x 1, x1.5 for one Pluto.
    assert score("AS", run=run).total == int(16 * 1.5)
    # Two Pair has no matching planet.
    assert score("AS AD KS KD", run=run).total == (20 + 42) * 2


def test_observatory_needs_the_voucher_and_applies_before_jokers():
    run = make_run(["j_joker"])
    run.add_consumable("c_mercury")
    assert score("AS AD", run=run).total == 32 * 6
    run.redeem_voucher("v_telescope")
    assert score("AS AD", run=run).total == 32 * 6
    run.redeem_voucher("v_observatory")
    # SPEC order: vouchers score_main before jokers -> (2 * 1.5 + 4) mult.
    assert score("AS AD", run=run).total == int(32 * 6 * 1.5)


def test_observatory_dry_run_is_pure():
    run = make_run()
    run.redeem_voucher("v_telescope")
    run.redeem_voucher("v_observatory")
    run.add_consumable("c_mercury")
    ctx = score_hand(run, cards("AS AD"), [], dry_run=True)
    assert ctx.total == 96
    assert [c.key for c in run.consumables] == ["c_mercury"]
    assert run.hand_levels[HandType.PAIR] == 1
