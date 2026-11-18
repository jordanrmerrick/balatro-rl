from collections import Counter

import pytest
from test_shop_support import add_joker_def, isolate_content, shop_run

from balatro.cards import Edition
from balatro.engine import new_run
from balatro.registry import Rarity
from balatro.shop import enter_shop
from balatro.shop import items as I
from balatro.state import Phase, ShopItem


@pytest.fixture
def content(monkeypatch):
    return isolate_content(monkeypatch)


def test_first_shop_layout_and_prices(content):
    run = shop_run(seed=1)
    shop = run.shop
    assert len(shop.cards) == 2 and len(shop.packs) == 2 and len(shop.vouchers) == 1
    assert shop.reroll_cost == 5 and shop.free_rerolls == 0
    # The first shop of a run always leads with a normal Buffoon Pack at $4.
    first = shop.packs[0]
    assert (first.kind, first.size, first.cost) == ("buffoon", "normal", 4)
    for item in shop.cards:
        assert item.cost == I.list_price(run, item)
    for pack in shop.packs:
        assert pack.cost == {"normal": 4, "jumbo": 6, "mega": 8}[pack.size]
    assert shop.vouchers[0] in ("v_t_clearance", "v_t_other")


def test_first_buffoon_only_once(content):
    run = shop_run(seed=1)
    seen = []
    for _ in range(30):
        enter_shop(run)
        seen.append(run.shop.packs[0].kind)
    assert seen.count("buffoon") < 30


def test_slot_counts_follow_run(content):
    run = shop_run(seed=2, shop_slots=4, booster_slots=3, joker_rate=0.0, planet_rate=0.0,
                   tarot_rate=0.0, playing_card_rate=4.0)
    assert len(run.shop.cards) == 4 and len(run.shop.packs) == 3


def test_same_seed_same_shop(content):
    def snap(run):
        return ([(i.kind, i.key, i.edition, i.cost) for i in run.shop.cards],
                [(p.kind, p.size) for p in run.shop.packs], list(run.shop.vouchers))

    assert snap(shop_run(seed=7)) == snap(shop_run(seed=7))


def test_item_type_weights(content):
    run = new_run(seed=3)
    counts = Counter()
    for _ in range(4000):
        item = I.main_row_item(run)
        counts[item.kind if item.kind != "consumable" else
               I.CONSUMABLES[item.key].kind.value] += 1
    # 20 : 4 : 4 -> 71.4% / 14.3% / 14.3%
    assert abs(counts["joker"] / 4000 - 20 / 28) < 0.03
    assert abs(counts["tarot"] / 4000 - 4 / 28) < 0.02
    assert abs(counts["planet"] / 4000 - 4 / 28) < 0.02
    assert counts["card"] == 0 and counts["spectral"] == 0


def test_only_planets_when_other_rates_zero(content):
    run = new_run(seed=3)
    run.joker_rate = run.tarot_rate = 0.0
    kinds = {I.CONSUMABLES[I.main_row_item(run).key].kind.value for _ in range(50)}
    assert kinds == {"planet"}


def test_spectral_rate_ghost_deck(content):
    run = new_run(seed=4)
    run.joker_rate = run.tarot_rate = run.planet_rate = 0.0
    run.spectral_rate = 2.0
    keys = {I.main_row_item(run).key for _ in range(50)}
    # Shop spectrals never include the hidden Soul / Black Hole.
    assert keys == {"c_t_seal"}


def test_rarity_weights(content):
    run = new_run(seed=5)
    rar = Counter()
    for _ in range(4000):
        item = I.joker_item(run, "shop_joker")
        rar[I.JOKERS[item.key].rarity] += 1
    assert abs(rar[Rarity.COMMON] / 4000 - 0.70) < 0.03
    assert abs(rar[Rarity.UNCOMMON] / 4000 - 0.25) < 0.03
    assert abs(rar[Rarity.RARE] / 4000 - 0.05) < 0.015
    assert rar[Rarity.LEGENDARY] == 0


@pytest.mark.parametrize("rate,expect", [
    (1.0, {Edition.FOIL: 0.02, Edition.HOLO: 0.014, Edition.POLYCHROME: 0.003,
           Edition.NEGATIVE: 0.003}),
    (2.0, {Edition.FOIL: 0.04, Edition.HOLO: 0.028, Edition.POLYCHROME: 0.006,
           Edition.NEGATIVE: 0.003}),
])
def test_edition_rates(content, rate, expect):
    run = new_run(seed=6)
    run.edition_rate = rate
    n = 40000
    got = Counter(I.poll_edition(run, "edition_test") for _ in range(n))
    for ed, p in expect.items():
        assert abs(got[ed] / n - p) < max(0.003, p * 0.2), (ed, got[ed] / n)


def test_edition_surcharge_and_discount(content):
    run = new_run(seed=1)
    base = 6  # j_t_uncommon
    for ed, extra in [(None, 0), (Edition.FOIL, 2), (Edition.HOLO, 3),
                      (Edition.POLYCHROME, 5), (Edition.NEGATIVE, 5)]:
        item = ShopItem(kind="joker", key="j_t_uncommon", edition=ed)
        assert I.list_price(run, item) == base + extra
    run.discount = 0.25  # Clearance Sale: (6 + 5) * 0.75 = 8.25 -> 8
    assert I.list_price(run, ShopItem(kind="joker", key="j_t_uncommon",
                                      edition=Edition.POLYCHROME)) == 8
    run.discount = 0.5  # Liquidation: 4 * 0.5 = 2
    assert I.list_price(run, ShopItem(kind="joker", key="j_t_common_a")) == 2
    assert I.make_pack(run, "arcana", "mega").cost == 4
    # Rental jokers cost $1.
    assert I.list_price(run, ShopItem(kind="joker", key="j_t_rare", rental=True)) == 1


def test_stickers_eternal(content):
    add_joker_def(content, "j_t_no_eternal", eternal_compatible=False)
    run = new_run(seed=8)
    run.sticker_odds = {"eternal": 1.0, "perishable": 0.0, "rental": 0.0}
    for _ in range(40):
        item = I.joker_item(run, "shop_joker")
        assert not item.perishable and not item.rental
        assert item.eternal == (item.key != "j_t_no_eternal")


def test_stickers_perishable_and_rental(content):
    add_joker_def(content, "j_t_no_perish", perishable_compatible=False)
    run = new_run(seed=8)
    run.sticker_odds = {"eternal": 0.0, "perishable": 1.0, "rental": 1.0}
    for _ in range(40):
        item = I.joker_item(run, "shop_joker")
        assert not item.eternal and item.rental and item.cost == 1
        assert item.perishable == (item.key != "j_t_no_perish")


def test_stickers_eternal_perishable_exclusive(content):
    run = new_run(seed=9)
    run.sticker_odds = {"eternal": 0.3, "perishable": 0.3, "rental": 0.3}
    got = Counter()
    for _ in range(3000):
        item = I.joker_item(run, "shop_joker")
        assert not (item.eternal and item.perishable)
        got["eternal"] += item.eternal
        got["perishable"] += item.perishable
        got["rental"] += item.rental
    for k in ("eternal", "perishable", "rental"):
        assert abs(got[k] / 3000 - 0.3) < 0.03


def test_magic_trick_cards_plain(content):
    run = new_run(seed=10)
    run.joker_rate = run.tarot_rate = run.planet_rate = 0.0
    run.playing_card_rate = 4.0
    for _ in range(100):
        item = I.main_row_item(run)
        assert item.kind == "card" and item.key is None
        c = item.card
        assert c.enhancement is None and c.edition is None and c.seal is None
        assert item.cost == 1


def test_magic_trick_voucher_without_rate_attribute(content):
    run = new_run(seed=10)
    run.joker_rate = run.tarot_rate = run.planet_rate = 0.0
    run.vouchers.append("v_magic_trick")
    assert I.main_row_item(run).kind == "card"


def test_illusion_enhancements_and_editions(content):
    run = new_run(seed=11)
    run.joker_rate = run.tarot_rate = run.planet_rate = 0.0
    run.playing_card_rate = 4.0
    run.playing_card_editions = True
    n = 3000
    enh = eds = 0
    for _ in range(n):
        item = I.main_row_item(run)
        c = item.card
        enh += c.enhancement is not None
        eds += c.edition is not None
        assert c.edition is not Edition.NEGATIVE
        assert item.cost == 1 + I.EDITION_SURCHARGE.get(c.edition, 0)
    assert abs(enh / n - 0.4) < 0.03
    assert abs(eds / n - 0.2) < 0.03


def test_astronomer_makes_planets_and_celestial_free(content):
    add_joker_def(content, "j_t_astronomer", flags=frozenset({"astronomer"}))
    run = new_run(seed=1)
    planet = I.consumable_item(run, I.KIND_BY_NAME["planet"], "t")
    pack = I.make_pack(run, "celestial", "jumbo")
    assert I.price(run, planet) == 3 and I.pack_price(run, pack) == 6
    run.add_joker("j_t_astronomer")
    assert I.price(run, planet) == 0 and I.pack_price(run, pack) == 0
    tarot = I.consumable_item(run, I.KIND_BY_NAME["tarot"], "t")
    assert I.price(run, tarot) == 3


def test_shop_enter_emitted_after_build(content):
    from test_shop_support import events

    run = shop_run(seed=1, jokers=["j_t_recorder"])
    assert events(run) == [("shop_enter", 2)]


def test_vouchers_one_per_ante_persist(content):
    run = shop_run(seed=12)
    v = list(run.shop.vouchers)
    enter_shop(run)
    assert run.shop.vouchers == v  # same ante, unbought: still offered
    run.ante = 2
    enter_shop(run)
    assert len(run.shop.vouchers) == 1


def test_voucher_requires_base(content):
    run = shop_run(seed=13)
    for ante in range(2, 30):
        run.ante = ante
        run.flags["bosses_defeated"] = ante - 1
        enter_shop(run)
        assert "v_t_clearance_plus" not in run.shop.vouchers
    run.vouchers.append("v_t_clearance")
    seen = set()
    for ante in range(30, 60):
        run.ante = ante
        run.flags["bosses_defeated"] = ante - 1
        enter_shop(run)
        seen |= set(run.shop.vouchers)
        assert "v_t_clearance" not in run.shop.vouchers
    assert seen == {"v_t_clearance_plus", "v_t_other"}


def test_no_vouchers_left(content):
    run = new_run(seed=1)
    run.vouchers = ["v_t_clearance", "v_t_clearance_plus", "v_t_other"]
    run.phase = Phase.SHOP
    enter_shop(run)
    assert run.shop.vouchers == []


def test_reroll_base_minus_discount(content):
    run = shop_run(seed=1, reroll_discount=2)
    assert run.shop.reroll_cost == 3
