"""Skip tags."""

import pytest

from balatro import actions as A
from balatro import shop as shop_mod
from balatro.cards import Edition
from balatro.engine import add_tag, new_run, step
from balatro.hands import HandType
from balatro.registry import JOKERS, TAGS, Rarity, VoucherDef
from balatro.state import PackItem, Phase, ShopItem, ShopState

ALL_TAGS = [
    "tag_uncommon",
    "tag_rare",
    "tag_negative",
    "tag_foil",
    "tag_holo",
    "tag_polychrome",
    "tag_investment",
    "tag_voucher",
    "tag_boss",
    "tag_standard",
    "tag_charm",
    "tag_meteor",
    "tag_buffoon",
    "tag_handy",
    "tag_garbage",
    "tag_ethereal",
    "tag_coupon",
    "tag_double",
    "tag_juggle",
    "tag_d6",
    "tag_top_up",
    "tag_speed",
    "tag_orbital",
    "tag_economy",
]
ANTE_2 = {
    "tag_negative",
    "tag_standard",
    "tag_meteor",
    "tag_buffoon",
    "tag_handy",
    "tag_garbage",
    "tag_ethereal",
    "tag_top_up",
    "tag_orbital",
}


def shop_with(run, jokers=("j_joker", "j_jolly_joker"), packs=1):
    run.shop = ShopState(
        cards=[ShopItem(kind="joker", key=k, cost=JOKERS[k].cost) for k in jokers],
        packs=[PackItem("arcana", cost=4) for _ in range(packs)],
    )
    return run.shop


@pytest.fixture
def opened(monkeypatch):
    """Record pack openings instead of using the shop lane's implementation."""
    calls = []

    def fake_open(run, pack, return_phase=Phase.SHOP):
        calls.append((pack.kind, pack.size, pack.cost, return_phase))

    monkeypatch.setattr(shop_mod, "open_pack", fake_open)
    return calls


def test_registry_and_min_antes():
    assert sorted(TAGS) == sorted(ALL_TAGS)
    assert {k for k, t in TAGS.items() if t.min_ante == 2} == ANTE_2
    assert {t.min_ante for t in TAGS.values()} == {1, 2}


def test_uncommon_and_rare_tags_put_free_jokers_in_shop(monkeypatch):
    from helpers import isolate_registry

    isolate_registry(monkeypatch, JOKERS, keep=("j_joker", "j_greedy_joker", "j_jolly_joker", "j_hack", "j_baron", "j_ride_the_bus"))
    run = new_run(seed=1)
    add_tag(run, "tag_uncommon")
    add_tag(run, "tag_rare")
    shop = shop_with(run)
    run.emit("shop_enter")
    assert [(it.key, it.cost) for it in shop.cards] == [("j_hack", 0), ("j_baron", 0)]
    assert JOKERS["j_hack"].rarity is Rarity.UNCOMMON and run.tags == []


def test_extra_joker_tag_waits_for_reroll(monkeypatch):
    from helpers import isolate_registry

    isolate_registry(monkeypatch, JOKERS, keep=("j_joker", "j_greedy_joker", "j_jolly_joker", "j_hack", "j_baron", "j_ride_the_bus"))
    run = new_run(seed=1)
    for _ in range(3):
        add_tag(run, "tag_uncommon")
    shop = shop_with(run)
    run.emit("shop_enter")
    assert [it.cost for it in shop.cards] == [0, 0] and len(run.tags) == 1
    shop.cards = [ShopItem(kind="joker", key="j_joker", cost=2)]  # shop rerolled
    run.emit("shop_reroll")
    assert shop.cards[0].key == "j_hack" and shop.cards[0].cost == 0 and run.tags == []


@pytest.mark.parametrize(
    "key,ed",
    [
        ("tag_negative", Edition.NEGATIVE),
        ("tag_foil", Edition.FOIL),
        ("tag_holo", Edition.HOLO),
        ("tag_polychrome", Edition.POLYCHROME),
    ],
)
def test_edition_tags_make_next_base_joker_free(key, ed):
    run = new_run(seed=1)
    add_tag(run, key)
    shop = shop_with(run)
    shop.cards[0].edition = Edition.FOIL
    shop.cards.insert(0, ShopItem(kind="consumable", key="c_x", cost=3))
    run.emit("shop_enter")
    assert shop.cards[1].edition is Edition.FOIL and shop.cards[1].cost == 2
    assert shop.cards[2].edition is ed and shop.cards[2].cost == 0
    assert shop.cards[0].cost == 3 and run.tags == []


def test_edition_tag_is_stored_when_no_base_joker():
    run = new_run(seed=1)
    add_tag(run, "tag_foil")
    shop_with(run, jokers=())
    run.emit("shop_enter")
    assert [t.key for t in run.tags] == ["tag_foil"]
    shop = shop_with(run, jokers=("j_joker",))
    run.emit("shop_reroll")
    assert shop.cards[0].edition is Edition.FOIL and run.tags == []


def test_investment_pays_25_after_boss_without_interest():
    run = new_run(seed=1)
    add_tag(run, "tag_investment")
    run.blind_index = 2
    run.blinds[2].boss_key = "bl_wall"
    step(run, A.SelectBlind())
    run.round.target = 1
    run.money = 0
    step(run, A.PlayHand((0,)))
    cash = run.flags["last_cashout"]
    assert cash["interest"] == 0
    assert run.money == 5 + 3 + 25 and run.tags == []


def test_investment_waits_through_small_blind():
    run = new_run(seed=1)
    add_tag(run, "tag_investment")
    step(run, A.SelectBlind())
    run.round.target = 1
    step(run, A.PlayHand((0,)))
    assert [t.key for t in run.tags] == ["tag_investment"]


def test_voucher_tag_adds_voucher(monkeypatch):
    class V1(VoucherDef):
        key = "v_test_a"
        name = "A"

    class V2(VoucherDef):
        key = "v_test_b"
        name = "B"
        requires = "v_test_a"

    monkeypatch.setattr("balatro.content.run.tags.VOUCHERS", {"v_test_a": V1(), "v_test_b": V2()})
    run = new_run(seed=1)
    add_tag(run, "tag_voucher")
    shop = shop_with(run)
    shop.vouchers = []
    run.emit("shop_enter")
    assert shop.vouchers == ["v_test_a"] and run.tags == []


def test_boss_tag_rerolls_boss():
    run = new_run(seed=5)
    before = run.blinds[2].boss_key
    add_tag(run, "tag_boss")
    assert run.blinds[2].boss_key != before and run.tags == []


@pytest.mark.parametrize(
    "key,kind,size",
    [
        ("tag_standard", "standard", "mega"),
        ("tag_charm", "arcana", "mega"),
        ("tag_meteor", "celestial", "mega"),
        ("tag_buffoon", "buffoon", "mega"),
        ("tag_ethereal", "spectral", "normal"),
    ],
)
def test_pack_tags_open_free_pack_on_skip(opened, key, kind, size):
    run = new_run(seed=1)
    run.blinds[0].tag_key = key
    step(run, A.SkipBlind())
    assert opened == [(kind, size, 0, Phase.BLIND_SELECT)] and run.tags == []


def test_second_pack_tag_waits_while_pack_open(opened, monkeypatch):
    def fake_open(run, pack, return_phase=Phase.SHOP):
        opened.append(pack.kind)
        run.phase = Phase.PACK

    monkeypatch.setattr(shop_mod, "open_pack", fake_open)
    run = new_run(seed=1)
    add_tag(run, "tag_double")
    run.blinds[0].tag_key = "tag_charm"
    step(run, A.SkipBlind())
    assert opened == ["arcana"] and [t.key for t in run.tags] == ["tag_charm"]
    run.phase = Phase.BLIND_SELECT  # pack closed
    run.blinds[1].tag_key = None
    step(run, A.SkipBlind())
    assert opened == ["arcana", "arcana"] and run.tags == []


def test_handy_garbage_speed_economy():
    run = new_run(seed=1)
    run.flags.update(hands_played_total=7, unused_discards_total=4, blinds_skipped=3)
    run.money = 10
    add_tag(run, "tag_handy")
    assert run.money == 17
    add_tag(run, "tag_garbage")
    assert run.money == 21
    add_tag(run, "tag_speed")
    assert run.money == 36
    add_tag(run, "tag_economy")
    assert run.money == 36 + 36
    add_tag(run, "tag_economy")
    assert run.money == 72 + 40 and run.tags == []
    run.money = -5
    add_tag(run, "tag_economy")
    assert run.money == -5


def test_speed_tag_counts_current_skip():
    run = new_run(seed=1)
    run.blinds[0].tag_key = "tag_speed"
    step(run, A.SkipBlind())
    assert run.money == 4 + 5


def test_coupon_tag_frees_cards_and_packs():
    run = new_run(seed=1)
    add_tag(run, "tag_coupon")
    shop = shop_with(run, packs=2)
    shop.vouchers = []
    run.emit("shop_enter")
    assert [it.cost for it in shop.cards] == [0, 0] and [p.cost for p in shop.packs] == [0, 0]
    assert run.tags == []


def test_d6_tag_zero_reroll_cost():
    run = new_run(seed=1)
    add_tag(run, "tag_d6")
    shop = shop_with(run)
    assert shop.reroll_cost == 5
    run.emit("shop_enter")
    assert shop.reroll_cost == 0 and run.tags == []


def test_double_tag_copies_next_tag_not_itself():
    run = new_run(seed=1)
    run.flags["blinds_skipped"] = 1
    add_tag(run, "tag_double")
    add_tag(run, "tag_double")
    assert [t.key for t in run.tags] == ["tag_double", "tag_double"]
    run.money = 0
    add_tag(run, "tag_speed")  # both doubles copy it: 3 Speed Tags in total
    assert run.money == 15 and run.tags == []
    add_tag(run, "tag_d6")  # no doubles left
    assert [t.key for t in run.tags] == ["tag_d6"]


def test_double_tag_counts_copies():
    run = new_run(seed=1)
    run.flags["blinds_skipped"] = 2
    add_tag(run, "tag_double")
    run.money = 0
    add_tag(run, "tag_speed")
    assert run.money == 20 and run.tags == []


def test_juggle_tag_three_more_cards_next_round():
    run = new_run(seed=1)
    add_tag(run, "tag_juggle")
    step(run, A.SelectBlind())
    assert len(run.round.hand) == 11 and run.tags == []
    run.round.target = 10**9
    step(run, A.PlayHand((0,)))
    assert len(run.round.hand) == 11


def test_juggle_stacks_with_manacle():
    run = new_run(seed=1)
    add_tag(run, "tag_juggle")
    run.blind_index = 2
    run.blinds[2].boss_key = "bl_manacle"
    step(run, A.SelectBlind())
    assert len(run.round.hand) == 10


def test_top_up_creates_two_commons_if_room():
    run = new_run(seed=1, jokers=["j_joker"] * 4)
    add_tag(run, "tag_top_up")
    assert len(run.jokers) == 5 and JOKERS[run.jokers[4].key].rarity is Rarity.COMMON
    run = new_run(seed=1)
    add_tag(run, "tag_top_up")
    keys = [j.key for j in run.jokers]
    assert len(keys) == 2 and len(set(keys)) == 2
    assert all(JOKERS[k].rarity is Rarity.COMMON for k in keys)


def test_orbital_tag_levels_a_visible_hand_by_three():
    for seed in range(6):
        run = new_run(seed=seed)
        add_tag(run, "tag_orbital")
        leveled = [h for h, lv in run.hand_levels.items() if lv != 1]
        assert len(leveled) == 1 and run.hand_levels[leveled[0]] == 4
        assert leveled[0] not in (
            HandType.FIVE_OF_A_KIND,
            HandType.FLUSH_HOUSE,
            HandType.FLUSH_FIVE,
        )
