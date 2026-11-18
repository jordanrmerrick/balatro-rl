import random

import pytest
from test_shop_support import add_joker_def, isolate_content, shop_run

from balatro import actions as A
from balatro import pools
from balatro.cards import Enhancement
from balatro.engine import legal_actions, new_run, step
from balatro.hands import HandType
from balatro.registry import ConsumableKind, Rarity
from balatro.state import Phase, ShopItem, ShopState


@pytest.fixture
def content(monkeypatch):
    return isolate_content(monkeypatch)


def test_owned_and_shop_jokers_excluded(content):
    run = new_run(seed=1, jokers=["j_t_common_a"])
    assert pools.joker_pool(run, Rarity.COMMON) == ["j_t_common_b"]
    assert {pools.random_joker_key(run, Rarity.COMMON) for _ in range(20)} == {"j_t_common_b"}
    run.phase = Phase.SHOP
    run.shop = ShopState(cards=[ShopItem(kind="joker", key="j_t_common_b")])
    assert pools.joker_pool(run, Rarity.COMMON) == []
    # Empty pool -> the game's fallback Joker, when registered.
    assert pools.random_joker_key(run, Rarity.COMMON) is None


def test_fallback_joker(content):
    add_joker_def(content, "j_joker", cost=2)
    run = new_run(seed=1, jokers=["j_t_common_a", "j_t_common_b", "j_joker"])
    assert pools.random_joker_key(run, Rarity.COMMON) == "j_joker"


def test_showman_allows_duplicates(content):
    add_joker_def(content, "j_t_showman", rarity=Rarity.UNCOMMON, flags=frozenset({"showman"}))
    run = new_run(seed=1, jokers=["j_t_common_a", "j_t_common_b"])
    assert pools.joker_pool(run, Rarity.COMMON) == []
    run.add_joker("j_t_showman")
    assert pools.joker_pool(run, Rarity.COMMON) == ["j_t_common_a", "j_t_common_b"]
    assert "j_t_showman" in pools.joker_pool(run, Rarity.UNCOMMON)


def test_shop_row_has_no_duplicates(content):
    for seed in range(30):
        run = shop_run(seed=seed, shop_slots=5)
        keys = [i.key for i in run.shop.cards if i.key]
        assert len(keys) == len(set(keys))


def test_legendary_only_on_request(content):
    run = new_run(seed=1)
    for _ in range(500):
        assert pools.roll_rarity(run) is not Rarity.LEGENDARY
    assert pools.random_joker_key(run, Rarity.LEGENDARY) == "j_t_legend"


def test_gros_michel_and_cavendish(content):
    add_joker_def(content, "j_gros_michel", cost=5)
    add_joker_def(content, "j_cavendish", cost=4)
    run = new_run(seed=1)
    pool = pools.joker_pool(run, Rarity.COMMON)
    assert "j_gros_michel" in pool and "j_cavendish" not in pool
    run.flags["gros_michel_extinct"] = True
    pool = pools.joker_pool(run, Rarity.COMMON)
    assert "j_gros_michel" not in pool and "j_cavendish" in pool


def test_in_pool_hook_respected(content):
    add_joker_def(content, "j_t_never", in_pool=lambda self, run: False)
    run = new_run(seed=1)
    assert "j_t_never" not in pools.joker_pool(run, Rarity.COMMON)


def test_enhancement_gates(content):
    add_joker_def(content, "j_steel_joker", rarity=Rarity.UNCOMMON)
    run = new_run(seed=1)
    assert "j_steel_joker" not in pools.joker_pool(run, Rarity.UNCOMMON)
    run.deck[0].enhancement = Enhancement.STEEL
    assert "j_steel_joker" in pools.joker_pool(run, Rarity.UNCOMMON)


def test_secret_hand_planets(content):
    run = new_run(seed=1)
    assert "c_t_eris" not in pools.consumable_pool(run, ConsumableKind.PLANET)
    run.hand_play_counts[HandType.FLUSH_FIVE] = 1
    assert "c_t_eris" in pools.consumable_pool(run, ConsumableKind.PLANET)


def test_hidden_and_owned_consumables(content):
    run = new_run(seed=1)
    assert pools.consumable_pool(run, ConsumableKind.SPECTRAL) == ["c_t_seal"]
    assert set(pools.consumable_pool(run, ConsumableKind.SPECTRAL, allow_hidden=True)) == {
        "c_t_seal", "c_soul", "c_black_hole"}
    run.add_consumable("c_t_cash")
    assert pools.consumable_pool(run, ConsumableKind.TAROT) == ["c_t_gild"]
    assert pools.random_consumable_key(run, ConsumableKind.TAROT) == "c_t_gild"


def test_voucher_pool(content):
    run = new_run(seed=1)
    assert pools.voucher_pool(run) == ["v_t_clearance", "v_t_other"]
    run.vouchers.append("v_t_clearance")
    assert pools.voucher_pool(run) == ["v_t_clearance_plus", "v_t_other"]


def test_random_shop_playthroughs(content):
    """Engine + shop + packs together: random legal actions never crash and
    replay identically."""

    def play(seed):
        run = new_run(seed=seed)
        run.money = 30
        rnd = random.Random(seed)
        for _ in range(600):
            acts = legal_actions(run)
            if not acts:
                break
            if run.phase is Phase.ROUND:
                run.round.target = 1
                acts = [a for a in acts if isinstance(a, A.PlayHand)]
            elif run.phase is Phase.SHOP:
                acts = [a for a in acts if not isinstance(a, (A.SellJoker, A.MoveJoker,
                                                               A.SellConsumable))]
            step(run, rnd.choice(acts))
        return run

    for seed in range(3):
        a, b = play(seed), play(seed)
        assert (a.ante, a.money, [j.key for j in a.jokers], a.vouchers) == (
            b.ante, b.money, [j.key for j in b.jokers], b.vouchers)
        assert a.ante >= 2
