import pytest
from helpers import make_run, score

from balatro import actions as A
from balatro import pools
from balatro.engine import legal_actions, step
from balatro.hands import HAND_ORDER, HandType
from balatro.registry import CONSUMABLES, ConsumableKind

# key, hand, played cards, card chips, (chips, mult) at level 2
PLANETS = [
    ("c_pluto", HandType.HIGH_CARD, "AS", 11, (15, 2)),
    ("c_mercury", HandType.PAIR, "AS AD", 22, (25, 3)),
    ("c_uranus", HandType.TWO_PAIR, "AS AD KS KD", 42, (40, 3)),
    ("c_venus", HandType.THREE_OF_A_KIND, "AS AD AC", 33, (50, 5)),
    ("c_saturn", HandType.STRAIGHT, "AS 2D 3C 4H 5S", 25, (60, 7)),
    ("c_jupiter", HandType.FLUSH, "2H 5H 7H 9H KH", 33, (50, 6)),
    ("c_earth", HandType.FULL_HOUSE, "AS AD AC KS KD", 53, (65, 6)),
    ("c_mars", HandType.FOUR_OF_A_KIND, "AS AD AC AH", 44, (90, 10)),
    ("c_neptune", HandType.STRAIGHT_FLUSH, "AS 2S 3S 4S 5S", 25, (140, 12)),
    ("c_planet_x", HandType.FIVE_OF_A_KIND, "AS AD AC AH AS", 55, (155, 15)),
    ("c_ceres", HandType.FLUSH_HOUSE, "AS AS AS KS KS", 53, (180, 18)),
    ("c_eris", HandType.FLUSH_FIVE, "AS AS AS AS AS", 55, (210, 19)),
]


def test_all_twelve_planets_registered_one_per_hand():
    planets = {k: d for k, d in CONSUMABLES.items() if d.kind is ConsumableKind.PLANET}
    assert sorted(planets) == sorted(p[0] for p in PLANETS)
    assert {d.hand_type for d in planets.values()} == set(HAND_ORDER)
    assert all(d.cost == 3 and d.targets == (0, 0) for d in planets.values())
    for key, hand, *_ in PLANETS:
        assert pools.planet_for(hand) == key


@pytest.mark.parametrize("key,hand,spec,card_chips,lvl2", PLANETS, ids=[p[0] for p in PLANETS])
def test_planet_levels_up_its_hand(key, hand, spec, card_chips, lvl2):
    run = make_run()
    run.consumables.clear()
    run.add_consumable(key)
    step(run, A.UseConsumable(0, ()))
    assert run.consumables == []
    assert run.hand_levels[hand] == 2
    assert all(lv == 1 for h, lv in run.hand_levels.items() if h is not hand)
    assert run.flags["last_tarot_or_planet"] == key
    assert run.flags["consumables_used"]["planet"] == 1
    ctx = score(spec, run=run)
    assert ctx.hand is hand
    chips, mult = lvl2
    assert ctx.total == (chips + card_chips) * mult


def test_planet_stacks_levels():
    run = make_run()
    for _ in range(3):
        CONSUMABLES["c_mercury"].use(run, [])
    assert run.hand_levels[HandType.PAIR] == 4
    # Pair level 4: 10 + 3*15 chips, 2 + 3 mult
    assert score("AS AD", run=run).total == (55 + 22) * 5


def test_planet_usable_in_blind_select():
    run = make_run()
    run.add_consumable("c_jupiter")
    assert A.UseConsumable(0, ()) in legal_actions(run)


@pytest.mark.parametrize("key,hand", [
    ("c_planet_x", HandType.FIVE_OF_A_KIND),
    ("c_ceres", HandType.FLUSH_HOUSE),
    ("c_eris", HandType.FLUSH_FIVE),
])
def test_secret_planets_in_pool_only_after_hand_played(key, hand):
    run = make_run()
    d = CONSUMABLES[key]
    assert not d.in_pool(run)
    run.hand_play_counts[hand] = 1
    assert d.in_pool(run)


def test_regular_planets_always_in_pool_and_pool_picks_respect_secret():
    run = make_run()
    regular = [p[0] for p in PLANETS[:9]]
    assert all(CONSUMABLES[k].in_pool(run) for k in regular)
    seen = {pools.random_consumable_key(run, ConsumableKind.PLANET, "pv_test") for _ in range(200)}
    assert seen == set(regular)
    run.hand_play_counts[HandType.FLUSH_FIVE] = 2
    seen = {pools.random_consumable_key(run, ConsumableKind.PLANET, "pv_test") for _ in range(300)}
    assert seen == set(regular) | {"c_eris"}
