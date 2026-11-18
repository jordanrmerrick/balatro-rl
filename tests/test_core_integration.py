"""Core behaviour added while integrating Wave 1 (boss disabling, ordering,
out-of-cards, consumable selling, prices)."""

from balatro import actions as A
from balatro.engine import disable_boss, new_run, step
from balatro.state import Phase


def _boss_round(boss_key, jokers=(), seed=0):
    run = new_run(seed=seed, jokers=list(jokers))
    run.blind_index = 2
    run.blinds[2].boss_key = boss_key
    step(run, A.SelectBlind())
    return run


def test_burglar_applies_after_the_needle():
    run = _boss_round("bl_needle", ["j_burglar"])
    assert run.round.hands_left == 1 + 3 and run.round.discards_left == 0


def test_disable_boss_restores_needle_water_manacle():
    run = _boss_round("bl_needle")
    assert run.round.hands_left == 1 and run.round.target == 300  # Needle is 1x
    disable_boss(run)
    assert run.round.hands_left == 4 and run.round.target == 300  # Needle keeps 1x
    run = _boss_round("bl_water")
    disable_boss(run)
    assert run.round.discards_left == 3
    run = _boss_round("bl_manacle")
    assert len(run.round.hand) == 7
    disable_boss(run)
    assert len(run.round.hand) == 8 and not run.round.boss_active


def test_selling_luchador_disables_boss():
    run = _boss_round("bl_water", ["j_luchador"])
    step(run, A.SellJoker(0))
    assert not run.round.boss_active and run.round.discards_left == 3


def test_out_of_cards_ends_the_round():
    run = new_run(seed=0)
    step(run, A.SelectBlind())
    r = run.round
    r.target = 10**9
    r.hands_left = 100
    r.draw_pile = r.draw_pile[:2]
    for _ in range(3):
        if run.phase is not Phase.ROUND:
            break
        step(run, A.PlayHand(tuple(range(min(5, len(r.hand))))))
    assert run.phase is Phase.GAME_OVER


def test_consumable_sell_includes_extra_value_and_emits():
    run = new_run(seed=0, jokers=["j_campfire"])
    run.add_consumable("c_pluto")
    run.consumables[0].extra_sell_value = 2
    before = run.money
    step(run, A.SellConsumable(0))
    assert run.money == before + 1 + 2  # half of $3, plus Gift Card value
    assert run.jokers[0].state["sold"] == 1  # Campfire heard consumable_sold


def test_prices_follow_game_rounding():
    run = new_run(seed=0)
    run.discount = 0.25
    assert run.item_cost(10) == 7 and run.item_cost(6) == 4
    run.discount = 0.5
    assert run.item_cost(5) == 2 and run.item_cost(3) == 1
    run.discount = 0.0
    assert [run.item_cost(c) for c in (1, 4, 10)] == [1, 4, 10]


def test_starting_deck_size_flag():
    assert new_run(seed=0).flags["starting_deck_size"] == 52
    assert new_run(seed=0, deck="b_abandoned").flags["starting_deck_size"] == 40
