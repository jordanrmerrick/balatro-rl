"""Jokers 1-50 (lane jokers_a): run-event and economy jokers."""

from balatro import actions as A
from balatro.cards import Enhancement
from balatro.engine import legal_actions, step
from balatro.registry import JOKERS
from balatro.state import Phase
from helpers import make_run


def in_round(jokers=(), seed=1):
    run = make_run(jokers, seed=seed)
    step(run, A.SelectBlind())
    return run


def win_small_blind(run):
    step(run, A.SelectBlind())
    run.round.target = 1
    info = step(run, A.PlayHand((0,)))
    assert info.get("round_won")


def test_burglar_trades_discards_for_hands():
    run = make_run(["j_burglar"])
    base = run.hands_per_round
    step(run, A.SelectBlind())
    assert run.round.hands_left == base + 3 and run.round.discards_left == 0
    assert not any(isinstance(a, A.Discard) for a in legal_actions(run))


def test_marble_joker_adds_shuffled_stone_card():
    in_draw = 0
    for seed in range(8):
        run = make_run(["j_marble_joker"], seed=seed)
        size = len(run.deck)
        step(run, A.SelectBlind())
        r = run.round
        stones = [c for c in run.deck if c.enhancement is Enhancement.STONE]
        assert len(run.deck) == size + 1 and len(stones) == 1
        assert len(r.draw_pile) + len(r.hand) == size + 1
        in_draw += stones[0] in r.draw_pile
    # A stone card appended on top would always be drawn; shuffled in it usually is not.
    assert in_draw >= 4


def test_marble_joker_each_blind():
    run = make_run(["j_marble_joker"])
    win_small_blind(run)
    step(run, A.LeaveShop())
    step(run, A.SelectBlind())
    assert sum(c.enhancement is Enhancement.STONE for c in run.deck) == 2


def test_delayed_gratification_pays_for_unused_discards():
    run = in_round(["j_delayed_gratification"])
    dg = JOKERS["j_delayed_gratification"]
    r = run.round
    assert dg.end_of_round_money(run, run.jokers[0]) == 2 * r.discards_left
    step(run, A.Discard((0,)))
    assert dg.end_of_round_money(run, run.jokers[0]) == 0


def test_delayed_gratification_cash_out():
    run = make_run(["j_delayed_gratification"])
    step(run, A.SelectBlind())
    left = run.round.discards_left
    run.round.target = 1
    step(run, A.PlayHand((0,)))
    assert run.flags["last_cashout"]["jokers"] == 2 * left

    run = make_run(["j_delayed_gratification"])
    step(run, A.SelectBlind())
    step(run, A.Discard((0,)))
    run.round.target = 1
    step(run, A.PlayHand((0,)))
    assert run.flags["last_cashout"]["jokers"] == 0


def test_egg_gains_sell_value():
    run = make_run(["j_egg"])
    egg = run.jokers[0]
    assert run.joker_sell_value(egg) == 2
    win_small_blind(run)
    assert run.joker_sell_value(egg) == 5
    run.emit("round_end", boss=False)
    assert run.joker_sell_value(egg) == 8
    money = run.money
    step(run, A.SellJoker(0))
    assert run.money == money + 8


def test_chaos_the_clown_free_reroll():
    run = make_run(["j_chaos_the_clown"])
    win_small_blind(run)
    assert run.phase is Phase.SHOP and run.shop.free_rerolls == 1
    run = make_run(["j_chaos_the_clown", "j_chaos_the_clown"])
    win_small_blind(run)
    assert run.shop.free_rerolls == 2
    run = make_run()
    win_small_blind(run)
    assert run.shop.free_rerolls == 0
