import pytest

from balatro import actions as A
from balatro.cards import cards
from balatro.engine import new_run, step
from balatro.search import GreedyDiscardPolicy, estimate_clear_probability
from balatro.state import Phase


def _round_run(seed=1):
    run = new_run(seed=seed)
    step(run, A.SelectBlind())
    return run


def _rng_state(run):
    return {k: s.getstate() for k, s in run.rng._streams.items()}


def test_trivial_blind_is_certain():
    run = _round_run()
    run.round.target = 1
    assert estimate_clear_probability(run, samples=8) == 1.0
    assert estimate_clear_probability(run, policy=GreedyDiscardPolicy(), samples=4) == 1.0


def test_impossible_blind_is_zero():
    run = _round_run()
    run.round.target = 10**9
    assert estimate_clear_probability(run, samples=8) == 0.0
    assert estimate_clear_probability(run, policy=GreedyDiscardPolicy(), samples=4) == 0.0


def test_last_hand_with_made_hand_versus_none():
    run = _round_run(seed=2)
    r = run.round
    r.hand = cards("AS AD AH KS KD 2C 3C 4H")
    r.hands_left, r.discards_left = 1, 0
    r.target = 372  # exactly the full house (40 + 33 + 20) * 4
    assert estimate_clear_probability(run, samples=8) == 1.0
    r.target = 373
    assert estimate_clear_probability(run, samples=8) == 0.0


def test_blind_select_estimate_is_reasonable_and_pure():
    run = new_run(seed=3)
    before = _rng_state(run)
    p_small = estimate_clear_probability(run, samples=32)
    assert run.phase is Phase.BLIND_SELECT and run.round is None
    assert _rng_state(run) == before
    # Ante 1 small blind (300) is easy for the rollout policy.
    assert p_small >= 0.8
    # The same blind is impossible at a huge blind-size multiplier.
    run.blind_size_mult = 1000.0
    assert estimate_clear_probability(run, samples=8) == 0.0


def test_blind_select_with_policy():
    run = new_run(seed=3)
    run.blind_size_mult = 1000.0
    assert estimate_clear_probability(run, policy=GreedyDiscardPolicy(), samples=2) == 0.0
    run.blind_size_mult = 0.01  # target 3
    assert estimate_clear_probability(run, policy=GreedyDiscardPolicy(), samples=2) == 1.0
    assert run.phase is Phase.BLIND_SELECT


def test_estimate_ignores_draw_pile_order():
    for seed in (4, 9):
        run = _round_run(seed=seed)
        run.round.target = 500
        other = run.clone()
        other.round.draw_pile.reverse()
        before = _rng_state(run)
        a = estimate_clear_probability(run, samples=32)
        assert a == estimate_clear_probability(other, samples=32)
        assert 0.0 < a < 1.0
        assert _rng_state(run) == before
        pa = estimate_clear_probability(run, policy=GreedyDiscardPolicy(), samples=8)
        assert pa == estimate_clear_probability(other, policy=GreedyDiscardPolicy(), samples=8)


def test_estimate_rejects_shop_phase():
    run = _round_run()
    run.round.target = 1
    step(run, A.PlayHand((0,)))
    assert run.phase is Phase.SHOP
    with pytest.raises(ValueError):
        estimate_clear_probability(run)
