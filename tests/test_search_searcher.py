from balatro import actions as A
from balatro.cards import cards
from balatro.engine import legal_actions, new_run, step
from balatro.search import SearchRoundPolicy
from balatro.search.evaluate import drive_step, play_run
from balatro.state import Phase


def _round_run(seed=1, jokers=()):
    run = new_run(seed=seed, jokers=list(jokers))
    step(run, A.SelectBlind())
    return run


def _rng_state(run):
    return {k: s.getstate() for k, s in run.rng._streams.items()}


def test_search_actions_are_always_legal_over_full_runs():
    for seed in (0, 1):
        run = new_run(seed=seed)
        policy = SearchRoundPolicy(samples=8, seed=seed)
        while run.phase not in (Phase.WON, Phase.GAME_OVER):
            if run.phase is Phase.ROUND:
                a = policy.act(run)
                assert isinstance(a, (A.PlayHand, A.Discard))
                assert a in legal_actions(run)
                step(run, a)
            else:
                step(run, drive_step(run))


def test_takes_winning_play_with_highest_score():
    run = _round_run()
    r = run.round
    r.hand = cards("AS AD AH KS KD 2C 3C 4H")
    r.target = 100
    a = SearchRoundPolicy(samples=8).act(run)
    # Full house A A A K K scores (40 + 11*3 + 20) * 4 = 372, the best play.
    assert a == A.PlayHand((0, 1, 2, 3, 4))


def test_discards_toward_flush_when_behind():
    run = _round_run(seed=2)
    r = run.round
    r.hand = cards("2H 5H 9H KH 3S 7C 10D 4C")
    assert any(c.suit.value == "H" for c in r.draw_pile)
    # Any heart flush scores >= (35 + 2 + 5 + 9 + 10 + 2) * 4 = 252; the best
    # current play is King high (15). With one hand and one discard left, the
    # only way to clear is discarding the four non-hearts.
    r.target = 250
    r.hands_left = 1
    r.discards_left = 1
    a = SearchRoundPolicy(samples=16).act(run)
    assert isinstance(a, A.Discard)
    assert a == A.Discard((4, 5, 6, 7))


def test_decision_ignores_draw_pile_order():
    for seed in (3, 5, 8):
        run = _round_run(seed=seed)
        run.round.target = 600
        other = run.clone()
        other.round.draw_pile.reverse()
        p = SearchRoundPolicy(samples=8, seed=0)
        assert p.act(run) == p.act(other)
        # Different policy seed may sample differently but stays legal.
        assert SearchRoundPolicy(samples=8, seed=1).act(other) in legal_actions(other)


def test_decision_ignores_identity_of_face_down_cards():
    run = _round_run(seed=6)
    run.round.target = 600
    other = run.clone()
    # Swap a face-down hand card with a pile card: visible state is identical.
    r = other.round
    a, b = r.hand[0], r.draw_pile[10]
    r.hand[0], r.draw_pile[10] = b, a
    b.face_down = True
    run.round.hand[0].face_down = True
    p = SearchRoundPolicy(samples=8, seed=0)
    assert p.act(run) == p.act(other)


def test_search_does_not_touch_run_rng_or_state():
    run = _round_run(seed=7, jokers=["j_ride_the_bus"])
    run.round.target = 800
    before = _rng_state(run)
    hand = [c.uid for c in run.round.hand]
    pile = [c.uid for c in run.round.draw_pile]
    SearchRoundPolicy(samples=8).act(run)
    assert _rng_state(run) == before
    assert [c.uid for c in run.round.hand] == hand
    assert [c.uid for c in run.round.draw_pile] == pile
    assert run.jokers[0].state == {"mult": 0}
    assert run.round.hands_left == 4 and run.round.discards_left == 3


def test_search_beats_greedy_baselines_on_fixed_seeds():
    seeds = range(10)
    greedy = sum(play_run(s, "greedy").blinds_cleared for s in seeds)
    greedy_discard = sum(play_run(s, "greedy_discard").blinds_cleared for s in seeds)
    search = sum(play_run(s, "search", samples=16).blinds_cleared for s in seeds)
    assert search >= greedy + 10
    assert search > greedy_discard
