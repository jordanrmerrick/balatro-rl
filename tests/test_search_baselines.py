from balatro import actions as A
from balatro.cards import cards
from balatro.engine import legal_actions, new_run, step
from balatro.policy import GreedyRoundPolicy as CoreGreedy
from balatro.search import GreedyDiscardPolicy, GreedyRoundPolicy, RandomRoundPolicy
from balatro.search.evaluate import drive_step, play_run
from balatro.state import Phase


def _round_run(seed=1):
    run = new_run(seed=seed)
    step(run, A.SelectBlind())
    return run


def test_greedy_is_the_core_policy():
    assert GreedyRoundPolicy is CoreGreedy


def test_baselines_always_legal_over_full_runs():
    for policy in (RandomRoundPolicy(seed=1), GreedyDiscardPolicy(), GreedyRoundPolicy()):
        for seed in (0, 1, 2):
            run = new_run(seed=seed)
            while run.phase not in (Phase.WON, Phase.GAME_OVER):
                if run.phase is Phase.ROUND:
                    a = policy.act(run)
                    assert isinstance(a, (A.PlayHand, A.Discard))
                    assert a in legal_actions(run)
                    step(run, a)
                else:
                    step(run, drive_step(run))


def test_random_policy_is_seeded():
    run = _round_run()
    a = [RandomRoundPolicy(seed=5).act(run) for _ in range(3)]
    b = [RandomRoundPolicy(seed=5).act(run) for _ in range(3)]
    assert a == b
    p = RandomRoundPolicy(seed=5)
    assert len({p.act(run) for _ in range(10)}) > 1


def test_greedy_discard_plays_when_target_reachable():
    run = _round_run()
    r = run.round
    r.hand = cards("AS AD 2C 5H 7S 9D JC QH")
    r.target = 64  # pair of aces scores exactly 64
    assert GreedyDiscardPolicy().act(run) == A.PlayHand((0, 1))


def test_greedy_discard_keeps_best_play_and_discards_lowest():
    run = _round_run()
    r = run.round
    r.hand = cards("AS AD 2C 5H 7S 9D JC QH")
    r.target = 300
    # Keep the aces; discard the five lowest of the other six (QH stays).
    assert GreedyDiscardPolicy().act(run) == A.Discard((2, 3, 4, 5, 6))
    r.discards_left = 0
    assert GreedyDiscardPolicy().act(run) == A.PlayHand((0, 1))


def test_greedy_discard_respects_forced_card():
    run = _round_run()
    r = run.round
    r.hand = cards("AS AD 2C 5H 7S 9D JC QH")
    r.target = 300
    r.forced_card_uid = r.hand[0].uid
    a = GreedyDiscardPolicy().act(run)
    assert a in legal_actions(run)
    assert 0 in a.cards


def test_baseline_ordering_on_fixed_seeds():
    seeds = range(10)
    greedy = sum(play_run(s, "greedy").blinds_cleared for s in seeds)
    gd = sum(play_run(s, "greedy_discard").blinds_cleared for s in seeds)
    rnd = sum(play_run(s, "random").blinds_cleared for s in seeds)
    assert rnd <= greedy < gd
