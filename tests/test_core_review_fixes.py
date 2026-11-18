"""Regression tests for Wave 2 review findings."""

import copy
import random

from balatro import actions as A
from balatro.cards import Card, cards
from balatro.engine import legal_actions, new_run, refresh_debuffs, step
from balatro.registry import DECKS, load_all_content
from balatro.scoring import score_hand
from balatro.state import Phase


def _boss_round(boss_key, jokers=(), seed=0):
    run = new_run(seed=seed, jokers=list(jokers))
    run.blind_index = 2
    run.blinds[2].boss_key = boss_key
    step(run, A.SelectBlind())
    return run


def test_dry_run_matches_real_score_under_debuff_boss():
    run = _boss_round("bl_club")
    p, h = cards("2C 2S"), cards("KC 9H")
    run.round.hand = p + h
    refresh_debuffs(run)
    assert p[0].debuffed and h[0].debuffed
    dry = score_hand(run, p, h, dry_run=True).total
    assert dry == score_hand(run, p, h).total == (10 + 2) * 2


def test_rental_jokers_sell_for_one():
    run = new_run(seed=0)
    j = run.add_joker("j_blueprint", rental=True)
    assert run.joker_sell_value(j) == 1
    j.extra_sell_value = 2
    assert run.joker_sell_value(j) == 3


def test_chicot_shrinks_the_wall_to_a_normal_boss():
    assert _boss_round("bl_wall").round.target == 1200
    assert _boss_round("bl_wall", ["j_chicot"]).round.target == 600


def test_blocked_hand_still_runs_after_hooks():
    run = _boss_round("bl_psychic", ["j_ice_cream"])
    chips = run.jokers[0].state.get("chips")
    info = step(run, A.PlayHand((0,)))
    assert info["blocked"] and info["score"] == 0
    assert run.jokers[0].state.get("chips") == chips - 5


def test_fork_and_dry_runs_do_not_touch_real_streams():
    run = new_run(seed=4, jokers=["j_bloodstone", "j_8_ball", "j_ride_the_bus"])
    step(run, A.SelectBlind())
    def state():
        streams = {k: v.getstate() for k, v in run.rng._streams.items()}
        return streams, copy.deepcopy(run.jokers[2].state), run.money, repr(run.round.hand)

    before = state()
    for _ in range(20):
        score_hand(run, run.round.hand[:5], run.round.hand[5:], dry_run=True)
    assert state() == before


def test_out_of_cards_at_round_start_is_game_over():
    run = new_run(seed=0)
    run.base_hand_size = 0
    step(run, A.SelectBlind())
    assert run.phase is Phase.GAME_OVER


def test_clear_prob_feature_does_not_crash_in_shop():
    import pytest

    pytest.importorskip("torch")
    from balatro.rl.env import BalatroMacroEnv
    from balatro.search.estimate import estimate_clear_probability

    env = BalatroMacroEnv(clear_prob_fn=lambda r: estimate_clear_probability(r, samples=2))
    obs, info = env.reset(seed=0)
    for _ in range(6):  # play into the first shop and beyond
        mask = info["action_mask"]
        obs, _, done, trunc, info = env.step(int(mask.nonzero()[0][-1]))
        if done or trunc:
            break


def _replay(seed, policy_factory):
    run = new_run(seed=seed)
    pol = policy_factory()
    trace = []
    while run.phase not in (Phase.GAME_OVER, Phase.WON) and len(trace) < 400:
        if run.phase is Phase.ROUND:
            a = pol.act(run)
        elif run.phase is Phase.SHOP:
            a = A.LeaveShop()
        else:
            a = A.SelectBlind()
        trace.append(repr(a))
        step(run, a)
    return trace, run.ante, run.money


def test_search_is_independent_of_global_uid_counter():
    from balatro.search.searcher import SearchRoundPolicy

    a = _replay(1, lambda: SearchRoundPolicy(samples=4))
    [Card(c.rank, c.suit) for c in cards("AS KD") * 2500]  # bump the uid counter
    b = _replay(1, lambda: SearchRoundPolicy(samples=4))
    assert a == b


def test_greedy_does_not_see_face_down_cards():
    from balatro.policy import GreedyRoundPolicy

    run = _boss_round("bl_house")  # first hand drawn face down
    assert all(c.face_down for c in run.round.hand)
    a1 = GreedyRoundPolicy().act(run)
    # Swap hidden identities with draw-pile cards: the decision must not change.
    r = run.round
    r.hand, r.draw_pile[:8] = r.draw_pile[:8], r.hand
    for c in r.hand:
        c.face_down = True
    for c in r.draw_pile[:8]:
        c.face_down = False
    assert GreedyRoundPolicy().act(run) == a1


def _snapshot(run):
    deck = [(c.uid, repr(c), c.debuffed, c.face_down) for c in run.deck]
    return (run.phase, run.ante, run.blind_index, run.money, run.round_num,
            [(j.key, repr(j.state), j.edition) for j in run.jokers],
            [c.key for c in run.consumables], list(run.vouchers), [t.key for t in run.tags],
            deck, run.round.score if run.round else None)


def test_full_content_replay_is_deterministic():
    load_all_content()
    decks = sorted(DECKS)
    for seed in range(15):
        snaps = []
        for _ in range(2):
            rnd = random.Random(seed)
            run = new_run(seed=seed, deck=decks[seed % len(decks)], stake=1 + seed % 8)
            s = []
            for _ in range(600):
                acts = legal_actions(run)
                if not acts:
                    break
                if run.phase is Phase.ROUND and rnd.random() < 0.3:
                    run.round.target = 1
                step(run, rnd.choice(acts))
                s.append(_snapshot(run))
            # uids differ between the two passes (global counter): compare by
            # deck position instead of absolute uid.
            snaps.append([x[:9] + ([d[1:] for d in x[9]],) + x[10:] for x in s])
        assert snaps[0] == snaps[1], f"seed {seed} diverged"
