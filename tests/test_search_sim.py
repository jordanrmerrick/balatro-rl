from balatro import actions as A
from balatro.cards import Enhancement, cards
from balatro.engine import new_run, step
from balatro.hands import HandType, RuleFlags
from balatro.registry import JOKERS, JokerDef
from balatro.search.sim import (
    Scorer,
    build_belief,
    candidate_plays,
    discard_for_keep,
    draw_keeps,
    fill_with_junk,
    rollout,
    sample_orders,
)


def _round_run(seed=1, jokers=()):
    run = new_run(seed=seed, jokers=list(jokers))
    step(run, A.SelectBlind())
    return run


def _rng_state(run):
    return {k: s.getstate() for k, s in run.rng._streams.items()}


def test_candidate_plays_cover_made_hands():
    hand = cards("10H JS QS KS AS 9S 9H 2C")
    cands = set(candidate_plays(hand, RuleFlags()))
    assert (0, 1, 2, 3, 4) in cands  # straight 10-A
    assert (1, 2, 3, 4, 5) in cands  # spade flush
    assert (5, 6) in cands  # pair of nines
    assert (4,) in cands  # ace high


def test_candidate_plays_full_house_and_four_fingers():
    hand = cards("KS KH KD 4C 4D 7S 8S 9S")
    cands = set(candidate_plays(hand, RuleFlags()))
    assert (0, 1, 2, 3, 4) in cands  # full house
    assert (0, 1, 2) in cands
    # Four Fingers: 4-card straight 6? no -> 7 8 9 + spade K: 4-card flush
    ff = set(candidate_plays(hand, RuleFlags(four_fingers=True)))
    assert (0, 5, 6, 7) in ff  # K 7 8 9 of spades


def test_candidate_plays_add_stone_cards():
    hand = cards("AS AD 3C 5H")
    hand[2].enhancement = Enhancement.STONE
    cands = set(candidate_plays(hand, RuleFlags()))
    assert (0, 1, 2) in cands


def test_draw_keeps_and_discard_for_keep():
    hand = cards("2H 7H 9H KH 3S 4C 5D QC")
    keeps = draw_keeps(hand, RuleFlags())
    assert (0, 1, 2, 3) in keeps  # four hearts
    assert (0, 4, 5, 6) in keeps  # 2-3-4-5 straight draw
    # Keep the hearts; discard the four others (lowest value first, max 5).
    assert discard_for_keep(hand, {0, 1, 2, 3}, None) == (4, 5, 6, 7)
    # A forced card (Cerulean Bell) is always part of the discard.
    assert discard_for_keep(hand, {0, 1, 2, 3}, 0) == (0, 4, 5, 6, 7)
    assert fill_with_junk(hand, (3, 7)) == (0, 3, 4, 5, 7)


def test_scorer_matches_engine_and_is_pure():
    run = _round_run(jokers=["j_ride_the_bus", "j_joker"])
    before = _rng_state(run)
    scorer = Scorer(run, "t")
    s, h = scorer.score(cards("AS AD"), cards("3C"), 4, 0)
    # (10 + 11 + 11) * (2 + 1 bus + 4 joker)
    assert (s, h) == (32 * 7, HandType.PAIR)
    assert run.jokers[0].state["mult"] == 0
    assert _rng_state(run) == before


class _FinalHandProbe(JokerDef):
    key = "j_test_final_probe"
    name = "Final Probe"

    def main(self, ctx, inst):
        if ctx.is_final_hand:
            ctx.add_mult(100, self.name)
        if ctx.is_first_hand:
            ctx.add_mult(10, self.name)


def test_scorer_view_sees_simulated_hand_position(monkeypatch):
    monkeypatch.setitem(JOKERS, "j_test_final_probe", _FinalHandProbe())
    run = _round_run(jokers=["j_test_final_probe"])
    scorer = Scorer(run, "t")
    pair = cards("AS AD")
    assert scorer.score(pair, [], 4, 0)[0] == 32 * 12  # first hand
    assert scorer.score(pair, [], 3, 1)[0] == 32 * 2  # middle hand
    assert scorer.score(pair, [], 1, 3)[0] == 32 * 102  # final hand
    assert run.round.hands_left == 4 and run.round.hands_played == 0


def test_rollout_plays_out_a_known_pile():
    run = _round_run()
    scorer = Scorer(run, "t")
    hand = cards("AS AD 2C 3D 7H 8C 9D JC")
    pile = cards("AH AC KS KD 2S 3S 4S 5S 6S 7S 8S 9S 10S JS QS 2H 3H 4H 5H 6H")
    # Pair of aces scores 64; four hands of at most a pair can't reach 10_000.
    res = rollout(scorer, hand, pile, 0, 10_000, 4, 0, 0, 8, RuleFlags())
    assert not res.cleared and res.hands_used == 4
    # Need 64: the first pair of aces clears it in one hand.
    res = rollout(scorer, hand, pile, 0, 64, 4, 3, 0, 8, RuleFlags())
    assert res.cleared and res.hands_used == 1 and res.discards_used == 0 and res.scored == 64


def test_belief_hides_pile_order_and_face_down_cards():
    run = _round_run(seed=4)
    r = run.round
    b = build_belief(run, "k")
    assert [c.uid for c in b.pool] == sorted(c.uid for c in r.draw_pile)
    assert b.need == 300 and b.hands_left == 4 and b.discards_left == 3 and b.hand_limit == 8
    r.hand[0].face_down = True
    b2 = build_belief(run, "k")
    assert len(b2.pool) == len(r.draw_pile)
    union = {c.uid for c in r.draw_pile} | {r.hand[0].uid}
    assert {c.uid for c in b2.pool} | {b2.hand[0].uid} == union
    assert [c.uid for c in b2.hand[1:]] == [c.uid for c in r.hand[1:]]


def test_sample_orders_are_seeded_permutations():
    pool = cards("2S 3S 4S 5S 6S 7S")
    a = sample_orders(pool, 3, "x")
    b = sample_orders(pool, 3, "x")
    assert [[c.uid for c in o] for o in a] == [[c.uid for c in o] for o in b]
    assert all(sorted(c.uid for c in o) == sorted(c.uid for c in pool) for o in a)
    assert len({tuple(c.uid for c in o) for o in a}) > 1


def test_sim_run_assignments_do_not_reach_the_run():
    from balatro.rng import RNG
    from balatro.search.sim import SimRun

    run = _round_run()
    view = SimRun(run, run.round, RNG("v"))
    view.money = 999
    assert view.money == 999 and run.money == 4
    assert view.ante == run.ante and view.rng is not run.rng
