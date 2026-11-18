"""Passive and rule-changing jokers of lane jokers_c (flags, slot deltas, Chicot)."""

from helpers import make_run, score

from balatro import actions as A
from balatro import pools
from balatro.cards import Suit, cards
from balatro.engine import new_run, step
from balatro.registry import BOSSES, JOKERS, BossDef, Rarity


def test_troubadour_hand_size_and_hands():
    run = make_run(["j_troubadour"])
    step(run, A.SelectBlind())
    assert len(run.round.hand) == 10 and run.round.hands_left == 3


def test_merry_andy_discards_and_hand_size():
    run = make_run(["j_merry_andy"])
    step(run, A.SelectBlind())
    assert len(run.round.hand) == 7 and run.round.discards_left == 6


def test_smeared_joker_merges_suits():
    assert score("2H 5D 7H 9D KH").total == 5 + 10
    assert score("2H 5D 7H 9D KH", jokers=["j_smeared_joker"]).total == 272
    # Greedy Joker (diamonds) now also counts hearts.
    assert score("AH AS", jokers=["j_smeared_joker", "j_greedy_joker"]).total == 32 * 5


def test_oops_all_6s_doubles_probabilities():
    assert make_run(["j_oops_all_6s"]).prob_mult == 2
    assert make_run(["j_oops_all_6s", "j_oops_all_6s"]).prob_mult == 4


def test_showman_allows_owned_jokers_in_pool(monkeypatch):
    for k, d in list(JOKERS.items()):
        if d.rarity is Rarity.COMMON and k not in ("j_joker", "j_greedy_joker"):
            monkeypatch.delitem(JOKERS, k)
    run = make_run(["j_greedy_joker"])
    assert {pools.random_joker_key(run, Rarity.COMMON, "t") for _ in range(20)} == {"j_joker"}
    run = make_run(["j_greedy_joker", "j_showman"])
    assert "showman" in run.flag_set()
    picks = {pools.random_joker_key(run, Rarity.COMMON, "t") for _ in range(20)}
    assert picks == {"j_joker", "j_greedy_joker"}


def test_astronomer_sets_flag():
    assert "astronomer" in make_run(["j_astronomer"]).flag_set()


class _TestBoss(BossDef):
    key = "bl_test_hearts"
    name = "Test Hearts"

    def debuffs_card(self, run, card):
        return card.suit is Suit.HEARTS


def _run_at_boss(monkeypatch, jokers):
    for k in list(BOSSES):
        monkeypatch.delitem(BOSSES, k)
    monkeypatch.setitem(BOSSES, "bl_test_hearts", _TestBoss())
    run = new_run(seed=2, jokers=jokers)
    run.blind_index = 2
    assert run.current_blind.boss_key == "bl_test_hearts"
    return run


def test_chicot_disables_boss_at_blind_start(monkeypatch):
    run = _run_at_boss(monkeypatch, [])
    step(run, A.SelectBlind())
    assert run.round.boss_active and any(c.debuffed for c in run.round.hand + run.round.draw_pile)
    run = _run_at_boss(monkeypatch, ["j_chicot"])
    step(run, A.SelectBlind())
    assert not run.round.boss_active
    assert not any(c.debuffed for c in run.round.hand + run.round.draw_pile)


def test_chicot_obtained_mid_boss_disables_it(monkeypatch):
    run = _run_at_boss(monkeypatch, [])
    step(run, A.SelectBlind())
    run.add_joker("j_chicot")
    assert not run.round.boss_active
    assert not any(c.debuffed for c in run.round.hand + run.round.draw_pile)
    p = cards("AH AD")
    assert score(p, run=run).total == 64
