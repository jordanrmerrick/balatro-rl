"""Scoring-time jokers from lane jokers_b. "AS AD" is the reference Pair: 32 chips x 2 mult."""

import pytest

from balatro import actions as A
from balatro.cards import Enhancement, Seal, cards
from balatro.engine import step
from balatro.hands import HandType
from balatro.registry import JOKERS, JokerDef
from balatro.scoring import score_hand
from balatro.state import Run
from helpers import make_run, score

PAIR = 32 * 2


def force_chance(monkeypatch, mult):
    """Make every 'N in M' roll hit (large mult) or miss (0)."""
    monkeypatch.setattr(Run, "prob_mult", property(lambda self: mult))


def test_splash_scores_every_played_card():
    assert score("AS AD 3C").total == PAIR
    ctx = score("AS AD 3C", jokers=["j_splash"])
    assert len(ctx.scoring) == 3 and ctx.total == (32 + 3) * 2


def test_shortcut_allows_gapped_straight():
    ctx = score("2S 4D 6C 8H 10S", jokers=["j_shortcut"])
    assert ctx.hand is HandType.STRAIGHT
    assert ctx.total == (30 + 2 + 4 + 6 + 8 + 10) * 4
    assert score("2S 4D 6C 8H 10S").hand is HandType.HIGH_CARD


def test_blue_joker_counts_remaining_deck():
    assert score("AS AD", jokers=["j_blue_joker"]).total == (32 + 2 * 52) * 2
    run = make_run(["j_blue_joker"])
    step(run, A.SelectBlind())
    assert len(run.round.draw_pile) == 44
    assert score("AS AD", run=run).total == (32 + 88) * 2


def test_card_sharp_needs_repeat_hand_this_round():
    run = make_run(["j_card_sharp"])
    assert score("AS AD", run=run).total == PAIR  # no round
    step(run, A.SelectBlind())
    assert score("AS AD", run=run).total == PAIR
    run.round.hand_types_played.append(HandType.PAIR)
    assert score("AS AD", run=run).total == PAIR * 3
    assert score("AS KD", run=run).total == 16  # High Card not played yet


def test_square_joker_gains_on_four_card_hands():
    run = make_run(["j_square_joker"])
    assert score("2S 3D 5C 7H", run=run).total == 5 + 7 + 4
    assert score("2S 3D 5C 7H", run=run).total == 5 + 7 + 8
    assert score("AS AD", run=run).total == (32 + 8) * 2
    assert run.jokers[0].state["chips"] == 8


def test_spare_trousers_gains_on_two_pair():
    run = make_run(["j_spare_trousers"])
    assert score("AS AD KS KD", run=run).total == 62 * 4
    assert score("AS AD", run=run).total == 32 * 4
    # Full House contains Two Pair
    assert score("AS AD AC KS KD", run=run).total == (40 + 53) * (4 + 4)
    assert run.jokers[0].state["mult"] == 4


def test_green_joker_hands_and_discards():
    run = make_run(["j_green_joker"])
    assert score("AS AD", run=run).total == 32 * 3
    assert score("AS AD", run=run).total == 32 * 4
    run.emit("discard", cards=cards("2S"), first=True)
    assert run.jokers[0].state["mult"] == 1
    for _ in range(3):
        run.emit("discard", cards=cards("2S 3S"), first=False)
    assert run.jokers[0].state["mult"] == 0


def test_photograph_first_face_card_only():
    assert score("KS KD", jokers=["j_photograph"]).total == 30 * 4
    p = cards("KS KD")
    p[0].seal = Seal.RED  # retriggered first face: X2 twice
    assert score(p, jokers=["j_photograph"]).total == 40 * 8
    p = cards("KS KD")
    p[0].debuffed = True  # first *working* face card is the second King
    assert score(p, jokers=["j_photograph"]).total == 20 * 4
    assert score("AS AD", jokers=["j_photograph"]).total == PAIR


def test_ancient_joker_suit():
    run = make_run(["j_ancient_joker"])
    run.jokers[0].state["suit"] = "H"
    assert score("AH AD", run=run).total == int(32 * 2 * 1.5)
    assert score("AH KH", run=run).total == int(16 * 1.5)  # High Card: only AH scores
    run.jokers[0].state["suit"] = "C"
    assert score("AH AD", run=run).total == PAIR


def test_baseball_card_boosts_uncommons():
    assert score("AS AD", jokers=["j_shortcut", "j_baseball_card"]).total == int(PAIR * 1.5)
    assert score("AS AD", jokers=["j_juggler", "j_baseball_card"]).total == PAIR
    two = score("AS AD", jokers=["j_shortcut", "j_splash", "j_drunkard", "j_baseball_card"])
    assert two.total == int(PAIR * 1.5)  # splash/drunkard are common


def test_bull_chips_per_dollar():
    run = make_run(["j_bull"])
    assert score("AS AD", run=run).total == (32 + 8) * 2
    run.money = 15
    assert score("AS AD", run=run).total == (32 + 30) * 2
    run.money = -5
    assert score("AS AD", run=run).total == PAIR


def test_erosion_mult_per_missing_card():
    run = make_run(["j_erosion"])
    assert score("AS AD", run=run).total == PAIR
    run.deck = run.deck[5:]
    assert score("AS AD", run=run).total == 32 * (2 + 20)
    run.flags["starting_deck_size"] = 40  # e.g. Abandoned Deck once core records it
    assert score("AS AD", run=run).total == PAIR


def test_stone_joker_and_pool_gate():
    run = make_run(["j_stone_joker"])
    assert not JOKERS["j_stone_joker"].in_pool(run)
    run.deck[0].enhancement = Enhancement.STONE
    run.deck[1].enhancement = Enhancement.STONE
    assert JOKERS["j_stone_joker"].in_pool(run)
    assert score("AS AD", run=run).total == (32 + 50) * 2


def test_fortune_teller_tarots_used():
    run = make_run(["j_fortune_teller"])
    assert score("AS AD", run=run).total == PAIR
    run.flags["consumables_used"] = {"tarot": 3, "planet": 5}
    assert score("AS AD", run=run).total == 32 * 5


def test_cavendish_xmult_and_pool():
    assert score("AS AD", jokers=["j_cavendish"]).total == PAIR * 3
    run = make_run()
    assert not JOKERS["j_cavendish"].in_pool(run)
    run.flags["gros_michel_extinct"] = True
    assert JOKERS["j_cavendish"].in_pool(run)


def test_ramen_and_popcorn_main():
    assert score("AS AD", jokers=["j_ramen"]).total == PAIR * 2
    assert score("AS AD", jokers=["j_popcorn"]).total == 32 * 22


def test_vampire_drains_enhancements():
    run = make_run(["j_vampire"])
    p = cards("AS AD 3C")
    p[0].enhancement = Enhancement.MULT
    p[1].enhancement = Enhancement.BONUS
    p[2].enhancement = Enhancement.GLASS  # not scoring: kept
    ctx = score(p, run=run)
    assert [c.enhancement for c in p] == [None, None, Enhancement.GLASS]
    assert run.jokers[0].state["xmult"] == 1.2
    assert ctx.total == int(32 * 2 * 1.2)


def test_midas_mask_gilds_scoring_faces():
    p = cards("KS KD QC")
    ctx = score(p, jokers=["j_midas_mask"])
    assert [c.enhancement for c in p] == [Enhancement.GOLD, Enhancement.GOLD, None]
    assert ctx.total == 30 * 2


def test_hiker_permanent_chips():
    run = make_run(["j_hiker"])
    p = cards("AS AD")
    assert score(p, run=run).total == PAIR
    assert [c.perma_bonus for c in p] == [5, 5]
    assert score(p, run=run).total == (32 + 10) * 2
    p[0].seal = Seal.RED
    # AS triggers twice: 11+10, then 11+15 ; AD 11+10 -> 78 + 10 base
    assert score(p, run=run).total == (10 + 21 + 26 + 21) * 2


def test_obelisk_counts_most_played():
    run = make_run(["j_obelisk"])
    run.hand_play_counts[HandType.HIGH_CARD] = 3
    assert score("AS AD", run=run).total == int(PAIR * 1.2)
    assert score("AS AD", run=run).total == int(PAIR * 1.4)
    run.hand_play_counts[HandType.PAIR] = 4
    assert score("AS AD", run=run).total == PAIR
    assert run.jokers[0].state["xmult"] == 1.0


def test_obelisk_through_engine_and_dry_run():
    run = make_run(["j_obelisk"])
    step(run, A.SelectBlind())
    r = run.round
    r.target = 10**9
    r.hand[:2] = cards("2S 9D")
    step(run, A.PlayHand((0,)))  # High Card: most played -> reset
    assert run.jokers[0].state["xmult"] == 1.0
    r.hand[:2] = cards("AS AD")
    # Pair would tie High Card at 1 play each -> not strictly most played -> +0.2
    dry = score_hand(run, r.hand[:2], r.hand[2:], dry_run=True)
    assert dry.total == int(PAIR * 1.2) and run.jokers[0].state["xmult"] == 1.0
    info = step(run, A.PlayHand((0, 1)))
    assert info["score"] == int(PAIR * 1.2)
    assert run.jokers[0].state["xmult"] == 1.2


def test_lucky_cat_counts_one_per_lucky_trigger(monkeypatch):
    run = make_run(["j_lucky_cat"])
    assert not JOKERS["j_lucky_cat"].in_pool(run)
    run.deck[0].enhancement = Enhancement.LUCKY
    assert JOKERS["j_lucky_cat"].in_pool(run)
    force_chance(monkeypatch, 1000)
    p = cards("AS AD")
    p[0].enhancement = Enhancement.LUCKY
    ctx = score(p, run=run)
    assert run.jokers[0].state["xmult"] == 1.25  # both rolls hit: still one trigger
    assert ctx.money == 20 and ctx.total == int(32 * 22 * 1.25)
    force_chance(monkeypatch, 0)
    assert score(p, run=run).total == int(PAIR * 1.25)
    assert run.jokers[0].state["xmult"] == 1.25


def test_reserved_parking_held_faces(monkeypatch):
    force_chance(monkeypatch, 1000)
    ctx = score("AS AD", held="KS QS JS 3C", jokers=["j_reserved_parking"])
    assert ctx.money == 3 and ctx.total == PAIR
    force_chance(monkeypatch, 0)
    assert score("AS AD", held="KS QS", jokers=["j_reserved_parking"]).money == 0


def test_scaling_jokers_main_values():
    run = make_run(["j_constellation", "j_hologram", "j_red_card", "j_flash_card", "j_madness"])
    for j in run.jokers:
        if "xmult" in j.state:
            j.state["xmult"] = 1.5
        else:
            j.state["mult"] = 3
    # +3 +3 mult, then x1.5 three times (constellation, hologram, madness order)
    # order: constellation x1.5, hologram x1.5, red +3, flash +3, madness x1.5
    assert score("AS AD", run=run).total == int(32 * ((2 * 1.5 * 1.5 + 3 + 3) * 1.5))


class _Copier(JokerDef):
    """Test-only Blueprint stand-in: replays the right neighbour's hooks in copy scope."""

    key = "j_test_copier"
    name = "Test Copier"

    def before(self, ctx, inst):
        other = ctx.joker_right_of(inst)
        with ctx.copy_scope(inst):
            other.defn.before(ctx, other)

    def card_scored(self, ctx, inst, card):
        other = ctx.joker_right_of(inst)
        with ctx.copy_scope(inst):
            other.defn.card_scored(ctx, other, card)

    def main(self, ctx, inst):
        other = ctx.joker_right_of(inst)
        with ctx.copy_scope(inst):
            other.defn.main(ctx, other)


@pytest.mark.parametrize(
    "key,field,after",
    [
        ("j_green_joker", "mult", 1),
        ("j_square_joker", "chips", 4),
        ("j_spare_trousers", "mult", 2),
        ("j_vampire", "xmult", 1.1),
        ("j_obelisk", "xmult", 1.2),
        ("j_lucky_cat", "xmult", 1.25),
    ],
)
def test_copying_does_not_mutate_state(monkeypatch, key, field, after):
    monkeypatch.setitem(JOKERS, "j_test_copier", _Copier())
    force_chance(monkeypatch, 1000)
    run = make_run(["j_test_copier", key])
    run.hand_play_counts[HandType.HIGH_CARD] = 5
    p = cards("AS AD KS KD")
    p[0].enhancement = Enhancement.LUCKY
    score(p, run=run)
    assert run.jokers[1].state[field] == after


def test_copied_hiker_and_photograph_stack(monkeypatch):
    monkeypatch.setitem(JOKERS, "j_test_copier", _Copier())
    p = cards("AS AD")
    score(p, jokers=["j_test_copier", "j_hiker"])
    assert [c.perma_bonus for c in p] == [10, 10]
    assert score("KS KD", jokers=["j_test_copier", "j_photograph"]).total == 30 * 8

