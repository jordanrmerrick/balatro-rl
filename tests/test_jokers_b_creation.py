"""Jokers from lane jokers_b that create or destroy cards during scoring (deferred effects)."""

import pytest

from balatro import actions as A
from balatro.cards import Rank, Seal, Suit
from balatro.engine import step
from balatro.registry import CONSUMABLES, ConsumableDef, ConsumableKind
from balatro.scoring import score_hand
from helpers import make_run, score


class _Tarot(ConsumableDef):
    key = "c_test_tarot"
    name = "Test Tarot"
    kind = ConsumableKind.TAROT


class _Spectral(ConsumableDef):
    key = "c_test_spectral"
    name = "Test Spectral"
    kind = ConsumableKind.SPECTRAL


@pytest.fixture
def test_consumables(monkeypatch):
    from helpers import isolate_registry

    isolate_registry(monkeypatch, CONSUMABLES)
    monkeypatch.setitem(CONSUMABLES, "c_test_tarot", _Tarot())
    monkeypatch.setitem(CONSUMABLES, "c_test_spectral", _Spectral())


def apply_deferred(run, ctx):
    for fn in ctx.deferred:
        fn(run)


def start_round_with(run, rank, suit):
    """Select the blind and move the deck's ``rank``/``suit`` card to hand index 0."""
    step(run, A.SelectBlind())
    run.round.target = 10**9
    return move_to_hand_front(run, rank, suit)


def move_to_hand_front(run, rank, suit):
    """Put the deck's ``rank``/``suit`` card at hand index 0, keeping the hand size."""
    r = run.round
    card = next(c for c in r.hand + r.draw_pile if c.rank is rank and c.suit is suit)
    if card in r.draw_pile:
        i = r.draw_pile.index(card)
        r.draw_pile[i] = r.hand.pop()
    else:
        r.hand.remove(card)
    r.hand.insert(0, card)
    return card


def test_dna_copies_single_card_first_hand():
    run = make_run(["j_dna", "j_hologram"])
    original = start_round_with(run, Rank.ACE, Suit.SPADES)
    original.seal = Seal.GOLD
    step(run, A.PlayHand((0,)))
    assert len(run.deck) == 53
    copy = run.deck[-1]
    assert (copy.rank, copy.suit, copy.seal) == (Rank.ACE, Suit.SPADES, Seal.GOLD)
    assert copy.uid != original.uid and copy in run.round.hand
    assert len(run.round.hand) == 8
    assert run.jokers[1].state["xmult"] == 1.25  # Hologram saw the new card
    step(run, A.PlayHand((0,)))  # second hand: no copy
    assert len(run.deck) == 53


def test_dna_needs_exactly_one_card():
    run = make_run(["j_dna"])
    step(run, A.SelectBlind())
    run.round.target = 10**9
    step(run, A.PlayHand((0, 1)))
    assert len(run.deck) == 52


def test_dna_dry_run_adds_nothing():
    run = make_run(["j_dna"])
    step(run, A.SelectBlind())
    r = run.round
    score_hand(run, r.hand[:1], r.hand[1:], dry_run=True)
    assert len(run.deck) == 52 and len(r.hand) == 8


def test_sixth_sense_destroys_six_and_makes_spectral(test_consumables):
    run = make_run(["j_sixth_sense"])
    six = start_round_with(run, Rank.SIX, Suit.CLUBS)
    step(run, A.PlayHand((0,)))
    assert all(c.uid != six.uid for c in run.deck) and len(run.deck) == 51
    assert six not in run.round.discard_pile
    assert [c.key for c in run.consumables] == ["c_test_spectral"]


def test_sixth_sense_only_first_hand_single_six(test_consumables):
    run = make_run(["j_sixth_sense"])
    start_round_with(run, Rank.SEVEN, Suit.CLUBS)
    step(run, A.PlayHand((0,)))
    move_to_hand_front(run, Rank.SIX, Suit.CLUBS)
    step(run, A.PlayHand((0,)))  # a 6, but not the first hand
    assert len(run.deck) == 52 and run.consumables == []


def test_sixth_sense_needs_room(test_consumables):
    run = make_run(["j_sixth_sense"])
    run.add_consumable("c_test_tarot")
    run.add_consumable("c_test_tarot")
    start_round_with(run, Rank.SIX, Suit.CLUBS)
    step(run, A.PlayHand((0,)))
    assert len(run.deck) == 51  # still destroyed
    assert [c.key for c in run.consumables] == ["c_test_tarot", "c_test_tarot"]


def test_superposition_ace_and_straight(test_consumables):
    run = make_run(["j_superposition"])
    ctx = score("AS 2D 3C 4H 5S", run=run)
    apply_deferred(run, ctx)
    assert [c.key for c in run.consumables] == ["c_test_tarot"]
    run.consumables.clear()
    apply_deferred(run, score("2S 3D 4C 5H 6S", run=run))
    apply_deferred(run, score("AS AD", run=run))
    assert run.consumables == []


def test_seance_straight_flush(test_consumables):
    run = make_run(["j_seance"])
    apply_deferred(run, score("2H 3H 4H 5H 7H", run=run))
    assert run.consumables == []
    apply_deferred(run, score("2H 3H 4H 5H 6H", run=run))
    assert [c.key for c in run.consumables] == ["c_test_spectral"]


def test_vagabond_when_broke(test_consumables):
    run = make_run(["j_vagabond"])
    run.money = 5
    apply_deferred(run, score("AS AD", run=run))
    assert run.consumables == []
    run.money = 4
    apply_deferred(run, score("AS AD", run=run))
    assert [c.key for c in run.consumables] == ["c_test_tarot"]


def test_vagabond_through_engine(test_consumables):
    run = make_run(["j_vagabond"])
    step(run, A.SelectBlind())
    run.round.target = 10**9
    step(run, A.PlayHand((0,)))
    assert [c.key for c in run.consumables] == ["c_test_tarot"]
    # pools exclude owned consumables (no Showman), so the next tarot finds nothing
    step(run, A.PlayHand((0,)))
    assert len(run.consumables) == 1

