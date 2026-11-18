import pytest

from balatro.cards import Enhancement, cards
from balatro.hands import HandType as H
from balatro.hands import RuleFlags, evaluate_hand, hand_chips_mult


@pytest.mark.parametrize(
    "spec,hand,n_scoring",
    [
        ("AS", H.HIGH_CARD, 1),
        ("AS 3D", H.HIGH_CARD, 1),
        ("AS AD", H.PAIR, 2),
        ("AS AD 3C", H.PAIR, 2),
        ("AS AD 3C 3H", H.TWO_PAIR, 4),
        ("AS AD AC 4H", H.THREE_OF_A_KIND, 3),
        ("AS 2D 3C 4H 5S", H.STRAIGHT, 5),
        ("10S JD QC KH AS", H.STRAIGHT, 5),
        ("2H 5H 7H 9H KH", H.FLUSH, 5),
        ("AS AD AC 4H 4S", H.FULL_HOUSE, 5),
        ("AS AD AC AH 4S", H.FOUR_OF_A_KIND, 4),
        ("9H 10H JH QH KH", H.STRAIGHT_FLUSH, 5),
        ("AS AD AC AH AS", H.FIVE_OF_A_KIND, 5),
        ("AH AH AH 4H 4H", H.FLUSH_HOUSE, 5),
        ("AH AH AH AH AH", H.FLUSH_FIVE, 5),
        ("QS KD AC 2H 3S", H.HIGH_CARD, 1),  # no wraparound straights
    ],
)
def test_hand_types(spec, hand, n_scoring):
    r = evaluate_hand(cards(spec))
    assert r.hand is hand
    assert len(r.scoring) == n_scoring


def test_contains():
    r = evaluate_hand(cards("AS AD AC 4H 4S"))
    assert r.has(H.PAIR) and r.has(H.TWO_PAIR) and r.has(H.THREE_OF_A_KIND)
    assert not r.has(H.FLUSH)


def test_four_fingers_flush_and_straight():
    f = RuleFlags(four_fingers=True)
    r = evaluate_hand(cards("2H 5H 7H 9H KS"), f)
    assert r.hand is H.FLUSH and len(r.scoring) == 4
    r = evaluate_hand(cards("2H 3D 4C 5S 9S"), f)
    assert r.hand is H.STRAIGHT and len(r.scoring) == 4
    assert evaluate_hand(cards("2H 5H 7H 9H KS")).hand is H.HIGH_CARD


def test_shortcut():
    assert evaluate_hand(cards("2H 4D 6C 8S 10S"), RuleFlags(shortcut=True)).hand is H.STRAIGHT
    assert evaluate_hand(cards("2H 4D 6C 8S 10S")).hand is H.HIGH_CARD


def test_smeared_and_wild():
    assert evaluate_hand(cards("2H 5D 7H 9D KH"), RuleFlags(smeared=True)).hand is H.FLUSH
    cs = cards("2H 5H 7H 9H KS")
    cs[4].enhancement = Enhancement.WILD
    assert evaluate_hand(cs).hand is H.FLUSH


def test_stone_always_scores_splash_scores_all():
    cs = cards("AS AD 3C")
    cs[2].enhancement = Enhancement.STONE
    r = evaluate_hand(cs)
    assert r.hand is H.PAIR and len(r.scoring) == 3
    r = evaluate_hand(cards("AS AD 3C 7H"), RuleFlags(splash=True))
    assert len(r.scoring) == 4


def test_levels():
    assert hand_chips_mult(H.PAIR, 1) == (10, 2)
    assert hand_chips_mult(H.PAIR, 2) == (25, 3)
    assert hand_chips_mult(H.FLUSH_FIVE, 3) == (260, 22)
