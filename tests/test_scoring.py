from balatro.cards import Edition, Enhancement, Seal, cards
from helpers import make_run, score


def test_plain_hands():
    assert score("AS AD").total == 64
    assert score("2H 5H 7H 9H KH").total == 272
    assert score("AS 2D 3C 4H 5S").total == 220


def test_examples_jokers():
    assert score("AS AD", jokers=["j_joker"]).total == 32 * 6
    assert score("AD AS", jokers=["j_greedy_joker"]).total == 32 * 5
    assert score("AS AD", jokers=["j_jolly_joker"]).total == 32 * 10
    assert score("2S 2D", jokers=["j_hack"]).total == (10 + 8) * 2
    assert score("AS AD", held="KS KD 3C", jokers=["j_baron"]).total == int(32 * 2 * 1.5 * 1.5)


def test_joker_order_matters():
    # +mult then xmult vs xmult then +mult (Baron is held-phase, so use polychrome edition)
    r = make_run(["j_joker"])
    r.jokers[0].edition = Edition.POLYCHROME
    assert score("AS AD", run=r).total == int(32 * (2 + 4) * 1.5)


def test_enhancements_editions_seals():
    p = cards("AS AD")
    p[0].enhancement = Enhancement.GLASS
    p[1].enhancement = Enhancement.MULT
    # chips 32; mult: 2, glass x2 on first card -> 4, +4 on second -> 8
    assert score(p).total == 32 * 8
    p = cards("AS AD")
    p[0].seal = Seal.RED
    p[1].edition = Edition.FOIL
    assert score(p).total == (10 + 22 + 11 + 50) * 2
    h = cards("3C")
    h[0].enhancement = Enhancement.STEEL
    assert score("AS AD", held=h).total == int(32 * 3)
    p = cards("AS AD")
    p[0].seal = Seal.GOLD
    assert score(p).money == 3


def test_stone_card():
    p = cards("AS AD 3C")
    p[2].enhancement = Enhancement.STONE
    assert score(p).total == (10 + 22 + 50) * 2


def test_level_up():
    from balatro.hands import HandType

    r = make_run()
    r.level_up(HandType.PAIR)
    assert score("AS AD", run=r).total == (25 + 22) * 3


def test_stateful_joker_and_dry_run_is_pure():
    from balatro.scoring import score_hand

    r = make_run(["j_ride_the_bus"])
    score_hand(r, cards("2S 2D"), [], dry_run=True)
    assert r.jokers[0].state["mult"] == 0
    ctx = score_hand(r, cards("2S 2D"), [])
    assert r.jokers[0].state["mult"] == 1 and ctx.total == 14 * 3
    score_hand(r, cards("KS KD"), [])
    assert r.jokers[0].state["mult"] == 0
