"""Jokers 1-50 (lane jokers_a): flat, conditional and per-card scoring jokers."""

import pytest

from balatro import actions as A
from balatro.cards import Edition, Enhancement, cards
from balatro.engine import step
from balatro.hands import HandType
from balatro.registry import JOKERS, Rarity
from balatro.scoring import score_hand
from helpers import make_run, score

# key: (rarity, cost, blueprint_compatible, perishable_compatible, eternal_compatible)
BATCH_A = {
    "j_lusty_joker": (Rarity.COMMON, 5, True, True, True),
    "j_wrathful_joker": (Rarity.COMMON, 5, True, True, True),
    "j_gluttonous_joker": (Rarity.COMMON, 5, True, True, True),
    "j_zany_joker": (Rarity.COMMON, 4, True, True, True),
    "j_mad_joker": (Rarity.COMMON, 4, True, True, True),
    "j_crazy_joker": (Rarity.COMMON, 4, True, True, True),
    "j_droll_joker": (Rarity.COMMON, 4, True, True, True),
    "j_sly_joker": (Rarity.COMMON, 3, True, True, True),
    "j_wily_joker": (Rarity.COMMON, 4, True, True, True),
    "j_clever_joker": (Rarity.COMMON, 4, True, True, True),
    "j_devious_joker": (Rarity.COMMON, 4, True, True, True),
    "j_crafty_joker": (Rarity.COMMON, 4, True, True, True),
    "j_half_joker": (Rarity.COMMON, 5, True, True, True),
    "j_joker_stencil": (Rarity.UNCOMMON, 8, True, True, True),
    "j_four_fingers": (Rarity.UNCOMMON, 7, False, True, True),
    "j_mime": (Rarity.UNCOMMON, 5, True, True, True),
    "j_credit_card": (Rarity.COMMON, 1, False, True, True),
    "j_ceremonial_dagger": (Rarity.UNCOMMON, 6, True, False, True),
    "j_banner": (Rarity.COMMON, 5, True, True, True),
    "j_mystic_summit": (Rarity.COMMON, 5, True, True, True),
    "j_marble_joker": (Rarity.UNCOMMON, 6, True, True, True),
    "j_loyalty_card": (Rarity.UNCOMMON, 5, True, True, True),
    "j_8_ball": (Rarity.COMMON, 5, True, True, True),
    "j_misprint": (Rarity.COMMON, 4, True, True, True),
    "j_dusk": (Rarity.UNCOMMON, 5, True, True, True),
    "j_raised_fist": (Rarity.COMMON, 5, True, True, True),
    "j_chaos_the_clown": (Rarity.COMMON, 4, False, True, True),
    "j_fibonacci": (Rarity.UNCOMMON, 8, True, True, True),
    "j_steel_joker": (Rarity.UNCOMMON, 7, True, True, True),
    "j_scary_face": (Rarity.COMMON, 4, True, True, True),
    "j_abstract_joker": (Rarity.COMMON, 4, True, True, True),
    "j_delayed_gratification": (Rarity.COMMON, 4, False, True, True),
    "j_pareidolia": (Rarity.UNCOMMON, 5, False, True, True),
    "j_gros_michel": (Rarity.COMMON, 5, True, True, False),
    "j_even_steven": (Rarity.COMMON, 4, True, True, True),
    "j_odd_todd": (Rarity.COMMON, 4, True, True, True),
    "j_scholar": (Rarity.COMMON, 4, True, True, True),
    "j_business_card": (Rarity.COMMON, 4, True, True, True),
    "j_supernova": (Rarity.COMMON, 5, True, True, True),
    "j_space_joker": (Rarity.UNCOMMON, 5, True, True, True),
    "j_egg": (Rarity.COMMON, 4, False, True, True),
    "j_burglar": (Rarity.UNCOMMON, 6, True, True, True),
    "j_blackboard": (Rarity.UNCOMMON, 6, True, True, True),
    "j_runner": (Rarity.COMMON, 5, True, False, True),
    "j_ice_cream": (Rarity.COMMON, 5, True, True, False),
}


@pytest.mark.parametrize("key", sorted(BATCH_A))
def test_batch_a_metadata(key):
    d = JOKERS[key]
    rarity, cost, bp, perish, eternal = BATCH_A[key]
    assert (d.rarity, d.cost, d.blueprint_compatible, d.perishable_compatible,
            d.eternal_compatible) == (rarity, cost, bp, perish, eternal)


def in_round(jokers=(), seed=1):
    run = make_run(jokers, seed=seed)
    step(run, A.SelectBlind())
    return run


# ---------------------------------------------------------------- suit jokers
def test_suit_mult_jokers():
    # Pair of aces: 32 chips, base mult 2; +3 only for the matching suit.
    assert score("AH AS", jokers=["j_lusty_joker"]).total == 32 * 5
    assert score("AH AS", jokers=["j_wrathful_joker"]).total == 32 * 5
    assert score("AC AD", jokers=["j_gluttonous_joker"]).total == 32 * 5
    assert score("AH AD", jokers=["j_gluttonous_joker"]).total == 32 * 2
    assert score("AH AD", jokers=["j_wrathful_joker"]).total == 32 * 2
    w = cards("AH AD")
    w[1].enhancement = Enhancement.WILD
    assert score(w, jokers=["j_lusty_joker"]).total == 32 * 8


# ---------------------------------------------------------------- contains jokers
def test_contains_mult_jokers():
    assert score("3S 3D 3C", jokers=["j_zany_joker"]).total == 39 * 15
    # Four of a Kind contains Three of a Kind
    assert score("3S 3D 3C 3H", jokers=["j_zany_joker"]).total == 72 * 19
    assert score("AS AD KS KD", jokers=["j_mad_joker"]).total == 62 * 12
    assert score("2S 3D 4C 5H 6S", jokers=["j_crazy_joker"]).total == 50 * 16
    assert score("2H 5H 7H 9H KH", jokers=["j_droll_joker"]).total == 68 * 14
    assert score("AS AD", jokers=["j_zany_joker"]).total == 64


def test_contains_chip_jokers():
    assert score("AS AD", jokers=["j_sly_joker"]).total == (32 + 50) * 2
    assert score("AS", jokers=["j_sly_joker"]).total == 16
    assert score("3S 3D 3C", jokers=["j_wily_joker"]).total == (39 + 100) * 3
    assert score("AS AD KS KD", jokers=["j_clever_joker"]).total == (62 + 80) * 2
    assert score("2S 3D 4C 5H 6S", jokers=["j_devious_joker"]).total == (50 + 100) * 4
    assert score("2H 5H 7H 9H KH", jokers=["j_crafty_joker"]).total == (68 + 80) * 4


# ---------------------------------------------------------------- flat / conditional
def test_half_joker():
    assert score("AS AD", jokers=["j_half_joker"]).total == 32 * 22
    assert score("AS AD 3C", jokers=["j_half_joker"]).total == 32 * 22
    assert score("AS AD KS KD", jokers=["j_half_joker"]).total == 62 * 2


def test_joker_stencil():
    # 5 slots, 1 joker: 4 empty + itself = X5
    assert score("AS AD", jokers=["j_joker_stencil"]).total == 32 * 10
    # Joker (+4) then Stencil X4
    assert score("AS AD", jokers=["j_joker", "j_joker_stencil"]).total == 32 * 6 * 4
    # Two stencils: 3 empty + 2 stencils = X5 each
    assert score("AS AD", jokers=["j_joker_stencil", "j_joker_stencil"]).total == 32 * 50
    r = make_run(["j_joker_stencil"])
    r.jokers[0].edition = Edition.NEGATIVE
    assert score("AS AD", run=r).total == 32 * 12
    full = ["j_joker"] * 4 + ["j_joker_stencil"]
    assert score("AS AD", jokers=full).total == 32 * 18


def test_banner_and_mystic_summit():
    run = in_round(["j_banner"])
    run.round.discards_left = 3
    assert score_hand(run, cards("AS AD"), []).total == (32 + 90) * 2
    run.round.discards_left = 0
    assert score_hand(run, cards("AS AD"), []).total == 64

    run = in_round(["j_mystic_summit"])
    run.round.discards_left = 1
    assert score_hand(run, cards("AS AD"), []).total == 64
    run.round.discards_left = 0
    assert score_hand(run, cards("AS AD"), []).total == 32 * 17


def test_misprint_uses_named_stream():
    from balatro.rng import RNG

    for seed in range(5):
        expected = RNG(seed).randint("misprint", 0, 23)
        assert score("AS AD", jokers=["j_misprint"], seed=seed).total == 32 * (2 + expected)
    values = {score("AS AD", jokers=["j_misprint"], seed=s).total // 32 - 2 for s in range(40)}
    assert values <= set(range(24)) and len(values) > 5


def test_steel_joker_counts_full_deck():
    r = make_run(["j_steel_joker"])
    assert score("AS AD", run=r).total == 64
    for c in r.deck[:2]:
        c.enhancement = Enhancement.STEEL
    assert score("AS AD", run=r).total == int(32 * 2 * 1.4)
    for c in r.deck[:5]:
        c.enhancement = Enhancement.STEEL
    assert score("AS AD", run=r).total == 32 * 4


def test_abstract_joker():
    assert score("AS AD", jokers=["j_abstract_joker"]).total == 32 * 5
    assert score("AS AD", jokers=["j_joker", "j_abstract_joker"]).total == 32 * 12


def test_blackboard():
    j = ["j_blackboard"]
    assert score("AS AD", held="KS QC", jokers=j).total == 32 * 6
    assert score("AS AD", held="KS QH", jokers=j).total == 64
    assert score("AS AD", held="", jokers=j).total == 32 * 6
    stone = cards("KS")
    stone[0].enhancement = Enhancement.STONE
    assert score("AS AD", held=stone, jokers=j).total == 64
    wild = cards("KH")
    wild[0].enhancement = Enhancement.WILD
    assert score("AS AD", held=wild, jokers=j).total == 32 * 6


# ---------------------------------------------------------------- per-card
def test_fibonacci():
    j = ["j_fibonacci"]
    assert score("AS AD", jokers=j).total == 32 * 18
    assert score("8S 8D", jokers=j).total == 26 * 18
    assert score("KS KD", jokers=j).total == 30 * 2


def test_even_steven_and_odd_todd():
    assert score("8S 8D", jokers=["j_even_steven"]).total == 26 * 10
    assert score("AS AD", jokers=["j_even_steven"]).total == 64
    assert score("AS AD", jokers=["j_odd_todd"]).total == (32 + 62) * 2
    assert score("9S 9D", jokers=["j_odd_todd"]).total == (28 + 62) * 2
    assert score("8S 8D", jokers=["j_odd_todd"]).total == 26 * 2
    stone = cards("8S 8D 2C")
    stone[2].enhancement = Enhancement.STONE
    assert score(stone, jokers=["j_even_steven"]).total == (26 + 50) * 10


def test_scholar():
    assert score("AS AD", jokers=["j_scholar"]).total == (32 + 40) * 10
    assert score("KS KD", jokers=["j_scholar"]).total == 60


def test_scary_face_and_pareidolia():
    assert score("KS KD", jokers=["j_scary_face"]).total == (30 + 60) * 2
    assert score("AS AD", jokers=["j_scary_face"]).total == 64
    # Pareidolia: every card is a face card
    assert score("AS AD", jokers=["j_pareidolia", "j_scary_face"]).total == (32 + 60) * 2
    ctx = score("2S", jokers=["j_pareidolia"])
    assert ctx.is_face(ctx.played[0])


def test_business_card(monkeypatch):
    from balatro.scoring import ScoreContext

    streams = []

    def always(self, stream, n, d):
        streams.append((stream, n, d))
        return True

    monkeypatch.setattr(ScoreContext, "chance", always)
    assert score("KS KD", jokers=["j_business_card"]).money == 4
    assert streams == [("business_card", 1, 2)] * 2
    assert score("AS AD", jokers=["j_business_card"]).money == 0
    monkeypatch.setattr(ScoreContext, "chance", lambda self, s, n, d: False)
    assert score("KS KD", jokers=["j_business_card"]).money == 0


# ---------------------------------------------------------------- retrigger / held
def test_dusk_retriggers_final_hand():
    run = in_round(["j_dusk"])
    run.round.hands_left = 1
    assert score_hand(run, cards("AS AD"), []).total == 64
    run.round.hands_left = 0  # engine decrements before scoring the last hand
    assert score_hand(run, cards("AS AD"), []).total == (10 + 44) * 2


def test_dusk_through_engine():
    run = in_round(["j_dusk"])
    run.round.target = 10**9
    hands = run.round.hands_left
    scores = []
    for _ in range(hands):
        run.round.hand[:2] = cards("AS AD")
        scores.append(step(run, A.PlayHand((0, 1)))["score"])
    assert scores[:-1] == [64] * (hands - 1) and scores[-1] == 108


def test_mime_retriggers_held():
    assert score("AS AD", held="KS", jokers=["j_mime", "j_baron"]).total == int(32 * 2 * 2.25)
    steel = cards("3C")
    steel[0].enhancement = Enhancement.STEEL
    assert score("AS AD", held=steel, jokers=["j_mime"]).total == int(32 * 2 * 2.25)
    assert score("AS AD", held="5S", jokers=["j_mime", "j_raised_fist"]).total == 32 * 22


def test_mime_retriggers_gold_cards_at_end_of_round():
    run = in_round(["j_mime"])
    hand = cards("KS 5D 2C")
    hand[0].enhancement = Enhancement.GOLD
    hand[1].enhancement = Enhancement.GOLD
    hand[1].debuffed = True
    run.round.hand = hand
    money = run.money
    run.emit("round_end", boss=False)
    assert run.money == money + 3


def test_raised_fist():
    j = ["j_raised_fist"]
    held = cards("KS 5D 5C 9H")
    assert score("AS AD", held=held, jokers=j).total == 32 * 12
    held[1].debuffed = True
    assert score("AS AD", held=held, jokers=j).total == 32 * 12
    held = cards("KS 5D 5C 9H")
    held[2].debuffed = True  # the rightmost lowest card is debuffed -> +0
    assert score("AS AD", held=held, jokers=j).total == 64
    assert score("AS AD", held="AH", jokers=j).total == 32 * 24
    assert score("AS AD", held="KH QH", jokers=j).total == 32 * 22
    stone = cards("2S KH")
    stone[0].enhancement = Enhancement.STONE
    assert score("AS AD", held=stone, jokers=j).total == 32 * 22
    assert score("AS AD", held="", jokers=j).total == 64


# ---------------------------------------------------------------- rule flags
def test_four_fingers():
    j = ["j_four_fingers"]
    ctx = score("2H 5H 7H 9H", jokers=j)
    assert ctx.hand is HandType.FLUSH and ctx.total == (35 + 23) * 4
    assert score("2H 5H 7H 9H").hand is HandType.HIGH_CARD
    ctx = score("2S 3D 4C 5H", jokers=j)
    assert ctx.hand is HandType.STRAIGHT and ctx.total == (30 + 14) * 4


def test_credit_card_debt_limit():
    r = make_run(["j_credit_card"])
    r.money = 0
    assert r.can_afford(20) and not r.can_afford(21)
    r = make_run()
    r.money = 0
    assert not r.can_afford(1)
