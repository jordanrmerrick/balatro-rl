"""Scoring jokers of lane jokers_c: per-card, retrigger, held and whole-hand."""

import pytest
from helpers import make_run, score

from balatro.cards import Enhancement, cards
from balatro.registry import JOKERS, Rarity
from balatro.state import BlindInfo, RoundState

C, U, R, L = Rarity.COMMON, Rarity.UNCOMMON, Rarity.RARE, Rarity.LEGENDARY

# key: (name, rarity, cost, blueprint_compatible, perishable_compatible, eternal_compatible)
EXPECTED = {
    "j_walkie_talkie": ("Walkie Talkie", C, 4, True, True, True),
    "j_seltzer": ("Seltzer", U, 6, True, True, False),
    "j_castle": ("Castle", U, 6, True, False, True),
    "j_smiley_face": ("Smiley Face", C, 4, True, True, True),
    "j_campfire": ("Campfire", R, 9, True, True, True),
    "j_golden_ticket": ("Golden Ticket", C, 5, True, True, True),
    "j_mr_bones": ("Mr. Bones", U, 5, False, True, False),
    "j_acrobat": ("Acrobat", U, 6, True, True, True),
    "j_sock_and_buskin": ("Sock and Buskin", U, 6, True, True, True),
    "j_swashbuckler": ("Swashbuckler", C, 4, True, True, True),
    "j_troubadour": ("Troubadour", U, 6, False, True, True),
    "j_certificate": ("Certificate", U, 6, True, True, True),
    "j_smeared_joker": ("Smeared Joker", U, 7, False, True, True),
    "j_throwback": ("Throwback", U, 6, True, True, True),
    "j_hanging_chad": ("Hanging Chad", C, 4, True, True, True),
    "j_rough_gem": ("Rough Gem", U, 7, True, True, True),
    "j_bloodstone": ("Bloodstone", U, 7, True, True, True),
    "j_arrowhead": ("Arrowhead", U, 7, True, True, True),
    "j_onyx_agate": ("Onyx Agate", U, 7, True, True, True),
    "j_glass_joker": ("Glass Joker", U, 6, True, False, True),
    "j_showman": ("Showman", U, 5, False, True, True),
    "j_flower_pot": ("Flower Pot", U, 6, True, True, True),
    "j_blueprint": ("Blueprint", R, 10, True, True, True),
    "j_wee_joker": ("Wee Joker", R, 8, True, False, True),
    "j_merry_andy": ("Merry Andy", U, 7, False, True, True),
    "j_oops_all_6s": ("Oops! All 6s", U, 4, False, True, True),
    "j_the_idol": ("The Idol", U, 6, True, True, True),
    "j_seeing_double": ("Seeing Double", U, 6, True, True, True),
    "j_matador": ("Matador", U, 7, True, True, True),
    "j_hit_the_road": ("Hit the Road", R, 8, True, True, True),
    "j_the_duo": ("The Duo", R, 8, True, True, True),
    "j_the_trio": ("The Trio", R, 8, True, True, True),
    "j_the_family": ("The Family", R, 8, True, True, True),
    "j_the_order": ("The Order", R, 8, True, True, True),
    "j_the_tribe": ("The Tribe", R, 8, True, True, True),
    "j_stuntman": ("Stuntman", R, 7, True, True, True),
    "j_invisible_joker": ("Invisible Joker", R, 8, False, True, False),
    "j_brainstorm": ("Brainstorm", R, 10, True, True, True),
    "j_satellite": ("Satellite", U, 6, False, True, True),
    "j_shoot_the_moon": ("Shoot the Moon", C, 5, True, True, True),
    "j_drivers_license": ("Driver's License", R, 7, True, True, True),
    "j_cartomancer": ("Cartomancer", U, 6, True, True, True),
    "j_astronomer": ("Astronomer", U, 8, False, True, True),
    "j_burnt_joker": ("Burnt Joker", R, 8, True, True, True),
    "j_bootstraps": ("Bootstraps", U, 7, True, True, True),
    "j_canio": ("Canio", L, 20, True, False, True),
    "j_triboulet": ("Triboulet", L, 20, True, True, True),
    "j_yorick": ("Yorick", L, 20, True, False, True),
    "j_chicot": ("Chicot", L, 20, False, True, True),
    "j_perkeo": ("Perkeo", L, 20, True, True, True),
}


def test_batch_c_registry_metadata():
    assert len(EXPECTED) == 50  # jokers 101-150
    for key, (name, rarity, cost, bp, perish, eternal) in EXPECTED.items():
        d = JOKERS[key]
        assert (d.name, d.rarity, d.cost) == (name, rarity, cost), key
        assert d.blueprint_compatible is bp, key
        assert d.perishable_compatible is perish, key
        assert d.eternal_compatible is eternal, key


def _with_round(run, hands_left=1, boss_active=False):
    run.round = RoundState(target=1000, blind=BlindInfo("boss" if boss_active else "small"),
                           draw_pile=[], hands_left=hands_left, boss_active=boss_active)
    return run


# --------------------------------------------------------------- per-card


def test_walkie_talkie():
    assert score("10S 10D", jokers=["j_walkie_talkie"]).total == 50 * 10
    assert score("4S 4D", jokers=["j_walkie_talkie"]).total == 38 * 10
    assert score("AS AD", jokers=["j_walkie_talkie"]).total == 64


def test_smiley_face():
    assert score("KS KD", jokers=["j_smiley_face"]).total == 30 * 12
    assert score("AS AD", jokers=["j_smiley_face"]).total == 64


def test_golden_ticket():
    p = cards("AS AD")
    p[0].enhancement = Enhancement.GOLD
    ctx = score(p, jokers=["j_golden_ticket"])
    assert ctx.money == 4 and ctx.total == 64
    run = make_run()
    assert not JOKERS["j_golden_ticket"].in_pool(run)
    run.deck[0].enhancement = Enhancement.GOLD
    assert JOKERS["j_golden_ticket"].in_pool(run)


def test_rough_gem():
    assert score("AD AH", jokers=["j_rough_gem"]).money == 1
    assert score("2D 5D 7D 9D KD", jokers=["j_rough_gem"]).money == 5


def test_bloodstone_with_oops_always_triggers():
    ctx = score("AH AD", jokers=["j_bloodstone", "j_oops_all_6s"])
    assert ctx.total == int(32 * 2 * 1.5)
    assert score("AS AD", jokers=["j_bloodstone", "j_oops_all_6s"]).total == 64


def test_bloodstone_is_a_coin_flip():
    hits = 0
    run = make_run(["j_bloodstone"], seed=5)
    for _ in range(200):
        hits += score("AH", run=run).total == int(16 * 1.5)
    assert 70 < hits < 130


def test_arrowhead_and_onyx_agate():
    assert score("AS AD", jokers=["j_arrowhead"]).total == 82 * 2
    assert score("AC AD", jokers=["j_onyx_agate"]).total == 32 * 9


def test_triboulet():
    assert score("KS KD", jokers=["j_triboulet"]).total == 30 * 8
    assert score("QS QD", jokers=["j_triboulet"]).total == 30 * 8
    assert score("JS JD", jokers=["j_triboulet"]).total == 30 * 2


def test_the_idol():
    run = make_run(["j_the_idol"])
    run.jokers[0].state.update(rank=14, suit="S")
    assert score("AS AD", run=run).total == 32 * 4
    run.deck = cards("7H")
    run.emit("round_end", boss=False)
    assert run.jokers[0].state == {"rank": 7, "suit": "H"}
    assert score("7H 7S", run=run).total == 24 * 4


def test_wee_joker_scales_per_scored_two():
    run = make_run(["j_wee_joker"])
    assert score("2S 2D", run=run).total == (14 + 16) * 2
    assert run.jokers[0].state["chips"] == 16
    run = make_run(["j_wee_joker", "j_hack"])
    assert score("2S 2D", run=run).total == (18 + 32) * 2


# --------------------------------------------------------------- retriggers


def test_seltzer_retriggers_and_counts_down():
    run = make_run(["j_seltzer"])
    assert score("AS AD", run=run).total == 54 * 2
    assert run.jokers[0].state["hands_left"] == 9


def test_seltzer_removed_after_last_hand():
    from balatro import actions as A
    from balatro.engine import step

    run = make_run(["j_seltzer"])
    step(run, A.SelectBlind())
    run.round.target = 10**9
    run.jokers[0].state["hands_left"] = 1
    step(run, A.PlayHand((0,)))
    assert run.jokers == []


def test_sock_and_buskin():
    assert score("KS KD", jokers=["j_sock_and_buskin"]).total == 50 * 2
    assert score("AS AD", jokers=["j_sock_and_buskin"]).total == 64


def test_hanging_chad_retriggers_first_scoring_card_twice():
    assert score("AS AD", jokers=["j_hanging_chad"]).total == (10 + 33 + 11) * 2
    # 3C does not score, so the first scoring card is AS.
    assert score("3C AS", jokers=["j_hanging_chad"]).total == 5 + 33


# --------------------------------------------------------------- held / hand


def test_shoot_the_moon():
    assert score("AS AD", held="QS QD 3C", jokers=["j_shoot_the_moon"]).total == 32 * 28


def test_acrobat_final_hand_only():
    run = _with_round(make_run(["j_acrobat"]), hands_left=0)
    assert score("AS AD", run=run).total == 64 * 3
    run.round.hands_left = 1
    assert score("AS AD", run=run).total == 64


def test_swashbuckler_adds_other_sell_values():
    # Joker sells for $1, Hack for $3.
    run = make_run(["j_swashbuckler", "j_joker", "j_hack"])
    assert score("AS AD", run=run).total == 32 * (2 + 4 + 4)


def test_throwback():
    run = make_run(["j_throwback"])
    assert score("AS AD", run=run).total == 64
    run.flags["blinds_skipped"] = 2
    assert score("AS AD", run=run).total == 96


def test_throwback_counts_engine_skips():
    from balatro import actions as A
    from balatro.engine import step

    run = make_run(["j_throwback"])
    step(run, A.SkipBlind())
    assert score("AS AD", run=run).total == 80


FOUR_ACES = (60 + 44)  # Four of a Kind chips with four aces


def test_flower_pot():
    assert score("AS AD AH AC 2S", jokers=["j_flower_pot"]).total == FOUR_ACES * 21
    assert score("AS AD AH AS", jokers=["j_flower_pot"]).total == FOUR_ACES * 7
    p = cards("AS AD AH AH")
    p[3].enhancement = Enhancement.WILD  # wild fills the missing club
    assert score(p, jokers=["j_flower_pot"]).total == FOUR_ACES * 21


def test_flower_pot_smeared_reassigns_suits():
    assert score("AS AC AH AH", jokers=["j_flower_pot"]).total == FOUR_ACES * 7
    assert score("AS AC AH AH", jokers=["j_flower_pot", "j_smeared_joker"]).total == FOUR_ACES * 21


def test_seeing_double():
    assert score("AC AD", jokers=["j_seeing_double"]).total == 128
    assert score("AS AD", jokers=["j_seeing_double"]).total == 64
    assert score("AC AC", jokers=["j_seeing_double"]).total == 64
    p = cards("AC AD")
    p[0].debuffed = True
    assert score(p, jokers=["j_seeing_double"]).total == 21 * 2
    p = cards("AC AC")
    p[1].enhancement = Enhancement.WILD
    assert score(p, jokers=["j_seeing_double"]).total == 128


@pytest.mark.parametrize(
    "key,spec,total",
    [
        ("j_the_duo", "AS AD", 64 * 2),
        ("j_the_duo", "AS", 16),
        ("j_the_duo", "AS AD AC 2S 2D", (40 + 37) * 4 * 2),  # full house contains a pair
        ("j_the_trio", "AS AD AC", 63 * 9),
        ("j_the_family", "AS AD AC AH", FOUR_ACES * 28),
        ("j_the_order", "AS 2D 3C 4H 5S", 220 * 3),
        ("j_the_tribe", "2H 5H 7H 9H KH", 272 * 2),
        ("j_the_tribe", "AS AD", 64),
    ],
)
def test_hand_type_xmult_jokers(key, spec, total):
    assert score(spec, jokers=[key]).total == total


def test_stuntman():
    run = make_run(["j_stuntman"])
    assert score("AS AD", run=run).total == 282 * 2
    assert run.hand_size == 6


def test_drivers_license():
    run = make_run(["j_drivers_license"])
    for c in run.deck[:15]:
        c.enhancement = Enhancement.BONUS
    assert score("AS AD", run=run).total == 64
    run.deck[15].enhancement = Enhancement.GLASS
    assert score("AS AD", run=run).total == 192


def test_bootstraps():
    run = make_run(["j_bootstraps"])
    run.money = 4
    assert score("AS AD", run=run).total == 64
    run.money = 14
    assert score("AS AD", run=run).total == 32 * 6
