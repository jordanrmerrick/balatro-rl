"""Metadata for jokers 51-100 (lane jokers_b): keys, rarity, cost, stickers, copy rules."""

import pytest

from balatro.registry import JOKERS, Rarity

C, U, R = Rarity.COMMON, Rarity.UNCOMMON, Rarity.RARE

# key, name, rarity, cost, blueprint_compatible, perishable_compatible, eternal_compatible
META = [
    ("j_dna", "DNA", R, 8, True, True, True),
    ("j_splash", "Splash", C, 3, False, True, True),
    ("j_blue_joker", "Blue Joker", C, 5, True, True, True),
    ("j_sixth_sense", "Sixth Sense", U, 6, False, True, True),
    ("j_constellation", "Constellation", U, 6, True, False, True),
    ("j_hiker", "Hiker", U, 5, True, True, True),
    ("j_faceless_joker", "Faceless Joker", C, 4, True, True, True),
    ("j_green_joker", "Green Joker", C, 4, True, False, True),
    ("j_superposition", "Superposition", C, 4, True, True, True),
    ("j_to_do_list", "To Do List", C, 4, True, True, True),
    ("j_cavendish", "Cavendish", C, 4, True, True, False),
    ("j_card_sharp", "Card Sharp", U, 6, True, True, True),
    ("j_red_card", "Red Card", C, 5, True, False, True),
    ("j_madness", "Madness", U, 7, True, False, True),
    ("j_square_joker", "Square Joker", C, 4, True, False, True),
    ("j_seance", "Séance", U, 6, True, True, True),
    ("j_riff_raff", "Riff-Raff", C, 6, True, True, True),
    ("j_vampire", "Vampire", U, 7, True, False, True),
    ("j_shortcut", "Shortcut", U, 7, False, True, True),
    ("j_hologram", "Hologram", U, 7, True, False, True),
    ("j_vagabond", "Vagabond", R, 8, True, True, True),
    ("j_cloud_9", "Cloud 9", U, 7, False, True, True),
    ("j_rocket", "Rocket", U, 6, False, False, True),
    ("j_obelisk", "Obelisk", R, 8, True, False, True),
    ("j_midas_mask", "Midas Mask", U, 7, False, True, True),
    ("j_luchador", "Luchador", U, 5, True, True, False),
    ("j_photograph", "Photograph", C, 5, True, True, True),
    ("j_gift_card", "Gift Card", U, 6, False, True, True),
    ("j_turtle_bean", "Turtle Bean", U, 6, False, True, False),
    ("j_erosion", "Erosion", U, 6, True, True, True),
    ("j_reserved_parking", "Reserved Parking", C, 6, True, True, True),
    ("j_mail_in_rebate", "Mail-In Rebate", C, 4, True, True, True),
    ("j_to_the_moon", "To the Moon", U, 5, False, True, True),
    ("j_hallucination", "Hallucination", C, 4, True, True, True),
    ("j_fortune_teller", "Fortune Teller", C, 6, True, True, True),
    ("j_juggler", "Juggler", C, 4, False, True, True),
    ("j_drunkard", "Drunkard", C, 4, False, True, True),
    ("j_stone_joker", "Stone Joker", U, 6, True, True, True),
    ("j_golden_joker", "Golden Joker", C, 6, False, True, True),
    ("j_lucky_cat", "Lucky Cat", U, 6, True, False, True),
    ("j_baseball_card", "Baseball Card", R, 8, True, True, True),
    ("j_bull", "Bull", U, 6, True, True, True),
    ("j_diet_cola", "Diet Cola", U, 6, True, True, False),
    ("j_trading_card", "Trading Card", U, 6, False, True, True),
    ("j_flash_card", "Flash Card", U, 5, True, False, True),
    ("j_popcorn", "Popcorn", C, 5, True, True, False),
    ("j_spare_trousers", "Spare Trousers", U, 6, True, False, True),
    ("j_ancient_joker", "Ancient Joker", R, 8, True, True, True),
    ("j_ramen", "Ramen", U, 6, True, True, False),
]


def test_all_49_registered():
    assert len(META) == 49
    assert all(k in JOKERS for k, *_ in META)


@pytest.mark.parametrize("key,name,rarity,cost,bp,perish,eternal", META)
def test_joker_meta(key, name, rarity, cost, bp, perish, eternal):
    d = JOKERS[key]
    assert (d.name, d.rarity, d.cost) == (name, rarity, cost)
    assert d.blueprint_compatible is bp
    assert d.perishable_compatible is perish
    assert d.eternal_compatible is eternal


def test_rule_flags():
    assert JOKERS["j_splash"].flags == frozenset({"splash"})
    assert JOKERS["j_shortcut"].flags == frozenset({"shortcut"})
