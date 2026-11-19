"""Strategy-level vocabulary: what each joker mainly contributes.

Categories (one primary category per joker):

* ``chips``: adds chips (+chips).
* ``mult``: adds mult (+mult).
* ``xmult``: multiplies mult (xMult), what late antes need.
* ``economy``: makes money (payouts, interest, sell value, gold cards).
* ``retrigger``: retriggers cards.
* ``copy``: copies another joker (Blueprint, Brainstorm).
* ``utility``: rule changes, card or consumable generation, everything else.

The scoring categories were first found by probing each joker in the simulator
(which scoring operation shows up in the trace under its name). Jokers whose
effect is conditional or not scoring were labelled by hand.
"""

from __future__ import annotations

from ..registry import JOKERS

CATEGORIES = ("chips", "mult", "xmult", "economy", "retrigger", "copy", "utility")

_CHIPS = """arrowhead banner blue_joker bull castle clever_joker crafty_joker devious_joker
ice_cream odd_todd runner scary_face sly_joker square_joker stuntman wee_joker wily_joker
hiker stone_joker""".split()
_MULT = """abstract_joker bootstraps ceremonial_dagger crazy_joker droll_joker even_steven
fibonacci flash_card gluttonous_joker greedy_joker green_joker gros_michel half_joker joker
jolly_joker lusty_joker mad_joker misprint onyx_agate popcorn raised_fist red_card
ride_the_bus shoot_the_moon smiley_face spare_trousers supernova wrathful_joker zany_joker
swashbuckler erosion mystic_summit fortune_teller scholar walkie_talkie""".split()
_XMULT = """ancient_joker baron blackboard bloodstone campfire canio cavendish flower_pot
glass_joker hit_the_road joker_stencil madness photograph ramen seeing_double the_duo
the_family the_idol the_order the_tribe the_trio triboulet lucky_cat obelisk hologram
vampire steel_joker constellation card_sharp throwback drivers_license yorick acrobat
baseball_card loyalty_card""".split()
_ECONOMY = """golden_joker rocket cloud_9 to_the_moon delayed_gratification business_card
faceless_joker reserved_parking mail_in_rebate satellite golden_ticket rough_gem matador
trading_card egg gift_card credit_card to_do_list midas_mask""".split()
_RETRIGGER = "hack dusk sock_and_buskin hanging_chad seltzer mime".split()
_COPY = "blueprint brainstorm".split()

JOKER_CATEGORY: dict[str, str] = {}
for _cat, _names in (("chips", _CHIPS), ("mult", _MULT), ("xmult", _XMULT),
                     ("economy", _ECONOMY), ("retrigger", _RETRIGGER), ("copy", _COPY)):
    for _n in _names:
        JOKER_CATEGORY["j_" + _n] = _cat


def joker_category(key: str) -> str:
    return JOKER_CATEGORY.get(key, "utility")


def check_table() -> list[str]:
    """Keys in the table that are not registered jokers (should be empty)."""
    return sorted(k for k in JOKER_CATEGORY if k not in JOKERS)
