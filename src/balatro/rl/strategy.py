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

from collections import Counter
from dataclasses import dataclass

from ..registry import JOKERS

CATEGORIES = ("chips", "mult", "xmult", "economy", "retrigger", "copy", "utility")

_CHIPS = ["arrowhead", "banner", "blue_joker", "bull", "castle", "clever_joker", "crafty_joker", "devious_joker", "ice_cream", "odd_todd", "runner", "scary_face", "sly_joker", "square_joker", "stuntman", "wee_joker", "wily_joker", "hiker", "stone_joker"]
_MULT = ["abstract_joker", "bootstraps", "ceremonial_dagger", "crazy_joker", "droll_joker", "even_steven", "fibonacci", "flash_card", "gluttonous_joker", "greedy_joker", "green_joker", "gros_michel", "half_joker", "joker", "jolly_joker", "lusty_joker", "mad_joker", "misprint", "onyx_agate", "popcorn", "raised_fist", "red_card", "ride_the_bus", "shoot_the_moon", "smiley_face", "spare_trousers", "supernova", "wrathful_joker", "zany_joker", "swashbuckler", "erosion", "mystic_summit", "fortune_teller", "scholar", "walkie_talkie"]
_XMULT = ["ancient_joker", "baron", "blackboard", "bloodstone", "campfire", "canio", "cavendish", "flower_pot", "glass_joker", "hit_the_road", "joker_stencil", "madness", "photograph", "ramen", "seeing_double", "the_duo", "the_family", "the_idol", "the_order", "the_tribe", "the_trio", "triboulet", "lucky_cat", "obelisk", "hologram", "vampire", "steel_joker", "constellation", "card_sharp", "throwback", "drivers_license", "yorick", "acrobat", "baseball_card", "loyalty_card"]
_ECONOMY = ["golden_joker", "rocket", "cloud_9", "to_the_moon", "delayed_gratification", "business_card", "faceless_joker", "reserved_parking", "mail_in_rebate", "satellite", "golden_ticket", "rough_gem", "matador", "trading_card", "egg", "gift_card", "credit_card", "to_do_list", "midas_mask"]
_RETRIGGER = ["hack", "dusk", "sock_and_buskin", "hanging_chad", "seltzer", "mime"]
_COPY = ["blueprint", "brainstorm"]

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


# --------------------------------------------------------------------------- shaping
# Potential-based shaping: the env adds ``scale * (gamma * phi(s') - phi(s))`` to
# each step's reward, with ``phi(terminal) = 0``. Shaping of this form leaves the
# optimal policy unchanged (Ng et al., 1999); it only makes good intermediate
# positions visible to learning sooner.


@dataclass(frozen=True)
class ShapingWeights:
    """Position value, relative to +1 per blind cleared ("moderate").

    * ``money_to_cap``: holding money up to the interest cap (all antes).
    * ``economy_joker``: each economy joker, weighted by early-game weight.
    * ``xmult_joker``: each xMult joker, weighted by late-game weight, which
      ramps linearly from 0 at ``xmult_ramp[0]`` to 1 at ``xmult_ramp[1]``
      (ante 4 = 5k base chips, ante 6 = 20k)."""

    money_to_cap: float = 0.5
    economy_joker: float = 0.2
    max_economy: int = 3
    xmult_joker: float = 0.3
    max_xmult: int = 5
    xmult_ramp: tuple[int, int] = (4, 6)
    # Money held above the interest cap, as a fraction of the cap (capped at 1),
    # times this, in early antes only: negative values make unspent excess cost
    # potential, nudging it into rerolls/jokers. 0 = off (preset v1).
    excess_money_early: float = 0.0
    # The same for late antes (weighted by the late-game weight): money held
    # past the cap buys nothing there either. 0 = off (presets v1, v2).
    excess_money_late: float = 0.0
    # Each voucher owned (up to max_vouchers): their payoff (an extra hand,
    # discard, joker slot, cheaper rerolls...) comes over many later rounds.
    voucher: float = 0.0
    max_vouchers: int = 8


def late_weight(ante: int, ramp: tuple[int, int] = (4, 6)) -> float:
    lo, hi = ramp
    return min(max((ante - lo) / (hi - lo), 0.0), 1.0)


def category_counts(run) -> Counter:
    return Counter(joker_category(j.key) for j in run.jokers)


def potential(run, w: ShapingWeights | None = None) -> float:
    w = w or SHAPING_PRESETS["v1"]
    from ..state import Phase

    if run.phase in (Phase.WON, Phase.GAME_OVER):
        return 0.0
    late = late_weight(run.ante, w.xmult_ramp)
    cap = max(run.interest_cap, 1)
    cats = category_counts(run)
    excess = min(max(run.money - cap, 0) / cap, 1.0)
    return (w.money_to_cap * min(max(run.money, 0), cap) / cap
            + w.economy_joker * min(cats["economy"], w.max_economy) * (1.0 - late)
            + w.xmult_joker * min(cats["xmult"], w.max_xmult) * late
            + w.excess_money_early * excess * (1.0 - late)
            + w.excess_money_late * excess * late
            + w.voucher * min(len(run.vouchers), w.max_vouchers))


SHAPING_PRESETS: dict[str, ShapingWeights] = {
    # Moderate weights used in the first guided run.
    "v1": ShapingWeights(),
    # Stronger economy: economy jokers worth twice as much early, and money held
    # beyond the interest cap counts against the position early (up to -0.25).
    "v2": ShapingWeights(economy_joker=0.4, excess_money_early=-0.25),
    # v2, plus vouchers (each worth a quarter of a blind) and the excess-money
    # penalty in late antes too: the agent bought ~0.7 vouchers a game while
    # leaving shops with $50-100 from ante 4 on.
    "v3": ShapingWeights(economy_joker=0.4, excess_money_early=-0.25, excess_money_late=-0.25,
                         voucher=0.25),
}


# --------------------------------------------------------------------------- features
STRATEGY_FEATURE_NAMES = tuple(
    [f"n_{c}_jokers" for c in CATEGORIES]
    + ["money_to_cap", "money_over_cap", "interest_now", "late_weight", "joker_slots_full",
       "reroll_cost", "free_rerolls"])


def strategy_features(run) -> list[float]:
    cap = max(run.interest_cap, 1)
    cats = category_counts(run)
    shop = run.shop
    interest = 0 if run.no_interest else (min(max(run.money, 0), run.interest_cap) // 5) * run.interest_per_5
    return ([cats.get(c, 0) / 5.0 for c in CATEGORIES]
            + [min(max(run.money, 0), cap) / cap, max(run.money - cap, 0) / cap,
               interest / 5.0, late_weight(run.ante),
               float(len(run.jokers) >= run.joker_slots),
               (shop.reroll_cost / 10.0) if shop is not None else 0.0,
               float(shop.free_rerolls) if shop is not None else 0.0])
