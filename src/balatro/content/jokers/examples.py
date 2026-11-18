"""Reference jokers written by the core (Wave 0). Copy these patterns.

Covers each hook style: flat ``main``, per-card ``card_scored``, ``contains``
checks, retriggers, held-in-hand effects, and stateful scaling with
``ctx.copying``.
"""

from __future__ import annotations

from ...cards import Rank, Suit
from ...hands import HandType
from ...registry import JokerDef, Rarity, register_joker


@register_joker
class Joker(JokerDef):
    key = "j_joker"
    name = "Joker"
    rarity = Rarity.COMMON
    cost = 2

    def main(self, ctx, inst):
        ctx.add_mult(4, self.name)


@register_joker
class GreedyJoker(JokerDef):
    key = "j_greedy_joker"
    name = "Greedy Joker"
    rarity = Rarity.COMMON
    cost = 5

    def card_scored(self, ctx, inst, card):
        if ctx.is_suit(card, Suit.DIAMONDS):
            ctx.add_mult(3, self.name)


@register_joker
class JollyJoker(JokerDef):
    key = "j_jolly_joker"
    name = "Jolly Joker"
    rarity = Rarity.COMMON
    cost = 3

    def main(self, ctx, inst):
        if ctx.contains(HandType.PAIR):
            ctx.add_mult(8, self.name)


@register_joker
class Hack(JokerDef):
    key = "j_hack"
    name = "Hack"
    rarity = Rarity.UNCOMMON
    cost = 6

    def repetitions_scored(self, ctx, inst, card):
        if not card.is_stone and card.rank in (Rank.TWO, Rank.THREE, Rank.FOUR, Rank.FIVE):
            return 1
        return 0


@register_joker
class Baron(JokerDef):
    key = "j_baron"
    name = "Baron"
    rarity = Rarity.RARE
    cost = 8

    def card_held(self, ctx, inst, card):
        if not card.is_stone and card.rank is Rank.KING:
            ctx.x_mult(1.5, self.name)


@register_joker
class RideTheBus(JokerDef):
    key = "j_ride_the_bus"
    name = "Ride the Bus"
    rarity = Rarity.COMMON
    cost = 6
    perishable_compatible = False

    def init_state(self):
        return {"mult": 0}

    def before(self, ctx, inst):
        if ctx.copying:
            return
        if any(ctx.is_face(c) for c in ctx.scoring):
            inst.state["mult"] = 0
        else:
            inst.state["mult"] += 1

    def main(self, ctx, inst):
        if inst.state["mult"]:
            ctx.add_mult(inst.state["mult"], self.name)
