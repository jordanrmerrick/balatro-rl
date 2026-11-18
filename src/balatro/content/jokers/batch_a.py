"""Jokers 1-50 (lane jokers_a), minus the ones already in ``examples.py``
(Joker, Greedy Joker, Jolly Joker, Hack, Ride the Bus).

Values follow Balatro 1.0.1 (fan wiki infoboxes for cost, rarity and sticker
compatibility).
"""

from __future__ import annotations

from typing import ClassVar

from ... import pools
from ...cards import RANK_CHIPS, Card, Enhancement, Rank, Seal, Suit
from ...hands import HandType
from ...registry import ConsumableKind, JokerDef, Rarity, register_joker

# ---------------------------------------------------------------------------
# Shared shapes
# ---------------------------------------------------------------------------


class _SuitMultJoker(JokerDef):
    """+3 Mult for each scored card of ``suit`` (Greedy Joker family)."""

    suit: ClassVar[Suit]
    rarity = Rarity.COMMON
    cost = 5

    def card_scored(self, ctx, inst, card):
        if ctx.is_suit(card, self.suit):
            ctx.add_mult(3, self.name)


class _HandContainsJoker(JokerDef):
    """Flat +chips or +mult when the played hand contains ``hand_type``."""

    hand_type: ClassVar[HandType]
    chips: ClassVar[int] = 0
    mult: ClassVar[int] = 0
    rarity = Rarity.COMMON
    cost = 4

    def main(self, ctx, inst):
        if ctx.contains(self.hand_type):
            if self.chips:
                ctx.add_chips(self.chips, self.name)
            if self.mult:
                ctx.add_mult(self.mult, self.name)


def _rank_in(card: Card, ranks: frozenset[Rank]) -> bool:
    return not card.is_stone and card.rank in ranks


# ---------------------------------------------------------------------------
# Suit jokers
# ---------------------------------------------------------------------------


@register_joker
class LustyJoker(_SuitMultJoker):
    key = "j_lusty_joker"
    name = "Lusty Joker"
    suit = Suit.HEARTS


@register_joker
class WrathfulJoker(_SuitMultJoker):
    key = "j_wrathful_joker"
    name = "Wrathful Joker"
    suit = Suit.SPADES


@register_joker
class GluttonousJoker(_SuitMultJoker):
    key = "j_gluttonous_joker"
    name = "Gluttonous Joker"
    suit = Suit.CLUBS


# ---------------------------------------------------------------------------
# "Contains <hand>" jokers
# ---------------------------------------------------------------------------


@register_joker
class ZanyJoker(_HandContainsJoker):
    key = "j_zany_joker"
    name = "Zany Joker"
    hand_type = HandType.THREE_OF_A_KIND
    mult = 12


@register_joker
class MadJoker(_HandContainsJoker):
    key = "j_mad_joker"
    name = "Mad Joker"
    hand_type = HandType.TWO_PAIR
    mult = 10


@register_joker
class CrazyJoker(_HandContainsJoker):
    key = "j_crazy_joker"
    name = "Crazy Joker"
    hand_type = HandType.STRAIGHT
    mult = 12


@register_joker
class DrollJoker(_HandContainsJoker):
    key = "j_droll_joker"
    name = "Droll Joker"
    hand_type = HandType.FLUSH
    mult = 10


@register_joker
class SlyJoker(_HandContainsJoker):
    key = "j_sly_joker"
    name = "Sly Joker"
    hand_type = HandType.PAIR
    chips = 50
    cost = 3


@register_joker
class WilyJoker(_HandContainsJoker):
    key = "j_wily_joker"
    name = "Wily Joker"
    hand_type = HandType.THREE_OF_A_KIND
    chips = 100


@register_joker
class CleverJoker(_HandContainsJoker):
    key = "j_clever_joker"
    name = "Clever Joker"
    hand_type = HandType.TWO_PAIR
    chips = 80


@register_joker
class DeviousJoker(_HandContainsJoker):
    key = "j_devious_joker"
    name = "Devious Joker"
    hand_type = HandType.STRAIGHT
    chips = 100


@register_joker
class CraftyJoker(_HandContainsJoker):
    key = "j_crafty_joker"
    name = "Crafty Joker"
    hand_type = HandType.FLUSH
    chips = 80


# ---------------------------------------------------------------------------
# Flat / conditional scoring jokers
# ---------------------------------------------------------------------------


@register_joker
class HalfJoker(JokerDef):
    key = "j_half_joker"
    name = "Half Joker"
    rarity = Rarity.COMMON
    cost = 5

    def main(self, ctx, inst):
        if len(ctx.played) <= 3:
            ctx.add_mult(20, self.name)


@register_joker
class JokerStencil(JokerDef):
    key = "j_joker_stencil"
    name = "Joker Stencil"
    rarity = Rarity.UNCOMMON
    cost = 8

    def main(self, ctx, inst):
        # Empty slots, with every Joker Stencil counted as empty.
        empty = ctx.run.joker_slots - len(ctx.jokers)
        stencils = sum(1 for j in ctx.jokers if j.key == self.key)
        x = empty + stencils
        if x > 1:
            ctx.x_mult(x, self.name)


@register_joker
class Banner(JokerDef):
    key = "j_banner"
    name = "Banner"
    rarity = Rarity.COMMON
    cost = 5

    def main(self, ctx, inst):
        r = ctx.run.round
        if r is not None and r.discards_left > 0:
            ctx.add_chips(30 * r.discards_left, self.name)


@register_joker
class MysticSummit(JokerDef):
    key = "j_mystic_summit"
    name = "Mystic Summit"
    rarity = Rarity.COMMON
    cost = 5

    def main(self, ctx, inst):
        r = ctx.run.round
        if r is not None and r.discards_left == 0:
            ctx.add_mult(15, self.name)


@register_joker
class Misprint(JokerDef):
    key = "j_misprint"
    name = "Misprint"
    rarity = Rarity.COMMON
    cost = 4

    def main(self, ctx, inst):
        ctx.add_mult(ctx.rng.randint("misprint", 0, 23), self.name)


@register_joker
class SteelJoker(JokerDef):
    key = "j_steel_joker"
    name = "Steel Joker"
    rarity = Rarity.UNCOMMON
    cost = 7

    def main(self, ctx, inst):
        n = sum(1 for c in ctx.run.deck if c.enhancement is Enhancement.STEEL)
        if n:
            ctx.x_mult(1 + 0.2 * n, self.name)


@register_joker
class AbstractJoker(JokerDef):
    key = "j_abstract_joker"
    name = "Abstract Joker"
    rarity = Rarity.COMMON
    cost = 4

    def main(self, ctx, inst):
        ctx.add_mult(3 * len(ctx.jokers), self.name)


@register_joker
class GrosMichel(JokerDef):
    key = "j_gros_michel"
    name = "Gros Michel"
    rarity = Rarity.COMMON
    cost = 5
    eternal_compatible = False

    def in_pool(self, run):
        return not run.flags.get("gros_michel_extinct", False)

    def main(self, ctx, inst):
        ctx.add_mult(15, self.name)

    def round_end(self, run, inst, **kw):
        if run.chance("gros_michel", 1, 6):
            run.flags["gros_michel_extinct"] = True
            run.remove_joker(inst)
            run.note("Gros Michel went extinct")


@register_joker
class Supernova(JokerDef):
    key = "j_supernova"
    name = "Supernova"
    rarity = Rarity.COMMON
    cost = 5

    def main(self, ctx, inst):
        # The engine counts the hand in ``hand_play_counts`` before scoring a
        # real play; a dry run scores a hypothetical play not yet counted.
        n = ctx.run.hand_play_counts[ctx.hand] + (1 if ctx.dry_run else 0)
        if n:
            ctx.add_mult(n, self.name)


@register_joker
class Blackboard(JokerDef):
    key = "j_blackboard"
    name = "Blackboard"
    rarity = Rarity.UNCOMMON
    cost = 6

    def main(self, ctx, inst):
        if all(ctx.is_suit(c, Suit.SPADES) or ctx.is_suit(c, Suit.CLUBS) for c in ctx.held):
            ctx.x_mult(3, self.name)


@register_joker
class LoyaltyCard(JokerDef):
    key = "j_loyalty_card"
    name = "Loyalty Card"
    rarity = Rarity.UNCOMMON
    cost = 5

    EVERY = 6

    # Counts run-wide hands played since obtained (like the game's
    # hands_played - hands_played_at_create), so hands played while debuffed
    # (Crimson Heart) still count.
    def init_state(self):
        return {"start": None}

    def added(self, run, inst):
        inst.state["start"] = run.flags.get("hands_played_total", 0)

    def hands_since(self, run, inst, dry_run: bool) -> int:
        start = inst.state["start"] or 0
        # The engine counts the hand before real scoring; dry runs preview it.
        return run.flags.get("hands_played_total", 0) - start + (1 if dry_run else 0)

    def main(self, ctx, inst):
        if self.hands_since(ctx.run, inst, ctx.dry_run) % self.EVERY == 0:
            ctx.x_mult(4, self.name)


# ---------------------------------------------------------------------------
# Per-card scoring jokers
# ---------------------------------------------------------------------------

_FIBONACCI = frozenset({Rank.ACE, Rank.TWO, Rank.THREE, Rank.FIVE, Rank.EIGHT})
_EVEN = frozenset({Rank.TWO, Rank.FOUR, Rank.SIX, Rank.EIGHT, Rank.TEN})
_ODD = frozenset({Rank.ACE, Rank.THREE, Rank.FIVE, Rank.SEVEN, Rank.NINE})


@register_joker
class Fibonacci(JokerDef):
    key = "j_fibonacci"
    name = "Fibonacci"
    rarity = Rarity.UNCOMMON
    cost = 8

    def card_scored(self, ctx, inst, card):
        if _rank_in(card, _FIBONACCI):
            ctx.add_mult(8, self.name)


@register_joker
class EvenSteven(JokerDef):
    key = "j_even_steven"
    name = "Even Steven"
    rarity = Rarity.COMMON
    cost = 4

    def card_scored(self, ctx, inst, card):
        if _rank_in(card, _EVEN):
            ctx.add_mult(4, self.name)


@register_joker
class OddTodd(JokerDef):
    key = "j_odd_todd"
    name = "Odd Todd"
    rarity = Rarity.COMMON
    cost = 4

    def card_scored(self, ctx, inst, card):
        if _rank_in(card, _ODD):
            ctx.add_chips(31, self.name)


@register_joker
class Scholar(JokerDef):
    key = "j_scholar"
    name = "Scholar"
    rarity = Rarity.COMMON
    cost = 4

    def card_scored(self, ctx, inst, card):
        if _rank_in(card, frozenset({Rank.ACE})):
            ctx.add_chips(20, self.name)
            ctx.add_mult(4, self.name)


@register_joker
class ScaryFace(JokerDef):
    key = "j_scary_face"
    name = "Scary Face"
    rarity = Rarity.COMMON
    cost = 4

    def card_scored(self, ctx, inst, card):
        if ctx.is_face(card):
            ctx.add_chips(30, self.name)


@register_joker
class BusinessCard(JokerDef):
    key = "j_business_card"
    name = "Business Card"
    rarity = Rarity.COMMON
    cost = 4

    def card_scored(self, ctx, inst, card):
        if ctx.is_face(card) and ctx.chance("business_card", 1, 2):
            ctx.add_money(2, self.name)


@register_joker
class EightBall(JokerDef):
    key = "j_8_ball"
    name = "8 Ball"
    rarity = Rarity.COMMON
    cost = 5

    def card_scored(self, ctx, inst, card):
        if _rank_in(card, frozenset({Rank.EIGHT})) and ctx.chance("8_ball", 1, 4):
            ctx.defer(_create_tarot)


def _create_tarot(run) -> None:
    """Create a random Tarot if there is a free consumable slot."""
    if len(run.consumables) >= run.consumable_slots:
        return
    key = pools.random_consumable_key(run, ConsumableKind.TAROT, "8_ball_tarot")
    if key is not None:
        run.add_consumable(key)


# ---------------------------------------------------------------------------
# Retrigger / held-in-hand jokers
# ---------------------------------------------------------------------------


@register_joker
class Dusk(JokerDef):
    key = "j_dusk"
    name = "Dusk"
    rarity = Rarity.UNCOMMON
    cost = 5

    def repetitions_scored(self, ctx, inst, card):
        return 1 if ctx.is_final_hand else 0


@register_joker
class Mime(JokerDef):
    key = "j_mime"
    name = "Mime"
    rarity = Rarity.UNCOMMON
    cost = 5

    def repetitions_held(self, ctx, inst, card):
        return 1

    def round_end(self, run, inst, **kw):
        # Core pays Gold cards and Blue seals held at end of round without
        # asking jokers for retriggers, so Mime adds its own extra trigger here.
        # RULE-UNSURE: Mime retriggers end-of-round Gold card money and Blue
        # seal planets (wiki Mime page says yes).
        r = run.round
        if r is None:
            return
        planet = pools.planet_for(run.last_hand_played) if run.last_hand_played else None
        for c in r.hand:
            if c.debuffed:
                continue
            if c.enhancement is Enhancement.GOLD:
                run.earn(3)
            if c.seal is Seal.BLUE and planet:
                run.add_consumable(planet)


@register_joker
class RaisedFist(JokerDef):
    key = "j_raised_fist"
    name = "Raised Fist"
    rarity = Rarity.COMMON
    cost = 5

    def card_held(self, ctx, inst, card):
        # The rightmost card of the lowest rank held (Stone cards ignored);
        # +2x its chip value (Ace 11, faces 10).
        target = None
        for c in ctx.held:
            if not c.is_stone and (target is None or c.rank <= target.rank):
                target = c
        if target is not None and target.uid == card.uid:
            ctx.add_mult(2 * RANK_CHIPS[card.rank], self.name)


# ---------------------------------------------------------------------------
# Scaling jokers
# ---------------------------------------------------------------------------


@register_joker
class Runner(JokerDef):
    key = "j_runner"
    name = "Runner"
    rarity = Rarity.COMMON
    cost = 5
    perishable_compatible = False

    def init_state(self):
        return {"chips": 0}

    def before(self, ctx, inst):
        if not ctx.copying and ctx.contains(HandType.STRAIGHT):
            inst.state["chips"] += 15

    def main(self, ctx, inst):
        if inst.state["chips"]:
            ctx.add_chips(inst.state["chips"], self.name)


@register_joker
class IceCream(JokerDef):
    key = "j_ice_cream"
    name = "Ice Cream"
    rarity = Rarity.COMMON
    cost = 5
    eternal_compatible = False

    def init_state(self):
        return {"chips": 100}

    def main(self, ctx, inst):
        if inst.state["chips"] > 0:
            ctx.add_chips(inst.state["chips"], self.name)

    def after(self, ctx, inst):
        if ctx.copying:
            return
        inst.state["chips"] -= 5
        if inst.state["chips"] <= 0:
            ctx.defer(lambda run: run.remove_joker(inst))


@register_joker
class CeremonialDagger(JokerDef):
    key = "j_ceremonial_dagger"
    name = "Ceremonial Dagger"
    rarity = Rarity.UNCOMMON
    cost = 6
    perishable_compatible = False

    def init_state(self):
        return {"mult": 0}

    def main(self, ctx, inst):
        if inst.state["mult"]:
            ctx.add_mult(inst.state["mult"], self.name)

    def blind_selected(self, run, inst, **kw):
        if inst not in run.jokers:
            return
        i = run.jokers.index(inst)
        if i + 1 >= len(run.jokers):
            return
        victim = run.jokers[i + 1]
        if victim.eternal:
            return
        inst.state["mult"] += 2 * run.joker_sell_value(victim)
        run.remove_joker(victim)


@register_joker
class SpaceJoker(JokerDef):
    key = "j_space_joker"
    name = "Space Joker"
    rarity = Rarity.UNCOMMON
    cost = 5

    def before(self, ctx, inst):
        # Levels up before base chips/mult are read, so this hand benefits.
        # ``ctx.hand_levels`` is the run's table on real plays and a copy in
        # dry runs.
        if ctx.chance("space_joker", 1, 4):
            ctx.hand_levels[ctx.hand] += 1
            ctx.trace.append((self.name, "level_up", 1))


# ---------------------------------------------------------------------------
# Run-event / economy jokers
# ---------------------------------------------------------------------------


@register_joker
class MarbleJoker(JokerDef):
    key = "j_marble_joker"
    name = "Marble Joker"
    rarity = Rarity.UNCOMMON
    cost = 6

    def blind_selected(self, run, inst, **kw):
        card = Card(
            run.rng.choice("marble", list(Rank)),
            run.rng.choice("marble", list(Suit)),
            enhancement=Enhancement.STONE,
        )
        run.add_cards_to_deck([card])
        # The game shuffles the deck after blind-select effects, so the new card
        # lands at a random spot in the draw pile rather than on top.
        r = run.round
        if r is not None and card in r.draw_pile:
            r.draw_pile.remove(card)
            r.draw_pile.insert(run.rng.randint("marble", 0, len(r.draw_pile)), card)


@register_joker
class Burglar(JokerDef):
    key = "j_burglar"
    name = "Burglar"
    rarity = Rarity.UNCOMMON
    cost = 6

    def blind_selected(self, run, inst, **kw):
        r = run.round
        if r is not None:
            r.hands_left += 3
            r.discards_left = 0


@register_joker
class DelayedGratification(JokerDef):
    key = "j_delayed_gratification"
    name = "Delayed Gratification"
    rarity = Rarity.COMMON
    cost = 4
    blueprint_compatible = False

    def end_of_round_money(self, run, inst):
        r = run.round
        if r is not None and r.discards_used == 0 and r.discards_left > 0:
            return 2 * r.discards_left
        return 0


@register_joker
class Egg(JokerDef):
    key = "j_egg"
    name = "Egg"
    rarity = Rarity.COMMON
    cost = 4
    blueprint_compatible = False

    def round_end(self, run, inst, **kw):
        inst.extra_sell_value += 3


@register_joker
class ChaosTheClown(JokerDef):
    key = "j_chaos_the_clown"
    name = "Chaos the Clown"
    rarity = Rarity.COMMON
    cost = 4
    blueprint_compatible = False

    # +1 free reroll per shop while owned: granted on entering a shop, and
    # immediately when obtained (or lost when removed) while a shop is open.
    def shop_enter(self, run, inst, **kw):
        if run.shop is not None:
            run.shop.free_rerolls += 1

    def added(self, run, inst):
        if run.shop is not None:
            run.shop.free_rerolls += 1

    def removed(self, run, inst):
        if run.shop is not None and run.shop.free_rerolls > 0:
            run.shop.free_rerolls -= 1


# ---------------------------------------------------------------------------
# Rule-change jokers
# ---------------------------------------------------------------------------


@register_joker
class FourFingers(JokerDef):
    key = "j_four_fingers"
    name = "Four Fingers"
    rarity = Rarity.UNCOMMON
    cost = 7
    blueprint_compatible = False
    flags = frozenset({"four_fingers"})


@register_joker
class CreditCard(JokerDef):
    key = "j_credit_card"
    name = "Credit Card"
    rarity = Rarity.COMMON
    cost = 1
    blueprint_compatible = False
    flags = frozenset({"credit_card"})


@register_joker
class Pareidolia(JokerDef):
    key = "j_pareidolia"
    name = "Pareidolia"
    rarity = Rarity.UNCOMMON
    cost = 5
    blueprint_compatible = False
    flags = frozenset({"pareidolia"})
