"""The 15 starting decks.

Starting vouchers and consumables are granted only when their content is
registered (vouchers and consumables come from other lanes).
"""

from __future__ import annotations

import math

from ...cards import FACE_RANKS, Card, Rank, Suit, standard_deck
from ...registry import CONSUMABLES, TAGS, VOUCHERS, DeckDef, register_deck


def _grant(run, vouchers=(), consumables=()) -> None:
    for v in vouchers:
        if v in VOUCHERS:
            run.redeem_voucher(v)
    for c in consumables:
        if c in CONSUMABLES:
            run.add_consumable(c)


@register_deck
class RedDeck(DeckDef):
    key = "b_red"
    name = "Red Deck"

    def apply(self, run):
        run.base_discards += 1


@register_deck
class BlueDeck(DeckDef):
    key = "b_blue"
    name = "Blue Deck"

    def apply(self, run):
        run.base_hands += 1


@register_deck
class YellowDeck(DeckDef):
    key = "b_yellow"
    name = "Yellow Deck"

    def apply(self, run):
        run.money += 10


@register_deck
class GreenDeck(DeckDef):
    key = "b_green"
    name = "Green Deck"

    def apply(self, run):
        run.money_per_hand = 2
        run.money_per_discard = 1
        run.no_interest = True


@register_deck
class BlackDeck(DeckDef):
    key = "b_black"
    name = "Black Deck"

    def apply(self, run):
        run.base_joker_slots += 1
        run.base_hands -= 1


@register_deck
class MagicDeck(DeckDef):
    key = "b_magic"
    name = "Magic Deck"

    def apply(self, run):
        _grant(run, vouchers=["v_crystal_ball"], consumables=["c_fool", "c_fool"])


@register_deck
class NebulaDeck(DeckDef):
    key = "b_nebula"
    name = "Nebula Deck"

    def apply(self, run):
        run.base_consumable_slots -= 1
        _grant(run, vouchers=["v_telescope"])


@register_deck
class GhostDeck(DeckDef):
    key = "b_ghost"
    name = "Ghost Deck"

    def apply(self, run):
        run.spectral_rate = 2.0
        _grant(run, consumables=["c_hex"])


@register_deck
class AbandonedDeck(DeckDef):
    key = "b_abandoned"
    name = "Abandoned Deck"

    def build_cards(self, run):
        return [c for c in standard_deck() if c.rank not in FACE_RANKS]


@register_deck
class CheckeredDeck(DeckDef):
    key = "b_checkered"
    name = "Checkered Deck"

    def build_cards(self, run):
        return [Card(r, s) for s in (Suit.SPADES, Suit.HEARTS) for _ in range(2) for r in Rank]


@register_deck
class ZodiacDeck(DeckDef):
    key = "b_zodiac"
    name = "Zodiac Deck"

    def apply(self, run):
        _grant(run, vouchers=["v_tarot_merchant", "v_planet_merchant", "v_overstock"])


@register_deck
class PaintedDeck(DeckDef):
    key = "b_painted"
    name = "Painted Deck"

    def apply(self, run):
        run.base_hand_size += 2
        run.base_joker_slots -= 1


@register_deck
class AnaglyphDeck(DeckDef):
    key = "b_anaglyph"
    name = "Anaglyph Deck"

    def round_end(self, run, boss=False, **kw):
        if boss and "tag_double" in TAGS:
            from ...engine import add_tag

            add_tag(run, "tag_double")


@register_deck
class PlasmaDeck(DeckDef):
    key = "b_plasma"
    name = "Plasma Deck"

    def apply(self, run):
        run.blind_size_mult = 2.0

    def final_score(self, ctx):
        half = math.floor((ctx.chips + ctx.mult) / 2)
        ctx.chips = half
        ctx.mult = half
        ctx.trace.append((self.name, "balance", half))


@register_deck
class ErraticDeck(DeckDef):
    key = "b_erratic"
    name = "Erratic Deck"

    def build_cards(self, run):
        ranks, suits = list(Rank), list(Suit)
        return [
            Card(run.rng.choice("erratic_deck", ranks), run.rng.choice("erratic_deck", suits))
            for _ in range(52)
        ]
