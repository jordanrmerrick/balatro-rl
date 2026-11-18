"""The 32 vouchers: 16 base vouchers and their 16 upgrades (``requires``).

Most vouchers only change ``Run`` attributes that the shop, engine and round
setup read. Telescope, Omen Globe and Magic Trick are also checked by the shop
with ``run.has_voucher``. Observatory is the only scoring voucher.

All vouchers cost $10 in 1.0.1.
"""

from __future__ import annotations

from ...registry import CONSUMABLES, ConsumableKind, VoucherDef, register_voucher

# ---------------------------------------------------------------------------
# Shop size and prices
# ---------------------------------------------------------------------------


@register_voucher
class Overstock(VoucherDef):
    key = "v_overstock"
    name = "Overstock"

    def apply(self, run):
        run.shop_slots += 1


@register_voucher
class OverstockPlus(VoucherDef):
    key = "v_overstock_plus"
    name = "Overstock Plus"
    requires = "v_overstock"

    def apply(self, run):
        run.shop_slots += 1


@register_voucher
class ClearanceSale(VoucherDef):
    key = "v_clearance_sale"
    name = "Clearance Sale"

    def apply(self, run):
        run.discount = max(run.discount, 0.25)


@register_voucher
class Liquidation(VoucherDef):
    key = "v_liquidation"
    name = "Liquidation"
    requires = "v_clearance_sale"

    def apply(self, run):
        run.discount = max(run.discount, 0.5)


@register_voucher
class RerollSurplus(VoucherDef):
    key = "v_reroll_surplus"
    name = "Reroll Surplus"

    def apply(self, run):
        _discount_rerolls(run, 2)


@register_voucher
class RerollGlut(VoucherDef):
    key = "v_reroll_glut"
    name = "Reroll Glut"
    requires = "v_reroll_surplus"

    def apply(self, run):
        _discount_rerolls(run, 2)


def _discount_rerolls(run, amount: int) -> None:
    """Future shops start ``amount`` cheaper; an open shop's next reroll drops
    right away (the shop never recomputes ``reroll_cost`` from the base)."""
    run.reroll_discount += amount
    if run.shop is not None:
        run.shop.reroll_cost = max(0, run.shop.reroll_cost - amount)


# ---------------------------------------------------------------------------
# Shop odds
# ---------------------------------------------------------------------------


@register_voucher
class Hone(VoucherDef):
    key = "v_hone"
    name = "Hone"

    def apply(self, run):
        run.edition_rate = max(run.edition_rate, 2.0)


@register_voucher
class GlowUp(VoucherDef):
    key = "v_glow_up"
    name = "Glow Up"
    requires = "v_hone"

    def apply(self, run):
        run.edition_rate = max(run.edition_rate, 4.0)


@register_voucher
class TarotMerchant(VoucherDef):
    key = "v_tarot_merchant"
    name = "Tarot Merchant"

    def apply(self, run):
        # RULE-UNSURE: shown as "2X"; the game sets the weight 4 -> 9.6.
        run.tarot_rate = max(run.tarot_rate, 9.6)


@register_voucher
class TarotTycoon(VoucherDef):
    key = "v_tarot_tycoon"
    name = "Tarot Tycoon"
    requires = "v_tarot_merchant"

    def apply(self, run):
        # RULE-UNSURE: shown as "4X"; the game sets the weight to 32.
        run.tarot_rate = max(run.tarot_rate, 32.0)


@register_voucher
class PlanetMerchant(VoucherDef):
    key = "v_planet_merchant"
    name = "Planet Merchant"

    def apply(self, run):
        # RULE-UNSURE: shown as "2X"; the game sets the weight 4 -> 9.6.
        run.planet_rate = max(run.planet_rate, 9.6)


@register_voucher
class PlanetTycoon(VoucherDef):
    key = "v_planet_tycoon"
    name = "Planet Tycoon"
    requires = "v_planet_merchant"

    def apply(self, run):
        # RULE-UNSURE: shown as "4X"; the game sets the weight to 32.
        run.planet_rate = max(run.planet_rate, 32.0)


@register_voucher
class MagicTrick(VoucherDef):
    key = "v_magic_trick"
    name = "Magic Trick"

    def apply(self, run):
        run.playing_card_rate = max(run.playing_card_rate, 4.0)


@register_voucher
class Illusion(VoucherDef):
    key = "v_illusion"
    name = "Illusion"
    requires = "v_magic_trick"

    def apply(self, run):
        run.playing_card_editions = True


# ---------------------------------------------------------------------------
# Consumables and packs
# ---------------------------------------------------------------------------


@register_voucher
class CrystalBall(VoucherDef):
    key = "v_crystal_ball"
    name = "Crystal Ball"

    def apply(self, run):
        run.base_consumable_slots += 1


@register_voucher
class OmenGlobe(VoucherDef):
    """Spectral cards may appear in Arcana Packs (the shop checks has_voucher)."""

    key = "v_omen_globe"
    name = "Omen Globe"
    requires = "v_crystal_ball"


@register_voucher
class Telescope(VoucherDef):
    """Celestial Packs always contain the most played hand's planet (the shop
    checks has_voucher)."""

    key = "v_telescope"
    name = "Telescope"


@register_voucher
class Observatory(VoucherDef):
    key = "v_observatory"
    name = "Observatory"
    requires = "v_telescope"

    def score_main(self, ctx):
        # RULE-UNSURE: the game applies this after the jokers; SPEC step 6
        # runs voucher score_main before them.
        for cons in ctx.run.consumables:
            d = CONSUMABLES.get(cons.key)
            if d is not None and d.kind is ConsumableKind.PLANET and d.hand_type is ctx.hand:
                ctx.x_mult(1.5, f"{self.name} ({d.name})")


# ---------------------------------------------------------------------------
# Hands, discards, hand size, slots
# ---------------------------------------------------------------------------


@register_voucher
class Grabber(VoucherDef):
    key = "v_grabber"
    name = "Grabber"

    def apply(self, run):
        run.base_hands += 1


@register_voucher
class NachoTong(VoucherDef):
    key = "v_nacho_tong"
    name = "Nacho Tong"
    requires = "v_grabber"

    def apply(self, run):
        run.base_hands += 1


@register_voucher
class Wasteful(VoucherDef):
    key = "v_wasteful"
    name = "Wasteful"

    def apply(self, run):
        run.base_discards += 1


@register_voucher
class Recyclomancy(VoucherDef):
    key = "v_recyclomancy"
    name = "Recyclomancy"
    requires = "v_wasteful"

    def apply(self, run):
        run.base_discards += 1


@register_voucher
class PaintBrush(VoucherDef):
    key = "v_paint_brush"
    name = "Paint Brush"

    def apply(self, run):
        run.base_hand_size += 1


@register_voucher
class Palette(VoucherDef):
    key = "v_palette"
    name = "Palette"
    requires = "v_paint_brush"

    def apply(self, run):
        run.base_hand_size += 1


@register_voucher
class Blank(VoucherDef):
    """Does nothing."""

    key = "v_blank"
    name = "Blank"


@register_voucher
class Antimatter(VoucherDef):
    key = "v_antimatter"
    name = "Antimatter"
    requires = "v_blank"

    def apply(self, run):
        run.base_joker_slots += 1


# ---------------------------------------------------------------------------
# Economy
# ---------------------------------------------------------------------------


@register_voucher
class SeedMoney(VoucherDef):
    key = "v_seed_money"
    name = "Seed Money"

    def apply(self, run):
        run.interest_cap = max(run.interest_cap, 50)


@register_voucher
class MoneyTree(VoucherDef):
    key = "v_money_tree"
    name = "Money Tree"
    requires = "v_seed_money"

    def apply(self, run):
        run.interest_cap = max(run.interest_cap, 100)


# ---------------------------------------------------------------------------
# Antes and blinds
# ---------------------------------------------------------------------------


@register_voucher
class Hieroglyph(VoucherDef):
    key = "v_hieroglyph"
    name = "Hieroglyph"

    def apply(self, run):
        # No floor on the ante: buying it in ante 1 gives ante 0 (wiki).
        run.ante -= 1
        # RULE-UNSURE: the wiki says it cannot take hands per round below 1;
        # we floor the base value at 1.
        run.base_hands = max(1, run.base_hands - 1)


@register_voucher
class Petroglyph(VoucherDef):
    key = "v_petroglyph"
    name = "Petroglyph"
    requires = "v_hieroglyph"

    def apply(self, run):
        run.ante -= 1
        run.base_discards = max(0, run.base_discards - 1)


@register_voucher
class DirectorsCut(VoucherDef):
    key = "v_directors_cut"
    name = "Director's Cut"

    def apply(self, run):
        if run.boss_rerolls >= 0:
            run.boss_rerolls = max(run.boss_rerolls, 1)


@register_voucher
class Retcon(VoucherDef):
    key = "v_retcon"
    name = "Retcon"
    requires = "v_directors_cut"

    def apply(self, run):
        run.boss_rerolls = -1  # unlimited
