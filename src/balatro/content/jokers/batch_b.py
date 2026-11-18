"""Jokers 51-100 (lane jokers_b). Values follow Balatro 1.0.1.

Baron is in ``examples.py``. Every other joker from the SPEC list is here, in
list order. Scaling values are stored in ``inst.state`` and rounded to two
decimals so repeated float additions do not drift.
"""

from __future__ import annotations

from ... import pools
from ...blinds import blind_target
from ...cards import Enhancement, Rank, Suit
from ...hands import HAND_ORDER, SECRET_HANDS, HandType
from ...registry import TAGS, ConsumableKind, JokerDef, Rarity, register_joker


def _create_consumable(run, kind: ConsumableKind, stream: str) -> None:
    """Create a random consumable of ``kind`` if there is room ("must have room")."""
    if len(run.consumables) >= run.consumable_slots:
        return
    key = pools.random_consumable_key(run, kind, stream)
    if key is not None:
        run.add_consumable(key)


def _is_face_outside_scoring(run, card) -> bool:
    """Face test for run events (discards): debuffed cards are not faces, as in the game."""
    return not card.debuffed and card.is_face("pareidolia" in run.flag_set())


@register_joker
class DNA(JokerDef):
    key = "j_dna"
    name = "DNA"
    rarity = Rarity.RARE
    cost = 8

    def before(self, ctx, inst):
        if ctx.is_first_hand and len(ctx.played) == 1:
            # Copy now, before Hiker / Midas Mask change the original this hand.
            dup = ctx.played[0].copy()
            ctx.defer(lambda run: run.add_cards_to_deck([dup], to_hand=run.round is not None))


@register_joker
class Splash(JokerDef):
    key = "j_splash"
    name = "Splash"
    rarity = Rarity.COMMON
    cost = 3
    blueprint_compatible = False
    flags = frozenset({"splash"})


@register_joker
class BlueJoker(JokerDef):
    key = "j_blue_joker"
    name = "Blue Joker"
    rarity = Rarity.COMMON
    cost = 5

    def main(self, ctx, inst):
        r = ctx.run.round
        remaining = len(r.draw_pile) if r is not None else len(ctx.run.deck)
        if remaining:
            ctx.add_chips(2 * remaining, self.name)


@register_joker
class SixthSense(JokerDef):
    key = "j_sixth_sense"
    name = "Sixth Sense"
    rarity = Rarity.UNCOMMON
    cost = 6
    blueprint_compatible = False

    def after(self, ctx, inst):
        # Works even when the 6 is debuffed; blocked hands never reach ``after``.
        if not (ctx.is_first_hand and len(ctx.played) == 1):
            return
        card = ctx.played[0]
        if card.is_stone or card.rank is not Rank.SIX:
            return
        if any(c.uid == card.uid for c in ctx.destroyed):
            return  # another Sixth Sense already took it
        ctx.destroy(card)
        ctx.defer(lambda run: _create_consumable(run, ConsumableKind.SPECTRAL, "sixth_sense"))


@register_joker
class Constellation(JokerDef):
    key = "j_constellation"
    name = "Constellation"
    rarity = Rarity.UNCOMMON
    cost = 6
    perishable_compatible = False

    def init_state(self):
        return {"xmult": 1.0}

    def consumable_used(self, run, inst, cons=None, **kw):
        if cons is not None and cons.defn.kind is ConsumableKind.PLANET:
            inst.state["xmult"] = round(inst.state["xmult"] + 0.1, 2)

    def main(self, ctx, inst):
        if inst.state["xmult"] > 1:
            ctx.x_mult(inst.state["xmult"], self.name)


@register_joker
class Hiker(JokerDef):
    key = "j_hiker"
    name = "Hiker"
    rarity = Rarity.UNCOMMON
    cost = 5

    def card_scored(self, ctx, inst, card):
        # A card change, not joker state, so a Blueprint copy also adds +5.
        card.perma_bonus += 5


@register_joker
class FacelessJoker(JokerDef):
    key = "j_faceless_joker"
    name = "Faceless Joker"
    rarity = Rarity.COMMON
    cost = 4

    def discard(self, run, inst, cards=(), **kw):
        # RULE-UNSURE: debuffed face cards do not count (game is_face() skips debuffed cards).
        if sum(1 for c in cards if _is_face_outside_scoring(run, c)) >= 3:
            run.earn(5)


@register_joker
class GreenJoker(JokerDef):
    key = "j_green_joker"
    name = "Green Joker"
    rarity = Rarity.COMMON
    cost = 4
    perishable_compatible = False

    def init_state(self):
        return {"mult": 0}

    def before(self, ctx, inst):
        if not ctx.copying:
            inst.state["mult"] += 1

    def discard(self, run, inst, **kw):
        inst.state["mult"] = max(0, inst.state["mult"] - 1)

    def main(self, ctx, inst):
        if inst.state["mult"]:
            ctx.add_mult(inst.state["mult"], self.name)


@register_joker
class Superposition(JokerDef):
    key = "j_superposition"
    name = "Superposition"
    rarity = Rarity.COMMON
    cost = 4

    def main(self, ctx, inst):
        has_ace = any(not c.is_stone and c.rank is Rank.ACE for c in ctx.scoring)
        if has_ace and ctx.contains(HandType.STRAIGHT):
            ctx.defer(lambda run: _create_consumable(run, ConsumableKind.TAROT, "superposition"))


def _visible_hands(run) -> list[HandType]:
    """Hands shown in the run's hand list: secret hands appear once played."""
    return [h for h in HAND_ORDER if h not in SECRET_HANDS or run.hand_play_counts[h] > 0]


@register_joker
class ToDoList(JokerDef):
    key = "j_to_do_list"
    name = "To Do List"
    rarity = Rarity.COMMON
    cost = 4

    def init_state(self):
        return {"hand": HandType.HIGH_CARD.value}

    def _reroll(self, run, inst):
        # RULE-UNSURE: picks from visible hands (secret hands only once played),
        # never repeating the current target.
        options = [h for h in _visible_hands(run) if h.value != inst.state["hand"]]
        inst.state["hand"] = run.rng.choice("to_do_list", options).value

    def added(self, run, inst):
        self._reroll(run, inst)

    def round_end(self, run, inst, **kw):
        self._reroll(run, inst)

    def before(self, ctx, inst):
        if ctx.hand.value == inst.state["hand"]:
            ctx.add_money(4, self.name)


@register_joker
class Cavendish(JokerDef):
    key = "j_cavendish"
    name = "Cavendish"
    rarity = Rarity.COMMON
    cost = 4
    eternal_compatible = False

    def in_pool(self, run):
        return bool(run.flags.get("gros_michel_extinct"))

    def main(self, ctx, inst):
        ctx.x_mult(3, self.name)

    def round_end(self, run, inst, **kw):
        if run.chance("cavendish", 1, 1000):
            run.remove_joker(inst)


@register_joker
class CardSharp(JokerDef):
    key = "j_card_sharp"
    name = "Card Sharp"
    rarity = Rarity.UNCOMMON
    cost = 6

    def main(self, ctx, inst):
        r = ctx.run.round
        # hand_types_played gets this hand appended only after scoring.
        if r is not None and ctx.hand in r.hand_types_played:
            ctx.x_mult(3, self.name)


@register_joker
class RedCard(JokerDef):
    key = "j_red_card"
    name = "Red Card"
    rarity = Rarity.COMMON
    cost = 5
    perishable_compatible = False

    def init_state(self):
        return {"mult": 0}

    def pack_skipped(self, run, inst, **kw):
        inst.state["mult"] += 3

    def main(self, ctx, inst):
        if inst.state["mult"]:
            ctx.add_mult(inst.state["mult"], self.name)


@register_joker
class Madness(JokerDef):
    key = "j_madness"
    name = "Madness"
    rarity = Rarity.UNCOMMON
    cost = 7
    perishable_compatible = False

    def init_state(self):
        return {"xmult": 1.0}

    def blind_selected(self, run, inst, blind=None, **kw):
        if blind is None or blind.kind == "boss":
            return
        inst.state["xmult"] = round(inst.state["xmult"] + 0.5, 2)
        victims = [j for j in run.jokers if j is not inst and not j.eternal]
        if victims:
            run.remove_joker(run.rng.choice("madness", victims))

    def main(self, ctx, inst):
        if inst.state["xmult"] > 1:
            ctx.x_mult(inst.state["xmult"], self.name)


@register_joker
class SquareJoker(JokerDef):
    key = "j_square_joker"
    name = "Square Joker"
    rarity = Rarity.COMMON
    cost = 4
    perishable_compatible = False

    def init_state(self):
        return {"chips": 0}

    def before(self, ctx, inst):
        if not ctx.copying and len(ctx.played) == 4:
            inst.state["chips"] += 4

    def main(self, ctx, inst):
        if inst.state["chips"]:
            ctx.add_chips(inst.state["chips"], self.name)


@register_joker
class Seance(JokerDef):
    key = "j_seance"
    name = "Séance"
    rarity = Rarity.UNCOMMON
    cost = 6

    def main(self, ctx, inst):
        # RULE-UNSURE: triggers when the hand *contains* a Straight Flush (game code
        # checks poker_hands['Straight Flush']), so a Royal Flush counts too.
        if ctx.contains(HandType.STRAIGHT_FLUSH):
            ctx.defer(lambda run: _create_consumable(run, ConsumableKind.SPECTRAL, "seance"))


@register_joker
class RiffRaff(JokerDef):
    key = "j_riff_raff"
    name = "Riff-Raff"
    rarity = Rarity.COMMON
    cost = 6

    def blind_selected(self, run, inst, **kw):
        room = min(2, run.joker_slots - len(run.jokers))
        for _ in range(room):
            key = pools.random_joker_key(run, Rarity.COMMON, "riff_raff")
            if key is None:
                break
            run.add_joker(key)


@register_joker
class Vampire(JokerDef):
    key = "j_vampire"
    name = "Vampire"
    rarity = Rarity.UNCOMMON
    cost = 7
    perishable_compatible = False

    def init_state(self):
        return {"xmult": 1.0}

    def before(self, ctx, inst):
        if ctx.copying:
            return
        drained = [c for c in ctx.scoring if c.enhancement is not None and not c.debuffed]
        for c in drained:
            c.enhancement = None
        if drained:
            inst.state["xmult"] = round(inst.state["xmult"] + 0.1 * len(drained), 2)

    def main(self, ctx, inst):
        if inst.state["xmult"] > 1:
            ctx.x_mult(inst.state["xmult"], self.name)


@register_joker
class Shortcut(JokerDef):
    key = "j_shortcut"
    name = "Shortcut"
    rarity = Rarity.UNCOMMON
    cost = 7
    blueprint_compatible = False
    flags = frozenset({"shortcut"})


@register_joker
class Hologram(JokerDef):
    key = "j_hologram"
    name = "Hologram"
    rarity = Rarity.UNCOMMON
    cost = 7
    perishable_compatible = False

    def init_state(self):
        return {"xmult": 1.0}

    def cards_added(self, run, inst, cards=(), **kw):
        if cards:
            inst.state["xmult"] = round(inst.state["xmult"] + 0.25 * len(cards), 2)

    def main(self, ctx, inst):
        if inst.state["xmult"] > 1:
            ctx.x_mult(inst.state["xmult"], self.name)


@register_joker
class Vagabond(JokerDef):
    key = "j_vagabond"
    name = "Vagabond"
    rarity = Rarity.RARE
    cost = 8

    def main(self, ctx, inst):
        if ctx.current_money <= 4:
            ctx.defer(lambda run: _create_consumable(run, ConsumableKind.TAROT, "vagabond"))


@register_joker
class Cloud9(JokerDef):
    key = "j_cloud_9"
    name = "Cloud 9"
    rarity = Rarity.UNCOMMON
    cost = 7
    blueprint_compatible = False

    def end_of_round_money(self, run, inst):
        return sum(1 for c in run.deck if not c.is_stone and c.rank is Rank.NINE)


@register_joker
class Rocket(JokerDef):
    key = "j_rocket"
    name = "Rocket"
    rarity = Rarity.UNCOMMON
    cost = 6
    blueprint_compatible = False
    perishable_compatible = False

    def init_state(self):
        return {"dollars": 1}

    def round_end(self, run, inst, boss=False, **kw):
        # round_end fires before cash-out, so the boss round already pays the raise.
        if boss:
            inst.state["dollars"] += 2

    def end_of_round_money(self, run, inst):
        return inst.state["dollars"]


@register_joker
class Obelisk(JokerDef):
    key = "j_obelisk"
    name = "Obelisk"
    rarity = Rarity.RARE
    cost = 8
    perishable_compatible = False

    def init_state(self):
        return {"xmult": 1.0}

    def before(self, ctx, inst):
        if ctx.copying:
            return
        counts = dict(ctx.run.hand_play_counts)
        if ctx.dry_run:
            # The engine counts the hand before real scoring; dry runs skip that.
            counts[ctx.hand] += 1
        mine = counts[ctx.hand]
        if all(n < mine for h, n in counts.items() if h is not ctx.hand):
            inst.state["xmult"] = 1.0
        else:
            inst.state["xmult"] = round(inst.state["xmult"] + 0.2, 2)

    def main(self, ctx, inst):
        if inst.state["xmult"] > 1:
            ctx.x_mult(inst.state["xmult"], self.name)


@register_joker
class MidasMask(JokerDef):
    key = "j_midas_mask"
    name = "Midas Mask"
    rarity = Rarity.UNCOMMON
    cost = 7
    blueprint_compatible = False

    def before(self, ctx, inst):
        if ctx.copying:
            return
        for c in ctx.scoring:
            if not c.debuffed and ctx.is_face(c):
                c.enhancement = Enhancement.GOLD


@register_joker
class Luchador(JokerDef):
    key = "j_luchador"
    name = "Luchador"
    rarity = Rarity.UNCOMMON
    cost = 5
    eternal_compatible = False

    def sold(self, run, inst, **kw):
        r = run.round
        if r is None or r.blind.kind != "boss" or not r.boss_active:
            return
        boss = r.blind.boss
        r.boss_active = False
        if boss is not None:
            # RULE-UNSURE: a disabled boss falls back to the standard 2x boss size
            # (The Wall, Violet Vessel), per the wiki.
            if boss.size != 2.0:
                r.target = blind_target(run.ante, 2.0, run.scaling, run.blind_size_mult)
            # RULE-UNSURE: undoing round setup (The Needle, The Manacle, ...) needs a
            # boss hook; core has none yet, so call ``on_disable`` if a boss defines it.
            undo = getattr(boss, "on_disable", None)
            if undo is not None:
                undo(run)
        for c in r.hand + r.draw_pile + r.discard_pile:
            c.debuffed = False
            c.face_down = False


@register_joker
class Photograph(JokerDef):
    key = "j_photograph"
    name = "Photograph"
    rarity = Rarity.COMMON
    cost = 5

    def card_scored(self, ctx, inst, card):
        first = next((c for c in ctx.scoring if not c.debuffed and ctx.is_face(c)), None)
        if first is not None and first.uid == card.uid:
            ctx.x_mult(2, self.name)


@register_joker
class GiftCard(JokerDef):
    key = "j_gift_card"
    name = "Gift Card"
    rarity = Rarity.UNCOMMON
    cost = 6
    blueprint_compatible = False

    def round_end(self, run, inst, **kw):
        for j in run.jokers:
            j.extra_sell_value += 1
        for c in run.consumables:
            # ConsumableInstance has no sell-value field yet (see lane handoff, Core
            # requests); keep the bonus on the instance so core can read it.
            c.extra_sell_value = getattr(c, "extra_sell_value", 0) + 1


@register_joker
class TurtleBean(JokerDef):
    key = "j_turtle_bean"
    name = "Turtle Bean"
    rarity = Rarity.UNCOMMON
    cost = 6
    blueprint_compatible = False
    eternal_compatible = False

    def init_state(self):
        return {"hand_size": 5}

    def hand_size_delta(self, run, inst):
        return inst.state["hand_size"]

    def round_end(self, run, inst, **kw):
        inst.state["hand_size"] -= 1
        if inst.state["hand_size"] <= 0:
            run.remove_joker(inst)


@register_joker
class Erosion(JokerDef):
    key = "j_erosion"
    name = "Erosion"
    rarity = Rarity.UNCOMMON
    cost = 6

    def main(self, ctx, inst):
        # RULE-UNSURE: core does not record the deck's starting size yet (see Core
        # requests); read ``starting_deck_size`` if set, else assume 52.
        start = ctx.run.flags.get("starting_deck_size", 52)
        missing = start - len(ctx.run.deck)
        if missing > 0:
            ctx.add_mult(4 * missing, self.name)


@register_joker
class ReservedParking(JokerDef):
    key = "j_reserved_parking"
    name = "Reserved Parking"
    rarity = Rarity.COMMON
    cost = 6

    def card_held(self, ctx, inst, card):
        if ctx.is_face(card) and ctx.chance("reserved_parking", 1, 2):
            ctx.add_money(1, self.name)


@register_joker
class MailInRebate(JokerDef):
    key = "j_mail_in_rebate"
    name = "Mail-In Rebate"
    rarity = Rarity.COMMON
    cost = 4

    def init_state(self):
        return {"rank": int(Rank.ACE)}

    def _reroll(self, run, inst):
        # A random non-Stone card of the deck, so common ranks come up more often.
        pool = [c for c in run.deck if not c.is_stone]
        inst.state["rank"] = int(run.rng.choice("mail_in_rebate", pool).rank) if pool else int(Rank.ACE)

    def added(self, run, inst):
        self._reroll(run, inst)

    def round_end(self, run, inst, **kw):
        self._reroll(run, inst)

    def discard(self, run, inst, cards=(), **kw):
        n = sum(1 for c in cards if not c.debuffed and not c.is_stone and int(c.rank) == inst.state["rank"])
        if n:
            run.earn(5 * n)


@register_joker
class ToTheMoon(JokerDef):
    key = "j_to_the_moon"
    name = "To the Moon"
    rarity = Rarity.UNCOMMON
    cost = 5
    blueprint_compatible = False

    def end_of_round_money(self, run, inst):
        # One extra interest step: $1 per $5 held, up to the interest cap.
        if run.no_interest:
            return 0
        return min(max(run.money, 0), run.interest_cap) // 5


@register_joker
class Hallucination(JokerDef):
    key = "j_hallucination"
    name = "Hallucination"
    rarity = Rarity.COMMON
    cost = 4

    def pack_opened(self, run, inst, **kw):
        if run.chance("hallucination", 1, 2):
            _create_consumable(run, ConsumableKind.TAROT, "hallucination_tarot")


@register_joker
class FortuneTeller(JokerDef):
    key = "j_fortune_teller"
    name = "Fortune Teller"
    rarity = Rarity.COMMON
    cost = 6

    def main(self, ctx, inst):
        used = ctx.run.flags.get("consumables_used", {}).get(ConsumableKind.TAROT.value, 0)
        if used:
            ctx.add_mult(used, self.name)


@register_joker
class Juggler(JokerDef):
    key = "j_juggler"
    name = "Juggler"
    rarity = Rarity.COMMON
    cost = 4
    blueprint_compatible = False

    def hand_size_delta(self, run, inst):
        return 1


@register_joker
class Drunkard(JokerDef):
    key = "j_drunkard"
    name = "Drunkard"
    rarity = Rarity.COMMON
    cost = 4
    blueprint_compatible = False

    def discards_delta(self, run, inst):
        return 1


@register_joker
class StoneJoker(JokerDef):
    key = "j_stone_joker"
    name = "Stone Joker"
    rarity = Rarity.UNCOMMON
    cost = 6

    def in_pool(self, run):
        return any(c.is_stone for c in run.deck)

    def main(self, ctx, inst):
        n = sum(1 for c in ctx.run.deck if c.is_stone)
        if n:
            ctx.add_chips(25 * n, self.name)


@register_joker
class GoldenJoker(JokerDef):
    key = "j_golden_joker"
    name = "Golden Joker"
    rarity = Rarity.COMMON
    cost = 6
    blueprint_compatible = False

    def end_of_round_money(self, run, inst):
        return 4


@register_joker
class LuckyCat(JokerDef):
    key = "j_lucky_cat"
    name = "Lucky Cat"
    rarity = Rarity.UNCOMMON
    cost = 6
    perishable_compatible = False

    def init_state(self):
        return {"xmult": 1.0}

    def in_pool(self, run):
        return any(c.enhancement is Enhancement.LUCKY for c in run.deck)

    def card_scored(self, ctx, inst, card):
        # A card hitting both the mult and the money roll counts once.
        if not ctx.copying and ctx.lucky_triggered:
            inst.state["xmult"] = round(inst.state["xmult"] + 0.25, 2)

    def main(self, ctx, inst):
        if inst.state["xmult"] > 1:
            ctx.x_mult(inst.state["xmult"], self.name)


@register_joker
class BaseballCard(JokerDef):
    key = "j_baseball_card"
    name = "Baseball Card"
    rarity = Rarity.RARE
    cost = 8

    def other_joker(self, ctx, inst, other):
        if other.defn.rarity is Rarity.UNCOMMON:
            ctx.x_mult(1.5, self.name)


@register_joker
class Bull(JokerDef):
    key = "j_bull"
    name = "Bull"
    rarity = Rarity.UNCOMMON
    cost = 6

    def main(self, ctx, inst):
        if ctx.current_money > 0:
            ctx.add_chips(2 * ctx.current_money, self.name)


@register_joker
class DietCola(JokerDef):
    key = "j_diet_cola"
    name = "Diet Cola"
    rarity = Rarity.UNCOMMON
    cost = 6
    eternal_compatible = False

    def sold(self, run, inst, **kw):
        if "tag_double" in TAGS:
            from ...engine import add_tag

            add_tag(run, "tag_double")


@register_joker
class TradingCard(JokerDef):
    key = "j_trading_card"
    name = "Trading Card"
    rarity = Rarity.UNCOMMON
    cost = 6
    blueprint_compatible = False

    def discard(self, run, inst, cards=(), first=False, **kw):
        if first and len(cards) == 1:
            run.destroy_cards(list(cards))
            run.earn(3)


@register_joker
class FlashCard(JokerDef):
    key = "j_flash_card"
    name = "Flash Card"
    rarity = Rarity.UNCOMMON
    cost = 5
    perishable_compatible = False

    def init_state(self):
        return {"mult": 0}

    def shop_reroll(self, run, inst, **kw):
        inst.state["mult"] += 2

    def main(self, ctx, inst):
        if inst.state["mult"]:
            ctx.add_mult(inst.state["mult"], self.name)


@register_joker
class Popcorn(JokerDef):
    key = "j_popcorn"
    name = "Popcorn"
    rarity = Rarity.COMMON
    cost = 5
    eternal_compatible = False

    def init_state(self):
        return {"mult": 20}

    def round_end(self, run, inst, **kw):
        inst.state["mult"] -= 4
        if inst.state["mult"] <= 0:
            run.remove_joker(inst)

    def main(self, ctx, inst):
        ctx.add_mult(inst.state["mult"], self.name)


@register_joker
class SpareTrousers(JokerDef):
    key = "j_spare_trousers"
    name = "Spare Trousers"
    rarity = Rarity.UNCOMMON
    cost = 6
    perishable_compatible = False

    def init_state(self):
        return {"mult": 0}

    def before(self, ctx, inst):
        if not ctx.copying and ctx.contains(HandType.TWO_PAIR):
            inst.state["mult"] += 2

    def main(self, ctx, inst):
        if inst.state["mult"]:
            ctx.add_mult(inst.state["mult"], self.name)


@register_joker
class AncientJoker(JokerDef):
    key = "j_ancient_joker"
    name = "Ancient Joker"
    rarity = Rarity.RARE
    cost = 8

    def init_state(self):
        return {"suit": Suit.SPADES.value}

    def _reroll(self, run, inst):
        options = [s for s in Suit if s.value != inst.state["suit"]]
        inst.state["suit"] = run.rng.choice("ancient_joker", options).value

    def added(self, run, inst):
        self._reroll(run, inst)

    def round_end(self, run, inst, **kw):
        self._reroll(run, inst)

    def card_scored(self, ctx, inst, card):
        if ctx.is_suit(card, Suit(inst.state["suit"])):
            ctx.x_mult(1.5, self.name)


@register_joker
class Ramen(JokerDef):
    key = "j_ramen"
    name = "Ramen"
    rarity = Rarity.UNCOMMON
    cost = 6
    eternal_compatible = False

    def init_state(self):
        return {"xmult": 2.0}

    def discard(self, run, inst, cards=(), **kw):
        inst.state["xmult"] = round(inst.state["xmult"] - 0.01 * len(cards), 2)
        if inst.state["xmult"] <= 1:
            run.remove_joker(inst)

    def main(self, ctx, inst):
        ctx.x_mult(inst.state["xmult"], self.name)
