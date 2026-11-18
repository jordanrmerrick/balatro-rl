"""Jokers 101-150 (lane jokers_c): copy jokers, legendaries and friends.

Values follow Balatro 1.0.1 (fan wiki infoboxes). Uncertain readings are
marked ``# RULE-UNSURE:`` and listed in docs/lanes/jokers_c.md.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

from ... import pools
from ...cards import Card, Edition, Enhancement, Rank, Seal, Suit
from ...hands import HandType, evaluate_hand
from ...registry import ConsumableKind, JokerDef, Rarity, register_joker

if TYPE_CHECKING:  # pragma: no cover
    from ...state import JokerInstance, Run


def _rank_is(card: Card, *ranks: Rank) -> bool:
    return not card.is_stone and card.rank in ranks


def _random_deck_card(run: Run, stream: str) -> Card | None:
    """A random non-Stone card of the full deck (Castle, The Idol targets)."""
    pool = [c for c in run.deck if not c.is_stone]
    return run.rng.choice(stream, pool) if pool else None


# ---------------------------------------------------------------------------
# Copy jokers: Blueprint and Brainstorm
# ---------------------------------------------------------------------------

# Run events a copy joker forwards, and the joker keys whose effect for that
# event the game lets Blueprint/Brainstorm copy. Other run-event effects are
# end-of-round, destruction or scaling effects the game never copies (e.g.
# Ceremonial Dagger and Madness destroying jokers on blind select).
# RULE-UNSURE: this allowlist is our reading of which run-event effects the
# game copies; scoring hooks are always copied for compatible jokers.
COPYABLE_RUN_EVENTS: dict[str, frozenset[str]] = {
    "blind_selected": frozenset({"j_cartomancer", "j_marble_joker", "j_riff_raff", "j_burglar"}),
    "round_start": frozenset({"j_certificate"}),
    "discard": frozenset({"j_burnt_joker", "j_faceless_joker", "j_mail_in_rebate"}),
    "hand_played": frozenset({"j_matador"}),
    "pack_opened": frozenset({"j_hallucination"}),
    "shop_exit": frozenset({"j_perkeo"}),
}


class _CopyJoker(JokerDef):
    """Shared behavior of Blueprint and Brainstorm."""

    rarity = Rarity.RARE
    cost = 10

    def next_in_chain(
        self, jokers: list[JokerInstance], inst: JokerInstance
    ) -> JokerInstance | None:
        raise NotImplementedError

    # --- scoring hooks: run the target's hook inside ctx.copy_scope ----------
    def before(self, ctx, inst):
        t = copy_target(ctx.jokers, inst)
        if t is not None:
            with ctx.copy_scope(inst):
                t.defn.before(ctx, t)

    def repetitions_scored(self, ctx, inst, card):
        t = copy_target(ctx.jokers, inst)
        if t is None:
            return 0
        with ctx.copy_scope(inst):
            return t.defn.repetitions_scored(ctx, t, card)

    def card_scored(self, ctx, inst, card):
        t = copy_target(ctx.jokers, inst)
        if t is not None:
            with ctx.copy_scope(inst):
                t.defn.card_scored(ctx, t, card)

    def repetitions_held(self, ctx, inst, card):
        t = copy_target(ctx.jokers, inst)
        if t is None:
            return 0
        with ctx.copy_scope(inst):
            return t.defn.repetitions_held(ctx, t, card)

    def card_held(self, ctx, inst, card):
        t = copy_target(ctx.jokers, inst)
        if t is not None:
            with ctx.copy_scope(inst):
                t.defn.card_held(ctx, t, card)

    def main(self, ctx, inst):
        t = copy_target(ctx.jokers, inst)
        if t is not None:
            with ctx.copy_scope(inst):
                t.defn.main(ctx, t)

    def other_joker(self, ctx, inst, other):
        t = copy_target(ctx.jokers, inst)
        if t is not None:
            with ctx.copy_scope(inst):
                t.defn.other_joker(ctx, t, other)

    def after(self, ctx, inst):
        t = copy_target(ctx.jokers, inst)
        if t is not None:
            with ctx.copy_scope(inst):
                t.defn.after(ctx, t)


def copy_target(jokers: list[JokerInstance], inst: JokerInstance) -> JokerInstance | None:
    """The joker a Blueprint/Brainstorm ``inst`` copies, following chains of
    copy jokers. None if the chain loops, ends, hits a debuffed joker, or ends
    on a joker that is not blueprint-compatible."""
    seen = {inst.uid}
    cur = inst
    while True:
        nxt = cur.defn.next_in_chain(jokers, cur)  # type: ignore[attr-defined]
        if nxt is None or nxt.uid in seen or nxt.debuffed:
            return None
        if isinstance(nxt.defn, _CopyJoker):
            seen.add(nxt.uid)
            cur = nxt
            continue
        return nxt if nxt.defn.blueprint_compatible else None


def _forward_run_event(event: str):
    allowed = COPYABLE_RUN_EVENTS[event]

    def hook(self, run, inst, **kw):
        t = copy_target(run.jokers, inst)
        if t is None or t.key not in allowed:
            return
        fn = getattr(t.defn, event, None)
        if fn is None:
            return
        # The copy acts on a detached twin so the target's state never changes
        # (copies do not scale) while run effects (cards, money) still apply.
        twin = copy.copy(t)
        twin.state = copy.deepcopy(t.state)
        fn(run, twin, **kw)

    hook.__name__ = event
    return hook


for _event in COPYABLE_RUN_EVENTS:
    setattr(_CopyJoker, _event, _forward_run_event(_event))


def _index_of(jokers: list[JokerInstance], inst: JokerInstance) -> int:
    for i, j in enumerate(jokers):
        if j is inst:
            return i
    return -1


@register_joker
class Blueprint(_CopyJoker):
    key = "j_blueprint"
    name = "Blueprint"

    def next_in_chain(self, jokers, inst):
        i = _index_of(jokers, inst)
        return jokers[i + 1] if 0 <= i < len(jokers) - 1 else None


@register_joker
class Brainstorm(_CopyJoker):
    key = "j_brainstorm"
    name = "Brainstorm"

    def next_in_chain(self, jokers, inst):
        return jokers[0] if jokers else None


# ---------------------------------------------------------------------------
# Per-card scoring jokers
# ---------------------------------------------------------------------------


@register_joker
class WalkieTalkie(JokerDef):
    key = "j_walkie_talkie"
    name = "Walkie Talkie"
    rarity = Rarity.COMMON
    cost = 4

    def card_scored(self, ctx, inst, card):
        if _rank_is(card, Rank.TEN, Rank.FOUR):
            ctx.add_chips(10, self.name)
            ctx.add_mult(4, self.name)


@register_joker
class SmileyFace(JokerDef):
    key = "j_smiley_face"
    name = "Smiley Face"
    rarity = Rarity.COMMON
    cost = 4

    def card_scored(self, ctx, inst, card):
        if ctx.is_face(card):
            ctx.add_mult(5, self.name)


@register_joker
class GoldenTicket(JokerDef):
    key = "j_golden_ticket"
    name = "Golden Ticket"
    rarity = Rarity.COMMON
    cost = 5

    def in_pool(self, run):
        return any(c.enhancement is Enhancement.GOLD for c in run.deck)

    def card_scored(self, ctx, inst, card):
        if card.enhancement is Enhancement.GOLD:
            ctx.add_money(4, self.name)


@register_joker
class RoughGem(JokerDef):
    key = "j_rough_gem"
    name = "Rough Gem"
    rarity = Rarity.UNCOMMON
    cost = 7

    def card_scored(self, ctx, inst, card):
        if ctx.is_suit(card, Suit.DIAMONDS):
            ctx.add_money(1, self.name)


@register_joker
class Bloodstone(JokerDef):
    key = "j_bloodstone"
    name = "Bloodstone"
    rarity = Rarity.UNCOMMON
    cost = 7

    def card_scored(self, ctx, inst, card):
        if ctx.is_suit(card, Suit.HEARTS) and ctx.chance("bloodstone", 1, 2):
            ctx.x_mult(1.5, self.name)


@register_joker
class Arrowhead(JokerDef):
    key = "j_arrowhead"
    name = "Arrowhead"
    rarity = Rarity.UNCOMMON
    cost = 7

    def card_scored(self, ctx, inst, card):
        if ctx.is_suit(card, Suit.SPADES):
            ctx.add_chips(50, self.name)


@register_joker
class OnyxAgate(JokerDef):
    key = "j_onyx_agate"
    name = "Onyx Agate"
    rarity = Rarity.UNCOMMON
    cost = 7

    def card_scored(self, ctx, inst, card):
        if ctx.is_suit(card, Suit.CLUBS):
            ctx.add_mult(7, self.name)


@register_joker
class Triboulet(JokerDef):
    key = "j_triboulet"
    name = "Triboulet"
    rarity = Rarity.LEGENDARY
    cost = 20

    def card_scored(self, ctx, inst, card):
        if _rank_is(card, Rank.KING, Rank.QUEEN):
            ctx.x_mult(2, self.name)


@register_joker
class TheIdol(JokerDef):
    key = "j_the_idol"
    name = "The Idol"
    rarity = Rarity.UNCOMMON
    cost = 6

    def init_state(self):
        return {"rank": int(Rank.ACE), "suit": Suit.SPADES.value}

    def _reroll(self, run, inst):
        c = _random_deck_card(run, "the_idol")
        if c is not None:
            inst.state["rank"], inst.state["suit"] = int(c.rank), c.suit.value

    def added(self, run, inst):
        self._reroll(run, inst)

    def round_end(self, run, inst, boss):
        self._reroll(run, inst)

    def card_scored(self, ctx, inst, card):
        if (_rank_is(card, Rank(inst.state["rank"]))
                and ctx.is_suit(card, Suit(inst.state["suit"]))):
            ctx.x_mult(2, self.name)


@register_joker
class WeeJoker(JokerDef):
    key = "j_wee_joker"
    name = "Wee Joker"
    rarity = Rarity.RARE
    cost = 8
    perishable_compatible = False

    def init_state(self):
        return {"chips": 0}

    def card_scored(self, ctx, inst, card):
        if not ctx.copying and _rank_is(card, Rank.TWO):
            inst.state["chips"] += 8

    def main(self, ctx, inst):
        if inst.state["chips"]:
            ctx.add_chips(inst.state["chips"], self.name)


# ---------------------------------------------------------------------------
# Retriggers
# ---------------------------------------------------------------------------


@register_joker
class Seltzer(JokerDef):
    key = "j_seltzer"
    name = "Seltzer"
    rarity = Rarity.UNCOMMON
    cost = 6
    eternal_compatible = False

    def init_state(self):
        return {"hands_left": 10}

    def repetitions_scored(self, ctx, inst, card):
        return 1

    def after(self, ctx, inst):
        if ctx.copying:
            return
        inst.state["hands_left"] -= 1
        if inst.state["hands_left"] <= 0:
            ctx.defer(lambda run: run.remove_joker(inst))


@register_joker
class SockAndBuskin(JokerDef):
    key = "j_sock_and_buskin"
    name = "Sock and Buskin"
    rarity = Rarity.UNCOMMON
    cost = 6

    def repetitions_scored(self, ctx, inst, card):
        return 1 if ctx.is_face(card) else 0


@register_joker
class HangingChad(JokerDef):
    key = "j_hanging_chad"
    name = "Hanging Chad"
    rarity = Rarity.COMMON
    cost = 4

    def repetitions_scored(self, ctx, inst, card):
        # Wiki (1.0.1): "Retrigger first played card used in scoring 2 additional times".
        return 2 if ctx.scoring and ctx.scoring[0] is card else 0


# ---------------------------------------------------------------------------
# Held-in-hand and whole-hand jokers
# ---------------------------------------------------------------------------


@register_joker
class ShootTheMoon(JokerDef):
    key = "j_shoot_the_moon"
    name = "Shoot the Moon"
    rarity = Rarity.COMMON
    cost = 5

    def card_held(self, ctx, inst, card):
        if _rank_is(card, Rank.QUEEN):
            ctx.add_mult(13, self.name)


@register_joker
class Acrobat(JokerDef):
    key = "j_acrobat"
    name = "Acrobat"
    rarity = Rarity.UNCOMMON
    cost = 6

    def main(self, ctx, inst):
        if ctx.is_final_hand:
            ctx.x_mult(3, self.name)


@register_joker
class Swashbuckler(JokerDef):
    key = "j_swashbuckler"
    name = "Swashbuckler"
    rarity = Rarity.COMMON
    cost = 4

    def main(self, ctx, inst):
        total = sum(ctx.run.joker_sell_value(j) for j in ctx.jokers if j is not inst)
        if total:
            ctx.add_mult(total, self.name)


@register_joker
class Throwback(JokerDef):
    key = "j_throwback"
    name = "Throwback"
    rarity = Rarity.UNCOMMON
    cost = 6

    def main(self, ctx, inst):
        skipped = ctx.run.flags.get("blinds_skipped", 0)
        if skipped:
            ctx.x_mult(1 + 0.25 * skipped, self.name)


def _suit_slots(scoring: list[Card], smeared: bool, order: tuple[Suit, ...],
                fill_all: bool) -> dict[Suit, int]:
    """Suit tally used by Flower Pot and Seeing Double (game logic): non-wild
    cards first, then Wild cards fill a suit that is still missing."""
    counts = {s: 0 for s in Suit}
    for c in scoring:
        if c.enhancement is Enhancement.WILD:
            continue
        if fill_all:
            for s in order:
                if c.is_suit(s, smeared):
                    counts[s] += 1
        else:
            for s in order:
                if c.is_suit(s, smeared) and counts[s] == 0:
                    counts[s] += 1
                    break
    for c in scoring:
        if c.enhancement is not Enhancement.WILD or c.debuffed:
            continue
        for s in order:
            if counts[s] == 0:
                counts[s] += 1
                break
    return counts


@register_joker
class FlowerPot(JokerDef):
    key = "j_flower_pot"
    name = "Flower Pot"
    rarity = Rarity.UNCOMMON
    cost = 6

    def main(self, ctx, inst):
        order = (Suit.HEARTS, Suit.DIAMONDS, Suit.SPADES, Suit.CLUBS)
        counts = _suit_slots(ctx.scoring, ctx.flags.smeared, order, fill_all=False)
        if all(counts[s] > 0 for s in Suit):
            ctx.x_mult(3, self.name)


@register_joker
class SeeingDouble(JokerDef):
    key = "j_seeing_double"
    name = "Seeing Double"
    rarity = Rarity.UNCOMMON
    cost = 6

    def main(self, ctx, inst):
        scoring = [c for c in ctx.scoring if not c.debuffed]
        order = (Suit.CLUBS, Suit.DIAMONDS, Suit.SPADES, Suit.HEARTS)
        # RULE-UNSURE: with Smeared Joker a single Spade counts as both Club and
        # Spade here (the game's per-suit tally); we follow that tally.
        counts = _suit_slots(scoring, ctx.flags.smeared, order, fill_all=True)
        others = counts[Suit.HEARTS] + counts[Suit.DIAMONDS] + counts[Suit.SPADES]
        if counts[Suit.CLUBS] > 0 and others > 0:
            ctx.x_mult(2, self.name)


def _hand_xmult(cls_name: str, key: str, name: str, hand: HandType, x: float):
    def main(self, ctx, inst):
        if ctx.contains(hand):
            ctx.x_mult(x, self.name)

    cls = type(cls_name, (JokerDef,), {
        "key": key, "name": name, "rarity": Rarity.RARE, "cost": 8, "main": main,
        "__module__": __name__, "__doc__": f"X{x} Mult if played hand contains a {hand.value}.",
    })
    return register_joker(cls)


TheDuo = _hand_xmult("TheDuo", "j_the_duo", "The Duo", HandType.PAIR, 2)
TheTrio = _hand_xmult("TheTrio", "j_the_trio", "The Trio", HandType.THREE_OF_A_KIND, 3)
TheFamily = _hand_xmult("TheFamily", "j_the_family", "The Family", HandType.FOUR_OF_A_KIND, 4)
TheOrder = _hand_xmult("TheOrder", "j_the_order", "The Order", HandType.STRAIGHT, 3)
TheTribe = _hand_xmult("TheTribe", "j_the_tribe", "The Tribe", HandType.FLUSH, 2)


@register_joker
class Stuntman(JokerDef):
    key = "j_stuntman"
    name = "Stuntman"
    rarity = Rarity.RARE
    cost = 7

    def hand_size_delta(self, run, inst):
        return -2

    def main(self, ctx, inst):
        ctx.add_chips(250, self.name)


@register_joker
class DriversLicense(JokerDef):
    key = "j_drivers_license"
    name = "Driver's License"
    rarity = Rarity.RARE
    cost = 7

    def main(self, ctx, inst):
        if sum(1 for c in ctx.run.deck if c.enhancement is not None) >= 16:
            ctx.x_mult(3, self.name)


@register_joker
class Bootstraps(JokerDef):
    key = "j_bootstraps"
    name = "Bootstraps"
    rarity = Rarity.UNCOMMON
    cost = 7

    def main(self, ctx, inst):
        n = max(0, ctx.current_money) // 5
        if n:
            ctx.add_mult(2 * n, self.name)


# ---------------------------------------------------------------------------
# Scaling jokers driven by run events
# ---------------------------------------------------------------------------


@register_joker
class Castle(JokerDef):
    key = "j_castle"
    name = "Castle"
    rarity = Rarity.UNCOMMON
    cost = 6
    perishable_compatible = False

    def init_state(self):
        return {"chips": 0, "suit": Suit.SPADES.value}

    def _reroll(self, run, inst):
        c = _random_deck_card(run, "castle")
        if c is not None:
            inst.state["suit"] = c.suit.value

    def added(self, run, inst):
        self._reroll(run, inst)

    def round_end(self, run, inst, boss):
        self._reroll(run, inst)

    def discard(self, run, inst, cards, first):
        suit = Suit(inst.state["suit"])
        smeared = run.rule_flags().smeared
        n = sum(1 for c in cards if not c.debuffed and c.is_suit(suit, smeared))
        inst.state["chips"] += 3 * n

    def main(self, ctx, inst):
        if inst.state["chips"]:
            ctx.add_chips(inst.state["chips"], self.name)


@register_joker
class Campfire(JokerDef):
    key = "j_campfire"
    name = "Campfire"
    rarity = Rarity.RARE
    cost = 9
    # RULE-UNSURE: perishable-compatible per the wiki infobox (it resets every
    # boss) even though SPEC says scaling jokers are not.

    def init_state(self):
        return {"sold": 0}

    def joker_sold(self, run, inst, other):
        inst.state["sold"] += 1

    def consumable_sold(self, run, inst, cons):
        # Core does not emit consumable_sold yet (see Core requests).
        inst.state["sold"] += 1

    def round_end(self, run, inst, boss):
        if boss:
            inst.state["sold"] = 0

    def main(self, ctx, inst):
        if inst.state["sold"]:
            ctx.x_mult(1 + 0.25 * inst.state["sold"], self.name)


@register_joker
class GlassJoker(JokerDef):
    key = "j_glass_joker"
    name = "Glass Joker"
    rarity = Rarity.UNCOMMON
    cost = 6
    perishable_compatible = False

    def init_state(self):
        return {"glass": 0}

    def in_pool(self, run):
        return any(c.enhancement is Enhancement.GLASS for c in run.deck)

    def cards_destroyed(self, run, inst, cards):
        inst.state["glass"] += sum(1 for c in cards if c.enhancement is Enhancement.GLASS)

    def main(self, ctx, inst):
        if inst.state["glass"]:
            ctx.x_mult(1 + 0.75 * inst.state["glass"], self.name)


@register_joker
class HitTheRoad(JokerDef):
    key = "j_hit_the_road"
    name = "Hit the Road"
    rarity = Rarity.RARE
    cost = 8
    # RULE-UNSURE: perishable-compatible per the wiki infobox (it resets every
    # round) even though SPEC says scaling jokers are not.

    def init_state(self):
        return {"jacks": 0}

    def discard(self, run, inst, cards, first):
        inst.state["jacks"] += sum(
            1 for c in cards if not c.debuffed and _rank_is(c, Rank.JACK)
        )

    def round_end(self, run, inst, boss):
        inst.state["jacks"] = 0

    def main(self, ctx, inst):
        if inst.state["jacks"]:
            ctx.x_mult(1 + 0.5 * inst.state["jacks"], self.name)


@register_joker
class Canio(JokerDef):
    key = "j_canio"
    name = "Canio"
    rarity = Rarity.LEGENDARY
    cost = 20
    # RULE-UNSURE: wiki lists Perishable-compatible; we mark scaling jokers False
    # per SPEC (legendaries never get shop stickers anyway).
    perishable_compatible = False

    def init_state(self):
        return {"faces": 0}

    def cards_destroyed(self, run, inst, cards):
        pareidolia = "pareidolia" in run.flag_set()
        inst.state["faces"] += sum(1 for c in cards if c.is_face(pareidolia))

    def main(self, ctx, inst):
        if inst.state["faces"]:
            ctx.x_mult(1 + inst.state["faces"], self.name)


@register_joker
class Yorick(JokerDef):
    key = "j_yorick"
    name = "Yorick"
    rarity = Rarity.LEGENDARY
    cost = 20
    # RULE-UNSURE: same perishable reading as Canio.
    perishable_compatible = False

    def init_state(self):
        return {"xmult": 1, "remaining": 23}

    def discard(self, run, inst, cards, first):
        for _ in cards:
            inst.state["remaining"] -= 1
            if inst.state["remaining"] <= 0:
                inst.state["remaining"] = 23
                inst.state["xmult"] += 1

    def main(self, ctx, inst):
        if inst.state["xmult"] > 1:
            ctx.x_mult(inst.state["xmult"], self.name)


# ---------------------------------------------------------------------------
# Run-event effects
# ---------------------------------------------------------------------------


@register_joker
class Certificate(JokerDef):
    key = "j_certificate"
    name = "Certificate"
    rarity = Rarity.UNCOMMON
    cost = 6

    def round_start(self, run, inst):
        rank = run.rng.choice("certificate", list(Rank))
        suit = run.rng.choice("certificate", list(Suit))
        seal = run.rng.choice("certificate", list(Seal))
        run.add_cards_to_deck([Card(rank, suit, seal=seal)], to_hand=True)


@register_joker
class Cartomancer(JokerDef):
    key = "j_cartomancer"
    name = "Cartomancer"
    rarity = Rarity.UNCOMMON
    cost = 6

    def blind_selected(self, run, inst, blind):
        if len(run.consumables) >= run.consumable_slots:
            return
        key = pools.random_consumable_key(run, ConsumableKind.TAROT, "cartomancer")
        if key is not None:
            run.add_consumable(key)


@register_joker
class BurntJoker(JokerDef):
    key = "j_burnt_joker"
    name = "Burnt Joker"
    rarity = Rarity.RARE
    cost = 8

    def discard(self, run, inst, cards, first):
        if first and cards:
            run.level_up(evaluate_hand(cards, run.rule_flags()).hand)


@register_joker
class Matador(JokerDef):
    key = "j_matador"
    name = "Matador"
    rarity = Rarity.UNCOMMON
    cost = 7

    def hand_played(self, run, inst, ctx):
        r = run.round
        if r is None or not r.boss_active:
            return
        # RULE-UNSURE: the boss "triggers" when the hand is blocked, contains a
        # debuffed card, or the boss lane sets round.boss_triggered (The Flint,
        # The Arm, The Ox, ...), per the wiki's Matador page.
        if r.boss_triggered or ctx.blocked or any(c.debuffed for c in ctx.played):
            run.earn(8)


@register_joker
class Satellite(JokerDef):
    key = "j_satellite"
    name = "Satellite"
    rarity = Rarity.UNCOMMON
    cost = 6
    blueprint_compatible = False

    # Unique planet keys used this run. Core only counts uses by kind, so
    # Satellite records keys itself while owned (see Core requests).
    FLAG = "satellite_planets_used"

    def consumable_used(self, run, inst, cons):
        if cons.defn.kind is ConsumableKind.PLANET:
            run.flags.setdefault(self.FLAG, set()).add(cons.key)

    def end_of_round_money(self, run, inst):
        return len(run.flags.get(self.FLAG, ()))


@register_joker
class Perkeo(JokerDef):
    key = "j_perkeo"
    name = "Perkeo"
    rarity = Rarity.LEGENDARY
    cost = 20

    def shop_exit(self, run, inst):
        if not run.consumables:
            return
        src = run.rng.choice("perkeo", list(run.consumables))
        run.add_consumable(src.key, Edition.NEGATIVE)


@register_joker
class InvisibleJoker(JokerDef):
    key = "j_invisible_joker"
    name = "Invisible Joker"
    rarity = Rarity.RARE
    cost = 8
    blueprint_compatible = False
    eternal_compatible = False

    def init_state(self):
        return {"rounds": 0}

    def round_end(self, run, inst, boss):
        inst.state["rounds"] += 1

    def sold(self, run, inst):
        if inst.state["rounds"] < 2:
            return
        others = [j for j in run.jokers if j is not inst]
        if not others or len(run.jokers) > run.joker_slots:
            return
        src = run.rng.choice("invisible_joker", others)
        edition = None if src.edition is Edition.NEGATIVE else src.edition
        new = run.add_joker(src.key, edition, force=True, eternal=src.eternal,
                            rental=src.rental)
        if new is None:
            return
        new.state = (new.defn.init_state() if src.key == self.key
                     else copy.deepcopy(src.state))
        new.perishable = src.perishable
        new.extra_sell_value = src.extra_sell_value


# ---------------------------------------------------------------------------
# Passive / rule-changing jokers
# ---------------------------------------------------------------------------


@register_joker
class MrBones(JokerDef):
    key = "j_mr_bones"
    name = "Mr. Bones"
    rarity = Rarity.UNCOMMON
    cost = 5
    blueprint_compatible = False
    eternal_compatible = False

    def prevents_death(self, run, inst):
        r = run.round
        if r is None or r.score < 0.25 * r.target:
            return False
        run.remove_joker(inst)
        return True


@register_joker
class Troubadour(JokerDef):
    key = "j_troubadour"
    name = "Troubadour"
    rarity = Rarity.UNCOMMON
    cost = 6
    blueprint_compatible = False

    def hand_size_delta(self, run, inst):
        return 2

    def hands_delta(self, run, inst):
        return -1


@register_joker
class MerryAndy(JokerDef):
    key = "j_merry_andy"
    name = "Merry Andy"
    rarity = Rarity.UNCOMMON
    cost = 7
    blueprint_compatible = False

    def discards_delta(self, run, inst):
        return 3

    def hand_size_delta(self, run, inst):
        return -1


@register_joker
class SmearedJoker(JokerDef):
    key = "j_smeared_joker"
    name = "Smeared Joker"
    rarity = Rarity.UNCOMMON
    cost = 7
    blueprint_compatible = False
    flags = frozenset({"smeared"})


@register_joker
class Showman(JokerDef):
    key = "j_showman"
    name = "Showman"
    rarity = Rarity.UNCOMMON
    cost = 5
    blueprint_compatible = False
    flags = frozenset({"showman"})


@register_joker
class OopsAll6s(JokerDef):
    key = "j_oops_all_6s"
    name = "Oops! All 6s"
    rarity = Rarity.UNCOMMON
    cost = 4
    blueprint_compatible = False
    flags = frozenset({"oops"})


@register_joker
class Astronomer(JokerDef):
    key = "j_astronomer"
    name = "Astronomer"
    rarity = Rarity.UNCOMMON
    cost = 8
    blueprint_compatible = False
    flags = frozenset({"astronomer"})


@register_joker
class Chicot(JokerDef):
    key = "j_chicot"
    name = "Chicot"
    rarity = Rarity.LEGENDARY
    cost = 20
    blueprint_compatible = False
    flags = frozenset({"chicot"})

    def added(self, run, inst):
        # Obtained during a boss blind: disable it now (the engine checks the
        # flag only when a blind starts).
        # RULE-UNSURE: effects already applied in the boss's on_blind_start
        # (e.g. The Water's 0 discards) are not undone.
        r = run.round
        if r is not None and r.boss_active:
            from ...engine import refresh_debuffs

            r.boss_active = False
            refresh_debuffs(run)
            for c in r.hand:
                c.face_down = False
