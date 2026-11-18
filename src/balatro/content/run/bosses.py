"""Boss blinds: 23 regular bosses and 5 showdown (ante 8) bosses.

Conventions used here:

* Per-round boss state lives in ``run.round.state``; boss state that must
  outlive the round (Crimson Heart's disabled joker) lives in ``run.flags``
  under a ``bl_`` key.
* ``run.round.boss_triggered`` is reset at the start of every played hand and
  set when the boss's ability affects that hand. Only bosses that the game
  marks as Matador-compatible set it: The Ox, The Arm, The Psychic, The Eye,
  The Mouth, The Flint, Verdant Leaf, and the debuff bosses (when a scoring
  card is debuffed).
* Effects applied in ``on_hand_played`` (The Arm, The Ox, The Tooth) do not run
  for dry-run scoring, so ``modify_base`` mirrors their effect on ``ctx`` when
  ``ctx.dry_run`` is set, keeping search estimates honest.
"""

from __future__ import annotations

import math

from ...cards import Card, Enhancement, Seal, Suit
from ...hands import HAND_ORDER, HandType, evaluate_hand, hand_chips_mult
from ...registry import BossDef, ConsumableKind, register_boss


def _suit_debuffed(run, card: Card, suit: Suit) -> bool:
    """Suit test for suit-debuff bosses. Checks the Wild enhancement directly
    (``Card.is_wild`` is False for an already-debuffed card, which would make
    the debuff flip-flop between refreshes)."""
    if card.is_stone:
        return False
    if card.enhancement is Enhancement.WILD or card.suit is suit:
        return True
    if "smeared" in run.flag_set():
        red = {Suit.HEARTS, Suit.DIAMONDS}
        return (card.suit in red) == (suit in red)
    return False


def _draw_hand_now(run) -> None:
    """Fill the hand immediately (the engine's own draw afterwards draws 0).
    Used by bosses that must act on the freshly drawn hand."""
    from ...engine import draw_to_hand

    draw_to_hand(run)


def _round_continues(run) -> bool:
    r = run.round
    return r is not None and r.score < r.target and r.hands_left > 0


class _Boss(BossDef):
    # Matador: a debuffed scoring card counts as the boss triggering.
    debuff_triggers = False

    def on_hand_played(self, run, played):
        r = run.round
        r.boss_triggered = False
        result = evaluate_hand(played, run.rule_flags())
        if self.debuff_triggers and any(c.debuffed for c in result.scoring):
            r.boss_triggered = True
        self.hand_effect(run, played, result)

    def hand_effect(self, run, played, result) -> None:
        """Boss-specific effect when a hand is played, before scoring."""


# ---------------------------------------------------------------------------
# Regular bosses
# ---------------------------------------------------------------------------


@register_boss
class TheHook(_Boss):
    key = "bl_hook"
    name = "The Hook"
    min_ante = 1

    def hand_effect(self, run, played, result):
        from ... import pools

        r = run.round
        if not r.hand:
            return
        n = min(2, len(r.hand))
        idx = sorted(run.rng.stream("bl_hook").sample(range(len(r.hand)), n))
        gone = [r.hand[i] for i in idx]
        ids = {c.uid for c in gone}
        r.hand = [c for c in r.hand if c.uid not in ids]
        r.discard_pile.extend(gone)
        # RULE-UNSURE: Hook discards fire discard effects (Mail-In Rebate,
        # Castle, purple seals) but never count as the round's first discard
        # (Burnt Joker does not trigger), so first=False.
        run.emit("discard", cards=list(gone), first=False)
        for c in gone:
            if c.seal is Seal.PURPLE and not c.debuffed:
                key = pools.random_consumable_key(run, ConsumableKind.TAROT, "purple_seal")
                if key:
                    run.add_consumable(key)


def most_played_hand(run) -> HandType:
    """The Ox's target: most played hand, ties to the stronger hand, High Card
    if nothing has been played."""
    best, best_n = HandType.HIGH_CARD, 0
    for h in reversed(HAND_ORDER):  # strongest first so ties keep the stronger
        n = run.hand_play_counts.get(h, 0)
        if n > best_n:
            best, best_n = h, n
    return best


@register_boss
class TheOx(_Boss):
    key = "bl_ox"
    name = "The Ox"
    min_ante = 6

    def on_blind_start(self, run):
        # RULE-UNSURE: the game fixes the hand when the ante starts; there is
        # no hook then, so it is fixed when the boss blind starts.
        run.round.state["ox_hand"] = most_played_hand(run)

    def hand_effect(self, run, played, result):
        if result.hand is run.round.state.get("ox_hand"):
            run.money = 0
            run.round.boss_triggered = True

    def modify_base(self, ctx):
        if ctx.dry_run and ctx.hand is ctx.round.state.get("ox_hand"):
            ctx.add_money(-ctx.current_money, self.name)


@register_boss
class TheHouse(_Boss):
    key = "bl_house"
    name = "The House"
    min_ante = 2

    def draws_face_down(self, run, card):
        r = run.round
        return r.hands_played == 0 and r.discards_used == 0


@register_boss
class TheWall(_Boss):
    key = "bl_wall"
    name = "The Wall"
    min_ante = 2
    size = 4.0


@register_boss
class TheWheel(_Boss):
    key = "bl_wheel"
    name = "The Wheel"
    min_ante = 2

    def draws_face_down(self, run, card):
        # RULE-UNSURE: Oops! All 6s applies to the 1 in 7.
        return run.chance("bl_wheel", 1, 7)


@register_boss
class TheArm(_Boss):
    key = "bl_arm"
    name = "The Arm"
    min_ante = 2

    def hand_effect(self, run, played, result):
        if run.hand_levels[result.hand] > 1:
            run.level_up(result.hand, -1)
            run.round.boss_triggered = True

    def modify_base(self, ctx):
        lv = ctx.hand_levels[ctx.hand]
        if ctx.dry_run and lv > 1:
            ctx.chips, ctx.mult = hand_chips_mult(ctx.hand, lv - 1)


class _SuitBoss(_Boss):
    suit: Suit
    debuff_triggers = True

    def debuffs_card(self, run, card):
        return _suit_debuffed(run, card, self.suit)


@register_boss
class TheClub(_SuitBoss):
    key = "bl_club"
    name = "The Club"
    min_ante = 1
    suit = Suit.CLUBS


@register_boss
class TheGoad(_SuitBoss):
    key = "bl_goad"
    name = "The Goad"
    min_ante = 1
    suit = Suit.SPADES


@register_boss
class TheWindow(_SuitBoss):
    key = "bl_window"
    name = "The Window"
    min_ante = 1
    suit = Suit.DIAMONDS


@register_boss
class TheHead(_SuitBoss):
    key = "bl_head"
    name = "The Head"
    min_ante = 1
    suit = Suit.HEARTS


@register_boss
class TheFish(_Boss):
    key = "bl_fish"
    name = "The Fish"
    min_ante = 2

    def hand_effect(self, run, played, result):
        run.round.state["fish_prepped"] = True

    def on_discard(self, run, cards):
        run.round.state["fish_prepped"] = False

    def draws_face_down(self, run, card):
        return bool(run.round.state.get("fish_prepped"))


@register_boss
class ThePsychic(_Boss):
    key = "bl_psychic"
    name = "The Psychic"
    min_ante = 1

    def hand_allowed(self, run, result):
        return len(result.played) >= 5

    def hand_effect(self, run, played, result):
        if not self.hand_allowed(run, result):
            run.round.boss_triggered = True


@register_boss
class TheWater(_Boss):
    key = "bl_water"
    name = "The Water"
    min_ante = 2

    def on_blind_start(self, run):
        run.round.state["water_removed"] = run.round.discards_left
        run.round.discards_left = 0

    def on_disable(self, run):
        run.round.discards_left += run.round.state.pop("water_removed", 0)


@register_boss
class TheManacle(_Boss):
    key = "bl_manacle"
    name = "The Manacle"
    min_ante = 1

    def on_blind_start(self, run):
        st = run.round.state
        st["hand_size_mod"] = st.get("hand_size_mod", 0) - 1

    def on_disable(self, run):
        st = run.round.state
        st["hand_size_mod"] = st.get("hand_size_mod", 0) + 1
        from ...engine import draw_to_hand

        draw_to_hand(run)


@register_boss
class TheEye(_Boss):
    key = "bl_eye"
    name = "The Eye"
    min_ante = 3

    def hand_allowed(self, run, result):
        return result.hand not in run.round.hand_types_played

    def hand_effect(self, run, played, result):
        if not self.hand_allowed(run, result):
            run.round.boss_triggered = True


@register_boss
class TheMouth(_Boss):
    key = "bl_mouth"
    name = "The Mouth"
    min_ante = 2

    def hand_allowed(self, run, result):
        seen = run.round.hand_types_played
        return not seen or result.hand is seen[0]

    def hand_effect(self, run, played, result):
        if not self.hand_allowed(run, result):
            run.round.boss_triggered = True


@register_boss
class ThePlant(_Boss):
    key = "bl_plant"
    name = "The Plant"
    min_ante = 4
    debuff_triggers = True

    def debuffs_card(self, run, card):
        return card.is_face("pareidolia" in run.flag_set())


@register_boss
class TheSerpent(_Boss):
    key = "bl_serpent"
    name = "The Serpent"
    min_ante = 5

    def _draw_three(self, run):
        r = run.round
        # draw_to_hand draws hand_size + hand_size_mod - len(hand) cards.
        r.state["hand_size_mod"] = 3 + len(r.hand) - run.hand_size

    def after_hand(self, run):
        self._draw_three(run)

    def on_discard(self, run, cards):
        self._draw_three(run)


@register_boss
class ThePillar(_Boss):
    key = "bl_pillar"
    name = "The Pillar"
    min_ante = 1
    debuff_triggers = True

    def debuffs_card(self, run, card):
        # RULE-UNSURE: changing a card's enhancement does not clear the debuff
        # here (the wiki says it does in the game).
        pta = run.flags.get("played_this_ante")
        return bool(pta and pta["ante"] == run.ante and card.uid in pta["uids"])


@register_boss
class TheNeedle(_Boss):
    key = "bl_needle"
    name = "The Needle"
    min_ante = 2
    size = 1.0

    def on_blind_start(self, run):
        run.round.state["needle_removed"] = run.round.hands_left - 1
        run.round.hands_left = 1

    def on_disable(self, run):
        run.round.hands_left += run.round.state.pop("needle_removed", 0)


@register_boss
class TheTooth(_Boss):
    key = "bl_tooth"
    name = "The Tooth"
    min_ante = 3

    def hand_effect(self, run, played, result):
        run.money -= len(played)

    def modify_base(self, ctx):
        if ctx.dry_run:
            ctx.add_money(-len(ctx.played), self.name)


@register_boss
class TheFlint(_Boss):
    key = "bl_flint"
    name = "The Flint"
    min_ante = 2

    def hand_effect(self, run, played, result):
        run.round.boss_triggered = True

    def modify_base(self, ctx):
        ctx.chips = max(math.floor(ctx.chips * 0.5 + 0.5), 0)
        ctx.mult = max(math.floor(ctx.mult * 0.5 + 0.5), 1)
        ctx.trace.append((self.name, "halve", 0))


@register_boss
class TheMark(_Boss):
    key = "bl_mark"
    name = "The Mark"
    min_ante = 2

    def draws_face_down(self, run, card):
        return card.is_face("pareidolia" in run.flag_set())


# ---------------------------------------------------------------------------
# Showdown bosses (ante 8, 16, ...)
# ---------------------------------------------------------------------------


class _Showdown(_Boss):
    showdown = True
    min_ante = 8
    reward = 8


@register_boss
class AmberAcorn(_Showdown):
    key = "bl_amber_acorn"
    name = "Amber Acorn"

    def on_blind_start(self, run):
        # RULE-UNSURE: jokers are also flipped face down in the game; the
        # simulator only records that for observers. With Chicot the game still
        # shuffles; here a disabled boss does nothing.
        run.rng.shuffle("bl_amber_acorn", run.jokers)
        run.round.state["jokers_face_down"] = True


@register_boss
class VerdantLeaf(_Showdown):
    key = "bl_verdant_leaf"
    name = "Verdant Leaf"
    debuff_triggers = True

    def on_blind_start(self, run):
        run.round.state["verdant_sold_at_start"] = run.flags.get("jokers_sold_total", 0)

    def debuffs_card(self, run, card):
        r = run.round
        start = r.state.get("verdant_sold_at_start")
        return start is not None and run.flags.get("jokers_sold_total", 0) <= start


@register_boss
class VioletVessel(_Showdown):
    key = "bl_violet_vessel"
    name = "Violet Vessel"
    size = 6.0


CRIMSON_FLAG = "bl_crimson_heart_disabled_uid"


def _crimson_restore(run) -> None:
    uid = run.flags.pop(CRIMSON_FLAG, None)
    for j in run.jokers:
        # A perishable joker that expired meanwhile stays debuffed.
        if j.uid == uid and j.perishable != 0:
            j.debuffed = False


@register_boss
class CrimsonHeart(_Showdown):
    key = "bl_crimson_heart"
    name = "Crimson Heart"

    def _pick(self, run):
        prev = run.flags.get(CRIMSON_FLAG)
        _crimson_restore(run)
        pool = [j for j in run.jokers if not j.debuffed]
        if len(pool) > 1:
            pool = [j for j in pool if j.uid != prev]
        if not pool:
            return
        j = run.rng.choice("bl_crimson_heart", pool)
        j.debuffed = True
        run.flags[CRIMSON_FLAG] = j.uid

    def on_blind_start(self, run):
        self._pick(run)

    def after_hand(self, run):
        # Also re-picks after the winning hand: that joker stays disabled
        # through cash-out until the boss is cleared (as in the game).
        self._pick(run)

    def on_defeat(self, run):
        _crimson_restore(run)


@register_boss
class CeruleanBell(_Showdown):
    key = "bl_cerulean_bell"
    name = "Cerulean Bell"

    def _force(self, run):
        r = run.round
        if any(c.uid == r.forced_card_uid for c in r.hand):
            return
        r.forced_card_uid = run.rng.choice("bl_cerulean_bell", r.hand).uid if r.hand else None

    def on_blind_start(self, run):
        _draw_hand_now(run)
        self._force(run)

    def after_hand(self, run):
        if _round_continues(run):
            _draw_hand_now(run)
            self._force(run)

    def on_discard(self, run, cards):
        _draw_hand_now(run)
        self._force(run)
