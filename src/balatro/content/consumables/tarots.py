"""The 22 tarot cards (consumables lane).

Also holds small helpers shared with ``spectrals.py``: the cards currently in
hand, consumable/joker room checks and the edition roll used by The Wheel of
Fortune, Aura and joker creation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ... import pools
from ...cards import Card, Edition, Enhancement, Rank, Suit
from ...registry import CONSUMABLES, ConsumableDef, ConsumableKind, Rarity, register_consumable

if TYPE_CHECKING:  # pragma: no cover
    from ...state import Run


# ---------------------------------------------------------------------------
# Shared helpers (also used by spectrals.py)
# ---------------------------------------------------------------------------


def hand_cards(run: Run) -> list[Card]:
    """Cards currently held in hand (empty outside a round)."""
    return run.round.hand if run.round is not None else []


def refresh_hand_debuffs(run: Run) -> None:
    """Re-check boss debuffs after cards change suit/rank/enhancement mid-round."""
    if run.round is not None:
        from ...engine import refresh_debuffs

        refresh_debuffs(run)


def in_hand_order(run: Run, targets: list[Card]) -> list[Card]:
    """``targets`` sorted by their position in hand (left to right)."""
    hand = hand_cards(run)
    pos = {id(c): i for i, c in enumerate(hand)}
    return sorted(targets, key=lambda c: pos.get(id(c), len(hand)))


def consumable_room(run: Run) -> int:
    return max(0, run.consumable_slots - len(run.consumables))


def can_create_consumable(run: Run, user_key: str) -> bool:
    """Creating consumables needs a free slot, unless the card being used sits
    in the consumable area itself (its slot frees up when it is used)."""
    # RULE-UNSURE: "in the area" is approximated by "a card with this key is in
    # run.consumables"; can_use is not told where the used card comes from.
    return consumable_room(run) > 0 or any(c.key == user_key for c in run.consumables)


def joker_room(run: Run) -> int:
    return max(0, run.joker_slots - len(run.jokers))


def poll_edition(
    run: Run, stream: str, *, guaranteed: bool = False, no_negative: bool = False
) -> Edition | None:
    """The game's edition roll. Natural odds: negative 0.3%, polychrome 0.3%,
    holographic 1.4%, foil 2% (all but negative scaled by ``run.edition_rate``).
    ``guaranteed`` multiplies the odds by 25, giving foil 50% / holo 35% /
    polychrome 15% when ``no_negative`` (The Wheel of Fortune, Aura)."""
    mod = 25 if guaranteed else 1
    # A guaranteed edition ignores Hone/Glow Up (the game's poll_edition uses
    # fixed odds in that branch).
    rate = 1.0 if guaranteed else run.edition_rate
    x = run.rng.random(stream)
    if not no_negative and x > 1 - 0.003 * mod:
        return Edition.NEGATIVE
    if x > 1 - 0.006 * rate * mod:
        return Edition.POLYCHROME
    if x > 1 - 0.02 * rate * mod:
        return Edition.HOLO
    if x > 1 - 0.04 * rate * mod:
        return Edition.FOIL
    return None


def create_joker(run: Run, rarity: Rarity | None, stream: str):
    """Create a random joker of ``rarity`` (None = rolled) if there is room.
    Created jokers may roll a natural edition but never get stickers."""
    # RULE-UNSURE: natural edition odds (incl. 0.3% Negative) apply to jokers
    # from Judgement / Wraith / The Soul, as for any created joker.
    if joker_room(run) <= 0:
        return None
    key = pools.random_joker_key(run, rarity, stream)
    if key is None:
        return None
    return run.add_joker(key, poll_edition(run, stream + "_edition"))


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------


class TarotDef(ConsumableDef):
    kind = ConsumableKind.TAROT
    cost = 3


class EnhanceTarot(TarotDef):
    """Turns up to ``targets[1]`` selected cards into ``enhancement``."""

    enhancement: Enhancement

    def use(self, run, targets):
        for c in targets:
            c.enhancement = self.enhancement
        refresh_hand_debuffs(run)


class SuitTarot(TarotDef):
    """Converts up to 3 selected cards to ``suit``."""

    targets = (1, 3)
    suit: Suit

    def use(self, run, targets):
        for c in targets:
            c.suit = self.suit
        refresh_hand_debuffs(run)


# ---------------------------------------------------------------------------
# Tarots
# ---------------------------------------------------------------------------


@register_consumable
class TheFool(TarotDef):
    key = "c_fool"
    name = "The Fool"

    def _last(self, run) -> str | None:
        last = run.flags.get("last_tarot_or_planet")
        if last is None or last == self.key or last not in CONSUMABLES:
            return None
        return last

    def can_use(self, run, targets):
        return (super().can_use(run, targets) and self._last(run) is not None
                and can_create_consumable(run, self.key))

    def use(self, run, targets):
        last = self._last(run)
        if last is not None and consumable_room(run) > 0:
            run.add_consumable(last)


@register_consumable
class TheMagician(EnhanceTarot):
    key = "c_magician"
    name = "The Magician"
    targets = (1, 2)
    enhancement = Enhancement.LUCKY


@register_consumable
class TheHighPriestess(TarotDef):
    key = "c_high_priestess"
    name = "The High Priestess"

    def can_use(self, run, targets):
        return super().can_use(run, targets) and can_create_consumable(run, self.key)

    def use(self, run, targets):
        for _ in range(min(2, consumable_room(run))):
            key = pools.random_consumable_key(run, ConsumableKind.PLANET, "high_priestess")
            if key is not None:
                run.add_consumable(key)


@register_consumable
class TheEmpress(EnhanceTarot):
    key = "c_empress"
    name = "The Empress"
    targets = (1, 2)
    enhancement = Enhancement.MULT


@register_consumable
class TheEmperor(TarotDef):
    key = "c_emperor"
    name = "The Emperor"

    def can_use(self, run, targets):
        return super().can_use(run, targets) and can_create_consumable(run, self.key)

    def use(self, run, targets):
        for _ in range(min(2, consumable_room(run))):
            key = pools.random_consumable_key(run, ConsumableKind.TAROT, "emperor")
            if key is not None:
                run.add_consumable(key)


@register_consumable
class TheHierophant(EnhanceTarot):
    key = "c_hierophant"
    name = "The Hierophant"
    targets = (1, 2)
    enhancement = Enhancement.BONUS


@register_consumable
class TheLovers(EnhanceTarot):
    key = "c_lovers"
    name = "The Lovers"
    targets = (1, 1)
    enhancement = Enhancement.WILD


@register_consumable
class TheChariot(EnhanceTarot):
    key = "c_chariot"
    name = "The Chariot"
    targets = (1, 1)
    enhancement = Enhancement.STEEL


@register_consumable
class Justice(EnhanceTarot):
    key = "c_justice"
    name = "Justice"
    targets = (1, 1)
    enhancement = Enhancement.GLASS


@register_consumable
class TheHermit(TarotDef):
    key = "c_hermit"
    name = "The Hermit"

    def use(self, run, targets):
        # Doubles money, at most +$20; nothing while in debt.
        run.earn(max(0, min(run.money, 20)))


@register_consumable
class TheWheelOfFortune(TarotDef):
    key = "c_wheel_of_fortune"
    name = "The Wheel of Fortune"

    def can_use(self, run, targets):
        return super().can_use(run, targets) and any(j.edition is None for j in run.jokers)

    def use(self, run, targets):
        eligible = [j for j in run.jokers if j.edition is None]
        if not eligible or not run.chance("wheel_of_fortune", 1, 4):
            return  # "Nope!"
        joker = run.rng.choice("wheel_of_fortune_joker", eligible)
        joker.edition = poll_edition(run, "wheel_of_fortune_edition",
                                     guaranteed=True, no_negative=True)


@register_consumable
class Strength(TarotDef):
    key = "c_strength"
    name = "Strength"
    targets = (1, 2)

    def use(self, run, targets):
        for c in targets:
            c.rank = Rank.TWO if c.rank is Rank.ACE else Rank(int(c.rank) + 1)
        refresh_hand_debuffs(run)


@register_consumable
class TheHangedMan(TarotDef):
    key = "c_hanged_man"
    name = "The Hanged Man"
    targets = (1, 2)

    def use(self, run, targets):
        run.destroy_cards(list(targets))


@register_consumable
class Death(TarotDef):
    key = "c_death"
    name = "Death"
    targets = (2, 2)

    def use(self, run, targets):
        left, right = in_hand_order(run, targets)
        left.rank = right.rank
        left.suit = right.suit
        left.enhancement = right.enhancement
        left.edition = right.edition
        left.seal = right.seal
        left.perma_bonus = right.perma_bonus
        refresh_hand_debuffs(run)


@register_consumable
class Temperance(TarotDef):
    key = "c_temperance"
    name = "Temperance"

    def use(self, run, targets):
        total = sum(run.joker_sell_value(j) for j in run.jokers)
        run.earn(min(total, 50))


@register_consumable
class TheDevil(EnhanceTarot):
    key = "c_devil"
    name = "The Devil"
    targets = (1, 1)
    enhancement = Enhancement.GOLD


@register_consumable
class TheTower(EnhanceTarot):
    key = "c_tower"
    name = "The Tower"
    targets = (1, 1)
    enhancement = Enhancement.STONE


@register_consumable
class TheStar(SuitTarot):
    key = "c_star"
    name = "The Star"
    suit = Suit.DIAMONDS


@register_consumable
class TheMoon(SuitTarot):
    key = "c_moon"
    name = "The Moon"
    suit = Suit.CLUBS


@register_consumable
class TheSun(SuitTarot):
    key = "c_sun"
    name = "The Sun"
    suit = Suit.HEARTS


@register_consumable
class TheWorld(SuitTarot):
    key = "c_world"
    name = "The World"
    suit = Suit.SPADES


@register_consumable
class Judgement(TarotDef):
    key = "c_judgement"
    name = "Judgement"

    def can_use(self, run, targets):
        return super().can_use(run, targets) and joker_room(run) > 0

    def use(self, run, targets):
        create_joker(run, None, "judgement")
