"""The 18 spectral cards, including the hidden The Soul and Black Hole
(consumables lane)."""

from __future__ import annotations

import copy

from ...cards import Card, Edition, Enhancement, Rank, Seal, Suit
from ...hands import HAND_ORDER
from ...registry import ConsumableDef, ConsumableKind, Rarity, register_consumable
from ...state import JokerInstance
from .tarots import create_joker, hand_cards, joker_room, poll_edition, refresh_hand_debuffs

# Familiar / Grim / Incantation never create Stone cards.
CREATED_CARD_ENHANCEMENTS = [e for e in Enhancement if e is not Enhancement.STONE]
FACE_RANKS = (Rank.JACK, Rank.QUEEN, Rank.KING)
NUMBER_RANKS = tuple(r for r in Rank if Rank.TWO <= r <= Rank.TEN)
SUITS = list(Suit)


class SpectralDef(ConsumableDef):
    kind = ConsumableKind.SPECTRAL
    cost = 4


class SealSpectral(SpectralDef):
    """Adds ``seal`` to 1 selected card (overwrites an existing seal)."""

    targets = (1, 1)
    seal: Seal

    def use(self, run, targets):
        for c in targets:
            c.seal = self.seal


class HandSpectral(SpectralDef):
    """Acts on the whole hand; unusable with fewer than 2 cards in hand."""

    def can_use(self, run, targets):
        # RULE-UNSURE: wiki says these can't be used with only 1 card in hand;
        # we require at least 2 cards held.
        return super().can_use(run, targets) and len(hand_cards(run)) > 1


class DestroyAndCreateSpectral(HandSpectral):
    """Destroy 1 random card in hand, add ``count`` random enhanced cards of
    ``ranks`` to the hand (Familiar, Grim, Incantation)."""

    count: int
    ranks: tuple[Rank, ...]
    stream: str

    def use(self, run, targets):
        hand = hand_cards(run)
        if hand:
            # RULE-UNSURE: the game reportedly does not notify Glass Joker for
            # these destructions; we use run.destroy_cards (emits cards_destroyed).
            run.destroy_cards([run.rng.choice(self.stream, hand)])
        new = [
            Card(
                run.rng.choice(self.stream, self.ranks),
                run.rng.choice(self.stream, SUITS),
                enhancement=run.rng.choice(self.stream, CREATED_CARD_ENHANCEMENTS),
            )
            for _ in range(self.count)
        ]
        run.add_cards_to_deck(new, to_hand=True)
        refresh_hand_debuffs(run)


@register_consumable
class Familiar(DestroyAndCreateSpectral):
    key = "c_familiar"
    name = "Familiar"
    count = 3
    ranks = FACE_RANKS
    stream = "familiar"


@register_consumable
class Grim(DestroyAndCreateSpectral):
    key = "c_grim"
    name = "Grim"
    count = 2
    ranks = (Rank.ACE,)
    stream = "grim"


@register_consumable
class Incantation(DestroyAndCreateSpectral):
    key = "c_incantation"
    name = "Incantation"
    count = 4
    ranks = NUMBER_RANKS
    stream = "incantation"


@register_consumable
class Talisman(SealSpectral):
    key = "c_talisman"
    name = "Talisman"
    seal = Seal.GOLD


@register_consumable
class Aura(SpectralDef):
    key = "c_aura"
    name = "Aura"
    targets = (1, 1)

    def can_use(self, run, targets):
        return super().can_use(run, targets) and all(c.edition is None for c in targets)

    def use(self, run, targets):
        for c in targets:
            c.edition = poll_edition(run, "aura", guaranteed=True, no_negative=True)


@register_consumable
class Wraith(SpectralDef):
    key = "c_wraith"
    name = "Wraith"

    def can_use(self, run, targets):
        return super().can_use(run, targets) and joker_room(run) > 0

    def use(self, run, targets):
        create_joker(run, Rarity.RARE, "wraith")
        run.money = 0  # also clears debt


@register_consumable
class Sigil(HandSpectral):
    key = "c_sigil"
    name = "Sigil"

    def use(self, run, targets):
        suit = run.rng.choice("sigil", SUITS)
        for c in hand_cards(run):
            c.suit = suit
        refresh_hand_debuffs(run)


@register_consumable
class Ouija(HandSpectral):
    key = "c_ouija"
    name = "Ouija"

    def use(self, run, targets):
        rank = run.rng.choice("ouija", list(Rank))
        for c in hand_cards(run):
            c.rank = rank
        run.base_hand_size -= 1
        refresh_hand_debuffs(run)


@register_consumable
class Ectoplasm(SpectralDef):
    key = "c_ectoplasm"
    name = "Ectoplasm"

    def can_use(self, run, targets):
        return super().can_use(run, targets) and any(j.edition is None for j in run.jokers)

    def use(self, run, targets):
        eligible = [j for j in run.jokers if j.edition is None]
        if eligible:
            run.rng.choice("ectoplasm", eligible).edition = Edition.NEGATIVE
        # The hand-size penalty grows by 1 with each Ectoplasm used this run.
        penalty = run.flags.get("ectoplasm_hand_size_penalty", 1)
        run.base_hand_size -= penalty
        run.flags["ectoplasm_hand_size_penalty"] = penalty + 1


@register_consumable
class Immolate(HandSpectral):
    key = "c_immolate"
    name = "Immolate"

    def use(self, run, targets):
        hand = hand_cards(run)
        doomed = run.rng.stream("immolate").sample(hand, min(5, len(hand)))
        run.destroy_cards(doomed)
        run.earn(20)


@register_consumable
class Ankh(SpectralDef):
    key = "c_ankh"
    name = "Ankh"

    def can_use(self, run, targets):
        # Usable with full joker slots: the other jokers are destroyed first.
        return super().can_use(run, targets) and bool(run.jokers) and run.joker_slots > 1

    def use(self, run, targets):
        if not run.jokers:
            return
        chosen = run.rng.choice("ankh", run.jokers)
        for j in list(run.jokers):
            if j is not chosen and not j.eternal:
                run.remove_joker(j)
        # RULE-UNSURE: the copy keeps state, edition (minus Negative), stickers
        # and extra sell value; its `added` hook runs like any obtained joker.
        dup = JokerInstance(
            key=chosen.key,
            state=copy.deepcopy(chosen.state),
            edition=None if chosen.edition is Edition.NEGATIVE else chosen.edition,
            eternal=chosen.eternal,
            perishable=chosen.perishable,
            rental=chosen.rental,
            debuffed=chosen.debuffed,
            extra_sell_value=chosen.extra_sell_value,
        )
        if len(run.jokers) >= run.joker_slots and dup.edition is not Edition.NEGATIVE:
            return  # every other joker was eternal: no room for the copy
        run.jokers.append(dup)
        added = getattr(dup.defn, "added", None)
        if added is not None:
            added(run, dup)


@register_consumable
class DejaVu(SealSpectral):
    key = "c_deja_vu"
    name = "Deja Vu"
    seal = Seal.RED


@register_consumable
class Hex(SpectralDef):
    key = "c_hex"
    name = "Hex"

    def can_use(self, run, targets):
        return super().can_use(run, targets) and any(j.edition is None for j in run.jokers)

    def use(self, run, targets):
        eligible = [j for j in run.jokers if j.edition is None]
        if not eligible:
            return
        chosen = run.rng.choice("hex", eligible)
        chosen.edition = Edition.POLYCHROME
        for j in list(run.jokers):
            if j is not chosen and not j.eternal:
                run.remove_joker(j)


@register_consumable
class Trance(SealSpectral):
    key = "c_trance"
    name = "Trance"
    seal = Seal.BLUE


@register_consumable
class Medium(SealSpectral):
    key = "c_medium"
    name = "Medium"
    seal = Seal.PURPLE


@register_consumable
class Cryptid(SpectralDef):
    key = "c_cryptid"
    name = "Cryptid"
    targets = (1, 1)

    def use(self, run, targets):
        copies = [t.copy() for t in targets for _ in range(2)]
        run.add_cards_to_deck(copies, to_hand=True)
        refresh_hand_debuffs(run)


@register_consumable
class TheSoul(SpectralDef):
    key = "c_soul"
    name = "The Soul"
    hidden = True

    def can_use(self, run, targets):
        return super().can_use(run, targets) and joker_room(run) > 0

    def use(self, run, targets):
        create_joker(run, Rarity.LEGENDARY, "soul")


@register_consumable
class BlackHole(SpectralDef):
    key = "c_black_hole"
    name = "Black Hole"
    hidden = True

    def use(self, run, targets):
        for h in HAND_ORDER:
            run.level_up(h, 1)
