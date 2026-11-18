"""Run state: everything that persists across a run, plus per-round state."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .cards import Card, Edition, next_uid
from .hands import HAND_ORDER, HandType, RuleFlags
from .registry import (
    BOSSES,
    CONSUMABLES,
    JOKERS,
    TAGS,
    VOUCHERS,
    BossDef,
    ConsumableDef,
    JokerDef,
    TagDef,
)
from .rng import RNG


class Phase(Enum):
    BLIND_SELECT = "blind_select"
    ROUND = "round"
    SHOP = "shop"
    PACK = "pack"
    GAME_OVER = "game_over"
    WON = "won"


BLIND_NAMES = ("small", "big", "boss")


@dataclass(eq=False)
class JokerInstance:
    key: str
    state: dict[str, Any] = field(default_factory=dict)
    edition: Edition | None = None
    eternal: bool = False
    perishable: int | None = None  # rounds left; None = not perishable
    rental: bool = False
    debuffed: bool = False
    extra_sell_value: int = 0  # Egg, Gift Card
    uid: int = field(default_factory=next_uid)

    @property
    def defn(self) -> JokerDef:
        return JOKERS[self.key]

    @property
    def name(self) -> str:
        return self.defn.name

    def __repr__(self) -> str:
        return f"<{self.key}{'/' + self.edition.value if self.edition else ''} {self.state or ''}>"


@dataclass(eq=False)
class ConsumableInstance:
    key: str
    edition: Edition | None = None  # only NEGATIVE is meaningful
    extra_sell_value: int = 0  # Gift Card
    uid: int = field(default_factory=next_uid)

    @property
    def defn(self) -> ConsumableDef:
        return CONSUMABLES[self.key]

    def __repr__(self) -> str:
        return f"<{self.key}>"


@dataclass(eq=False)
class TagInstance:
    key: str
    state: dict[str, Any] = field(default_factory=dict)
    uid: int = field(default_factory=next_uid)

    @property
    def defn(self) -> TagDef:
        return TAGS[self.key]


@dataclass
class BlindInfo:
    kind: str  # "small" | "big" | "boss"
    boss_key: str | None = None
    tag_key: str | None = None  # tag offered for skipping (small/big only)
    state: str = "upcoming"  # upcoming | current | defeated | skipped

    @property
    def boss(self) -> BossDef | None:
        return BOSSES[self.boss_key] if self.boss_key else None


@dataclass
class RoundState:
    target: int
    blind: BlindInfo
    draw_pile: list[Card]
    hand: list[Card] = field(default_factory=list)
    discard_pile: list[Card] = field(default_factory=list)
    hands_left: int = 4
    discards_left: int = 3
    hand_size: int = 8
    score: int = 0
    hands_played: int = 0
    discards_used: int = 0
    hand_types_played: list[HandType] = field(default_factory=list)
    boss_active: bool = False  # False for small/big, or when the boss is disabled
    boss_triggered: bool = False  # set by boss effects (Matador)
    forced_card_uid: int | None = None  # Cerulean Bell
    state: dict[str, Any] = field(default_factory=dict)  # scratch for bosses


@dataclass(eq=False)
class ShopItem:
    """One item in the shop's main row (or a booster-pack choice).

    kind: "joker" | "consumable" | "card" (playing card)."""

    kind: str
    key: str | None = None  # joker / consumable key; None for playing cards
    card: Card | None = None  # playing card, when kind == "card"
    edition: Edition | None = None
    cost: int = 0
    eternal: bool = False
    perishable: bool = False
    rental: bool = False
    uid: int = field(default_factory=next_uid)


@dataclass(eq=False)
class PackItem:
    """A booster pack. kind: "arcana" | "celestial" | "spectral" | "standard" |
    "buffoon"; size: "normal" | "jumbo" | "mega"."""

    kind: str
    size: str = "normal"
    cost: int = 4
    uid: int = field(default_factory=next_uid)


@dataclass
class ShopState:
    """Owned by the shop module; core only creates/clears it.

    Tags edit this in their ``shop_enter`` hook (e.g. set an item's cost to 0).
    The next reroll costs ``reroll_cost``; after a paid reroll the shop sets
    ``reroll_cost += 1`` (so a tag can set it to 0 for D6 Tag)."""

    cards: list[ShopItem] = field(default_factory=list)
    vouchers: list[str] = field(default_factory=list)
    packs: list[PackItem] = field(default_factory=list)
    reroll_cost: int = 5
    free_rerolls: int = 0
    state: dict[str, Any] = field(default_factory=dict)


@dataclass
class PackState:
    """Owned by the shop module: an open booster pack."""

    pack: PackItem
    choices: list[ShopItem]
    picks_left: int
    return_phase: Phase = Phase.SHOP
    state: dict[str, Any] = field(default_factory=dict)


class Run:
    """A whole run. Construct with :func:`balatro.engine.new_run`."""

    def __init__(self, seed: int | str = 0):
        self.seed = seed
        self.rng = RNG(seed)
        self.deck_key = ""  # "" = plain baseline deck
        self.stake = 1
        self.phase = Phase.BLIND_SELECT

        # Player resources
        self.deck: list[Card] = []
        self.jokers: list[JokerInstance] = []
        self.consumables: list[ConsumableInstance] = []
        self.vouchers: list[str] = []
        self.tags: list[TagInstance] = []
        self.money = 4

        # Base values (decks/vouchers/stakes change these directly; jokers use
        # the *_delta query hooks instead).
        self.base_hand_size = 8
        self.base_hands = 4
        self.base_discards = 3
        self.base_joker_slots = 5
        self.base_consumable_slots = 2

        # Economy / shop knobs (vouchers, decks, stakes)
        self.shop_slots = 2
        self.booster_slots = 2
        self.voucher_slots = 1
        self.interest_cap = 25  # interest computed on money up to this amount
        self.interest_per_5 = 1
        self.no_interest = False  # Green Deck
        self.money_per_hand = 1
        self.money_per_discard = 0  # Green Deck
        self.small_blind_reward = 3
        self.big_blind_reward = 4
        self.discount = 0.0  # Clearance Sale 0.25 / Liquidation 0.5
        self.reroll_base = 5
        self.reroll_discount = 0
        self.edition_rate = 1.0
        self.joker_rate = 20.0
        self.tarot_rate = 4.0
        self.planet_rate = 4.0
        self.spectral_rate = 0.0
        self.playing_card_rate = 0.0
        self.playing_card_editions = False  # Illusion
        self.boss_rerolls = 0  # Director's Cut: 1 (per ante), Retcon: unlimited (-1)
        self.blind_size_mult = 1.0  # Plasma Deck: 2.0
        self.scaling = 1  # blind-size table: 1 white..red, 2 green+, 3 purple+
        self.win_ante = 8
        self.endless = False
        self.sticker_odds = {"eternal": 0.0, "perishable": 0.0, "rental": 0.0}

        # Progress
        self.ante = 1
        self.round_num = 0  # rounds played (increments when a blind starts)
        self.blinds: list[BlindInfo] = []
        self.blind_index = 0
        self.round: RoundState | None = None
        self.shop: ShopState | None = None
        self.pack: PackState | None = None
        self.used_bosses: set[str] = set()

        # Hands
        self.hand_levels: dict[HandType, int] = {h: 1 for h in HAND_ORDER}
        self.hand_play_counts: dict[HandType, int] = {h: 0 for h in HAND_ORDER}
        self.last_hand_played: HandType | None = None

        # Misc trackers content may read/write. Use namespaced keys, e.g.
        # "last_tarot_or_planet" (The Fool), "tarots_used" (Fortune Teller).
        self.flags: dict[str, Any] = {}
        self.log: list[str] = []
        self.won = False

    # ------------------------------------------------------------------ copies
    def clone(self) -> "Run":
        """Deep copy (for search). Registries are shared, state is not."""
        return copy.deepcopy(self)

    # ------------------------------------------------------------- derived
    def active_jokers(self) -> list[JokerInstance]:
        return [j for j in self.jokers if not j.debuffed]

    def rule_flags(self) -> RuleFlags:
        names = self.flag_set()
        return RuleFlags(
            four_fingers="four_fingers" in names,
            shortcut="shortcut" in names,
            smeared="smeared" in names,
            splash="splash" in names,
        )

    def flag_set(self) -> set[str]:
        out: set[str] = set()
        for j in self.active_jokers():
            out |= j.defn.flags
        return out

    def flag_count(self, name: str) -> int:
        return sum(1 for j in self.active_jokers() if name in j.defn.flags)

    @property
    def prob_mult(self) -> int:
        """Multiplier on 'N in M' numerators (Oops! All 6s doubles per copy)."""
        return 2 ** self.flag_count("oops")

    def chance(self, stream: str, numerator: int, denominator: int) -> bool:
        """Roll an 'numerator in denominator' chance, honoring Oops! All 6s."""
        return self.rng.random(stream) < (numerator * self.prob_mult) / denominator

    def _sum_delta(self, hook: str) -> int:
        return sum(getattr(j.defn, hook)(self, j) for j in self.active_jokers())

    @property
    def hand_size(self) -> int:
        return self.base_hand_size + self._sum_delta("hand_size_delta")

    @property
    def hands_per_round(self) -> int:
        return self.base_hands + self._sum_delta("hands_delta")

    @property
    def discards_per_round(self) -> int:
        return self.base_discards + self._sum_delta("discards_delta")

    @property
    def joker_slots(self) -> int:
        neg = sum(1 for j in self.jokers if j.edition is Edition.NEGATIVE)
        return self.base_joker_slots + neg + self._sum_delta("joker_slots_delta")

    @property
    def consumable_slots(self) -> int:
        neg = sum(1 for c in self.consumables if c.edition is Edition.NEGATIVE)
        return self.base_consumable_slots + neg + self._sum_delta("consumable_slots_delta")

    @property
    def debt_limit(self) -> int:
        return -20 if "credit_card" in self.flag_set() else 0

    def can_afford(self, cost: int) -> bool:
        return self.money - cost >= self.debt_limit

    def has_voucher(self, key: str) -> bool:
        return key in self.vouchers

    @property
    def current_blind(self) -> BlindInfo | None:
        if 0 <= self.blind_index < len(self.blinds):
            return self.blinds[self.blind_index]
        return None

    def joker_sell_value(self, inst: JokerInstance) -> int:
        from .shop.items import EDITION_SURCHARGE

        if inst.rental:
            cost = 1  # rentals are priced at $1, so they sell for $1 (+ extra value)
        else:
            cost = self.item_cost(inst.defn.cost + EDITION_SURCHARGE.get(inst.edition, 0))
        base = max(1, cost // 2)
        return base + inst.extra_sell_value + inst.defn.sell_value_bonus(self, inst)

    def item_cost(self, base_cost: int) -> int:
        """Shop price after vouchers' discount (rounded like the game)."""
        import math

        return max(1, math.floor((base_cost + 0.5) * (1 - self.discount)))

    # ------------------------------------------------------------- events
    def emit(self, event: str, **kwargs) -> None:
        """Call ``event`` on every active joker (left to right), then tags and
        the deck. Hooks are looked up by method name; missing ones are skipped."""
        for j in list(self.active_jokers()):
            if j not in self.jokers:
                continue  # removed by an earlier hook
            fn = getattr(j.defn, event, None)
            if fn is not None:
                fn(self, j, **kwargs)
        for t in list(self.tags):
            fn = getattr(t.defn, event, None)
            if fn is not None and fn(self, t, **kwargs):
                if t in self.tags:
                    self.tags.remove(t)
        from .registry import DECKS

        deck = DECKS.get(self.deck_key)
        fn = getattr(deck, event, None) if deck is not None else None
        if fn is not None:
            fn(self, **kwargs)

    # ------------------------------------------------------------- helpers for content
    def add_joker(self, key: str, edition: Edition | None = None, *, force: bool = False,
                  eternal: bool = False, perishable: bool = False, rental: bool = False
                  ) -> JokerInstance | None:
        """Add a joker if there is room (or ``force``). Returns it or None."""
        if not force and edition is not Edition.NEGATIVE and len(self.jokers) >= self.joker_slots:
            return None
        d = JOKERS[key]
        inst = JokerInstance(key=key, state=d.init_state(), edition=edition, eternal=eternal,
                             perishable=5 if perishable else None, rental=rental)
        self.jokers.append(inst)
        fn = getattr(d, "added", None)
        if fn is not None:
            fn(self, inst)
        return inst

    def remove_joker(self, inst: JokerInstance, *, destroyed: bool = True) -> None:
        if inst in self.jokers:
            self.jokers.remove(inst)
            fn = getattr(inst.defn, "removed", None)
            if fn is not None:
                fn(self, inst)

    def add_consumable(self, key: str, edition: Edition | None = None, *,
                       force: bool = False) -> ConsumableInstance | None:
        if (not force and edition is not Edition.NEGATIVE
                and len(self.consumables) >= self.consumable_slots):
            return None
        inst = ConsumableInstance(key=key, edition=edition)
        self.consumables.append(inst)
        return inst

    def add_cards_to_deck(self, new_cards: list[Card], *, to_hand: bool = False) -> None:
        """Add playing cards to the deck (and to the hand mid-round if asked)."""
        self.deck.extend(new_cards)
        if self.round is not None:
            if to_hand:
                self.round.hand.extend(new_cards)
            else:
                self.round.draw_pile.extend(new_cards)
        self.emit("cards_added", cards=list(new_cards))

    def destroy_cards(self, doomed: list[Card]) -> None:
        """Remove playing cards from the deck and from every round pile."""
        ids = {c.uid for c in doomed}
        if not ids:
            return
        self.deck = [c for c in self.deck if c.uid not in ids]
        if self.round is not None:
            r = self.round
            r.hand = [c for c in r.hand if c.uid not in ids]
            r.draw_pile = [c for c in r.draw_pile if c.uid not in ids]
            r.discard_pile = [c for c in r.discard_pile if c.uid not in ids]
        self.emit("cards_destroyed", cards=list(doomed))

    def level_up(self, hand: HandType, amount: int = 1) -> None:
        self.hand_levels[hand] = max(1, self.hand_levels[hand] + amount)

    def earn(self, amount: int) -> None:
        self.money += amount

    def note(self, msg: str) -> None:
        self.log.append(msg)

    def redeem_voucher(self, key: str) -> None:
        if key not in self.vouchers:
            self.vouchers.append(key)
            VOUCHERS[key].apply(self)
