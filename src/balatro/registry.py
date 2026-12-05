"""Content registries and the base classes content plugs into.

Content (jokers, consumables, vouchers, bosses, tags, decks, stakes) is defined
as subclasses of the ``*Def`` classes below and registered with a decorator::

    @register_joker
    class GreedyJoker(JokerDef):
        key = "j_greedy_joker"
        name = "Greedy Joker"
        rarity = Rarity.COMMON
        cost = 5

        def card_scored(self, ctx, inst, card):
            if card.is_suit(Suit.DIAMONDS, ctx.flags.smeared):
                ctx.add_mult(3, self.name)

Hook rules (see docs/SPEC.md for the full list):

* **Scoring hooks** ``(self, ctx, inst, ...)`` may mutate only ``ctx``,
  ``inst.state`` and the cards they are given. Anything else (creating cards,
  changing money, destroying cards) goes through ``ctx`` helpers so dry-run
  scoring stays side-effect free. When ``ctx.copying`` is true (Blueprint /
  Brainstorm), do not mutate ``inst.state``.
* **Run-event hooks** ``(self, run, inst, **kw)`` may mutate the run.
* **Query hooks** return a value and must not mutate anything.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

if TYPE_CHECKING:  # pragma: no cover
    from .cards import Card
    from .hands import HandType
    from .scoring import ScoreContext
    from .state import JokerInstance, Run


class Rarity(Enum):
    COMMON = 1
    UNCOMMON = 2
    RARE = 3
    LEGENDARY = 4


class ConsumableKind(Enum):
    TAROT = "tarot"
    PLANET = "planet"
    SPECTRAL = "spectral"


# ---------------------------------------------------------------------------
# Jokers
# ---------------------------------------------------------------------------


class JokerDef:
    key: ClassVar[str]
    name: ClassVar[str]
    rarity: ClassVar[Rarity] = Rarity.COMMON
    cost: ClassVar[int] = 4
    blueprint_compatible: ClassVar[bool] = True
    # Allowed stickers (stakes): perishable is disallowed for scaling jokers.
    eternal_compatible: ClassVar[bool] = True
    perishable_compatible: ClassVar[bool] = True
    # Rule flags this joker turns on, e.g. {"four_fingers"}. See RULE_FLAG_NAMES.
    flags: ClassVar[frozenset[str]] = frozenset()
    # If True the joker is never offered in shops/packs unless conditions are met
    # (e.g. Cavendish after Gros Michel dies). Pool code calls ``in_pool``.

    def init_state(self) -> dict[str, Any]:
        return {}

    def in_pool(self, run: "Run") -> bool:
        return True

    # --- query hooks (pure) -------------------------------------------------
    def hand_size_delta(self, run: "Run", inst: "JokerInstance") -> int:
        return 0

    def hands_delta(self, run: "Run", inst: "JokerInstance") -> int:
        return 0

    def discards_delta(self, run: "Run", inst: "JokerInstance") -> int:
        return 0

    def joker_slots_delta(self, run: "Run", inst: "JokerInstance") -> int:
        return 0

    def consumable_slots_delta(self, run: "Run", inst: "JokerInstance") -> int:
        return 0

    def end_of_round_money(self, run: "Run", inst: "JokerInstance") -> int:
        """Money paid at cash-out (Golden Joker, Cloud 9, Rocket, ...)."""
        return 0

    def sell_value_bonus(self, run: "Run", inst: "JokerInstance") -> int:
        return 0

    # --- scoring hooks --------------------------------------------------------
    def before(self, ctx: "ScoreContext", inst: "JokerInstance") -> None:
        """Once, after the hand type is known and before any card scores."""

    def repetitions_scored(self, ctx: "ScoreContext", inst: "JokerInstance", card: "Card") -> int:
        """Extra triggers for a scoring card (Hack, Sock and Buskin, ...)."""
        return 0

    def card_scored(self, ctx: "ScoreContext", inst: "JokerInstance", card: "Card") -> None:
        """Each time a played card scores (per repetition)."""

    def repetitions_held(self, ctx: "ScoreContext", inst: "JokerInstance", card: "Card") -> int:
        """Extra triggers for a card held in hand (Mime)."""
        return 0

    def card_held(self, ctx: "ScoreContext", inst: "JokerInstance", card: "Card") -> None:
        """Each time a card held in hand triggers (Baron, Shoot the Moon, ...)."""

    def main(self, ctx: "ScoreContext", inst: "JokerInstance") -> None:
        """The joker's own turn in the left-to-right joker pass."""

    def other_joker(
        self, ctx: "ScoreContext", inst: "JokerInstance", other: "JokerInstance"
    ) -> None:
        """Called on every joker right after ``other`` takes its main turn
        (Baseball Card)."""

    def after(self, ctx: "ScoreContext", inst: "JokerInstance") -> None:
        """Once, after the score is final (Ice Cream decay, Seltzer countdown)."""

    # --- run-event hooks --------------------------------------------------------
    # Any method named after an event passed to ``Run.emit`` is called with
    # ``(run, inst, **kwargs)``. Core emits these (others are emitted by shop /
    # consumable code and listed in docs/SPEC.md):
    #   blind_selected(blind)       round_start()          discard(cards, first)
    #   hand_played(result)         round_end(boss)        blind_skipped()
    #   added()  (this joker obtained)   removed()   sold()  (this joker)
    #   joker_sold(other)  cards_added(cards)  cards_destroyed(cards)
    #   consumable_used(cons)       shop_enter()  shop_reroll()  shop_exit()
    #   pack_opened(pack)  pack_skipped(pack)  card_bought(item)
    def prevents_death(self, run: "Run", inst: "JokerInstance") -> bool:
        """Mr. Bones. Return True to survive (and handle self-destruction)."""
        return False


# ---------------------------------------------------------------------------
# Consumables
# ---------------------------------------------------------------------------


class ConsumableDef:
    key: ClassVar[str]
    name: ClassVar[str]
    kind: ClassVar[ConsumableKind]
    cost: ClassVar[int] = 3
    # Number of highlighted hand cards the card needs (min, max). (0, 0) = none.
    targets: ClassVar[tuple[int, int]] = (0, 0)
    # Planets only: the hand type this planet levels up.
    hand_type: ClassVar["HandType | None"] = None
    hidden: ClassVar[bool] = False  # e.g. The Soul / Black Hole are rare spawns

    def in_pool(self, run: "Run") -> bool:
        return True

    def can_use(self, run: "Run", targets: list["Card"]) -> bool:
        lo, hi = self.targets
        return lo <= len(targets) <= hi

    def use(self, run: "Run", targets: list["Card"]) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Vouchers, bosses, tags, decks, stakes
# ---------------------------------------------------------------------------


class VoucherDef:
    key: ClassVar[str]
    name: ClassVar[str]
    cost: ClassVar[int] = 10
    requires: ClassVar[str | None] = None  # key of the base voucher for tier-2 vouchers

    def apply(self, run: "Run") -> None:
        """Called once when redeemed. Usually tweaks Run attributes."""

    def score_main(self, ctx: "ScoreContext") -> None:
        """Called during scoring after held cards, before jokers (Observatory)."""


class BossDef:
    key: ClassVar[str]
    name: ClassVar[str]
    min_ante: ClassVar[int] = 1
    showdown: ClassVar[bool] = False  # ante-8 finisher bosses
    size: ClassVar[float] = 2.0  # blind target multiplier (The Wall: 4)
    reward: ClassVar[int] = 5

    def on_blind_start(self, run: "Run") -> None:
        """Round setup (The Water: 0 discards, The Needle: 1 hand, ...)."""

    def debuffs_card(self, run: "Run", card: "Card") -> bool:
        return False

    def hand_allowed(self, run: "Run", result) -> bool:
        """False -> the hand scores nothing (The Psychic, The Eye, The Mouth)."""
        return True

    def modify_base(self, ctx: "ScoreContext") -> None:
        """Adjust base chips/mult (The Flint)."""

    def on_hand_played(self, run: "Run", played: list["Card"]) -> None:
        """Before scoring (The Tooth, The Hook, The Arm, The Ox)."""

    def after_hand(self, run: "Run") -> None:
        """After scoring, before redrawing."""

    def on_discard(self, run: "Run", cards: list["Card"]) -> None:
        pass

    def draws_face_down(self, run: "Run", card: "Card") -> bool:
        return False

    def on_defeat(self, run: "Run") -> None:
        pass

    def on_disable(self, run: "Run") -> None:
        """Undo ``on_blind_start`` effects when disabled mid-round (called by
        ``engine.disable_boss``)."""


class TagDef:
    """Tags respond to run events by method name like jokers do, with signature
    ``(self, run, tag) -> bool``; return True when the tag is consumed."""

    key: ClassVar[str]
    name: ClassVar[str]
    min_ante: ClassVar[int] = 1

    def on_acquire(self, run: "Run", tag) -> bool:
        """Called when obtained. Return True if consumed immediately."""
        return False


class DeckDef:
    key: ClassVar[str]
    name: ClassVar[str]

    def build_cards(self, run: "Run") -> list["Card"]:
        from .cards import standard_deck

        return standard_deck()

    def apply(self, run: "Run") -> None:
        """Called once at run start after the deck is built."""

    def final_score(self, ctx: "ScoreContext") -> None:
        """Last scoring step (Plasma Deck balances chips and mult)."""


class StakeDef:
    key: ClassVar[str]
    name: ClassVar[str]
    level: ClassVar[int] = 1

    def apply(self, run: "Run") -> None:
        """Called at run start for this stake *and every lower stake*."""


# ---------------------------------------------------------------------------
# Registries
# ---------------------------------------------------------------------------

JOKERS: dict[str, JokerDef] = {}
CONSUMABLES: dict[str, ConsumableDef] = {}
VOUCHERS: dict[str, VoucherDef] = {}
BOSSES: dict[str, BossDef] = {}
TAGS: dict[str, TagDef] = {}
DECKS: dict[str, DeckDef] = {}
STAKES: dict[str, StakeDef] = {}

T = TypeVar("T")


def _register(table: dict, prefix: str):
    def deco(cls: type[T]) -> type[T]:
        key = cls.key  # type: ignore[attr-defined]
        if not key.startswith(prefix):
            raise ValueError(f"{cls.__name__}.key {key!r} must start with {prefix!r}")
        if key in table:
            raise ValueError(f"duplicate registration for {key!r}")
        table[key] = cls()
        return cls

    return deco


register_joker = _register(JOKERS, "j_")
register_consumable = _register(CONSUMABLES, "c_")
register_voucher = _register(VOUCHERS, "v_")
register_boss = _register(BOSSES, "bl_")
register_tag = _register(TAGS, "tag_")
register_deck = _register(DECKS, "b_")
register_stake = _register(STAKES, "stake_")


RULE_FLAG_NAMES = frozenset(
    {
        "four_fingers",  # Four Fingers
        "shortcut",  # Shortcut
        "smeared",  # Smeared Joker
        "splash",  # Splash
        "pareidolia",  # Pareidolia: all cards are face cards
        "showman",  # Showman: duplicates allowed in pools
        "oops",  # Oops! All 6s (each copy doubles probabilities)
        "credit_card",  # Credit Card: may go to -$20
        "astronomer",  # Astronomer: planets and celestial packs are free
        "chicot",  # Chicot: boss blind disabled
    }
)


_CONTENT_LOADED = False


def load_all_content() -> None:
    """Import every content module so registries are populated. The package
    walk (which lists directories) runs once per process; later calls, such as
    the one in every ``new_run``, return at once."""
    global _CONTENT_LOADED
    if _CONTENT_LOADED:
        return
    import importlib
    import pkgutil

    from . import content

    for mod in pkgutil.walk_packages(content.__path__, content.__name__ + "."):
        importlib.import_module(mod.name)
    _CONTENT_LOADED = True
