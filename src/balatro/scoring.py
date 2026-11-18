"""The scoring pipeline.

Order (matches the game closely enough for play; see docs/SPEC.md):

1. Detect the hand type and scoring cards (joker rule flags apply).
2. Boss check: a blocked hand (The Psychic, The Eye, The Mouth) scores 0.
3. Jokers ``before`` (Space Joker, Ride the Bus, Midas Mask, ...).
4. Base chips/mult from the hand's level, then boss ``modify_base`` (The Flint).
5. Each scoring card, left to right, repeated 1 + red seal + joker retriggers:
   card chips -> enhancement -> seal money -> card edition -> jokers ``card_scored``.
6. Each card held in hand, left to right, repeated 1 + red seal + Mime:
   steel x1.5 -> jokers ``card_held``.
7. Jokers left to right: joker edition (foil/holo) -> ``main`` -> every joker's
   ``other_joker`` -> polychrome x1.5.
8. Vouchers ``score_main`` (Observatory, after jokers as in the game).
9. Deck ``final_score`` (Plasma).
10. Score = floor(chips * mult). Jokers ``after``. Glass cards roll to shatter.

``score_hand`` never mutates the run. It returns a :class:`ScoreContext` whose
``money``, ``deferred`` and ``destroyed`` the round engine applies. With
``dry_run=True`` it also works on copies of the jokers/cards and a forked RNG,
so search can evaluate hypothetical plays cheaply.
"""

from __future__ import annotations

import copy
import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from .cards import Card, Edition, Enhancement, Seal, Suit
from .hands import HandResult, HandType, RuleFlags, evaluate_hand, hand_chips_mult
from .registry import DECKS, VOUCHERS

if TYPE_CHECKING:  # pragma: no cover
    from .rng import RNG
    from .state import JokerInstance, Run


@dataclass
class ScoreContext:
    run: "Run"
    played: list[Card]
    held: list[Card]
    result: HandResult
    jokers: list["JokerInstance"]
    flags: RuleFlags
    flag_names: set[str]
    hand_levels: dict[HandType, int]
    rng: "RNG"
    dry_run: bool = False
    chips: float = 0
    mult: float = 0
    money: int = 0
    total: int = 0
    blocked: bool = False
    copying: bool = False
    copier: "JokerInstance | None" = None
    boss_active: bool = False
    # Number of Lucky Card effects that fired on the card currently scoring
    # (read by Lucky Cat in ``card_scored``).
    lucky_triggered: int = 0
    deferred: list[Callable[["Run"], None]] = field(default_factory=list)
    destroyed: list[Card] = field(default_factory=list)
    trace: list[tuple[str, str, float]] = field(default_factory=list)

    # ---------------------------------------------------------------- info
    @property
    def hand(self) -> HandType:
        return self.result.hand

    @property
    def scoring(self) -> list[Card]:
        return self.result.scoring

    def contains(self, h: HandType) -> bool:
        return self.result.has(h)

    @property
    def current_money(self) -> int:
        return self.run.money + self.money

    @property
    def round(self):
        return self.run.round

    @property
    def is_first_hand(self) -> bool:
        r = self.run.round
        return r is not None and r.hands_played == 0

    @property
    def is_final_hand(self) -> bool:
        """True on the last hand of the round (Dusk, Acrobat). The engine has
        already decremented ``hands_left`` when scoring runs."""
        r = self.run.round
        return r is not None and r.hands_left == 0

    def is_face(self, card: Card) -> bool:
        """Face-card test as jokers see it: Pareidolia-aware, and False for
        debuffed cards (as the game's ``Card:is_face``)."""
        return not card.debuffed and card.is_face("pareidolia" in self.flag_names)

    def is_suit(self, card: Card, suit: Suit) -> bool:
        return card.is_suit(suit, self.flags.smeared)

    def joker_index(self, inst: "JokerInstance") -> int:
        for i, j in enumerate(self.jokers):
            if j is inst:
                return i
        return -1

    def joker_right_of(self, inst: "JokerInstance") -> "JokerInstance | None":
        i = self.joker_index(inst)
        return self.jokers[i + 1] if 0 <= i < len(self.jokers) - 1 else None

    def leftmost_joker(self) -> "JokerInstance | None":
        return self.jokers[0] if self.jokers else None

    # ---------------------------------------------------------------- effects
    def add_chips(self, n: float, src: str = "") -> None:
        self.chips += n
        self.trace.append((src, "+chips", n))

    def add_mult(self, n: float, src: str = "") -> None:
        self.mult += n
        self.trace.append((src, "+mult", n))

    def x_mult(self, x: float, src: str = "") -> None:
        self.mult *= x
        self.trace.append((src, "xmult", x))

    def add_money(self, n: int, src: str = "") -> None:
        self.money += n
        self.trace.append((src, "$", n))

    def chance(self, stream: str, numerator: int, denominator: int) -> bool:
        return self.rng.random(stream) < numerator * self.run.prob_mult / denominator

    def defer(self, fn: Callable[["Run"], None]) -> None:
        """Run ``fn(run)`` after scoring (skipped in dry runs). Use for effects
        that touch the run: creating cards/jokers/consumables, etc."""
        self.deferred.append(fn)

    def destroy(self, card: Card) -> None:
        if all(c.uid != card.uid for c in self.destroyed):
            self.destroyed.append(card)

    @contextmanager
    def copy_scope(self, copier: "JokerInstance"):
        prev = (self.copying, self.copier)
        self.copying, self.copier = True, copier
        try:
            yield
        finally:
            self.copying, self.copier = prev


def _card_scored(ctx: ScoreContext, card: Card) -> None:
    src = "" if ctx.dry_run else repr(card)
    ctx.add_chips(card.base_chips(), src)
    e = card.enhancement
    if e is Enhancement.MULT:
        ctx.add_mult(4, "mult card")
    elif e is Enhancement.GLASS:
        ctx.x_mult(2, "glass card")
    ctx.lucky_triggered = 0
    if e is Enhancement.LUCKY:
        if ctx.chance("lucky_mult", 1, 5):
            ctx.add_mult(20, "lucky card")
            ctx.lucky_triggered += 1
        if ctx.chance("lucky_money", 1, 15):
            ctx.add_money(20, "lucky card")
            ctx.lucky_triggered += 1
    if card.seal is Seal.GOLD:
        ctx.add_money(3, "gold seal")
    _edition(ctx, card.edition, src)
    for j in ctx.jokers:
        if not j.debuffed:
            j.defn.card_scored(ctx, j, card)


def _edition(ctx: ScoreContext, ed: Edition | None, src: str, poly: bool = True) -> None:
    if ed is Edition.FOIL:
        ctx.add_chips(50, src + " foil")
    elif ed is Edition.HOLO:
        ctx.add_mult(10, src + " holo")
    elif ed is Edition.POLYCHROME and poly:
        ctx.x_mult(1.5, src + " polychrome")


def _clone_for_dry_run(run: "Run", played: list[Card], held: list[Card]):
    jokers = []
    for j in run.jokers:
        jc = copy.copy(j)
        jc.state = copy.deepcopy(j.state)
        jokers.append(jc)
    return (
        [c.copy(new_uid=False) for c in played],
        [c.copy(new_uid=False) for c in held],
        jokers,
    )


def score_hand(
    run: "Run",
    played: list[Card],
    held: list[Card],
    *,
    dry_run: bool = False,
) -> ScoreContext:
    """Score ``played`` with ``held`` remaining in hand. Pure w.r.t. ``run``
    except that hooks may mutate joker state and cards when not a dry run."""
    if dry_run:
        played, held, jokers = _clone_for_dry_run(run, played, held)
        rng = run.rng.fork("dry")
        levels = dict(run.hand_levels)
    else:
        jokers = list(run.jokers)
        rng = run.rng
        levels = run.hand_levels

    names = set()
    for j in jokers:
        if not j.debuffed:
            names |= j.defn.flags
    flags = RuleFlags(
        four_fingers="four_fingers" in names,
        shortcut="shortcut" in names,
        smeared="smeared" in names,
        splash="splash" in names,
    )
    result = evaluate_hand(played, flags)
    rnd = run.round
    boss = rnd.blind.boss if rnd is not None else None
    boss_active = bool(rnd is not None and rnd.boss_active and boss is not None)
    ctx = ScoreContext(
        run=run, played=played, held=held, result=result, jokers=jokers, flags=flags,
        flag_names=names, hand_levels=levels, rng=rng, dry_run=dry_run, boss_active=boss_active,
    )

    if boss_active and not boss.hand_allowed(run, result):
        # The hand scores 0, but end-of-hand effects still happen in the game:
        # jokers' ``after`` (Ice Cream, Seltzer) and Glass shatter rolls.
        ctx.blocked = True
        ctx.trace.append((boss.name, "blocked", 0))
        _finish(ctx, jokers, result)
        return ctx

    # 3. before
    for j in jokers:
        if not j.debuffed:
            j.defn.before(ctx, j)

    # 4. base
    c, m = hand_chips_mult(result.hand, levels[result.hand])
    ctx.chips, ctx.mult = c, m
    ctx.trace.append((result.hand.value, "base", c * 1000 + m))
    if boss_active:
        boss.modify_base(ctx)

    # 5. scoring cards
    for card in result.scoring:
        if card.debuffed:
            continue
        reps = 1 + (1 if card.seal is Seal.RED else 0)
        for j in jokers:
            if not j.debuffed:
                reps += j.defn.repetitions_scored(ctx, j, card)
        for _ in range(reps):
            _card_scored(ctx, card)

    # 6. held cards
    for card in held:
        if card.debuffed:
            continue
        reps = 1 + (1 if card.seal is Seal.RED else 0)
        for j in jokers:
            if not j.debuffed:
                reps += j.defn.repetitions_held(ctx, j, card)
        for _ in range(reps):
            if card.enhancement is Enhancement.STEEL:
                ctx.x_mult(1.5, "steel card")
            for j in jokers:
                if not j.debuffed:
                    j.defn.card_held(ctx, j, card)

    # 8. jokers
    for j in jokers:
        if j.debuffed:
            continue
        _edition(ctx, j.edition, j.name, poly=False)
        j.defn.main(ctx, j)
        for k in jokers:
            if not k.debuffed:
                k.defn.other_joker(ctx, k, j)
        if j.edition is Edition.POLYCHROME:
            ctx.x_mult(1.5, j.name + " polychrome")

    # 8b. vouchers: consumable-area effects act after jokers (Observatory)
    for v in run.vouchers:
        VOUCHERS[v].score_main(ctx)

    # 9. deck
    deck = DECKS.get(run.deck_key)
    if deck is not None:
        deck.final_score(ctx)

    # 10. total + after
    ctx.total = int(math.floor(ctx.chips * ctx.mult))
    _finish(ctx, jokers, result)
    return ctx


def _finish(ctx: ScoreContext, jokers, result: HandResult) -> None:
    for j in jokers:
        if not j.debuffed:
            j.defn.after(ctx, j)
    for card in result.scoring:
        if card.enhancement is Enhancement.GLASS and not card.debuffed:
            if ctx.chance("glass", 1, 4):
                ctx.destroy(card)
