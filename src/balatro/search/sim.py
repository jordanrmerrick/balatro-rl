"""Shared machinery for round search: the agent's belief state, candidate
plays and discards, exact dry-run scoring, and a fast rollout policy.

Hidden information rules (the agent may know only what a player sees):

* The *composition* of the draw pile is known (a player can open the deck
  view); its *order* is not. Samplers sort the unknown cards canonically by
  ``uid`` and shuffle that copy with a local seeded stream, so nothing here ever
  depends on ``run.round.draw_pile`` order.
* Face-down hand cards (The House, The Wheel, ...) are unknown. They join the
  unknown pool and the hand slot is filled with a random pool card for the
  duration of one decision (a single determinization).
* Future game RNG is never touched: dry-run scoring goes through
  :class:`SimRun`, whose ``rng`` is a local :class:`~balatro.rng.RNG`, so
  ``score_hand``'s ``rng.fork`` never reads or advances ``run.rng``.
"""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..cards import Card, Edition, Enhancement, Rank, Seal, Suit
from ..hands import HAND_ORDER, HandType, RuleFlags
from ..rng import RNG
from ..scoring import score_hand

if TYPE_CHECKING:  # pragma: no cover
    from ..state import RoundState, Run

HAND_RANK = {h: i for i, h in enumerate(HAND_ORDER)}


# ---------------------------------------------------------------------------
# Scoring through a view of the run
# ---------------------------------------------------------------------------


class SimRun:
    """View of a ``Run`` for dry-run scoring of hypothetical states.

    ``round`` is a shallow copy of the real round with the simulated
    ``hand`` / ``hands_left`` / ``hands_played`` (so Dusk, Acrobat and
    first-hand jokers see the simulated position), and ``rng`` is a local
    stream. Every other attribute is read from the real run; assignments land
    on the view, never on the run."""

    def __init__(self, run: Run, round_: RoundState, rng: RNG):
        self.__dict__["_run"] = run
        self.__dict__["round"] = round_
        self.__dict__["rng"] = rng

    def __getattr__(self, name):
        return getattr(self.__dict__["_run"], name)

    def __setattr__(self, name, value):
        # A misbehaving hook that assigns to the run only shadows the view.
        self.__dict__[name] = value


class Scorer:
    """Exact dry-run scores for hypothetical plays, memoized per decision.

    ``hands_left`` / ``hands_played`` are the values *before* the play; the
    view mirrors the engine, which scores after decrementing ``hands_left``
    and before incrementing ``hands_played``."""

    def __init__(self, run: Run, seed: str):
        self.run = run
        self.rng = RNG(f"search-score/{seed}")
        self._views: dict[tuple[int, int], SimRun] = {}
        self._cache: dict[tuple, tuple[int, HandType]] = {}
        self.calls = 0

    def _view(self, hands_left: int, hands_played: int) -> SimRun:
        key = (hands_left, hands_played)
        v = self._views.get(key)
        if v is None:
            r = copy.copy(self.run.round)
            r.hands_left = max(0, hands_left - 1)
            r.hands_played = hands_played
            v = SimRun(self.run, r, self.rng)
            self._views[key] = v
        return v

    def score(self, played: list[Card], held: list[Card], hands_left: int,
              hands_played: int) -> tuple[int, HandType]:
        key = (tuple(c.uid for c in played), frozenset(c.uid for c in held),
               hands_left, hands_played)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        self.calls += 1
        view = self._view(hands_left, hands_played)
        view.round.hand = list(held)
        ctx = score_hand(view, played, held, dry_run=True)
        out = (0 if ctx.blocked else ctx.total, ctx.hand)
        self._cache[key] = out
        return out


# ---------------------------------------------------------------------------
# Belief state
# ---------------------------------------------------------------------------


@dataclass
class Belief:
    """What the agent knows about the current round."""

    hand: list[Card]  # hand as the agent sees it (face-down slots determinized)
    pool: list[Card]  # unknown cards still to come, canonical (uid) order
    need: int  # chips still required to clear the blind
    target: int
    hands_left: int
    discards_left: int
    hands_played: int
    hand_limit: int  # draw_to_hand refills to this many cards
    flags: RuleFlags
    forced_uid: int | None


def card_sig(c: Card) -> str:
    """A card's visible identity, for seeding: unlike ``uid`` it does not
    depend on how many cards the process created before."""
    if c.face_down:
        return "x"
    parts = (int(c.rank), c.suit.value, c.enhancement, c.edition, c.seal, c.perma_bonus)
    return ":".join("" if p is None else (p.value if hasattr(p, "value") else str(p))
                    for p in parts)


def hand_sig(hand: list[Card]) -> str:
    return ",".join(card_sig(c) for c in hand)


def canonical(cards_: list[Card]) -> list[Card]:
    # RULE-UNSURE: the player knows the remaining deck's composition (deck
    # view) but not its order; canonical uid order erases the order.
    return sorted(cards_, key=lambda c: c.uid)


def build_belief(run: Run, rng_seed: str) -> Belief:
    r = run.round
    assert r is not None
    hidden = [c for c in r.hand if c.face_down]
    pool = canonical(list(r.draw_pile) + hidden)
    hand = list(r.hand)
    if hidden:
        # RULE-UNSURE: face-down hand cards are unknown to the player; they are
        # determinized once per decision from the unknown pool.
        shuffled = list(pool)
        RNG(f"search-facedown/{rng_seed}").shuffle("facedown", shuffled)
        fill = iter(shuffled[: len(hidden)])
        hand = [next(fill) if c.face_down else c for c in r.hand]
        used = {c.uid for c in hand}
        pool = [c for c in pool if c.uid not in used]
    return Belief(
        hand=hand,
        pool=pool,
        need=r.target - r.score,
        target=r.target,
        hands_left=r.hands_left,
        discards_left=r.discards_left,
        hands_played=r.hands_played,
        hand_limit=run.hand_size + r.state.get("hand_size_mod", 0),
        flags=run.rule_flags(),
        forced_uid=r.forced_card_uid,
    )


def sample_orders(pool: list[Card], n: int, seed: str) -> list[list[Card]]:
    """``n`` random draw orders of ``pool`` (cards are drawn from the front)."""
    rng = RNG(f"search-sample/{seed}")
    out = []
    for _ in range(n):
        p = list(pool)
        rng.shuffle("pile", p)
        out.append(p)
    return out


# ---------------------------------------------------------------------------
# Card values and candidate plays
# ---------------------------------------------------------------------------


def card_value(c: Card) -> float:
    """Heuristic worth of keeping a card (higher = keep). Used to choose which
    non-essential cards to discard or dump."""
    if c.debuffed:
        return -1.0
    v = float(c.base_chips())
    e = c.enhancement
    if e is Enhancement.MULT or e is Enhancement.LUCKY:
        v += 20
    elif e is Enhancement.GLASS:
        v += 40
    elif e is Enhancement.STEEL:
        v += 60  # good held in hand
    elif e is Enhancement.WILD:
        v += 10
    elif e is Enhancement.GOLD:
        v += 15
    if c.edition is Edition.FOIL:
        v += 25
    elif c.edition is Edition.HOLO:
        v += 30
    elif c.edition is Edition.POLYCHROME:
        v += 50
    if c.seal is Seal.RED:
        v += 15
    elif c.seal is not None:
        v += 5
    return v


def _straight_rank_sets(ranks: set[int], flags: RuleFlags) -> list[tuple[int, ...]]:
    """Rank sequences (ace may be 1 or 14) forming a straight."""
    need = 4 if flags.four_fingers else 5
    vals = set(ranks)
    if 14 in vals:
        vals.add(1)
    out: list[tuple[int, ...]] = []
    if not flags.shortcut:
        for length in range(5, need - 1, -1):
            for s in range(1, 16 - length):
                seq = tuple(range(s, s + length))
                if all(x in vals for x in seq):
                    out.append(seq)
            if out:
                break
        return out
    for length in range(5, need - 1, -1):
        for combo in itertools.combinations(sorted(vals), length):
            if 1 in combo and 14 in combo:
                continue
            if all(1 <= b - a <= 2 for a, b in itertools.pairwise(combo)):
                out.append(combo)
        if out:
            break
    return out


def _straight_picks(hand: list[Card], members: list[int], flags: RuleFlags) -> list[tuple[int, ...]]:
    best_of_rank: dict[int, int] = {}
    for i in members:
        c = hand[i]
        if c.is_stone:
            continue
        r = int(c.rank)
        j = best_of_rank.get(r)
        if j is None or card_value(c) > card_value(hand[j]):
            best_of_rank[r] = i
    if 14 in best_of_rank:
        best_of_rank[1] = best_of_rank[14]
    return [tuple(sorted(best_of_rank[r] for r in seq))
            for seq in _straight_rank_sets(set(best_of_rank), flags)]


def candidate_plays(hand: list[Card], flags: RuleFlags) -> list[tuple[int, ...]]:
    """A small set of structurally strong plays (index tuples into ``hand``):
    best high card, every rank group, two pair, full house, flushes, straights
    and straight flushes. Stone cards are added as free chips where room."""
    n = len(hand)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: -card_value(hand[i]))
    groups: dict[Rank, list[int]] = {}
    for i in order:
        c = hand[i]
        if not c.is_stone:
            groups.setdefault(c.rank, []).append(i)
    stones = [i for i in order if hand[i].is_stone and not hand[i].debuffed]
    out: set[tuple[int, ...]] = set()
    singles = [i for i in order if not hand[i].is_stone]
    out.add((singles[0] if singles else order[0],))
    multi = sorted((g for g in groups.values() if len(g) >= 2),
                   key=lambda g: (len(g), hand[g[0]].rank), reverse=True)
    for g in multi:
        out.add(tuple(g[:5]))
    pairs = sorted(multi, key=lambda g: hand[g[0]].rank, reverse=True)
    if len(pairs) >= 2:
        out.add(tuple(pairs[0][:2] + pairs[1][:2]))
    trips = [g for g in multi if len(g) >= 3]
    if trips:
        t = trips[0]
        rest = [g for g in pairs if g is not t]
        if rest:
            out.add(tuple(t[:3] + rest[0][:2]))
    need = 4 if flags.four_fingers else 5
    for suit in Suit:
        members = [i for i in order if hand[i].is_suit(suit, flags.smeared)]
        if len(members) >= need:
            out.add(tuple(members[:5]))
            out.update(_straight_picks(hand, members, flags))
    if n >= need:
        out.update(_straight_picks(hand, list(range(n)), flags))
    if flags.splash:
        filled = set()
        for cand in out:
            extra = [i for i in order if i not in cand][: 5 - len(cand)]
            filled.add(tuple(cand) + tuple(extra))
        out |= filled
    if stones:
        filled = set()
        for cand in out:
            extra = [i for i in stones if i not in cand][: 5 - len(cand)]
            if extra:
                filled.add(tuple(cand) + tuple(extra))
        out |= filled
    return [tuple(sorted(c)) for c in out]


def fill_with_junk(hand: list[Card], idx: tuple[int, ...], keep: set[int] = frozenset()
                   ) -> tuple[int, ...]:
    """``idx`` plus the lowest-value other cards, up to 5 played cards. Playing
    junk alongside a hand cycles it out at no extra cost."""
    room = 5 - len(idx)
    if room <= 0:
        return idx
    rest = sorted((i for i in range(len(hand)) if i not in idx and i not in keep),
                  key=lambda i: card_value(hand[i]))
    return tuple(sorted(idx + tuple(rest[:room])))


def draw_keeps(hand: list[Card], flags: RuleFlags) -> list[tuple[int, ...]]:
    """Partial hands worth drawing to: flush draws and straight draws."""
    n = len(hand)
    order = sorted(range(n), key=lambda i: -card_value(hand[i]))
    need = 4 if flags.four_fingers else 5
    out: list[tuple[int, ...]] = []
    for suit in Suit:
        members = [i for i in order if hand[i].is_suit(suit, flags.smeared)]
        if need - 2 <= len(members) < need:
            out.append(tuple(sorted(members)))
    # Straight draws: need-1 distinct ranks inside a window of 5.
    best_of_rank: dict[int, int] = {}
    for i in order:
        c = hand[i]
        if not c.is_stone and int(c.rank) not in best_of_rank:
            best_of_rank[int(c.rank)] = i
    if 14 in best_of_rank:
        best_of_rank[1] = best_of_rank[14]
    span = 6 if flags.shortcut else 5
    seen = set()
    for lo in range(1, 15):
        window = [r for r in range(lo, lo + span) if r in best_of_rank]
        if len(window) == need - 1:
            k = tuple(sorted({best_of_rank[r] for r in window}))
            if k not in seen:
                seen.add(k)
                out.append(k)
    return out


def discard_for_keep(hand: list[Card], keep: set[int], forced: int | None
                     ) -> tuple[int, ...] | None:
    """Discard up to five of the non-kept cards (lowest value first)."""
    rest = sorted((i for i in range(len(hand)) if i not in keep and i != forced),
                  key=lambda i: card_value(hand[i]))
    if forced is not None:
        chosen = [forced] + rest[:4]
    else:
        chosen = rest[:5]
    if not chosen:
        return None
    return tuple(sorted(chosen))


# ---------------------------------------------------------------------------
# Fast rollout
# ---------------------------------------------------------------------------


@dataclass
class RolloutResult:
    cleared: bool
    hands_used: int
    discards_used: int
    scored: int


def best_structural_play(scorer: Scorer, hand: list[Card], flags: RuleFlags,
                         hands_left: int, hands_played: int
                         ) -> tuple[int, HandType, tuple[int, ...]]:
    best = (-1, HandType.HIGH_CARD, ())
    for idx in candidate_plays(hand, flags):
        ids = set(idx)
        played = [hand[i] for i in idx]
        held = [c for i, c in enumerate(hand) if i not in ids]
        s, h = scorer.score(played, held, hands_left, hands_played)
        if s > best[0] or (s == best[0] and len(idx) < len(best[2])):
            best = (s, h, idx)
    return best


def rollout_keep(hand: list[Card], flags: RuleFlags, best_idx: tuple[int, ...],
                 best_hand: HandType) -> set[int]:
    """What the rollout keeps when it discards: a flush/straight draw if the
    best made hand is weaker, else the best play's cards."""
    if HAND_RANK[best_hand] < HAND_RANK[HandType.STRAIGHT]:
        draws = draw_keeps(hand, flags)
        need = 4 if flags.four_fingers else 5
        strong = [d for d in draws if len(d) >= need - 1]
        if strong:
            return set(max(strong, key=lambda d: (len(d), sum(card_value(hand[i]) for i in d))))
    return set(best_idx)


def rollout(scorer: Scorer, hand: list[Card], order: list[Card], pos: int, need: int,
            hands_left: int, discards_left: int, hands_played: int, hand_limit: int,
            flags: RuleFlags) -> RolloutResult:
    """Play out the rest of a round with a fast heuristic policy.

    Each turn it finds the best structural play. It wins if that clears
    ``need``; otherwise it discards toward a draw when behind pace (best play
    times hands left is short of ``need``) and discards remain, else it plays
    the best hand (filled with junk to cycle cards)."""
    hand = list(hand)
    hands_used = discards_used = scored = 0
    while hands_left > 0:
        s, h, idx = best_structural_play(scorer, hand, flags, hands_left, hands_played)
        if not idx:
            break
        if s >= need:
            return RolloutResult(True, hands_used + 1, discards_used, scored + s)
        if discards_left > 0 and s * hands_left < need:
            keep = rollout_keep(hand, flags, idx, h)
            disc = discard_for_keep(hand, keep, None)
            if disc:
                ids = set(disc)
                hand = [c for i, c in enumerate(hand) if i not in ids]
                k = max(0, hand_limit - len(hand))
                hand.extend(order[pos:pos + k])
                pos += k
                discards_left -= 1
                discards_used += 1
                continue
        if hands_left > 1:
            filled = fill_with_junk(hand, idx)
            if filled != idx:
                ids = set(filled)
                fs, _ = scorer.score([hand[i] for i in filled],
                                     [c for i, c in enumerate(hand) if i not in ids],
                                     hands_left, hands_played)
                if fs >= s:
                    s, idx = fs, filled
        ids = set(idx)
        hand = [c for i, c in enumerate(hand) if i not in ids]
        need -= s
        scored += s
        hands_left -= 1
        hands_used += 1
        hands_played += 1
        k = max(0, hand_limit - len(hand))
        hand.extend(order[pos:pos + k])
        pos += k
    return RolloutResult(False, hands_used, discards_used, scored)
