"""Monte Carlo round search: :class:`SearchRoundPolicy`.

Per decision (``act``):

1. Score every legal play exactly with ``score_hand(dry_run=True)``. If one
   clears the blind, play the highest-scoring one.
2. Otherwise build a pruned candidate set instead of all 436 actions:
   the top plays by score (each also in a "junk-filled" variant that cycles
   low-value cards), and discards built from the top candidate keeps
   (structural made hands, flush/straight draws, keep-nothing).
3. Estimate each candidate by Monte Carlo: ``samples`` random draw orders of
   the *known composition* of unseen cards (never the real pile order), shared
   across candidates (common random numbers), each followed by the fast
   rollout policy from :mod:`balatro.search.sim` for the remaining hands.
4. Pick the candidate maximizing P(clear), tie-broken by fewer hands then
   fewer discards used, then by expected progress toward the target.

With ``prune=True`` candidates are evaluated by successive halving: half the
samples on all candidates, then the rest on the better half.

Cost on a plain deck (no jokers): ~3 ms when a winning play exists, else
about ``samples * candidates / 2`` rollouts of ~0.2-0.5 ms each. Measured mean
over whole runs: ~35 ms per decision at the default ``samples=32`` and ~70 ms
at ``samples=64``. Each joker adds roughly 10 us per scored candidate.
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import actions as A
from ..engine import legal_actions
from ..state import Phase, Run
from .sim import (
    Belief,
    RolloutResult,
    Scorer,
    build_belief,
    candidate_plays,
    card_value,
    discard_for_keep,
    draw_keeps,
    rollout,
    sample_orders,
)

# Tie-break weights. Their total stays below 1/128, so they only order
# candidates whose clear probabilities are equal at up to 128 samples.
HAND_COST = 1e-3
DISCARD_COST = 5e-4
PROGRESS_BONUS = 1e-3


def decision_seed(policy_seed: int | str, run: Run) -> str:
    """Seed for a decision's local streams, built only from visible state."""
    r = run.round
    assert r is not None
    hand = ",".join("x" if c.face_down else str(c.uid) for c in r.hand)
    return f"{policy_seed}/{run.round_num}/{r.hands_left}/{r.discards_left}/{r.score}/{hand}"


@dataclass
class Candidate:
    action: A.Action
    is_play: bool
    idx: tuple[int, ...]
    immediate: int = 0  # dry-run score of a play
    n: int = 0
    cleared: int = 0
    hands: int = 0
    discards: int = 0
    progress: float = 0.0

    def add(self, res: RolloutResult, need: int) -> None:
        self.n += 1
        self.cleared += res.cleared
        self.hands += res.hands_used
        self.discards += res.discards_used
        self.progress += min(1.0, res.scored / need) if need > 0 else 1.0

    @property
    def p_clear(self) -> float:
        return self.cleared / self.n if self.n else 0.0

    @property
    def value(self) -> float:
        if not self.n:
            return float("-inf")
        return (self.cleared - HAND_COST * self.hands - DISCARD_COST * self.discards
                + PROGRESS_BONUS * self.progress) / self.n


class SearchRoundPolicy:
    """Monte Carlo search over a pruned action set (see module docstring).

    Args:
        samples: draw-order samples per candidate.
        seed: policy seed; decisions are deterministic given visible state.
        play_candidates: distinct top play scores to consider.
        discard_candidates: max discard candidates.
        prune: evaluate with successive halving.
    """

    def __init__(self, samples: int = 32, seed: int | str = 0, play_candidates: int = 3,
                 discard_candidates: int = 8, prune: bool = True):
        self.samples = samples
        self.seed = seed
        self.play_candidates = play_candidates
        self.discard_candidates = discard_candidates
        self.prune = prune
        self.last_stats: dict = {}

    # ------------------------------------------------------------------ act
    def act(self, run: Run) -> A.Action:
        assert run.phase is Phase.ROUND and run.round is not None
        key = decision_seed(self.seed, run)
        belief = build_belief(run, key)
        scorer = Scorer(run, key)
        legal = legal_actions(run)
        plays = [a for a in legal if isinstance(a, A.PlayHand)]
        legal_discards = {a.cards for a in legal if isinstance(a, A.Discard)}
        hand = belief.hand
        if not plays:
            raise RuntimeError("no legal PlayHand: the hand is empty")

        scored: list[tuple[int, A.PlayHand]] = []
        for a in plays:
            ids = set(a.cards)
            s, _ = scorer.score([hand[i] for i in a.cards],
                                [c for i, c in enumerate(hand) if i not in ids],
                                belief.hands_left, belief.hands_played)
            scored.append((s, a))
        best_s, best_a = max(scored, key=lambda t: (t[0], -len(t[1].cards)))
        self.last_stats = {"candidates": 0, "score_calls": scorer.calls}
        if best_s >= belief.need or (belief.hands_left <= 1 and not legal_discards):
            return best_a

        cands = self._play_candidates(scored, hand, belief)
        if legal_discards:
            cands += self._discard_candidates(scorer, belief, legal_discards)
        if len(cands) == 1:
            return cands[0].action

        orders = sample_orders(belief.pool, self.samples, key)
        active = cands
        if self.prune and len(cands) > 2:
            # Successive halving with doubling chunks: every survivor sees the
            # same sample prefix, the finalists see all ``samples`` orders.
            used, chunk = 0, max(4, self.samples // 4)
            while used < self.samples:
                take = orders[used:used + chunk]
                for c in active:
                    self._evaluate(c, scorer, belief, take)
                used += len(take)
                # Only prune once some candidate has cleared: with zero clears
                # everywhere the ranking is just tie-break noise, and pruning
                # could drop the only line that can win (e.g. a flush draw).
                if (len(active) > 2 and used < self.samples
                        and any(c.cleared for c in active)):
                    active = sorted(active, key=lambda c: c.value,
                                    reverse=True)[: (len(active) + 1) // 2]
                chunk *= 2
        else:
            for c in cands:
                self._evaluate(c, scorer, belief, orders)
        best = max(active, key=lambda c: c.value)
        self.last_stats = {
            "candidates": len(cands),
            "score_calls": scorer.calls,
            "p_clear": best.p_clear,
            "values": {repr(c.action): round(c.value, 4) for c in active},
        }
        return best.action

    # ------------------------------------------------------------ candidates
    def _play_candidates(self, scored: list[tuple[int, A.PlayHand]], hand, belief: Belief
                         ) -> list[Candidate]:
        by_score: dict[int, list[A.PlayHand]] = {}
        for s, a in scored:
            by_score.setdefault(s, []).append(a)
        out: list[Candidate] = []
        seen: set[tuple[int, ...]] = set()
        for rank, s in enumerate(sorted(by_score, reverse=True)[: self.play_candidates]):
            group = by_score[s]
            # Cycle the most junk for this score; for the top score also the
            # minimal variant that keeps the most cards.
            variants = [max(group, key=lambda a: (len(a.cards),
                                                  -sum(card_value(hand[i]) for i in a.cards)))]
            if rank == 0:
                variants.append(min(group, key=lambda a: (len(a.cards),
                                                          -sum(card_value(hand[i])
                                                               for i in a.cards))))
            for a in variants:
                if a.cards not in seen:
                    seen.add(a.cards)
                    out.append(Candidate(a, True, a.cards, immediate=s))
        return out

    def _discard_candidates(self, scorer: Scorer, belief: Belief,
                            legal_discards: set[tuple[int, ...]]) -> list[Candidate]:
        hand = belief.hand
        forced = next((i for i, c in enumerate(hand) if c.uid == belief.forced_uid), None)
        made = []
        for idx in candidate_plays(hand, belief.flags):
            ids = set(idx)
            s, _ = scorer.score([hand[i] for i in idx],
                                [c for i, c in enumerate(hand) if i not in ids],
                                belief.hands_left, belief.hands_played)
            made.append((s, idx))
        made.sort(key=lambda t: (-t[0], len(t[1])))
        keeps: list[tuple[int, ...]] = [idx for _, idx in made[:2]]
        keeps += draw_keeps(hand, belief.flags)
        keeps += [idx for _, idx in made[2:5]]
        keeps.append(())
        out: list[Candidate] = []
        seen: set[tuple[int, ...]] = set()
        for keep in keeps:
            d = discard_for_keep(hand, set(keep), forced)
            if d is None or d in seen or d not in legal_discards:
                continue
            seen.add(d)
            out.append(Candidate(A.Discard(d), False, d))
            if len(out) >= self.discard_candidates:
                break
        return out

    # ------------------------------------------------------------ evaluation
    def _evaluate(self, cand: Candidate, scorer: Scorer, belief: Belief,
                  orders: list[list]) -> None:
        hand = belief.hand
        ids = set(cand.idx)
        rest = [c for i, c in enumerate(hand) if i not in ids]
        k = max(0, belief.hand_limit - len(rest))
        for order in orders:
            new_hand = rest + order[:k]
            if cand.is_play:
                need = belief.need - cand.immediate
                if belief.hands_left - 1 <= 0:
                    res = RolloutResult(False, 0, 0, 0)
                else:
                    res = rollout(scorer, new_hand, order, k, need, belief.hands_left - 1,
                                  belief.discards_left, belief.hands_played + 1,
                                  belief.hand_limit, belief.flags)
                res = RolloutResult(res.cleared, res.hands_used + 1, res.discards_used,
                                    res.scored + cand.immediate)
            else:
                res = rollout(scorer, new_hand, order, k, belief.need, belief.hands_left,
                              belief.discards_left - 1, belief.hands_played,
                              belief.hand_limit, belief.flags)
                res = RolloutResult(res.cleared, res.hands_used, res.discards_used + 1,
                                    res.scored)
            cand.add(res, belief.need)
