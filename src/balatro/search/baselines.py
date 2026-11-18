"""Baseline round policies.

* :class:`RandomRoundPolicy` -- uniform over legal plays and discards.
* :class:`GreedyRoundPolicy` -- re-exported from :mod:`balatro.policy`: play the
  highest dry-run score, never discard.
* :class:`GreedyDiscardPolicy` -- play the best hand if it clears the remaining
  target; otherwise, while discards remain, keep the best play's cards and
  discard the rest (up to five, lowest value first).
"""

from __future__ import annotations

from .. import actions as A
from ..engine import legal_actions
from ..policy import GreedyRoundPolicy
from ..rng import RNG
from ..state import Phase, Run
from .sim import Scorer, build_belief, discard_for_keep, hand_sig

__all__ = ["GreedyDiscardPolicy", "GreedyRoundPolicy", "RandomRoundPolicy"]


class RandomRoundPolicy:
    """Uniformly random legal PlayHand / Discard, from a local seeded stream."""

    def __init__(self, seed: int | str = 0):
        self.rng = RNG(f"random-policy/{seed}")

    def act(self, run: Run) -> A.Action:
        assert run.phase is Phase.ROUND and run.round is not None
        acts = [a for a in legal_actions(run) if isinstance(a, (A.PlayHand, A.Discard))]
        return self.rng.choice("act", acts)


class GreedyDiscardPolicy:
    """Greedy play with a simple discard rule.

    The best play is the legal subset with the highest dry-run score (ties go
    to fewer cards). If it reaches ``target - score`` it is played. Otherwise,
    if a discard remains, the best play's cards are kept and up to five of the
    other cards are discarded, lowest :func:`~balatro.search.sim.card_value`
    first. With no discards left (or nothing to discard) it plays the best."""

    def __init__(self, seed: int | str = 0):
        self.seed = seed

    def act(self, run: Run) -> A.Action:
        assert run.phase is Phase.ROUND and run.round is not None
        r = run.round
        key = f"greedy-discard/{self.seed}/{run.round_num}/{r.hands_left}/{hand_sig(r.hand)}"
        hand = build_belief(run, key).hand  # face-down cards are unknown
        scorer = Scorer(run, f"greedy-discard/{self.seed}")
        legal = legal_actions(run)
        best, best_s = None, -1
        for a in legal:
            if not isinstance(a, A.PlayHand):
                continue
            ids = set(a.cards)
            s, _ = scorer.score([hand[i] for i in a.cards],
                                [c for i, c in enumerate(hand) if i not in ids],
                                r.hands_left, r.hands_played)
            if s > best_s or (s == best_s and len(a.cards) < len(best.cards)):
                best, best_s = a, s
        assert best is not None
        if best_s >= r.target - r.score or r.discards_left <= 0:
            return best
        forced = next((i for i, c in enumerate(hand) if c.uid == r.forced_card_uid), None)
        d = discard_for_keep(hand, set(best.cards), forced)
        if d is not None and A.Discard(d) in legal:
            return A.Discard(d)
        return best
