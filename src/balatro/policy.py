"""Round-policy interface shared by search (lane H) and the RL env (lane I).

The RL agent makes strategic decisions (blind select, shop, packs); a
``RoundPolicy`` plays the cards inside a round.
"""

from __future__ import annotations

from typing import Protocol

from . import actions as A
from .engine import legal_actions
from .state import Phase, Run


class RoundPolicy(Protocol):
    def act(self, run: Run) -> A.Action:
        """Return a PlayHand / Discard / UseConsumable action for ``run`` in
        Phase.ROUND."""
        ...


class GreedyRoundPolicy:
    """Baseline: play the subset with the highest dry-run score. Never discards.

    Uses only what a player can see: face-down cards are filled in from the
    unknown cards (``search.sim.build_belief``), and plays are scored as the
    engine will score them (after ``hands_left`` is decremented)."""

    def __init__(self, seed: int | str = 0):
        self.seed = seed

    def act(self, run: Run) -> A.Action:
        from .search.sim import Scorer, build_belief, hand_sig

        assert run.phase is Phase.ROUND and run.round is not None
        r = run.round
        key = f"greedy/{self.seed}/{run.round_num}/{r.hands_left}/{hand_sig(r.hand)}"
        hand = build_belief(run, key).hand
        scorer = Scorer(run, key)
        best, best_score = None, -1
        for a in legal_actions(run):
            if not isinstance(a, A.PlayHand):
                continue
            ids = set(a.cards)
            s, _ = scorer.score([hand[i] for i in a.cards],
                                [c for i, c in enumerate(hand) if i not in ids],
                                r.hands_left, r.hands_played)
            if s > best_score:
                best, best_score = a, s
        if best is None:
            raise RuntimeError("no legal PlayHand: the hand is empty")
        return best
