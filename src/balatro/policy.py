"""Round-policy interface shared by search (lane H) and the RL env (lane I).

The RL agent makes strategic decisions (blind select, shop, packs); a
``RoundPolicy`` plays the cards inside a round.
"""

from __future__ import annotations

from typing import Protocol

from . import actions as A
from .engine import legal_actions
from .scoring import score_hand
from .state import Phase, Run


class RoundPolicy(Protocol):
    def act(self, run: Run) -> A.Action:
        """Return a PlayHand / Discard / UseConsumable action for ``run`` in
        Phase.ROUND."""
        ...


class GreedyRoundPolicy:
    """Baseline: play the subset with the highest dry-run score. Never discards."""

    def act(self, run: Run) -> A.Action:
        assert run.phase is Phase.ROUND and run.round is not None
        hand = run.round.hand
        best, best_score = None, -1
        for a in legal_actions(run):
            if not isinstance(a, A.PlayHand):
                continue
            ids = set(a.cards)
            played = [hand[i] for i in a.cards]
            held = [c for i, c in enumerate(hand) if i not in ids]
            s = score_hand(run, played, held, dry_run=True).total
            if s > best_score:
                best, best_score = a, s
        assert best is not None
        return best
