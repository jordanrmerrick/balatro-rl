"""Shared helpers for content tests. Import with ``from helpers import ...``."""

from balatro.cards import cards
from balatro.engine import new_run
from balatro.scoring import score_hand


def make_run(jokers=(), seed=1, **kw):
    return new_run(seed=seed, jokers=list(jokers), **kw)


def score(played, held="", jokers=(), run=None, **kw):
    """Score a hand outside any round. ``played``/``held`` are card specs like
    "AS AH" or lists of Card. Returns the ScoreContext."""
    run = run or make_run(jokers, **kw)
    p = cards(played) if isinstance(played, str) else played
    h = (cards(held) if held else []) if isinstance(held, str) else held
    return score_hand(run, p, h)


def isolate_registry(monkeypatch, table, keep=()):
    """Temporarily remove every entry of a registry dict except ``keep``.

    Use before registering throwaway test content so pools only see it, e.g.
    ``isolate_registry(monkeypatch, CONSUMABLES)``. Restored after the test."""
    for k in list(table):
        if k not in keep:
            monkeypatch.delitem(table, k)
