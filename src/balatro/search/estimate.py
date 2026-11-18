"""Clear-probability estimate for the current blind (an RL observation feature).

``estimate_clear_probability(run)`` works in two phases:

* ``Phase.ROUND``: from the current position (hand, score, hands and discards
  left). Unseen cards are re-sampled from their known composition.
* ``Phase.BLIND_SELECT``: for the upcoming blind (``run.current_blind``). A
  clone of the run with a fresh local RNG starts the blind (so boss setup,
  target and hand size apply), then every sample deals a new opening hand from
  a re-shuffled deck.

With ``policy=None`` each sample is played out by the fast rollout policy of
:mod:`balatro.search.sim` (greedy structural plays, discarding toward draws
when behind pace) on the agent's belief; this is a slight underestimate of
what :class:`~balatro.search.searcher.SearchRoundPolicy` achieves. Cost: about
0.2-0.6 ms per sample on a plain deck, i.e. ~7-20 ms at the default 32 samples
(+ ~1 ms for the clone at BLIND_SELECT); jokers add roughly 10 us per joker per
scored candidate.

With a ``policy`` (any :class:`~balatro.policy.RoundPolicy`) each sample is a
full-fidelity engine playthrough on a clone whose unseen cards are
re-shuffled and whose RNG is replaced, costing one clone plus every
``policy.act`` call of the round per sample.

Neither path reads the real draw-pile order or the run's future RNG.
"""

from __future__ import annotations

from ..engine import start_round, step
from ..rng import RNG
from ..state import Phase, Run
from .sim import Scorer, build_belief, canonical, rollout, sample_orders


def _visible_key(run: Run, seed: int | str) -> str:
    r = run.round
    if r is None:
        return f"{seed}/select/{run.round_num}/{run.ante}/{run.blind_index}"
    hand = ",".join("x" if c.face_down else str(c.uid) for c in r.hand)
    return f"{seed}/round/{run.round_num}/{r.hands_left}/{r.discards_left}/{r.score}/{hand}"


def _started_clone(run: Run, rng_seed: str) -> Run:
    """Clone a BLIND_SELECT run and start its current blind with a local RNG."""
    c = run.clone()
    c.rng = RNG(f"estimate-start/{rng_seed}")
    c.deck = canonical(c.deck)
    start_round(c)
    return c


def _reshuffle_unseen(run: Run, rng: RNG) -> None:
    """Re-randomize the unseen cards of a cloned mid-round run: the draw pile
    and face-down hand cards get a fresh assignment."""
    r = run.round
    assert r is not None
    slots = [i for i, c in enumerate(r.hand) if c.face_down]
    unseen = canonical(list(r.draw_pile) + [r.hand[i] for i in slots])
    rng.shuffle("pile", unseen)
    for i in slots:
        c = unseen.pop()
        c.face_down = True
        r.hand[i] = c
    for c in unseen:
        c.face_down = False
    r.draw_pile = unseen


def estimate_clear_probability(run: Run, policy=None, samples: int = 32,
                               seed: int | str = 0, max_steps: int = 200) -> float:
    """Estimated probability of clearing the current (or upcoming) blind.

    Deterministic for a given visible state, ``seed`` and ``samples``."""
    if samples <= 0:
        raise ValueError("samples must be positive")
    key = _visible_key(run, seed)
    if run.phase is Phase.BLIND_SELECT:
        if run.current_blind is None:
            raise ValueError("no upcoming blind")
        fresh_hand = True
    elif run.phase is Phase.ROUND:
        fresh_hand = False
    else:
        raise ValueError(f"cannot estimate in phase {run.phase}")

    if policy is not None:
        return _estimate_with_policy(run, policy, samples, key, fresh_hand, max_steps)

    base = _started_clone(run, key) if fresh_hand else run
    belief = build_belief(base, key)
    if belief.need <= 0:
        return 1.0
    hand, pool = belief.hand, belief.pool
    if fresh_hand:
        pool = canonical(hand + pool)
        hand = []
    scorer = Scorer(base, key)
    cleared = 0
    for order in sample_orders(pool, samples, key):
        if fresh_hand:
            h, pos = order[: belief.hand_limit], belief.hand_limit
        else:
            h, pos = hand, 0
        res = rollout(scorer, h, order, pos, belief.need, belief.hands_left,
                      belief.discards_left, belief.hands_played, belief.hand_limit,
                      belief.flags)
        cleared += res.cleared
    return cleared / samples


def _estimate_with_policy(run: Run, policy, samples: int, key: str, fresh_hand: bool,
                          max_steps: int) -> float:
    cleared = 0
    for i in range(samples):
        if fresh_hand:
            sim = _started_clone(run, f"{key}/{i}")
        else:
            sim = run.clone()
            sim.rng = RNG(f"estimate-sample/{key}/{i}")
            _reshuffle_unseen(sim, sim.rng)
        for _ in range(max_steps):
            if sim.phase is not Phase.ROUND:
                break
            step(sim, policy.act(sim), validate=False)
        cleared += sim.phase not in (Phase.ROUND, Phase.GAME_OVER)
    return cleared / samples
