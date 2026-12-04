"""Look-ahead for card play: try the policy's best few plays to the end of the round.

At a card-play decision (play or discard), :class:`Lookahead` takes the
policy's ``top_k`` legal card actions and, for each, plays ``rollouts`` copies
of the run to the end of the round with the policy itself (greedy, card actions
only). It keeps the policy's choice unless another action clears the blind in
more rollouts.

The copies never use what a player can't see:

* the draw pile's order: each copy reshuffles the unknown cards (the draw pile
  plus any face-down hand cards) with its own seeded stream, and face-down hand
  slots are refilled from that pool;
* future luck: each copy gets a fresh :class:`~balatro.rng.RNG`, so it neither
  reads nor advances the real run's streams.

Every candidate sees the same reshuffles (rollout ``i`` uses the same seed for
each candidate), so the comparison is between actions, not between draws. The
real run is never modified.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch

from ..engine import legal_actions, step
from ..policy import GreedyRoundPolicy
from ..rng import RNG
from ..state import Phase, Run
from . import layout as L
from .model import MASK_VALUE, BalatroPolicy
from .obs import Vocab, encode

CARD_SLOTS = np.zeros(L.ACTION_DIM, dtype=bool)
CARD_SLOTS[L.OFFSETS["play_subset"] : L.OFFSETS["discard_subset"] + len(L.SUBSETS)] = True


@dataclass
class Choice:
    slot: int
    changed: bool  # look-ahead overrode the policy's own choice
    clear_rates: dict[int, float]  # candidate slot -> share of rollouts that cleared


def determinize(run: Run, seed: str) -> Run:
    """A copy of ``run`` whose hidden information is resampled: the unknown
    cards are reshuffled into the draw pile and face-down hand slots, and the
    copy has its own random streams."""
    c = run.clone()
    c.rng = RNG(f"lookahead/{seed}")
    r = c.round
    if r is None:
        return c
    shuffle = random.Random(f"lookahead-deal/{seed}")
    down = [i for i, card in enumerate(r.hand) if card.face_down]
    pool = sorted(r.draw_pile + [r.hand[i] for i in down], key=lambda card: card.uid)
    shuffle.shuffle(pool)
    for i in down:
        card = pool.pop()
        card.face_down = True
        r.hand[i] = card
    for card in pool:
        card.face_down = False
    r.draw_pile = pool
    return c


class Lookahead:
    def __init__(
        self,
        model: BalatroPolicy,
        vocab: Vocab | list[str],
        *,
        top_k: int = 3,
        rollouts: int = 4,
        strategy_features: bool = False,
        clear_prob_fn=None,
        max_round_steps: int = 200,
        seed: int = 0,
    ):
        self.model = model.eval()
        self.vocab = vocab if isinstance(vocab, Vocab) else Vocab(list(vocab))
        self.top_k, self.rollouts = top_k, rollouts
        self.strategy_features = strategy_features
        self.clear_prob_fn = clear_prob_fn
        self.max_round_steps = max_round_steps
        self.seed = seed
        self.fallback = GreedyRoundPolicy()
        self.decisions = 0
        self.changed = 0

    # --------------------------------------------------------------- rollouts
    def _logits(self, runs: list[Run], masks: np.ndarray) -> torch.Tensor:
        obs = [encode(r, self.vocab, self.clear_prob_fn, self.strategy_features) for r in runs]
        batch = {k: torch.as_tensor(np.stack([o[k] for o in obs])) for k in obs[0]}
        with torch.inference_mode():
            logits, _ = self.model(batch)
        return torch.where(torch.as_tensor(masks), logits, torch.full_like(logits, MASK_VALUE))

    def _finish_rounds(self, runs: list[Run], rounds: list) -> list[tuple[bool, float]]:
        """Play each run to the end of the round ``rounds[i]`` (greedy policy,
        card actions only); a round may already be over. Returns (cleared,
        progress) per run."""
        active = [i for i, r in enumerate(runs) if r.phase is Phase.ROUND and r.round is rounds[i]]
        steps = 0
        while active and steps < self.max_round_steps:
            steps += 1
            todo, masks, cands = [], [], []
            for i in active:
                mask, cand = L.build_mask(legal_actions(runs[i]))
                mask = mask & CARD_SLOTS
                if mask.any():
                    todo.append(i)
                    masks.append(mask)
                    cands.append(cand)
                else:  # a forced card beyond the slots: as the env does
                    step(runs[i], self.fallback.act(runs[i]))
            if todo:
                slots = self._logits([runs[i] for i in todo], np.stack(masks)).argmax(-1)
                for i, slot, cand in zip(todo, slots.tolist(), cands):
                    step(runs[i], cand[slot][0], validate=False)
            active = [
                i for i in active if runs[i].phase is Phase.ROUND and runs[i].round is rounds[i]
            ]
        out = []
        for r in rounds:
            out.append((r.blind.state == "defeated", min(r.score / max(r.target, 1), 1.0)))
        return out

    # ----------------------------------------------------------------- choose
    def choose(self, run: Run, logits: torch.Tensor, mask: np.ndarray, tag: str) -> Choice:
        """The slot to play in ``run``. ``logits`` are the policy's masked
        logits and ``mask`` the legal slots (as in the env). ``tag`` names the
        decision (game seed and step) so the reshuffles are reproducible."""
        policy_slot = int(torch.argmax(logits))
        card = np.flatnonzero(mask & CARD_SLOTS)
        if run.phase is not Phase.ROUND or not CARD_SLOTS[policy_slot] or len(card) < 2:
            return Choice(policy_slot, False, {})
        self.decisions += 1
        ranked = sorted(card.tolist(), key=lambda s: -float(logits[s]))[: self.top_k]
        _, cands = L.build_mask(legal_actions(run))
        rates: dict[int, float] = {}
        progress: dict[int, float] = {}
        for rank, slot in enumerate(ranked):
            copies = [determinize(run, f"{self.seed}/{tag}/{i}") for i in range(self.rollouts)]
            rounds = [c.round for c in copies]
            for c in copies:
                step(c, cands[slot][0], validate=False)
            results = self._finish_rounds(copies, rounds)
            rates[slot] = sum(ok for ok, _ in results) / len(results)
            progress[slot] = sum(p for _, p in results) / len(results)
            if rank == 0 and rates[slot] == 1.0:
                break  # the policy's choice always clears: nothing to gain
        best = max(ranked[: len(rates)], key=lambda s: (rates[s], progress[s]))
        # Override only for strictly more clears (not for ties or progress alone).
        if rates[best] > rates[policy_slot]:
            self.changed += 1
            return Choice(best, True, rates)
        return Choice(policy_slot, False, rates)
