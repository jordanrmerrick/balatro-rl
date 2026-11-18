"""Use a trained :class:`~balatro.rl.model.BalatroPolicy` as a round policy.

:class:`ModelRoundPolicy` implements ``act(run)`` in ``Phase.ROUND`` the same
way the agent-mode env does: encode the run, run the model, mask to legal
slots, pick a slot (argmax, or a seeded sample) and map it back to the engine
action through :func:`balatro.rl.layout.build_mask` candidates and the target
chooser. So it plugs into the policy-mode env (``EnvSpec(round_policy=
"checkpoint:PATH")``), the search evaluation driver and teacher comparisons.

By default only the ``play_subset`` / ``discard_subset`` slots are considered
(``anytime=False``): a round policy that may also move jokers can loop forever,
and the round teacher never uses anytime actions. ``anytime=True`` uses the full
agent-mode mask.

Instances are picklable before and after use: a checkpoint-backed policy loads
its model lazily and drops it (and the sampling generator) when pickled, so
subprocess workers each load their own copy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .. import actions as A
from ..engine import legal_actions, new_run, step
from ..policy import GreedyRoundPolicy
from ..state import Phase, Run
from . import layout as L
from .model import MASK_VALUE, BalatroPolicy
from .obs import Vocab, encode

CARD_SLOTS = slice(L.OFFSETS["play_subset"], L.OFFSETS["discard_subset"] + len(L.SUBSETS))


def load_checkpoint_model(path: str | Path, device: str = "cpu"
                          ) -> tuple[BalatroPolicy, Vocab, dict[str, Any]]:
    """Load a ``ppo.save_checkpoint`` payload: (model in eval mode, its vocab,
    the payload). Like ``ppo.load_policy``, plus the optional pairwise card
    term (``card_pair_dim``, read from the config or the state dict)."""
    payload = torch.load(path, map_location=device, weights_only=False)
    c, state = payload["config"], payload["model"]
    pair_dim = c.get("card_pair_dim", 0)
    if "card_pair_proj.weight" in state:
        pair_dim = state["card_pair_proj.weight"].shape[0] // (2 * len(L.CARD_GROUPS))
    model = BalatroPolicy(len(payload["vocab"]), d_model=c["d_model"], n_layers=c["n_layers"],
                          n_heads=c["n_heads"], ff_dim=c["ff_dim"], card_pair_dim=pair_dim)
    model.load_state_dict(state)
    return model.to(device).eval(), Vocab(list(payload["vocab"])), payload


def _resolve_fn(spec):
    if spec is None or callable(spec):
        return spec
    from .env import _import_object

    return _import_object(spec)


class ModelRoundPolicy:
    """Round policy backed by a ``BalatroPolicy``.

    Args:
        checkpoint_path: a ``ppo.save_checkpoint`` file (loaded on first use).
        device: torch device for inference.
        greedy: argmax over legal slots; otherwise sample from the masked
            softmax with a ``torch.Generator`` seeded with ``seed`` (the stream
            restarts when the policy is unpickled in another process).
        seed: sampling seed.
        anytime: also allow the anytime slots (sell/move joker, consumables).
        target_chooser: picks among actions sharing a slot (default
            :func:`balatro.rl.layout.default_target_chooser`, as in the env).
        clear_prob_fn: ``(run) -> float`` or ``"module:function"`` for the
            clear-probability observation; default: the checkpoint config's
            ``env.clear_prob_fn``, so observations match training.
        fallback: plays states where no allowed slot is legal (a forced card
            beyond hand position 9). Default :class:`GreedyRoundPolicy`.
    """

    def __init__(self, checkpoint_path: str | Path | None, device: str = "cpu",
                 greedy: bool = True, *, seed: int = 0, anytime: bool = False,
                 target_chooser: L.TargetChooser | None = None, clear_prob_fn: Any = None,
                 fallback: Any = None):
        self.checkpoint_path = None if checkpoint_path is None else str(checkpoint_path)
        self.device = device
        self.greedy = greedy
        self.seed = seed
        self.anytime = anytime
        self.target_chooser = target_chooser or L.default_target_chooser
        self.clear_prob_fn = clear_prob_fn
        self.fallback = fallback if fallback is not None else GreedyRoundPolicy()
        self._model: BalatroPolicy | None = None
        self._vocab: Vocab | None = None
        self._clear_prob: Any = None
        self._generator: torch.Generator | None = None

    @classmethod
    def from_model(cls, model: BalatroPolicy, vocab: Vocab | list[str],
                   **kwargs) -> ModelRoundPolicy:
        """Wrap an in-memory model (``vocab``: a ``Vocab`` or its token list).
        The model travels with the policy when pickled."""
        device = str(next(model.parameters()).device)
        kwargs.setdefault("device", device)
        policy = cls(None, **kwargs)
        policy._model = model.eval()
        policy._vocab = vocab if isinstance(vocab, Vocab) else Vocab(list(vocab))
        policy._clear_prob = _resolve_fn(policy.clear_prob_fn)
        return policy

    # ------------------------------------------------------------------ pickling
    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_generator"] = None
        state["_clear_prob"] = None
        if self.checkpoint_path is not None:
            state["_model"] = None
            state["_vocab"] = None
        return state

    # ------------------------------------------------------------------ loading
    def _ensure_loaded(self) -> None:
        if self._model is None:
            if self.checkpoint_path is None:
                raise RuntimeError("ModelRoundPolicy has neither a model nor a checkpoint")
            self._model, self._vocab, payload = load_checkpoint_model(self.checkpoint_path,
                                                                      self.device)
            if self.clear_prob_fn is None:
                self.clear_prob_fn = (payload.get("config", {}).get("env") or {}).get(
                    "clear_prob_fn")
        if self._clear_prob is None and self.clear_prob_fn is not None:
            self._clear_prob = _resolve_fn(self.clear_prob_fn)

    @property
    def model(self) -> BalatroPolicy:
        self._ensure_loaded()
        assert self._model is not None
        return self._model

    @property
    def vocab(self) -> Vocab:
        self._ensure_loaded()
        assert self._vocab is not None
        return self._vocab

    # ------------------------------------------------------------------ acting
    def slot_mask(self, run: Run) -> tuple[np.ndarray, dict[int, list[A.Action]]]:
        """The slots this policy may pick in ``run`` and their engine candidates."""
        mask, cands = L.build_mask(legal_actions(run))
        if not self.anytime:
            allowed = np.zeros_like(mask)
            allowed[CARD_SLOTS] = mask[CARD_SLOTS]
            mask = allowed
        return mask, cands

    def masked_logits(self, run: Run, mask: np.ndarray) -> torch.Tensor:
        """Model logits [ACTION_DIM] for ``run`` (CPU), illegal slots at MASK_VALUE."""
        model = self.model
        dev = next(model.parameters()).device
        obs = encode(run, self.vocab, self._clear_prob)
        batch = {k: torch.as_tensor(v, device=dev).unsqueeze(0) for k, v in obs.items()}
        with torch.inference_mode():
            logits, _ = model(batch)
        logits = logits[0].float().cpu()
        return torch.where(torch.as_tensor(mask), logits, torch.full_like(logits, MASK_VALUE))

    def choose_slot(self, logits: torch.Tensor) -> int:
        if self.greedy:
            return int(torch.argmax(logits))
        if self._generator is None:
            self._generator = torch.Generator().manual_seed(self.seed)
        probs = torch.softmax(logits, dim=-1)
        return int(torch.multinomial(probs, 1, generator=self._generator))

    def act(self, run: Run) -> A.Action:
        assert run.phase is Phase.ROUND and run.round is not None
        mask, cands = self.slot_mask(run)
        if not mask.any():
            return self.fallback.act(run)
        slot = self.choose_slot(self.masked_logits(run, mask))
        options = cands[slot]
        return options[0] if len(options) == 1 else self.target_chooser(run, options)


def play_no_shop_run(policy, seed: int, *, deck: str | None = None, max_rounds: int = 100):
    """One run with the ``search.evaluate`` no-shop driver (always select the
    blind, always leave the shop) and ``policy`` playing every round. Returns a
    :class:`balatro.search.evaluate.RunResult`."""
    from ..search.evaluate import RunResult, drive_step, play_round

    run = new_run(seed=seed, deck=deck)
    cleared = decisions = rounds = 0
    seconds = 0.0
    while run.phase not in (Phase.WON, Phase.GAME_OVER) and rounds < max_rounds:
        if run.phase is Phase.ROUND:
            rounds += 1
            ok, d, s = play_round(run, policy)
            cleared += ok
            decisions += d
            seconds += s
        else:
            step(run, drive_step(run))
    return RunResult(seed, run.ante, run.won, cleared, decisions, seconds)
