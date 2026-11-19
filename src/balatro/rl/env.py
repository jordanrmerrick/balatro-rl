"""``BalatroMacroEnv``: a gymnasium env over the agent's decisions.

``round_mode="policy"`` (default): the agent acts in ``BLIND_SELECT``,
``SHOP`` and ``PACK``. Whenever the run reaches ``Phase.ROUND`` the env plays
the whole round with an injected round policy (any object with
``act(run) -> Action``; default :class:`balatro.policy.GreedyRoundPolicy`).

``round_mode="agent"``: the agent also acts in ``Phase.ROUND``, one step per
engine action: ``play_subset`` / ``discard_subset`` slots plus the anytime
slots (sell / move joker, sell / use consumable; consumable targets come from
the target chooser). Outside rounds both modes are identical. Agent-mode
games are much longer, so the default ``max_episode_steps`` depends on the
mode (:data:`DEFAULT_MAX_EPISODE_STEPS`).

Actions are slots of :mod:`balatro.rl.layout`; the mask of legal slots is in
``info["action_mask"]`` and :meth:`BalatroMacroEnv.action_masks`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .. import actions as A
from ..engine import legal_actions, new_run, step
from ..policy import GreedyRoundPolicy
from ..registry import load_all_content
from ..state import BlindInfo, Phase, RoundState, Run
from . import layout as L
from .obs import Vocab, encode, observation_space

ROUND_MODES = ("policy", "agent")
# Default episode cap per round mode. A policy-mode game is at most ~25 blind
# decisions plus shop/pack steps; in agent mode every hand, discard and
# in-round anytime action is a step too (a full game is ~10-20x longer).
DEFAULT_MAX_EPISODE_STEPS: dict[str, int] = {"policy": 1000, "agent": 5000}
ANTE_BONUS_SCALES = ("constant", "ante")
_CARD_SLOTS = slice(L.OFFSETS["play_subset"], L.OFFSETS["discard_subset"] + len(L.SUBSETS))


@dataclass
class RewardConfig:
    """Reward terms. ``hand_progress`` pays ``coef * (p_after - p_before)``
    for every played hand, where ``p = min(round.score / round.target, 1)``.
    ``ante_bonus`` is paid when an ante's boss blind is beaten: the constant
    itself (``ante_bonus_scale="constant"``) or ``ante_bonus * ante`` for the
    ante just completed (``"ante"``). Both apply in either round mode."""

    blind_cleared: float = 1.0
    win: float = 10.0
    game_over: float = -1.0
    blind_skipped: float = 0.0
    hand_progress: float = 0.0
    ante_bonus: float = 0.0
    ante_bonus_scale: str = "constant"
    # Potential-based strategy shaping (``rl.strategy.potential``): each step adds
    # ``shaping * (shaping_gamma * phi(s') - phi(s))``, ``phi(terminal) = 0``.
    shaping: float = 0.0
    shaping_gamma: float = 0.99
    shaping_preset: str = "v1"

    def __post_init__(self):
        if self.ante_bonus_scale not in ANTE_BONUS_SCALES:
            raise ValueError(f"ante_bonus_scale must be one of {ANTE_BONUS_SCALES}, "
                             f"got {self.ante_bonus_scale!r}")


class RoundPolicyError(RuntimeError):
    pass


def round_progress(r: RoundState) -> float:
    """``min(score / target, 1)`` of a round (the ``hand_progress`` potential)."""
    return min(r.score / max(r.target, 1), 1.0)


class BalatroMacroEnv(gym.Env):
    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(
        self,
        round_policy: Any = None,
        reward: RewardConfig | None = None,
        *,
        round_mode: str = "policy",
        deck: str = "b_red",
        stake: int = 1,
        max_episode_steps: int | None = None,
        max_round_actions: int = 500,
        clear_prob_fn: Callable[[Run], float] | None = None,
        target_chooser: L.TargetChooser | None = None,
        allow_swap: bool = False,
        strategy_features: bool = False,
    ):
        super().__init__()
        if round_mode not in ROUND_MODES:
            raise ValueError(f"round_mode must be one of {ROUND_MODES}, got {round_mode!r}")
        load_all_content()
        # In agent mode the round policy only plays the rare round states where
        # no card slot is legal (a forced card beyond hand position 9).
        self.round_policy = round_policy if round_policy is not None else GreedyRoundPolicy()
        self.reward_cfg = reward or RewardConfig()
        self.round_mode = round_mode
        self.deck = deck
        self.stake = stake
        self.max_episode_steps = (DEFAULT_MAX_EPISODE_STEPS[round_mode]
                                  if max_episode_steps is None else max_episode_steps)
        self.max_round_actions = max_round_actions
        self.clear_prob_fn = clear_prob_fn
        self.target_chooser = target_chooser or L.default_target_chooser
        self.allow_swap = allow_swap
        self.strategy_features = strategy_features
        self._swaps: dict[int, tuple[int, int]] = {}
        self.vocab = Vocab.from_registries()
        self.observation_space = observation_space(self.vocab)
        self.action_space = spaces.Discrete(L.ACTION_DIM)
        self.run: Run | None = None
        self._mask = np.zeros(L.ACTION_DIM, dtype=bool)
        self._cands: dict[int, list[A.Action]] = {}

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        run_seed = options.get("run_seed")
        if run_seed is None:
            run_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.run = new_run(seed=run_seed, deck=options.get("deck", self.deck),
                           stake=options.get("stake", self.stake))
        self.run_seed = run_seed
        self.steps = 0
        self.blinds_cleared = 0
        self.hands_played = 0
        self.episode_return = 0.0
        self.shop_counts = {"rerolls": 0, "sells": 0, "swaps": 0, "swap_failed": 0}
        self.shaping_return = 0.0
        self._truncate = False
        reward = self._advance()
        self.episode_return += reward
        self._phi = self._potential()
        return self._obs(), self._info()

    def step(self, action: int):
        assert self.run is not None, "call reset() first"
        a = int(action)
        if not (0 <= a < L.ACTION_DIM) or not self._mask[a]:
            raise ValueError(f"action slot {a} ({L.slot_name(a) if 0 <= a < L.ACTION_DIM else '?'})"
                             f" is masked in phase {self.run.phase}")
        swap = self._swaps.get(a)
        if swap is not None:
            reward = 0.0
            self._do_swap(*swap)
        else:
            engine_action = self.engine_action(a)
            if isinstance(engine_action, A.Reroll):
                self.shop_counts["rerolls"] += 1
            elif isinstance(engine_action, A.SellJoker):
                self.shop_counts["sells"] += 1
            if self.run.phase is Phase.ROUND:
                reward = self._round_step(engine_action, validate=False)
            else:
                reward = 0.0
                step(self.run, engine_action, validate=False)
                if isinstance(engine_action, A.SkipBlind):
                    reward += self.reward_cfg.blind_skipped
        reward += self._advance()
        if self.reward_cfg.shaping:
            phi = self._potential()
            shaped = self.reward_cfg.shaping * (self.reward_cfg.shaping_gamma * phi - self._phi)
            self._phi = phi
            self.shaping_return += shaped
            reward += shaped
        self.steps += 1
        self.episode_return += reward
        terminated = self.run.phase in (Phase.WON, Phase.GAME_OVER)
        truncated = not terminated and (self._truncate or self.steps >= self.max_episode_steps)
        info = self._info()
        if terminated or truncated:
            info["episode"] = {
                "r": self.episode_return,
                "l": self.steps,
                "ante": self.run.ante,
                "blinds_cleared": self.blinds_cleared,
                "won": bool(self.run.won),
                "hands_played": self.hands_played,
                **self.shop_counts,
                "shaping": self.shaping_return,
            }
        return self._obs(), float(reward), terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        return self._mask.copy()

    # ------------------------------------------------------------------ helpers
    def engine_action(self, slot: int) -> A.Action:
        """The engine action a legal slot stands for in the current state.
        Swap slots are env macros (see :meth:`_do_swap`) and return the
        ``SellJoker`` they start with."""
        if slot in self._swaps:
            return A.SellJoker(self._swaps[slot][1])
        cands = self._cands[slot]
        if len(cands) == 1:
            return cands[0]
        assert self.run is not None
        return self.target_chooser(self.run, cands)

    def _obs(self) -> dict[str, np.ndarray]:
        assert self.run is not None
        return encode(self.run, self.vocab, self.clear_prob_fn, self.strategy_features)

    def _potential(self) -> float:
        if not self.reward_cfg.shaping:
            return 0.0
        from .strategy import SHAPING_PRESETS, potential

        assert self.run is not None
        return potential(self.run, SHAPING_PRESETS[self.reward_cfg.shaping_preset])

    # ------------------------------------------------------------------ swaps
    def _swap_candidates(self) -> dict[int, tuple[int, int]]:
        """Swap slots that are legal now: shop joker i affordable once owned
        joker j is sold, with a joker slot free after the sale. Only offered
        when buying i directly is not possible (slots full), so a swap is a
        replacement, never a disguised sell."""
        run = self.run
        assert run is not None
        if not self.allow_swap or run.phase is not Phase.SHOP or run.shop is None:
            return {}
        from ..cards import Edition
        from ..shop import items as I

        out: dict[int, tuple[int, int]] = {}
        for i, item in enumerate(run.shop.cards[:L.MAX_SHOP_CARDS]):
            if item.kind != "joker" or item.edition is Edition.NEGATIVE:
                continue
            if len(run.jokers) < run.joker_slots:
                continue  # room already: buy directly
            cost = I.price(run, item)
            for j, inst in enumerate(run.jokers[:L.MAX_JOKERS]):
                if inst.eternal:
                    continue
                slots_after = run.joker_slots - (1 if inst.edition is Edition.NEGATIVE else 0)
                if not inst.debuffed:
                    slots_after -= inst.defn.joker_slots_delta(run, inst)
                if len(run.jokers) - 1 >= slots_after:
                    continue
                if run.money + run.joker_sell_value(inst) - cost < run.debt_limit:
                    continue
                s = L.swap_slot(i, j)
                if s is not None:
                    out[s] = (i, j)
        return out

    def _do_swap(self, i: int, j: int) -> None:
        run = self.run
        assert run is not None
        step(run, A.SellJoker(j), validate=False)
        self.shop_counts["sells"] += 1
        if A.BuyCard(i) in legal_actions(run):
            step(run, A.BuyCard(i), validate=False)
            self.shop_counts["swaps"] += 1
        else:  # a sell hook changed the shop or money: the swap stops after the sale
            self.shop_counts["swap_failed"] += 1

    def _info(self) -> dict[str, Any]:
        run = self.run
        assert run is not None
        return {
            "action_mask": self._mask.copy(),
            "phase": run.phase.value,
            "ante": run.ante,
            "money": run.money,
            "blinds_cleared": self.blinds_cleared,
        }

    def _terminal_reward(self) -> float:
        assert self.run is not None
        if self.run.phase is Phase.WON:
            return self.reward_cfg.win
        if self.run.phase is Phase.GAME_OVER:
            return self.reward_cfg.game_over
        return 0.0

    def _advance(self) -> float:
        """Move the run on until the agent has a decision (or the run ends).
        Returns the reward earned on the way and refreshes the cached mask."""
        run = self.run
        assert run is not None
        reward = 0.0
        auto_steps = 0
        while True:
            if run.phase is Phase.ROUND and self.round_mode == "policy":
                reward += self._play_round()
                continue
            if run.phase in (Phase.WON, Phase.GAME_OVER):
                reward += self._terminal_reward()
                self._mask, self._cands = np.zeros(L.ACTION_DIM, dtype=bool), {}
                self._swaps = {}
                return reward
            legal = legal_actions(run)
            self._mask, self._cands = L.build_mask(legal)
            self._swaps = self._swap_candidates()
            for s in self._swaps:
                self._mask[s] = True
            if run.phase is Phase.ROUND:
                if self._mask[_CARD_SLOTS].any():
                    return reward
                # No play/discard slot is legal (only when a forced card sits at
                # hand position 10+): the round policy takes this one action.
                if auto_steps >= self.max_round_actions:
                    raise RoundPolicyError("round policy took too many fallback actions")
                reward += self._round_step(self.round_policy.act(run), validate=True)
                auto_steps += 1
                continue
            if self._mask.any():
                return reward
            # Only unmapped actions are legal (e.g. indices beyond the padding):
            # take the first so the run keeps moving.
            if not legal or auto_steps >= 100:
                self._truncate = True
                return reward
            step(run, legal[0], validate=False)
            auto_steps += 1

    def _round_step(self, action: A.Action, *, validate: bool) -> float:
        """Apply one ``Phase.ROUND`` action and return its round rewards:
        ``hand_progress`` for a played hand, and the blind/ante rewards if the
        action ended the round (terminal rewards are added by ``_advance``)."""
        run = self.run
        assert run is not None and run.phase is Phase.ROUND and run.round is not None
        r = run.round
        blind, ante = r.blind, run.ante
        before = round_progress(r)
        step(run, action, validate=validate)
        reward = 0.0
        if isinstance(action, A.PlayHand):
            self.hands_played += 1
            reward += self.reward_cfg.hand_progress * (round_progress(r) - before)
        if run.phase is not Phase.ROUND or run.round is not r:
            reward += self._round_end_reward(blind, ante)
        return reward

    def _round_end_reward(self, blind: BlindInfo, ante: int) -> float:
        if blind.state != "defeated":
            return 0.0
        self.blinds_cleared += 1
        reward = self.reward_cfg.blind_cleared
        if blind.kind == "boss":
            scale = ante if self.reward_cfg.ante_bonus_scale == "ante" else 1
            reward += self.reward_cfg.ante_bonus * scale
        return reward

    def _play_round(self) -> float:
        run = self.run
        assert run is not None and run.round is not None
        n = 0
        reward = 0.0
        while run.phase is Phase.ROUND:
            if n >= self.max_round_actions:
                raise RoundPolicyError(
                    f"round policy took more than {self.max_round_actions} actions")
            reward += self._round_step(self.round_policy.act(run), validate=True)
            n += 1
        return reward


def _import_object(path: str):
    """Resolve ``"package.module:name"``."""
    import importlib

    mod, _, name = path.partition(":")
    if not name:
        raise ValueError(f"expected 'module:name', got {path!r}")
    return getattr(importlib.import_module(mod), name)


CHECKPOINT_PREFIX = "checkpoint:"


def resolve_round_policy(spec: Any):
    """``"greedy"``, ``"checkpoint:PATH"`` (a
    :class:`~balatro.rl.policy_adapter.ModelRoundPolicy` on that checkpoint),
    ``"module:ClassName"`` (instantiated with no args), or a policy object
    (returned as is; it must be picklable to reach subprocess workers)."""
    if not isinstance(spec, str):
        return spec
    if spec == "greedy":
        return GreedyRoundPolicy()
    if spec.startswith(CHECKPOINT_PREFIX):
        from .policy_adapter import ModelRoundPolicy

        return ModelRoundPolicy(spec[len(CHECKPOINT_PREFIX):])
    return _import_object(spec)()


@dataclass
class EnvSpec:
    """Picklable description of an env, so subprocess workers can build it.

    ``round_policy`` is anything :func:`resolve_round_policy` accepts;
    ``round_mode`` is ``"policy"`` or ``"agent"``; ``max_episode_steps=None``
    uses the mode's default; ``clear_prob_fn`` is ``None`` or
    ``"module:function"`` (``(run) -> float``)."""

    round_policy: Any = "greedy"
    round_mode: str = "policy"
    deck: str = "b_red"
    stake: int = 1
    max_episode_steps: int | None = None
    clear_prob_fn: str | None = None
    blind_cleared_reward: float = 1.0
    win_reward: float = 10.0
    game_over_reward: float = -1.0
    blind_skipped_reward: float = 0.0
    hand_progress_reward: float = 0.0
    ante_bonus_reward: float = 0.0
    ante_bonus_scale: str = "constant"
    shaping: float = 0.0
    shaping_gamma: float = 0.99
    shaping_preset: str = "v1"
    allow_swap: bool = False
    strategy_features: bool = False

    def reward_config(self) -> RewardConfig:
        return RewardConfig(
            blind_cleared=self.blind_cleared_reward, win=self.win_reward,
            game_over=self.game_over_reward, blind_skipped=self.blind_skipped_reward,
            hand_progress=self.hand_progress_reward, ante_bonus=self.ante_bonus_reward,
            ante_bonus_scale=self.ante_bonus_scale, shaping=self.shaping,
            shaping_gamma=self.shaping_gamma, shaping_preset=self.shaping_preset)

    def build(self) -> BalatroMacroEnv:
        return BalatroMacroEnv(
            round_policy=resolve_round_policy(self.round_policy),
            reward=self.reward_config(),
            round_mode=self.round_mode,
            deck=self.deck,
            stake=self.stake,
            max_episode_steps=self.max_episode_steps,
            clear_prob_fn=_import_object(self.clear_prob_fn) if self.clear_prob_fn else None,
            allow_swap=self.allow_swap,
            strategy_features=self.strategy_features,
        )


def make_env(**kwargs) -> BalatroMacroEnv:
    """Picklable env factory (``functools.partial(make_env, ...)``) for vector envs."""
    return BalatroMacroEnv(**kwargs)
