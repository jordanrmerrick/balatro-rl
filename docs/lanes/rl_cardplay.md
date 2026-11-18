# Lane rl_cardplay: handoff

## Status

Done. Everything in the lane brief is built and tested:

1. `BalatroMacroEnv(round_mode="policy" | "agent")`, with `"policy"` as the default. `EnvSpec` gains `round_mode`. The episode cap now depends on the mode.
2. `RewardConfig.hand_progress` and `RewardConfig.ante_bonus`, with `ante_bonus_scale` set to `"constant"` or `"ante"`. Both rewards default to 0 and work in either mode.
3. `info["episode"]["hands_played"]` is added. The existing keys are unchanged.
4. Optional pairwise card-subset term, `BalatroPolicy(card_pair_dim=...)`. It is off by default, so the factorized head is still the default. Its cost and effect were measured (see below).
5. `rl/policy_adapter.py`:
   - `ModelRoundPolicy(checkpoint_path, device="cpu", greedy=True)`, plus `.from_model(model, vocab)`.
   - It is picklable and loads its model lazily.
   - Also `load_checkpoint_model` and `play_no_shop_run`.
6. Tests: 30 lane tests in `tests/test_rl_cardplay_*.py`. 27 are new, and 3 contract tests were already there. 62 rl tests pass in total.

Commits on `w3/rl_cardplay`, all signed:
- `60a5e74`: env modes, rewards, `hands_played`, `ModelRoundPolicy`, tests.
- `012278d`: the pairwise term, and the adapter loads it.
- `58ffa96`: `slot_of` checks card actions first.
- The final commit adds this report.

## Files

- `src/balatro/rl/env.py`:
  - `round_mode`, `ROUND_MODES` and `DEFAULT_MAX_EPISODE_STEPS = {"policy": 1000, "agent": 5000}`;
  - `RewardConfig.hand_progress / ante_bonus / ante_bonus_scale`, and `round_progress(r)`;
  - a shared `_round_step` / `_round_end_reward` used by both modes;
  - `EnvSpec` has the fields `round_mode`, `max_episode_steps=None` (use the mode's default), `hand_progress_reward`, `ante_bonus_reward`, `ante_bonus_scale` and `reward_config()`;
  - `resolve_round_policy` also accepts `"checkpoint:PATH"` and policy objects.
- `src/balatro/rl/policy_adapter.py` (new): `ModelRoundPolicy`, `load_checkpoint_model`, `play_no_shop_run`.
- `src/balatro/rl/model.py`: the optional `card_pair_dim` pairwise term, plus `CARD_PAIRS` and `pair_membership()`. Default behaviour, the state-dict keys and the `forward` / `get_action_and_value` signatures are unchanged.
- `src/balatro/rl/layout.py`: `slot_of` checks `PlayHand` / `Discard` first and skips the sort when the cards are already ascending. The mapping is unchanged.
- `src/balatro/rl/obs.py`: unchanged. The frozen round observations already cover agent mode.
- `tests/test_rl_cardplay_env.py` (15 tests), `tests/test_rl_cardplay_policy.py` (8), `tests/test_rl_cardplay_model.py` (4).
- `tests/test_rl_env.py`: one line changed, with supervisor approval. The exact `info["episode"]` dict in `test_rewards_clear_skip_and_win` now includes `"hands_played": 2`.
- `docs/lanes/rl_cardplay.md`: this report.

## Tests

Commands and results:
- `uv run --extra rl pytest`: **759 passed** in ~34s.
- `uv run pytest`: **759 passed**, because the venv already has the extra installed.
- `uv run --isolated pytest`: **696 passed, 9 skipped**. The lane's 4 files skip through `pytest.importorskip("numpy")`.
- `uv run --extra rl pytest tests/test_rl_cardplay_*.py`: **30 passed in ~11s**.
- `uv run --extra rl pytest tests/test_rl_*.py`: **62 passed in ~19s**.

What the tests check:
- **Agent-mode masks** (`assert_mask_matches_legal`, run on every step, rounds included):
  - every unmasked slot maps through `engine_action` to a legal engine action of that same slot;
  - every legal engine action that has a slot is unmasked;
  - round masks contain only card slots and anytime slots, and `discard_subset` appears exactly when discards remain;
  - outside rounds, no card slot is unmasked.

  The runs:
  - 12 seeds × 2 episodes of random masked play;
  - a run with jokers, consumables and money that also reaches shops and later blinds (with an easy greedy helper). It uses `play`, `discard`, `use_consumable`, `sell_joker` and `move_joker_right` inside rounds.
- **Exact round mask:**
  - 218 play and 218 discard slots for 8 cards;
  - the anytime slot names with 2 jokers and a Magician;
  - `use_consumable` resolves through the target chooser to `UseConsumable(0, (0, 1))`.
- **Observations:**
  - shapes and dtypes are stable, and every observation is in `observation_space` at every step;
  - the hand mask and the round vector show the right hands and discards left.
- **No hidden information:**
  - shuffling the draw pile leaves the observation unchanged;
  - swapping a face-down hand card with a draw-pile card of a different rank also leaves it unchanged.
- **Determinism:**
  - agent mode with the same seed gives the same trajectory, a different seed gives a different one;
  - agent-mode `SubprocVecEnv` (2 workers) gives the same results as `SyncVecEnv`.
- **Rewards, exact values:**
  - `hand_progress=3`, pair of aces on target 300: reward `3·64/300`;
  - a discard pays 0;
  - an overshooting hand pays `1 + 3·(1 − 0.64)`, the clamp plus the blind;
  - the default config pays 0;
  - `ante_bonus=0.5`, constant, gives boss rewards `[1.5, 11.5]`;
  - `"ante"` scaling gives `[1.5, 12.0]`, i.e. `0.5·1` and `0.5·2`;
  - the episode return equals the sum of rewards;
  - `hand_progress` totals are checked in both modes;
  - an invalid scale raises.
- **Policy mode and agent mode match:** for 3 seeds with random strategic play, an agent whose round actions copy the round policy reproduces policy mode exactly. That means the same strategic observations, masks and per-strategic-step rewards (with `hand_progress`, `ante_bonus` and ante scaling on), and the same episode `r`, `ante`, `blinds_cleared`, `won` and `hands_played`. Games are won at ante 9.
- **Fallback:** with a forced card at hand position 10, which has no slot, the round policy plays one hand and then the agent gets card slots back.
- **`ModelRoundPolicy`:**
  - it plays a full no-shop game from a checkpoint, both through `search.evaluate.drive_step` / `play_round` and through `play_no_shop_run`. Every action is a legal `PlayHand` or `Discard` that has a slot;
  - it is deterministic;
  - `from_model` gives the same result as the checkpoint;
  - its greedy actions equal the agent-mode env's `engine_action(argmax masked logits)`, both with `anytime=True` and restricted to card slots;
  - seeded sampling repeats with the same seed and differs with another;
  - when pickled it stays small (under 5 KB) and drops the model and generator;
  - the forced-card fallback works;
  - `clear_prob_fn` is taken from the checkpoint config;
  - `EnvSpec(round_policy="checkpoint:PATH")` and an object policy run in `SubprocVecEnv` and match `SyncVecEnv`.
- **Model:**
  - the pair membership matrix is correct;
  - the default model has no `card_pair*` keys;
  - the parameter count goes up by exactly `4·d·p + 4·p`;
  - the pair term adds exactly the hand-computed `(q_i·k_j + q_j·k_i)/√p` sum for subsets of size 1, 2, 3 and 5, and leaves strategic logits unchanged;
  - gradients flow through it, and a checkpoint reloads with the pair dimension inferred.

## Measured numbers

The machine is shared, so the timings are noisy.

- **Env, single process, random masked play** (`/tmp` benchmark, 20s per mode):

  | mode | steps/s | steps per episode | time per round step |
  |---|---|---|---|
  | policy | 148–166 | 5.9 | – |
  | agent | 1,624 (1,296 before the `slot_of` reorder) | 8.8 | 0.54 ms |

  In agent mode, `build_mask` over the ~440 legal round actions is the largest cost, followed by `encode`.
- **Episode lengths:**
  - Random play loses ante 1 in both modes.
  - With a `GreedyDiscardPolicy` playing rounds and no shop: 6.0 steps in policy mode and 27 in agent mode, mean ante 1.55.
  - Won games in the equivalence test (easy rounds, random shop): 84 vs 118, 162 vs 230 and 123 vs 163 steps (policy vs agent).
  - A capable agent that reaches ante 8 with shopping should take a few hundred steps. Policy-mode lengths are dominated by shop steps, so "~20x longer" holds only for no-shop play. The agent-mode cap of 5000 is mostly there to stop free in-round `MoveJoker` loops.
- **Model** (CPU, batch 64 of agent-mode observations, medians of 40 alternating runs):

  | variant | parameters | forward, 1 thread | forward, 4 threads | forward+backward |
  |---|---|---|---|---|
  | default (factorized) | 792,606 | 95.2 ms | 81.0 ms | 304 ms |
  | `card_pair_dim=16` | 800,862 (+8,256, +1.0%) | 101.3 ms | 77.3 ms | 309 ms |

  The difference is within noise.
- **Pairwise term vs factorized, copying a teacher:**
  - Data: 4,030 round decisions labelled by `GreedyDiscardPolicy` from 198 no-shop games; 57% of them are discards. 80/20 split.
  - Model: d=64, 2 layers, Adam 1e-3, batch 128, CPU.
  - After 600 steps: factorized val acc 0.143, pairwise 0.104.
  - After 1,500 steps:
    - factorized: train acc 0.693, val acc 0.259, val loss 6.14;
    - pairwise: train acc 0.746, val acc 0.208, val loss 6.64.
  - The pairwise term fits the training set better but generalises worse on this small dataset. **So the default stays factorized.** The term is opt-in for a larger copy-training comparison.
- **`ModelRoundPolicy`, untrained default-size checkpoint, no-shop, 200 seeds, 4 spawn workers with 1 torch thread each:**
  - ante 1 in all 200 runs, 0.06 blinds cleared per run;
  - 5.25 ms per decision on CPU;
  - 2.3s wall time.
  - For comparison, the searcher clears 3.38 blinds per run (spec).
- **PPO in agent mode** (`ppo.train` with `EnvSpec(round_mode="agent", hand_progress_reward=1, ante_bonus_reward=1)`, default model, MPS, 128 steps per env):
  - **16 envs, 4 workers, 3 updates:** 286 env steps/s; per update, ~4.6s of rollout and ~2.3s of update.
  - **64 envs, 12 workers, 6 updates** (the final 12-process benchmark, 98s wall):
    - **515 env steps/s** overall: rollout ~6.5s per 8,192 steps (~1,260 steps/s), update ~9.0s;
    - `ep_return_mean` −0.71 → −0.57;
    - `value_loss` 0.116 → 0.044;
    - entropy 4.8–4.96;
    - `approx_kl` ≤ 0.012;
    - `ep_blinds_mean` 0.006 → 0.024.

    In agent mode the env is cheap, so rollouts are bound by per-step model inference.

## Design choices

- **Agent mode:**
  - In `Phase.ROUND` the mask is `build_mask(legal_actions(run))`: play and discard subsets of hand positions 0–9, plus the anytime slots (sell/move joker, sell/use consumable).
  - `UseConsumable(i, targets)` shares slot `i`, and the env's target chooser picks the targets. The default chooser takes the most targets, first in engine order.
  - Agent card actions are applied with `validate=False`, because they come from `legal_actions`. Outside rounds the code path is the same in both modes.
- **The forced-card corner:**
  - If no play or discard slot is legal in a round (a Cerulean Bell forced card at hand position 10+), the env's `round_policy` takes that one action and the agent is asked again afterwards. The default round policy is greedy.
  - `max_round_actions` caps those fallback actions in a row.
  - Hands of 11 or more cards do happen (seen in tests); positions 10+ are just not selectable.
- **Round-end accounting:**
  - Both modes go through `_round_step`. It adds `hand_progress` for a `PlayHand`. If the action ended the round (phase left ROUND, or `run.round` was replaced), it also adds `blind_cleared` and, for a boss, `ante_bonus` when the blind is `"defeated"`.
  - This catches rounds won by selling Luchador and Mr. Bones saves (both count as cleared). Terminal win/game-over rewards still come from `_advance`.
- **`hand_progress`:**
  - It is `coef · (p_after − p_before)` with `p = min(score / max(target, 1), 1)`, computed around each `PlayHand`. The difference is not clamped, so a round's total progress reward adds up to its final progress.
  - It is paid in policy mode too, summed inside the macro step, so both modes give the same return for the same play.
- **`ante_bonus`:**
  - It is paid on the step that beats a boss. `"constant"` pays `ante_bonus`; `"ante"` pays `ante_bonus · (ante just completed)`.
  - The winning ante-8 boss pays it too, together with `win`.
- **`hands_played`:** counted by the env for every `PlayHand` in both modes, including fallback plays.
- **`max_episode_steps`:** defaults to `None`, which means 1000 for policy mode and 5000 for agent mode. An explicit value always wins.
- **`ModelRoundPolicy`:**
  - By default only card slots are allowed (`anytime=False`). A round policy that may move jokers can loop until `RoundPolicyError`, and `SearchRoundPolicy` never uses anytime actions.
  - `anytime=True` gives exactly the agent-mode env's choice.
  - Greedy mode takes the argmax.
  - Sampling uses a CPU `torch.Generator` seeded with `seed`. The stream restarts in each process that unpickles the policy.
  - Observations use the checkpoint's own vocabulary, and the checkpoint config's `env.clear_prob_fn` when one is set.
  - A checkpoint-backed policy pickles without its model. A `from_model` policy pickles with it.
- **`resolve_round_policy`:** also accepts `"checkpoint:PATH"`, so `--round-policy checkpoint:runs/x/latest.pt` works without CLI changes, and accepts picklable policy objects. Prefer the string forms in `PPOConfig`, because `config.json` is written with `json.dumps(asdict(cfg))`.
- **Observations:** unchanged. A face-down card shows only its flag. `draw_pile` is a composition, and its face-down cards are included in it. Draw order and RNG are never encoded; tests check this.

## Requests (files outside this lane)

1. **`scripts/train_rl.py`, owned by rl_async:**
   - Pass `--round-mode {policy,agent}` to `EnvSpec(round_mode=...)`; this is already in the spec.
   - Change `--max-episode-steps` to `default=None`, so agent mode gets its default of 5000.
   - Optionally expose the new reward fields. Suggested patch:
     ```python
     p.add_argument("--round-mode", choices=("policy", "agent"), default="policy")
     p.add_argument("--max-episode-steps", type=int, default=None)  # None: 1000 policy / 5000 agent
     p.add_argument("--hand-progress-reward", type=float, default=0.0)
     p.add_argument("--ante-bonus", type=float, default=0.0)
     p.add_argument("--ante-bonus-scale", choices=("constant", "ante"), default="constant")
     # EnvSpec(..., round_mode=a.round_mode, hand_progress_reward=a.hand_progress_reward,
     #         ante_bonus_reward=a.ante_bonus, ante_bonus_scale=a.ante_bonus_scale)
     ```
2. **`rl/ppo.py`, owned by rl_async, optional:** to train with the pairwise term, add `card_pair_dim: int = 0` to `PPOConfig`, pass it in `build_model`, and in `load_policy` use `c.get("card_pair_dim", 0)`. `policy_adapter.load_checkpoint_model` already infers it from the state dict.
3. **`rl/__init__.py`, unowned, optional:** add a line `* :mod:`balatro.rl.policy_adapter` -- ModelRoundPolicy (a checkpoint as a round policy)` to the docstring.
4. **Agent-mode logging, rl_async, optional:** the `ep_len_mean` values of the two modes are not comparable. Logging `hands_played` from `info["episode"]` would help.

## Assumptions about other lanes

- **rl_async:**
  - It uses `EnvSpec.round_mode` and `info["episode"]["ante"]`, and keeps the `save_checkpoint` payload `{model, vocab, config}` with `config["d_model"/"n_layers"/"n_heads"/"ff_dim"]`, plus `config["env"]["clear_prob_fn"]` when it is set.
  - Reference KL on "round states" can tell round states apart by `obs["round"][0] == 1`, or `info["phase"] == "round"`.
- **rl_imitation:**
  - It replays traces through `encode` and `layout.slot_of`, and evaluates copied models with `ModelRoundPolicy(path)` plus `play_no_shop_run(policy, seed)` (or `search.evaluate.play_round`).
  - Teacher round actions that use hand positions 10+ have no slot and should be skipped or masked out.
  - Teacher `PlayHand` card order does not matter to the slot, since the engine and `slot_of` sort it.
- **Everyone:**
  - Agent mode needs the agent's model to emit logits for the card slots. Both the default `BalatroPolicy` head and the `card_pair_dim` variant do.
  - `clear_prob_fn` runs on every agent-mode round step, so an expensive estimator slows agent mode a lot more than policy mode.
