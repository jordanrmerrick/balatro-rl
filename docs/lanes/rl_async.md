# Lane rl_async: handoff

## Status

Every item in the lane brief is built and tested. The throughput target is only partly met; see Throughput.
- **Async rollouts:** `AsyncVecEnv` is an EnvPool-style pool behind `--vec-env async`. It has two modes:
  - ready-batch: the learner acts on whichever envs are ready;
  - deterministic (`--async-deterministic`): one fixed batch per worker, reproducible for a given seed and `--num-workers`. With `--num-workers 1` it gives bit-identical results to `sync`/`subproc`.
- **Lockstep paths:** `sync` and `subproc` still work and still give identical results to each other.
- **New options:**
  - `--rollout-device` (default `cpu`), separate from `--device`. The weights are synced after every update.
  - Reference-policy KL: `--ref-checkpoint`, `--ref-kl-coef`, `--ref-kl-anneal-steps`, `--ref-kl-scope round|all`. The KL is logged.
  - `--init-checkpoint`: loads with `strict=False` and reports missing/unexpected keys. It fails clearly on a vocab or shape mismatch.
  - `--round-mode`, `--hand-progress-reward` and `--ante-bonus-reward` are forwarded to `EnvSpec` only if it has the fields. Otherwise a non-default value fails with a clear message.
- **New log columns:** `rollout_steps_per_s`, `episodes_won`, `ep_ante_1`..`ep_ante_8`, `ep_ante_9plus`, `card_play_frac`, `ref_kl`, `ref_kl_coef`, `policy_lag`. The old columns are unchanged and keep their order.
- **Opt-in `--overlap-update`** (option B, approved by the supervisor after A was finished): each update runs in a thread while the next rollout is collected with the previous weights.
- **Opt-in `--rollout-threads N`:** torch CPU threads used during rollouts.
- **Tests:** 36 new tests in 4 files, all passing:
  - `test_rl_async_vec_env.py`: 4;
  - `test_rl_async_ppo.py`: 15;
  - `test_rl_async_ref_kl.py`: 9;
  - `test_rl_async_script.py`: 8, including one test parametrized ×3.

  The old rl tests pass unchanged.
- **Throughput target: not met on this machine.** It is measured on `rollout_steps_per_s`, as the supervisor decided. Async reaches **~2.0–2.2×** the lockstep number measured at the same time, and **2.4×** the spec's ~270 reference. The shared machine had a load average of 35–41 on 18 cores during the 12-worker benchmark. Details below.

Commits on `w3/rl_async`:
- `c1ef6e5`: async pool, rollout device, ref-KL, init checkpoint, logging;
- `54ef8e7`: overlap update and rollout threads;
- a final commit with this doc.

## Files

- `src/balatro/rl/vec_env.py`:
  - `AsyncVecEnv` provides `send(env_ids, actions)`, `recv(min_results) -> [StepResult]`, `observe(env_ids)`, `groups`, `worker_of`, and the lockstep `reset`/`step`/`close`;
  - `StepResult(env_id, reward, done, info)`;
  - `_SharedObs`: observation and mask rows in one shared `RawArray`;
  - `SyncVecEnv` and `SubprocVecEnv` are unchanged apart from a shared `_close_workers` helper.
- `src/balatro/rl/ppo.py`:
  - `PPOConfig` gains `rollout_device`, `async_deterministic`, `async_min_batch`, `rollout_threads`, `overlap_update`, `init_checkpoint`, `ref_checkpoint`, `ref_kl_coef`, `ref_kl_anneal_steps` and `ref_kl_scope`;
  - rollouts: `RolloutBuffer`, `RolloutCollector`, `RolloutPolicy`, `group_generator`;
  - distribution helpers: `masked_log_probs`, `masked_entropy`, `masked_kl`;
  - reference KL: `ref_kl_coef_at`, `ref_kl_rows`;
  - checkpoints: `init_from_checkpoint`, `load_reference`, `check_vocab`;
  - logging: `episode_stats`, `card_play_fraction`;
  - devices: `make_rollout_model`, `sync_weights`;
  - `ppo_update`, split out of `train`.

  `save_checkpoint`, `load_policy`, `obs_to_tensors`, `pick_device`, `build_model` and `make_vec_env` keep their signatures. `make_vec_env` now also accepts `"async"`.
- `scripts/train_rl.py`: the new flags, plus `OPTIONAL_ENV_FIELDS` / `optional_env_kwargs` for the EnvSpec pass-through.
- Tests: `tests/test_rl_async_vec_env.py`, `tests/test_rl_async_ppo.py`, `tests/test_rl_async_ref_kl.py`, `tests/test_rl_async_script.py`.

## Tests

| Command | Result | Time |
|---|---|---|
| `uv run --extra rl pytest tests/test_rl_async_*.py` | 36 passed | ~23–27 s |
| `uv run --extra rl pytest` (full suite) | 768 passed | ~43 s |
| `uv run pytest` (this venv already has the rl extra, so it is the same as the full suite) | 768 passed | ~40 s |
| `uv run --isolated pytest` (clean env without the rl extra) | 696 passed, 10 skipped | ~11 s |

No test uses more than 4 worker processes. `uv run ruff check src/balatro/rl scripts/train_rl.py tests/test_rl_async_*.py` is clean.

What the tests check, with concrete values:
- **AsyncVecEnv:**
  - Lockstep `step` matches `SyncVecEnv` on obs, masks, rewards, dones and infos over 30 random steps, auto-reset included.
  - Groups and `worker_of` are exact.
  - Out-of-order `send`/`recv` on random subsets, with a different step count per env: each env's trajectory equals that env stepped alone (rewards, dones, scalars, masks, episode infos).
  - A double send raises "in flight", and so does `recv` with nothing in flight.
  - A worker exception (`RoundPolicyError`) is re-raised in the learner.
- **Collector:**
  - Ready-batch async over two rollouts: replaying env i alone with the recorded actions reproduces the recorded obs, masks, dones and rewards at every `[t, i]`, plus the bootstrap obs and done.
  - The recorded logprob and value equal the model's at that obs.
  - In deterministic async with one worker, every buffer is bit-identical to `SyncVecEnv` and the forward batches are `[n] * T`.
  - `min_batch=n` gives batches of `[n] * T`.
- **Determinism through `train()`:**
  - Async deterministic with one worker equals `sync`: every non-timing log column and every checkpoint tensor match.
  - Async deterministic with 4 envs and 2 workers, run twice, gives identical results.
- **Helpers:**
  - `episode_stats` on handcrafted episodes: an ante histogram of 0.4 / 0.2 / 0.4, 2 wins, NaN buckets when there are no episodes.
  - `card_play_fraction` is exact.
  - `masked_log_probs` and `masked_entropy` match `BalatroPolicy.get_action_and_value`. This guards the contract with the rl_cardplay lane.
  - Gumbel sampling is seeded by its generator and never picks a masked slot.
  - The rollout model is copied across devices and synced after a weight change (MPS).
  - An MPS-update / CPU-rollout `train()` smoke run passes.
- **Reference KL:**
  - Exact schedule values: 0.5 → 0.375 → 0.25 → 0 → 0, and a constant coefficient when the anneal is 0.
  - Exact KL on a 2-legal-action case, ¼·ln(½) + ¾·ln(1.5); the masked logit is ignored and the direction is checked.
  - The `round` scope selects exactly the rows with a card slot.
  - With lr=0 and init = ref, the KL is 0 (to 1e-6) and the weights equal the checkpoint's.
  - The logged coefficient follows the anneal: 20, 10, 0.
  - With coefficient 20 the KL stays below the coefficient-0 run on updates 1–2.
  - `round` scope in policy mode logs `nan`.
- **Init checkpoint:**
  - The exact missing/unexpected key lists are returned; the dropped key keeps its init value and the other keys are loaded.
  - A vocab mismatch fails clearly for init, ref and `train()`, naming index 5.
  - An architecture mismatch fails, naming `d_model: 32`.
- **Overlap:**
  - Update 1 is identical to the serial run, `policy_lag` is `0, 1, 1`, and overlapped runs are reproducible.
  - A wall-clock test with sleep-based slow update and rollout checks that overlap saves more than 1.5 delays over 3 updates.
  - `--rollout-threads` restores torch's thread count.
- **Script:**
  - All new flags reach `PPOConfig`; defaults are checked.
  - `--ref-kl-coef` without `--ref-checkpoint` is a usage error.
  - Each optional EnvSpec flag fails clearly when the field is missing. These tests skip once rl_cardplay adds the field.
  - The flags are forwarded to an `EnvSpec` subclass that has the fields, and nothing is forwarded for a spec without them.
  - `--smoke --vec-env async --num-workers 2` runs end to end.

## Throughput (measured numbers)

All runs used 64 envs, the default model (d=128, 3 layers), `--round-policy balatro.search.baselines:GreedyDiscardPolicy`, `--deck ''`, update on MPS and rollout on CPU. The machine is shared with the other two lanes, so the load average is given for each run.

**The final benchmark: 12 env workers plus the learner, 148 s in total, load average 35–41 on 18 cores.**
- Each run used `--num-steps 64` and 2 updates.
- The lockstep run used 12 workers, not the 16 in the brief, to stay under the 12-process cap.

| run | `rollout_steps_per_s` (upd 1 / upd 2) | `update_s` (upd 1 / upd 2) | `env_steps_per_s` at end |
|---|---|---|---|
| subproc, lockstep, 12 workers | 347 / 292 | 4.48 / 4.28 | 226 |
| async, ready-batch, 12 workers | **644 / 637** | 4.63 / 4.27 | 353 |
| async + `--overlap-update` | 652 / 472 (lag 1) | 4.80 / 4.14 | 401 |
| async `--async-deterministic` | 748 / 490 | 4.53 / 4.29 | 340 |
| async + `--rollout-threads 2` | 665 / 626 | 4.54 / 4.22 | 347 |

What the table shows:
- **Async vs lockstep (ready-batch):** 2.0× on update 1 and 2.2× on update 2 at the same load. Against the spec's ~270 reference it is 2.4×.
- **The 3× target is not met in these conditions:**
  - At ~640 steps/s across 12 workers, each env worker manages ~53 steps/s, about 19 ms per macro step, against ~5 ms on an idle core.
  - The workers were CPU-starved, and async collection is bound by env CPU. The learner keeps up: at 4 workers it spends about half its time in inference.
  - On a quieter machine the async number should grow with the worker count, since the per-worker rate was ~120 steps/s at 4 workers and load 14. The lockstep number does not grow that way: every step waits for the slowest worker.
- **`--async-deterministic`** is about as fast as ready-batch: between 0.8× and 1.15× in these runs.
- **`--rollout-threads 2`** makes no measurable difference.

**Quieter-machine check: 4 workers, rollout only, `--num-steps 32`, load average 14–16.**

| run | rollout steps/s (2 reps) | mean forward batch |
|---|---|---|
| subproc, lockstep | 277 / 240 | 64 |
| async, ready-batch | 450 / 492 | 3.6–3.9 |
| async, deterministic | 416 / 447 | 16 (one worker group) |

With only 4 workers lockstep loses less to stragglers, so the gain is ~1.8×. An earlier 4-worker run at load ~40 gave about 200 for lockstep and 360 for async.

**The update caps `env_steps_per_s`. Measured split on MPS for 8192 samples (64 × 128):**
- GAE plus host→MPS transfer: 0.25 s.
- 4 epochs × 4 minibatches of 2048 (the default): 8.8–9.5 s, ~550 ms per minibatch step.
- The cost is linear in epochs: 1 epoch takes 2.2 s, 2 epochs 4.3 s.
- Minibatch size, all at 4 epochs:

  | minibatches × size | total | per minibatch step |
  |---|---|---|
  | 2 × 4096 | 13.2 s | 1650 ms (memory-bound and worse) |
  | 4 × 2048 | 8.8–9.5 s | ~550 ms (the cheapest) |
  | 8 × 1024 | 10.0 s | 313 ms |
  | 16 × 512 | 11.1 s | 173 ms |

- That is ~0.27 ms per sample-epoch, so the update alone caps `env_steps_per_s` near 900 at the default settings. The CPU update takes ~51–55 s for the same batch.

**Overlap.** In steady state each update takes max(rollout, update) instead of their sum:
- update 2 took ~8.7 s against 6.4 + 4.3 s for the non-overlapped run;
- that is ~1.23× more steps per second.

The overlapped rollout is slower than an isolated one (472 vs ~640 steps/s), because the update thread competes for CPU and the GIL on a loaded machine.

## Design choices

- **Fixed T per env.** Each update collects exactly `num_steps` steps per env into `[T, N]` buffers, as before:
  - Each column is one env's contiguous trajectory. `dones[t, i]` means `obs[t, i]` starts a new episode.
  - GAE is unchanged and bootstraps from each env's own next obs and done, stored in the buffer as `next_obs` / `next_done`.
  - An env that finishes its T steps early waits for the update. Envs carry their state across updates, so trajectories are continuous.
- **Pool protocol:**
  - A worker steps its envs in the order it gets actions, and sends one small message per env as soon as that env is done: `(env_id, reward, done, info)`.
  - Observations and masks go into a shared `RawArray`, one row per env. The learner reads a row after the message arrives and before sending that env's next action.
  - Shared memory avoids pickling ~10 KB observations through pipes. On macOS such a pickle exceeds the socket buffer and would block the worker until the learner reads.
  - `recv` blocks for `min_results` and then drains everything else already available.
- **Ready-batch mode.** All ready envs that still need steps share one forward:
  - batching happens on its own, because more envs become ready while the learner is busy;
  - `--async-min-batch` can force larger batches;
  - it is not reproducible, because batch composition depends on timing and a row's logits change in the last float bits with batch size (measured up to 1.5e-7 on CPU).
- **Deterministic mode.** Each worker's env group is one fixed batch, acted on when the whole group is ready, with its own `torch.Generator` (`SeedSequence([seed, group])`):
  - groups never wait for each other;
  - same seed and `--num-workers` give identical results;
  - `--num-workers 1` is bit-identical to lockstep.

  This is how the spec's "same results with async on and off" criterion is met.
- **Sampling** is Gumbel-max with CPU noise from explicit generators. Lockstep uses group 0's generator. Sampling therefore no longer uses the global torch RNG. Old lockstep runs are not bit-reproduced by this version, but lockstep is still deterministic.
- **Loss computation.** `ppo_update` computes logprob and entropy from `model.forward` with `masked_log_probs` / `masked_entropy`, the same masked categorical as `get_action_and_value`. One forward then serves both PPO and the KL; a test checks equality with `get_action_and_value`.
- **Reference KL:**
  - KL(pi || pi_ref) is summed over legal actions and averaged over the in-scope minibatch states, so C is per in-scope state. A minibatch with no in-scope states adds nothing.
  - `C(t) = coef * max(0, 1 - t/N)`, where t is the env steps collected before this update's rollout. N ≤ 0 means a constant coefficient.
  - The reference is frozen (eval mode, `requires_grad=False`), sits on the update device, and only runs on the in-scope rows.
  - `ref_kl` in the log is the mean over every in-scope state across all minibatches of the update, and `nan` if none were in scope.
  - The other loss columns stay last-minibatch values, as before.
- **Init checkpoint:**
  - The vocab must equal the env's. A mismatch is a `ValueError` naming the counts and the first differing token.
  - Tensor shapes must match the model built from the CLI architecture flags; a mismatch is a `ValueError` listing the keys and the checkpoint's architecture.
  - The rest loads with `strict=False`. Missing and unexpected keys are printed and stored in `config.json` and the summary under `init_report`.
  - The optimizer starts fresh.
- **Rollout device.** The rollout model is the update model itself when both are on the same device. Otherwise it is a deep copy, synced with `load_state_dict` after every update (and always a copy with `--overlap-update`).
- **Overlap (`--overlap-update`):**
  - Rollout u+1 is collected with the weights from before update u, into a second buffer, while update u runs in a thread.
  - PPO ratios use the behaviour logprobs recorded at collection. `policy_lag` is 1 for updates after the first.
  - It is deterministic wherever the collection mode is.
- **Log columns.** The ante histogram counts finished episodes by `info["episode"]["ante"]`: ante < 1 counts as 1, and 9 and above go into `ep_ante_9plus`, where won runs (ante 9) land. With no episodes the buckets are `nan`. `card_play_frac` is the fraction of all rollout actions that hit a card-play slot; it is 0.0 in policy round mode.

## Requests (other lanes' files; not edited)

1. **rl_cardplay, `rl/env.py` (`EnvSpec`):** please name the fields `round_mode: str = "policy"`, `hand_progress_reward: float = 0.0` and `ante_bonus_reward: float = 0.0`, which matches the existing `*_reward` naming. `train_rl.py` also accepts `hand_progress` / `ante_bonus`. Whichever name exists is used, so no change in my lane is needed after the merge. The "fails clearly" script tests skip once the field exists.
2. **rl_cardplay, `rl/model.py`:** PPO now relies on the policy being the masked categorical over `forward()` logits (masked slots at `MASK_VALUE`). If `get_action_and_value` changes to a different distribution (for example factorized sampling of the subset head), `ppo.masked_log_probs` / `masked_entropy` must change to match. `test_masked_helpers_match_model_get_action_and_value` will catch it.
3. **rl_imitation:** BC checkpoints must contain `model`, `vocab`, and `config` with `d_model`, `n_layers`, `n_heads` and `ff_dim`, because `load_policy` builds the reference model from them. For `--init-checkpoint` the CLI architecture flags must match the checkpoint.
4. **`scripts/plot_training.py`** (not owned by any lane in this wave): optional charts for `rollout_steps_per_s`, `ep_ante_*`, `ref_kl` / `ref_kl_coef` and `card_play_frac`. Suggested patch: add `("rollout_steps_per_s", "Rollout steps/s")`, `("ref_kl", "KL to reference")` and `("card_play_frac", "Card-play step fraction")` to `PPO_CHARTS`.
5. **Core (performance only, carried over from the rl lane):** env CPU is now the limit for async collection. A `step_trusted` that skips `legal_actions` validation for round policies built from `legal_actions` would raise throughput directly.

## Assumptions about other lanes

- In agent round mode, card-play states are exactly those whose mask has a `play_subset` or `discard_subset` slot, which is what the `round` KL scope uses. Policy-mode envs never unmask them.
- `info["episode"]["ante"]` and `["won"]` keep their meaning, and `hands_played` may be added; extra keys are ignored.
- Env factories stay picklable (`EnvSpec.build`), and `env.observation_space` is a `Dict` of fixed-shape boxes. `AsyncVecEnv` builds `env_fns[0]` once in the parent to size the shared memory.
- In agent mode the per-step env time should be more uniform, so lockstep loses less to stragglers. The async pool's advantage then comes mostly from overlapping inference with env stepping.

## Follow-ups

- Rerun the 12–16 worker comparison on a quiet machine. The 3× target probably needs one.
- Choose update settings using the split above. The default 4 × 2048 is already the cheapest minibatch size per sample on MPS. Reducing epochs is the main lever.
