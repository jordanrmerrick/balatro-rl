# Lane rl: handoff

## Status

Done. Everything in the lane brief is built:
- `BalatroMacroEnv`: a gymnasium env with 62 masked action slots in 15 slot groups, observations in 9 entity types plus 3 global vectors, a configurable reward and an optional clear-probability hook.
- `BalatroPolicy`: a transformer policy/value net with 706,320 parameters at the default size.
- Masked PPO with sync and subprocess vector envs, plus `scripts/train_rl.py` with a `--smoke` flag.
- 31 rl tests, all passing.

The pyproject `rl` extra already listed `torch>=2.5`, `numpy>=2.0` and `gymnasium>=1.0`, and `uv.lock` already resolved them. `uv lock` made no changes. `uv sync --extra rl` installs torch 2.15.0, gymnasium 1.4.0 and numpy 2.5.5. No dependency files changed.

## Files

- `src/balatro/rl/__init__.py`: package docstring only. It imports nothing, so core never pulls in torch.
- `src/balatro/rl/layout.py`: the action slots, `slot_of(action)`, `build_mask(legal)` and `default_target_chooser`. Needs numpy only.
- `src/balatro/rl/obs.py`: `Vocab` (built from the registries, with `<unk>`), `ENTITY_TYPES`, `encode(run, vocab, clear_prob_fn)` and the observation space.
- `src/balatro/rl/env.py`: `BalatroMacroEnv`, `RewardConfig`, `EnvSpec` (a picklable env description for workers), `make_env` and `resolve_round_policy`.
- `src/balatro/rl/vec_env.py`: `SyncVecEnv` and `SubprocVecEnv`. Both auto-reset, and the subprocess one uses spawn.
- `src/balatro/rl/model.py`: `BalatroPolicy`, `count_parameters`.
- `src/balatro/rl/ppo.py`: `PPOConfig`, `train`, `save_checkpoint`, `load_policy`, `pick_device`.
- `scripts/train_rl.py`: the training CLI (`--smoke`, `--round-policy module:Class`, `--clear-prob-fn module:fn`, ...).
- Tests: `tests/test_rl_env.py`, `tests/test_rl_shop.py`, `tests/test_rl_model.py`, `tests/test_rl_ppo.py`.

## Tests

- `uv sync --extra rl && uv run pytest`: **66 passed in ~4s**. That is 35 core tests and 31 rl tests; the rl lane alone takes ~3.6s.
- `uv run --isolated pytest`, a clean env without the extra: **35 passed, 4 skipped**. The rl tests skip through `pytest.importorskip` on numpy, gymnasium and torch.
- In a fresh clone the rl tests only run after `uv sync --extra rl` (or with `uv run --extra rl pytest`).

What the tests cover:
- **Masks:** random masked rollouts with these checks on every step:
  - every unmasked slot resolves to an action in `engine.legal_actions`;
  - every legal action that has a slot is unmasked;
  - `info["action_mask"]` equals `action_masks()`;
  - the observation is in `observation_space` with stable shapes and dtypes.
- **Determinism:** same seed gives the same trajectory, a different seed gives a different one.
- **Rewards:** exact values for skip, clear, win (+11 on the final boss) and game over.
- **Truncation:** an episode ends with `truncated=True` at `max_episode_steps`.
- **Observations:** joker ids, state and numeric features; the deck summary; blind features.
- **Vocabulary:** content registered later gets its own id in a new env and `<unk>` in an env built earlier.
- **Fake shop:** a fake shop patched into `balatro.shop` with `monkeypatch` checks:
  - exact buy/voucher/pack/reroll masks at $20 and at $3;
  - money and state changes for buy, buy-and-use, sell, use, voucher and reroll;
  - pack picks through the target chooser;
  - unmapped-only states are stepped automatically.
- **Model:**
  - default size is between 0.5M and 2M parameters;
  - sampling never picks a masked slot;
  - a state with only one legal action has zero entropy;
  - entity logits come only from their own token;
  - every parameter gets a gradient;
  - ids are not mutated in place.
- **PPO and script:**
  - a 2-update CPU PPO run writes the log, config and checkpoint, and the checkpoint reloads;
  - PPO on CPU is deterministic;
  - `SubprocVecEnv` gives the same results as `SyncVecEnv`;
  - the script's `--smoke` run works end to end.

## Design choices (not rules)

- **Action slots** (`layout.SLOT_GROUPS`):
  - single slots: `select_blind`, `skip_blind`, `reroll_boss`, `reroll`, `leave_shop`, `skip_pack`;
  - `buy_card[6]`, `buy_and_use[6]`, `buy_voucher[3]`, `buy_pack[4]`, `pick_pack_card[6]`;
  - `sell_joker[10]`, `move_joker_right[9]` (the engine's adjacent `MoveJoker(i, i+1)`), `sell_consumable[6]`, `use_consumable[6]`.

  Actions with an index past the padding, and non-adjacent moves, get no slot. If the only legal actions in a state have no slot, the env takes `legal[0]` itself (at most 100 times in a row) so the mask is never empty.
- **Pack and consumable targets:** a heuristic chooser, not a learned target head. `PickPackCard(i, targets)` and `UseConsumable(i, targets)` share slot `i`. `default_target_chooser` picks the legal option with the most targets, taking the first one in engine order on ties. It can be replaced with `BalatroMacroEnv(target_chooser=fn)`. Outside rounds the engine only offers targetless `UseConsumable`, so the `use_consumable` slots are effectively targetless.
- **Rounds:** every `Phase.ROUND` is played inside one `step()` by `round_policy.act(run)` (default `GreedyRoundPolicy`, or any object with `act`). More than `max_round_actions` (500) actions in one round raises `RoundPolicyError`.
- **Rewards:** `RewardConfig`:
  - `blind_cleared=+1`, `win=+10`, `game_over=-1`, `blind_skipped=0`;
  - "cleared" means the blind's state is `"defeated"` after the round;
  - episodes are truncated at `max_episode_steps=1000`, which stops endless free `MoveJoker` loops.
- **Clear-probability hook:** `clear_prob_fn(run) -> float` fills the `clear_prob` and `clear_prob_present` scalars. It is off by default; on the CLI it is `--clear-prob-fn module:function`.
- **Observations:**
  - Each entity type has `<type>_ids` (int64), `<type>_feats` (float32) and `<type>_mask` (int8).
  - Entity types and their padded sizes: `joker` 10, `consumable` 6, `shop_card` 6, `shop_voucher` 3, `shop_pack` 4, `pack_choice` 6, `owned_voucher` 32, `tag` 8, `blind` 3.
  - Blind ids are the skip tag for small/big and the boss key for the boss.
  - Global vectors:
    - `scalars` (30): phase, ante, blind index, money, hands, discards, hand size, slots, reroll cost, picks left, next target, stake, boss rerolls, clear prob, ...;
    - `deck` (69): 52 rank×suit counts, then enhancement/edition/seal counts and deck size;
    - `hand_levels` (24): level and play count per hand.
  - Joker features include the first 4 numeric `inst.state` values (by key name, symlog).
  - One shared vocabulary holds `<pad>/<unk>/<none>/<card>/<pack:kind>` plus the sorted keys of JOKERS, CONSUMABLES, VOUCHERS, BOSSES and TAGS at env init.
  - Hand cards are not observed in `PACK` (see cross-lane assumptions).
- **Model:**
  - Each token is the sum of a key embedding, a feature Linear and a type embedding. Joker tokens also get a position embedding, and each global vector gets its own MLP token.
  - These tokens plus CLS (82 in total) go into a pre-norm `TransformerEncoder` with key-padding masks; the default is d=128, 3 layers, 4 heads, ff 512.
  - The policy reads global slots from CLS and entity slots from their own entity token (pointer-style), then concatenates them in layout order.
  - Masked logits use -1e8, and entropy counts only legal actions. The value head is an MLP on CLS.
- **PPO:**
  - CleanRL-style with GAE, clipped value loss, advantage normalisation, lr annealing and an optional target-KL stop.
  - Rollouts use the model in eval mode (dropout is 0 anyway).
  - The device is `mps` if available, else `cpu`; `--device` overrides it.
  - Output goes to `runs/<name>/`: `config.json`, `log.csv` (one row per update with throughput, rollout/update seconds, episode stats and losses), `ckpt_<update>.pt` and `latest.pt`. Each checkpoint stores the vocabulary.

## Throughput on this machine (Apple Silicon, MPS available: **yes**)

| run | device | envs | env steps/s | updates/s |
|---|---|---|---|---|
| `--smoke` (2 envs × 32 steps × 2 updates, small model), warm | mps | 2 subproc | 58.6 | 0.91 |
| `--smoke`, first run (cold imports/MPS init) | mps | 2 subproc | 23.2 | 0.36 |
| default model, 4 envs × 128 steps, 4 updates | cpu | 4 subproc | 162 | 0.32 |
| same | mps | 4 subproc | 160 | 0.31 |

- The smoke run finishes in ~2–5s.
- With the full model, one update on MPS splits into ~2.7s of rollout and 0.4s of update. On CPU the split is 1.8s and 1.2s.
- MPS speeds up the update step, but per-step batch-of-N inference transfers make rollouts slower.
- Rollouts are mostly env-bound: each macro step that starts a blind plays the whole round with the greedy policy, about 5ms per hand.
- The benchmarks used 4 workers because of the shared-machine cap. The default is 8.

## RULE-UNSURE list

None. This lane implements no game rules: it only reads engine state and goes through `engine.legal_actions` and `engine.step`. One observation feature does copy engine logic: blind targets in the observation use `blinds.blind_target` with the same size multipliers as `engine.start_round` (boss `size`, 2.0 when no boss is registered).

## Core requests

None needed. Two optional suggestions:
1. `engine.step(..., validate=True)` rebuilds `legal_actions` on every round-policy action. The env keeps validation on for injected round policies because it is safer. If search policies become the bottleneck, a `step_trusted` helper, or skipping validation for policies built from `legal_actions`, would help. That is a performance-only change. The env already uses `validate=False` for its own macro actions, which come from `legal_actions`.
2. The core has no field for the hand cards drawn while an Arcana or Spectral pack is open. If the shop lane draws a hand for pack targets, a documented place for it (e.g. `PackState.state["hand"]`, or `run.round`) would let the obs encoder show those cards. Until then, targets are picked by the heuristic chooser.

## Cross-lane assumptions

- **shop:**
  - `shop_actions` emits `BuyCard(i)` / `BuyAndUse(i)` for `run.shop.cards[i]`, `BuyVoucher(i)` for `run.shop.vouchers[i]`, `BuyPack(i)` for `run.shop.packs[i]`, and `Reroll()` / `LeaveShop()`.
  - `pack_actions` emits `PickPackCard(i, targets)` for `run.pack.choices[i]` and `SkipPack()`.
  - `ShopItem.cost` and `PackItem.cost` are the final prices.
  - `PackItem.kind` is one of arcana / celestial / spectral / standard / buffoon; any other kind gets `<unk>`.
  - At most 6 shop cards, 3 vouchers, 4 packs and 6 pack choices are visible to the agent; any extras have no slot.
  - Voucher prices are read as `run.item_cost(VOUCHERS[key].cost)`, because `ShopState.vouchers` holds keys only.
- **search:**
  - Round policies only need `act(run) -> Action` in `Phase.ROUND` and must be picklable to run in subprocess workers. Pass them to the CLI as `--round-policy package.module:ClassName`; they are built with no arguments.
  - The clear-probability estimate is `callable(run) -> float` in [0, 1], passed as `--clear-prob-fn module:function`, or as `clear_prob_fn=` on the env.
- **content lanes (jokers, consumables, planets/vouchers, run_mods):**
  - All keys must be in the registries after `load_all_content()`, so the vocabulary picks them up. A checkpoint is only valid for the vocabulary it was trained with; compare `payload["vocab"]` with `env.vocab.tokens`.
  - Joker `inst.state` numeric values are used as features, so numeric counters should be plain int/float.
