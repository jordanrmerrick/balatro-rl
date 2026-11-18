# Lane rl_imitation: handoff

## Status

Done. Every item in the lane brief is built and was run at the requested scale:
- **Teacher traces:** 4,000 games, generated in parallel. Rounds are played by `SearchRoundPolicy(samples=32)` and shops by a heuristic strategy. Replay rebuilds every game exactly: 0 mismatches out of 4,000.
- **BC dataset:** 144,068 teacher card-play states.
- **BC training:** on MPS. Validation loss falls from **6.17 to 3.25** and top-1 agreement with the teacher rises from 0.5% to **38.2%**. The validation split is by game.
- **Evaluation:** on the no-shop setup (200 seeds), the BC model clears **2.77 blinds per run with a mean ante of 1.57**. The teacher gets 3.38 and 1.81. For reference, `greedy_discard` gets 2.00 and 1.27, and `greedy` gets 0.95 and 1.02.
- **Tests:** 23 new tests, all passing. 10 trace tests need only the core simulator; 13 BC tests skip without the `rl` extra.

Commits on `w3/rl_imitation`: `f802b81`, `37cd7b9`, plus the final docs commit (its SHA is in the final reply).

## Files

- `src/balatro/rl/traces.py`: core only, with no numpy or torch. It holds:
  - `HeuristicStrategyPolicy`;
  - `play_teacher_game`;
  - `action_to_tuple` and `action_from_tuple`;
  - `generate_shard`, `write_traces`, `load_traces` and `trace_files`;
  - `replay`, `replay_final` and `ReplayMismatch`.
- `src/balatro/rl/imitation.py`:
  - **Dataset:** `BCDataset`, `build_dataset`, `save_dataset`, `load_dataset` and `split_by_game`.
  - **Training:** `BCConfig`, `train_bc`, `lr_at` and `evaluate_bc`.
  - **Evaluation:** `evaluate_round_play`, `load_round_policy` and `format_comparison`. The private `_GreedyModelRoundPolicy` plays the rounds.
  - **CLI:** `python -m balatro.rl.imitation`, which runs the evaluation.
- `scripts/gen_teacher_traces.py`: parallel trace generation. Each worker writes one shard, and the run also writes a manifest with throughput.
- `scripts/train_bc.py`: builds or loads the dataset cache, trains, and can then evaluate.
- `tests/test_rl_imitation_traces.py` (10 tests) and `tests/test_rl_imitation_bc.py` (13 tests).

## Commands

```bash
# traces (2000 games, 4 workers ~34 min; 12 workers ~11 min)
uv run --extra rl python scripts/gen_teacher_traces.py --games 2000 --workers 4 \
    --out data/traces_v1 --samples 32 --seed-offset 100000
# dataset + BC + evaluation of best.pt / best_acc.pt on seeds 0..199
uv run --extra rl python scripts/train_bc.py --traces data/traces_v1 --cache data/bc_v1_4k.npz \
    --name bc_v3 --epochs 40 --lr 5e-4 --max-minutes 30 --eval-seeds 200 --eval-workers 4
# evaluation alone
uv run --extra rl python -m balatro.rl.imitation --checkpoint runs/bc_v3/best.pt --seeds 200 --workers 4
```

## Tests

- `uv run --extra rl pytest tests/test_rl_imitation_traces.py tests/test_rl_imitation_bc.py`: **23 passed** in about 6 s. Run alongside the background jobs, it took up to 13 s.
- `uv run --extra rl pytest`, the full suite: **755 passed**.
- `uv run pytest`: 755 passed, because the worktree venv already has the extra. The clean-env check `uv run --isolated --no-extra rl pytest` gives **706 passed, 7 skipped**. In that environment the trace tests run and `test_rl_imitation_bc.py` skips through `pytest.importorskip("numpy")`.
- At most 2 processes run inside the tests.

What the tests check:
- **Serialisation:** every action type survives a JSON round trip, with exact tuples such as `("PlayHand", (0, 2, 3))`.
- **Heuristic:**
  - Concrete picks in a hand-built shop: a rare $8 joker over an uncommon or common one, then the uncommon when the rare is unaffordable, then the Mercury planet (Pair is the most played hand) over Pluto, then `LeaveShop`.
  - The voucher reserve boundary: $19 leaves the shop, $20 buys the voucher.
  - Epsilon exploration is the same for the same seed, differs across seeds, and never sells or moves jokers.
  - The `max_shop_actions` exit.
- **Generation and replay:**
  - The same seed gives the same trace.
  - `teacher_mask` is True exactly when the run is in `Phase.ROUND`, and teacher actions are only plays and discards.
  - Replay reproduces the stored finals. A tampered final (money + 1) raises `ReplayMismatch`, and so does an illegal first action.
  - Truncated games replay.
  - The script with 2 workers writes per-worker shards plus a manifest, and its traces are identical to a 1-worker run.
- **Dataset:**
  - Observations, masks, targets and game ids are compared element by element against a fresh replay plus `encode`.
  - States plus strategic actions equal the total trace length.
  - `max_states` truncates exactly.
  - When `slot_of` is monkeypatched to drop discards, `skipped_no_slot` equals the number of discards.
  - A trace that fails replay is dropped whole: `replay_mismatches` is 1 and the other games stay.
  - The npz cache round-trips. A stale cache (a missing observation key) raises.
  - The game split is disjoint and deterministic.
  - The LR schedule has exact warmup, midpoint and floor values.
- **Training:**
  - On the tiny dataset, train loss falls from 6.03 to 4.44 and train accuracy rises.
  - `best.pt` is byte-identical to the checkpoint with the lowest validation loss, and `best_acc.pt` to the one with the highest validation accuracy.
  - CPU training is deterministic.
- **Checkpoints:**
  - The payload keys equal `ppo.save_checkpoint`'s, and `ppo.load_policy` loads them.
  - The reloaded model reproduces the logged validation loss.
  - PPO's Adam accepts the saved optimizer state.
- **Evaluation:**
  - The evaluation driver gives the same result as `search.evaluate.play_run` for the greedy policy.
  - The model policy is legal and makes the same decision when the draw pile is reversed, so it never sees pile order.
  - Evaluation with 2 workers matches 1 worker.
  - The script runs end to end, and a second run loads the cache instead of rebuilding.

## Measured numbers

### Trace generation (samples=32, plain deck, stake 1, epsilon 0.05)

| run | games | workers | wall | games/h per worker | games/h total | teacher states |
|---|---|---|---|---|---|---|
| seeds 100000.. | 2000 | 4 | 2049 s | 890 | 3,514 | 72,595 |
| seeds 200000.. | 2000 | 12 | 677 s | 944 | 10,634 | 71,994 |

- The 4,000 games under the heuristic shop reached a mean ante of 3.51, with 9.15 blinds cleared on average and 2 wins.
- Ante reached: 242 games at ante 1, 601 at 2, 1026 at 3, 1374 at 4, 593 at 5, 112 at 6, 41 at 7, 9 at 8 and 2 at 9.
- Games average 63.4 actions, of which about 36 are teacher actions.
- Shards are tiny: about 250 KB per 2,000 games.

### Dataset

- 4,000 games give 144,068 states, built in 99.8 s (about 0.7 ms per state).
- Skipped states:
  - 521 have no slot, because the teacher used a card at hand position 10 or above;
  - 0 have a masked slot;
  - 0 games failed replay.
- The compressed npz cache is 13 MB on disk and about 1.3 GB in memory.

### BC training

Model and data:
- Model: `BalatroPolicy` at the PPO defaults (d_model 128, 3 layers, 4 heads, ff 512).
- Batch size 256, AdamW with weight decay 0.01, 200 warmup steps, then cosine decay to 5% of the peak LR, gradient clipping at 1.0.
- Validation is 10% of games.
- MPS throughput is about 3,500–4,400 samples/s; it dropped to about 2,200 while other lanes used the GPU. CPU throughput is about 370.

| run | data | schedule | best val loss (epoch) | val top-1 (play / discard / kind) | blinds cleared (mean ante), 200 seeds |
|---|---|---|---|---|---|
| bc_v1 | 2k games, 72k states | 20 epochs, lr 3e-4, 5.7 min | 3.98 (20) | 0.246 (0.30 / 0.16 / 0.74) | 2.00 (1.27) |
| bc_v2 | 2k games | 70 planned, lr 5e-4; stopped at epoch 46 because it overfit | 3.68 (21) | 0.317 | best.pt 2.36 (1.42); epoch-26 checkpoint 2.57 (1.50) |
| **bc_v3** | 4k games, 144k states | 40 planned, lr 5e-4; hit the 30-min cap after epoch 39 | **3.246 (22)** | **0.382 (0.47 / 0.23 / 0.78)** | **2.77 (1.57)** |

In bc_v3 the validation loss bottomed out at epoch 22. Train loss kept falling to 1.84 by epoch 39, so later epochs overfit. `best.pt` and `best_acc.pt` are both the epoch-22 checkpoint.

### Evaluation reference (re-run on this tree, seeds 0..199, no shop)

The evaluation uses the same driver semantics as `balatro.search.evaluate`.

| policy | blinds cleared per run | mean ante | ante 1 / 2 / 3 |
|---|---|---|---|
| search (samples=32), the teacher | 3.38 | 1.81 | 38 / 161 / 1 |
| **BC bc_v3** | **2.77** | **1.57** | 85 / 115 / 0 |
| greedy_discard | 2.00 | 1.27 | n/a |
| greedy | 0.95 | 1.02 | n/a |

- The BC model takes 2.5 ms per decision on CPU, and 200 seeds take 3–5 s with 4 workers. The search takes 47 ms per decision and 53.5 s.

## Design choices

- **Heuristic strategy:**
  - Blinds: always select. Skipping only happens through epsilon exploration.
  - Shop, in priority order: the rarest, then most expensive, affordable joker with a free slot; then buy-and-use a planet for the most-played hand; then a voucher if $10 remains afterwards; otherwise leave.
  - It never buys packs on its own. Inside a pack it picks the rarest joker, then a matching planet, then the first choice, and skips if nothing is pickable.
  - Epsilon is 0.05. Exploration chooses uniformly among the non-destructive legal actions: skip blind, any buy, reroll, leave, or any pick. It never sells or moves.
  - It leaves after 20 actions in one shop visit.
  - Its randomness comes from a private `random.Random("heuristic-strategy/<seed>")`, so `run.rng` is never touched.
- **Teacher:** `SearchRoundPolicy(samples, seed=<game seed>)`, matching `search.evaluate`. Teacher states are every `Phase.ROUND` decision. The teacher only plays or discards; anytime actions inside rounds are not used.
- **Seeds:** trace seeds start at 100000 and 200000, so they never overlap the evaluation seeds 0..199. The deck is `''` (the plain deck) to match the no-shop evaluation; `--deck` and `--stake` are configurable.
- **Trace format:**
  - One JSON line per game: `version`, `seed`, `deck`, `stake`, `samples`, `epsilon`, `actions`, `teacher_mask`, `final`, `truncated` and `seconds`.
  - `final` holds ante, money, round_num, phase, won and blinds_cleared.
  - Replay checks each action against `legal_actions` and compares every `final` field.
- **`replay`** yields the live `Run` before each action, which avoids a deepcopy per state. Callers must encode it, or `clone()` it, before advancing.
- **Dataset:**
  - Arrays keep the encoder's own dtypes. Masks are bit-packed in the npz.
  - `load_dataset` refuses caches whose observation keys, shapes or dtypes differ from the current encoder. Traces are the durable artifact and caches are disposable.
- **Training:**
  - Loss is masked cross-entropy on the teacher's slot only; the value head is not trained.
  - AdamW uses one parameter group in `model.parameters()` order, so its state loads into PPO's Adam.
  - Checkpoints are written with `ppo.save_checkpoint` itself (`ckpt_<epoch>.pt`, `latest.pt`), so the format is exact. `config` is `asdict(PPOConfig(d_model=..., ...))`.
  - `best.pt` has the lowest validation loss, the calibrated choice for a KL reference. `best_acc.pt` has the highest validation top-1, which usually plays best greedily.
- **Evaluation policy:** argmax of the masked logits over all legal slots. When several actions share a slot it uses `default_target_chooser`. It only sees `obs.encode`, so draw-pile order and face-down identities stay hidden; a test checks this.

## Requests for files this lane does not own

1. `.gitignore`: add `data/`, which holds traces and npz caches; `runs/` is already ignored. Nothing under `data/` or `runs/` was committed. Suggested patch:
   ```
   +data/
   ```
2. rl_async (`ppo.py` / `train_rl.py`):
   - `--init-checkpoint` and `--ref-checkpoint` should load `payload["model"]` and build the model from `payload["config"]` model sizes, as `ppo.load_policy` does.
   - They should not take env settings from a BC checkpoint's `config`: its `env` is the default `EnvSpec`, so the deck there is `b_red`, not the trace deck.
   - The optimizer state is AdamW. It loads into Adam, but resuming it is probably not wanted.
   - This lane relies on `save_checkpoint(run_dir, model, optimizer, cfg, vocab, update, global_step)` keeping its signature.
3. rl_cardplay:
   - `imitation._GreedyModelRoundPolicy` is a private stand-in for `policy_adapter.ModelRoundPolicy`. After the merge, `evaluate_round_play` can switch to it with a one-line change in `load_round_policy`.
   - If the card-play head or the observations change, BC checkpoints and npz caches from this worktree become stale. Re-run `train_bc.py --traces data/traces_v1 --cache <new>.npz`; traces stay valid.

## Assumptions about other lanes

- The checkpoint payload stays `model` / `optimizer` / `config` / `vocab` / `update` / `global_step`, and `load_policy` reads `config["d_model" | "n_layers" | "n_heads" | "ff_dim"]`.
- The agent-mode env uses the same card slots (`layout.SUBSETS`) and the same `obs.encode`. BC targets are only `play_subset` and `discard_subset` slots, so in agent mode the reference KL on round states compares directly.
- PPO in agent mode probably runs on deck `b_red` (the `EnvSpec` default). The traces here use the plain deck to match the no-shop evaluation. For a closer match, generate extra traces with `--deck b_red`; the card-play states are very similar either way.

## Open risks

- **The BC player is still below the teacher:** 2.77 vs 3.38 blinds. Validation top-1 agreement is 38%, and discard agreement only 23%. The model overfits after about 22 epochs on 144k states. More traces would help, since generation is cheap at about 10.6k games/h with 12 workers, as would dropout or a stronger subset head (owned by rl_cardplay).
- **Not tuned:** BC was not tuned beyond the three runs above.
