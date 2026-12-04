# Hand-off: Balatro RL

- **Goal:** train an agent that wins Balatro reliably, starting at White Stake on a plain deck and moving to harder stakes later.
- **Status:** the best agent (`g_E_gamma`) wins 18.6% of games and reaches ante 8 in 34% (1,000 fixed seeds, greedy play). With look-ahead at card play it wins about 20%.
- **Where training runs:** on a home PC with an RTX 4090, through the training rig ([RIG.md](RIG.md)). It runs at about 2,000–2,300 steps/s and is limited by the CPU, not the GPU.
- **Next:** see "In flight and next": a further-horizon run, a deeper model, and speeding up rollouts.

## How the system works

- **Simulator:** a rules-faithful, seeded Python engine. Every random effect uses a named random stream, so a seed replays a game exactly.
  - Rules come from memory and the fan wiki, not the game's source code.
  - Known rule differences are listed in [KNOWN_GAPS.md](KNOWN_GAPS.md).
  - The contract every content module follows is [SPEC.md](SPEC.md).
- **Searcher (teacher):** samples possible redraws without seeing the real draw order and picks the play or discard most likely to clear the blind. It plays one blind well but ignores the long game.
- **Agent:** one transformer (0.8M parameters) makes every decision: blinds, shop, packs, joker order, consumables and card play.
  - It sees the game as a set of items: jokers, shop items, hand cards and so on.
  - A set of cards to play or discard is scored as the sum of its cards' scores.
  - One action swaps an owned joker for a shop joker in a single step.
  - The card-play contract is [RL_CARDPLAY_SPEC.md](RL_CARDPLAY_SPEC.md).
- **Training recipe:**
  1. Record 20,000 games played by the searcher.
  2. Train the model to copy its card play.
  3. Run PPO with the agent playing everything. A penalty keeps it close to the copied model at first and fades out over 3M steps.
  4. Add strategy guidance: a shaping reward that values economy early and x-mult from ante 4–6, extra strategy inputs, and the swap action.

## Results so far

All rows are greedy play on seeds 0–999, plain deck, White Stake, unless noted.

| Agent (run) | Win rate | Mean ante | Reach ante 8 | Notes |
|---|---|---|---|---|
| Round players only, no shop (searcher) | 0% | 1.81 | 0% | Card play alone can't win |
| `ppo_v1`, `v2_*`: PPO for the shop, searcher plays cards | ~0.03% | ~4 | – | Averages from training, not this evaluation; levels off at ante 4 |
| `v3_agent_bc`: agent plays cards, starts from the copied searcher | 3.3% | 5.47 | 8.6% | Card play was the bottleneck |
| `ab_A_control`: v3 + 4M more steps | 6.1% | 5.78 | 15.5% | |
| `ab_B_guided`: v3 + 4M steps with guidance | 8.4% | 5.95 | 19.8% | Beats the control at p≈0.02 on the same seeds |
| `g_B_long`: B + 8M steps | 14.0% | 6.21 | 26.4% | |
| `g_C_econ`: B + 8M steps, stronger economy shaping and shop exploration | 14.3% | 6.27 | 26.8% | About level with g_B_long |
| `g_D_cos`: C + 8M steps, learning rate easing from 1e-4 to 1e-5 (cosine) | 16.4% | 6.52 | 31.8% | +0.25 antes per game over C (paired t = 4.0) |
| `g_E_gamma`: as D, with discount 0.997 instead of 0.99 | **18.6%** | **6.62** | **34.0%** | Best so far; beats C at p = 0.0003; buys more packs |
| `g_E_gamma` with look-ahead 3×4 (seeds 0–199 only) | 20.0% | 6.78 | 33.0% | Greedy on the same seeds: 17.5%; +0.21 antes (t = 2.6) |

Evaluations from different machines differ slightly (17 games in 1,000 here), because floating-point differences flip near-tied choices. Compare agents only on evaluations from the same machine.

**What the agent still does badly** (from `eval_agent.py`'s shop and death diagnostics, in each run's `eval_deaths_1000.json`):
- **Money:** it leaves shops holding far more than the $25 interest cap ($47 at ante 4 and $77 at ante 8 for `g_E_gamma`, down from $54 and $102).
- **Vouchers and rerolls:** about 0.7 vouchers per game, and few rerolls in antes 1–3.
- **x-mult:** lost games end with about half an x-mult joker on average.
- **Where games die:** three quarters of losses are at boss blinds, mostly in antes 5–8. Over half end within 25% of the target score, so a little more power would turn many of them into wins. The Mouth, The Wall, The Needle, The Eye and Violet Vessel end the most runs.

## Pick it up

**Setup:**
1. Clone the repository and run `uv sync --extra rl` (Python 3.12).
2. Download the release archive and unpack it at the repository root with `tar xzf balatro-artifacts.tar.gz`. It restores `runs/<run>/latest.pt`, the copied models (`runs/bc_v4/best.pt`, `runs/bc_v5_big/*.pt`), the full evaluation files and `data/traces_v1`.
3. Run `uv run --extra rl pytest`. All tests should pass.

**Common commands:**
- **Evaluate** (writes per-game results and shop diagnostics by ante):
  `uv run --extra rl python scripts/eval_agent.py runs/g_C_econ/latest.pt --seeds 1000 --deck "" --workers 12`
- **Train** (copy the flags from a script):
  `scripts/run_guidance_bc.sh` is the latest recipe, and `scripts/run_agent_v3.sh` is the copy-then-PPO start.
- **Dashboard:** `uv run python scripts/plot_training.py <runs...> --out runs/compare.html --watch 60`
- **Rebuild the copy-training data:** `scripts/train_bc.py --traces data/traces_v1 --cache data/<name>.npz`. A rebuild takes about 80 minutes on one core.

**Throughput on the RTX 4090 PC (Ryzen 7 7800X3D):** about 2,300 steps/s with 6–12 env workers, so 8M steps take about an hour. More workers don't help, and 15 is slower; picking actions on the GPU (`--rollout-device cuda`) is about 5% faster.

**Throughput on the M5 Pro:**
- **One agent-mode PPO run:** about 1,500 steps/s, so 8M steps take about 1.5 hours.
- **Two runs at once:** about 700 steps/s each.
- **Don't run copy-training at the same time as PPO.** They share the GPU, and everything slowed down by 2–3 times when this happened.
- **One test can fail on a busy machine.** `test_overlap_update_runs_rollout_during_update` compares wall-clock times, so it can fail while training runs. Rerun it when the machine is idle.

## In flight and next

- **Queued on the PC** (from `g_E_gamma`, 8M steps each, same recipe):
  - `g_F_997`: discount 0.997 again, the control.
  - `g_G_999`: discount 0.999, to see whether a still longer horizon helps.
  - `g_H_deep6`: 6 encoder layers instead of 3. The new layers start as the identity, so it begins exactly as `g_E_gamma` and tests whether more capacity helps.
  - Two rollout profiles (`scripts/profile_rollout.py`), to find what limits speed in the learner process.
- **Tried and dropped for now: teaching the policy its look-ahead's card play** (`scripts/distill_lookahead.py`). On 600 games, look-ahead changed 4% of card choices. Fine-tuning on them, plainly or anchored to the original policy, didn't beat `g_E_gamma` (16.5% and 17.0% against 17.5% on seeds 0–199). The overrides from 4 copies seem too noisy to learn from. More copies per candidate would give cleaner targets.
- **The larger copied model (`bc_v5_big`) is only one epoch trained** (its checkpoint is epoch 1 of 40). Deepening `g_E_gamma` is the cheaper capacity test.
- **Later:**
  - Use the GPU more: a bigger model with GPU action picking, more update epochs per batch, and batched search during training.
  - Speed up the learner process and the simulator; the PC is CPU-bound.
  - Fix the shop: vouchers, early rerolls and x-mult.
  - Move up the stakes, and try other decks.

## Where things are

- **Code:**
  - `src/balatro/` holds the engine, scoring, shop and content.
  - `src/balatro/rl/` holds the RL environment, model, PPO, imitation code and `strategy.py`, which has the joker categories and the shaping.
  - `src/balatro/search/` holds the searcher and the baseline round players.
- **History:**
  - Work was built in parallel lanes, one branch each (`lane/*` and `w3/*`), and merged into `main`.
  - Each lane's report is in `docs/lanes/`.
- **Artifacts:**
  - `artifacts/dashboards/` holds the comparison pages, and `artifacts/logs/` some copy-training logs.
  - Checkpoints, training logs and evaluation files for the runs up to `g_C_econ` are in the release. Later runs' files come back from the PC with `rig fetch <run>`.
