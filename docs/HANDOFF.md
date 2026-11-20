# Hand-off: Balatro RL

- **Goal:** train an agent that wins Balatro reliably, starting at White Stake on a plain deck and moving to harder stakes later.
- **Status:** the best agent wins 14% of games and reaches ante 8 in 27% (1,000 fixed seeds, greedy play). It was still improving slowly when training stopped.
- **Next:** four experiments were planned (D–G, listed under "In flight and next"). Only the larger-model copy-training had started.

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
| `g_C_econ`: B + 8M steps, stronger economy shaping and shop exploration | **14.3%** | **6.27** | **26.8%** | Best so far; about level with g_B_long |

**What the agent still does badly** (from the shop diagnostics in `artifacts/runs/*/eval_shop_1000_summary.json`):
- **Money:** it hoards far beyond the $25 interest cap and rarely buys economy jokers.
- **Rerolls:** it rarely rerolls in antes 1–3.
- **Swaps:** most of them replace a +mult joker with another +mult joker rather than bringing in x-mult.
- Games mostly end at antes 5–7.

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

**Throughput on the M5 Pro:**
- **One agent-mode PPO run:** about 1,500 steps/s, so 8M steps take about 1.5 hours.
- **Two runs at once:** about 700 steps/s each.
- **Don't run copy-training at the same time as PPO.** They share the GPU, and everything slowed down by 2–3 times when this happened.
- **One test can fail on a busy machine.** `test_overlap_update_runs_rollout_during_update` compares wall-clock times, so it can fail while training runs. Rerun it when the machine is idle.

## In flight and next

- **E, larger model (in progress):** copy-training of a 2.2M-parameter model (`bc_v5_big`: 192 dimensions, 4 layers, 6 heads).
  - It may have finished after the release was made. If not, rerun it with `scripts/train_bc.py --cache data/bc_v5_20k.npz --name bc_v5_big --d-model 192 --n-layers 4 --n-heads 6 --ff-dim 768`.
  - Then run PPO as in `run_agent_v3.sh`, with the same size flags and the guidance flags from `run_guidance_bc.sh`.
- **D, learning-rate restart:** continue `g_C_econ` for 8M steps with a learning rate that decays smoothly from 1e-4 to 1e-5. The current schedule decays linearly to zero, which explains part of the plateau. This needs a small change in `ppo.py`; it isn't built yet.
- **F, where games die:** at game over, record the ante, blind type, boss, how far short the score was, and the hands and discards left. `run.round` still holds this state after a loss. Extend `scripts/eval_agent.py`.
- **G, lookahead:** at card-play decisions, play out the policy's top few actions on cloned runs to the end of the round. Each clone gets a reshuffled draw pile and a fresh random stream, so nothing hidden is used. Pick the action with the best value, and evaluate on 200 seeds against greedy play.
- **Later:**
  - Move up the stakes.
  - Try other decks.
  - Train the policy to copy its own lookahead (AlphaZero-style).
  - Speed up the simulator once a faster GPU removes the model as the bottleneck (estimated 3–5 times on an RTX 4090).

## Where things are

- **Code:**
  - `src/balatro/` holds the engine, scoring, shop and content.
  - `src/balatro/rl/` holds the RL environment, model, PPO, imitation code and `strategy.py`, which has the joker categories and the shaping.
  - `src/balatro/search/` holds the searcher and the baseline round players.
- **History:**
  - Work was built in parallel lanes, one branch each (`lane/*` and `w3/*`), and merged into `main`.
  - Each lane's report is in `docs/lanes/`.
- **Artifacts:**
  - `artifacts/runs/<run>/` holds the config, training log, dashboard and evaluation summary for each run.
  - `artifacts/dashboards/` holds the comparison pages.
  - Checkpoints and raw data are in the release.
