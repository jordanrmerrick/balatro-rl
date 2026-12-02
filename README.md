# Balatro RL

- This project is a headless Python simulator of Balatro and a reinforcement-learning agent that plays the whole game.
- The best agent wins about 14% of White Stake games and reaches ante 8 in about 27%, on 1,000 fixed seeds.
- Start with [docs/HANDOFF.md](docs/HANDOFF.md): it covers the goals, what has been tried, the results, and how to pick the work up.

## What's here

- **Simulator** (`src/balatro/`): rules, scoring, shop and every joker, consumable, voucher, boss, tag, deck and stake.
- **Round search** (`src/balatro/search/`): a searcher that plays the cards in a blind and is used as a teacher.
- **RL** (`src/balatro/rl/`): a Gymnasium environment, a transformer policy, PPO with async rollouts, and imitation of the searcher.
- **Scripts** (`scripts/`): training, evaluation, teacher-data generation and the training dashboard.
- **Training rig** (`src/rig/`): queues training jobs from any machine to a home PC with a GPU, which can pause them at any time. See [docs/RIG.md](docs/RIG.md).
- **Artifacts:**
  - `artifacts/` in this repository holds run configs, training logs, dashboards and evaluation summaries.
  - The repository's GitHub Release holds checkpoints, full evaluation files and the teacher games.

## Quick start

```bash
uv sync --extra rl                      # Python 3.12, PyTorch, Gymnasium
uv run --extra rl pytest                # ~820 tests, ~40 s
uv run --extra rl python scripts/eval_agent.py runs/g_C_econ/latest.pt --seeds 200 --deck ""
uv run python scripts/plot_training.py g_C_econ --out /tmp/progress.html
```

To evaluate the released checkpoints, unpack the release archive at the repository root first. Its files go into `runs/` and `data/`. The full commands are in the hand-off guide.
