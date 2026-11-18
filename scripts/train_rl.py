"""Train the macro-decision PPO agent.

Examples::

    uv run --extra rl python scripts/train_rl.py --smoke
    uv run --extra rl python scripts/train_rl.py --name greedy_8env --num-envs 8 \
        --total-timesteps 2000000
    uv run --extra rl python scripts/train_rl.py --round-policy balatro.search:SomePolicy
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields

from balatro.rl.env import EnvSpec
from balatro.rl.ppo import PPOConfig, train


def smoke_config(cfg: PPOConfig) -> PPOConfig:
    """Tiny end-to-end config: 2 envs x 32 steps x 2 updates, small model."""
    cfg.num_envs = min(cfg.num_envs, 2)
    cfg.num_steps = 32
    cfg.total_timesteps = cfg.num_envs * cfg.num_steps * 2
    cfg.num_minibatches = 2
    cfg.update_epochs = 2
    cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.ff_dim = 64, 2, 4, 128
    cfg.checkpoint_every = 1
    return cfg


def parse_args(argv: list[str] | None = None) -> PPOConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--name", default="ppo", help="run name; output goes to <out-dir>/<name>/")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--smoke", action="store_true", help="tiny config, finishes in seconds")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto (mps if available, else cpu), cpu, mps")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=None,
                   help="worker processes for subproc envs (default: one per env); "
                        "fewer workers than envs packs several envs per process")
    p.add_argument("--vec-env", choices=("subproc", "sync"), default="subproc")
    p.add_argument("--num-steps", type=int, default=128)
    p.add_argument("--total-timesteps", type=int, default=1_000_000)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--num-minibatches", type=int, default=4)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--checkpoint-every", type=int, default=25)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--ff-dim", type=int, default=512)
    p.add_argument("--round-policy", default="greedy", help="'greedy' or 'module:ClassName'")
    p.add_argument("--clear-prob-fn", default=None, help="'module:function' (run) -> float")
    p.add_argument("--deck", default="b_red")
    p.add_argument("--stake", type=int, default=1)
    p.add_argument("--max-episode-steps", type=int, default=1000)
    p.add_argument("--blind-reward", type=float, default=1.0)
    p.add_argument("--win-reward", type=float, default=10.0)
    p.add_argument("--game-over-reward", type=float, default=-1.0)
    a = p.parse_args(argv)
    env = EnvSpec(round_policy=a.round_policy, deck=a.deck, stake=a.stake,
                  max_episode_steps=a.max_episode_steps, clear_prob_fn=a.clear_prob_fn,
                  blind_cleared_reward=a.blind_reward, win_reward=a.win_reward,
                  game_over_reward=a.game_over_reward)
    cfg = PPOConfig(
        run_name=a.name, out_dir=a.out_dir, seed=a.seed, device=a.device, num_envs=a.num_envs,
        num_workers=a.num_workers, vec_env=a.vec_env, num_steps=a.num_steps, total_timesteps=a.total_timesteps,
        learning_rate=a.lr, ent_coef=a.ent_coef, gamma=a.gamma,
        num_minibatches=a.num_minibatches, update_epochs=a.update_epochs,
        checkpoint_every=a.checkpoint_every, d_model=a.d_model, n_layers=a.n_layers,
        n_heads=a.n_heads, ff_dim=a.ff_dim, env=env,
    )
    if a.smoke:
        if a.name == "ppo":
            cfg.run_name = "smoke"
        cfg = smoke_config(cfg)
    return cfg


def main(argv: list[str] | None = None) -> int:
    cfg = parse_args(argv)
    shown = {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.name != "env"}
    print("config:", json.dumps(shown, default=str))
    summary = train(cfg)
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
