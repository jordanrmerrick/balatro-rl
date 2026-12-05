"""Train the macro-decision PPO agent.

Examples::

    uv run --extra rl python scripts/train_rl.py --smoke
    uv run --extra rl python scripts/train_rl.py --name greedy_8env --num-envs 8 \
        --total-timesteps 2000000
    uv run --extra rl python scripts/train_rl.py --round-policy balatro.search:SomePolicy
    uv run --extra rl python scripts/train_rl.py --name fast --num-envs 64 --vec-env async \
        --num-workers 12 --deck '' --round-policy balatro.search.baselines:GreedyDiscardPolicy
    uv run --extra rl python scripts/train_rl.py --round-mode agent --init-checkpoint bc.pt \
        --ref-checkpoint bc.pt --ref-kl-coef 0.1 --ref-kl-anneal-steps 2000000

Pausing: Ctrl+C (or SIGTERM, or creating the --stop-file) saves a checkpoint after
the current update and exits with code 75; a second Ctrl+C stops at once. Run the
same command with --resume to continue (it starts fresh if there is no checkpoint).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from dataclasses import fields

from balatro.rl.env import EnvSpec
from balatro.rl.ppo import PPOConfig, train

# Exit code of a run that stopped on request and can be resumed (EX_TEMPFAIL).
EXIT_STOPPED = 75
STOP_FILE_ENV = "TRAIN_STOP_FILE"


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
    p.add_argument("--device", default="auto", help="auto (cuda, then mps, then cpu), cuda, mps, cpu")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=None,
                   help="worker processes for subproc envs (default: one per env); "
                        "fewer workers than envs packs several envs per process")
    p.add_argument("--rollout-device", default="cpu",
                   help="device for policy inference during rollouts (weights synced after "
                        "every update); --device is the update device")
    p.add_argument("--vec-env", choices=("subproc", "sync", "async"), default="subproc",
                   help="async: act on whichever envs are ready (EnvPool-style)")
    p.add_argument("--async-deterministic", action="store_true",
                   help="async: one fixed batch per worker; reproducible for a given seed and "
                        "--num-workers (identical to lockstep with --num-workers 1)")
    p.add_argument("--async-min-batch", type=int, default=1,
                   help="async: wait until this many envs are ready before acting")
    p.add_argument("--rollout-threads", type=int, default=None,
                   help="torch CPU threads during rollouts (default: torch's default)")
    p.add_argument("--overlap-update", action="store_true",
                   help="collect the next rollout with the previous weights while the update "
                        "runs (one update of policy lag)")
    p.add_argument("--num-steps", type=int, default=128)
    p.add_argument("--total-timesteps", type=int, default=1_000_000)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--lr-schedule", choices=("linear", "cosine"), default="linear",
                   help="decay from --lr to --lr-min over the run: linear (the original) or "
                        "cosine (smooth)")
    p.add_argument("--lr-min", type=float, default=0.0, help="learning rate at the end of the run")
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
    p.add_argument("--max-episode-steps", type=int, default=None,
                   help="episode cap (default: 1000 in policy mode, 5000 in agent mode)")
    p.add_argument("--blind-reward", type=float, default=1.0)
    p.add_argument("--win-reward", type=float, default=10.0)
    p.add_argument("--game-over-reward", type=float, default=-1.0)
    p.add_argument("--round-mode", choices=("policy", "agent"), default="policy",
                   help="policy: rounds played by --round-policy; agent: the agent plays cards")
    p.add_argument("--hand-progress-reward", type=float, default=0.0,
                   help="RewardConfig.hand_progress: coef x change in min(score/target, 1)")
    p.add_argument("--ante-bonus-reward", type=float, default=0.0,
                   help="RewardConfig.ante_bonus: paid when an ante is completed")
    p.add_argument("--shaping", type=float, default=0.0,
                   help="scale of potential-based strategy shaping (rl.strategy.potential); "
                        "1.0 = the 'moderate' weights")
    p.add_argument("--shaping-preset", choices=("v1", "v2", "v3"), default="v1",
                   help="v1: moderate; v2: stronger economy (economy jokers x2, excess money "
                        "over the interest cap counts against early); v3: v2 plus vouchers and "
                        "the excess-money penalty in late antes")
    p.add_argument("--ent-coef-strategic", type=float, default=None,
                   help="entropy bonus on non-card-play states (default: --ent-coef)")
    p.add_argument("--allow-swap", action="store_true",
                   help="offer one-step 'replace owned joker j with shop joker i' actions")
    p.add_argument("--strategy-features", action="store_true",
                   help="fill the strategy scalars (joker category counts, money vs cap, ...)")
    p.add_argument("--ante-bonus-scale", choices=("constant", "ante"), default="constant",
                   help="constant: ante_bonus each ante; ante: ante_bonus x the ante beaten")
    p.add_argument("--init-checkpoint", default=None,
                   help="initialise the model from this checkpoint (strict=False)")
    p.add_argument("--ref-checkpoint", default=None,
                   help="frozen reference policy for the KL penalty")
    p.add_argument("--ref-kl-coef", type=float, default=0.0,
                   help="initial coefficient C of C(t) * KL(pi || pi_ref)")
    p.add_argument("--ref-kl-anneal-steps", type=int, default=0,
                   help="C decays linearly to 0 over this many env steps (0: constant)")
    p.add_argument("--ref-kl-scope", choices=("round", "all"), default="round",
                   help="round: only states with a card-play slot unmasked")
    p.add_argument("--resume", action="store_true",
                   help="continue from <out-dir>/<name>/latest.pt if it exists, else start fresh")
    p.add_argument("--stop-file", default=os.environ.get(STOP_FILE_ENV),
                   help="checkpoint and exit (code 75) once this file exists "
                        f"(default: ${STOP_FILE_ENV})")
    a = p.parse_args(argv)
    if a.ref_kl_coef > 0 and not a.ref_checkpoint:
        p.error("--ref-kl-coef needs --ref-checkpoint")
    env = EnvSpec(round_policy=a.round_policy, deck=a.deck, stake=a.stake,
                  max_episode_steps=a.max_episode_steps, clear_prob_fn=a.clear_prob_fn,
                  blind_cleared_reward=a.blind_reward, win_reward=a.win_reward,
                  game_over_reward=a.game_over_reward, round_mode=a.round_mode,
                  hand_progress_reward=a.hand_progress_reward,
                  ante_bonus_reward=a.ante_bonus_reward, ante_bonus_scale=a.ante_bonus_scale,
                  shaping=a.shaping, shaping_gamma=a.gamma, shaping_preset=a.shaping_preset,
                  allow_swap=a.allow_swap,
                  strategy_features=a.strategy_features)
    cfg = PPOConfig(
        run_name=a.name, out_dir=a.out_dir, seed=a.seed, device=a.device,
        rollout_device=a.rollout_device, num_envs=a.num_envs, num_workers=a.num_workers,
        vec_env=a.vec_env, async_deterministic=a.async_deterministic,
        async_min_batch=a.async_min_batch, rollout_threads=a.rollout_threads,
        overlap_update=a.overlap_update, num_steps=a.num_steps,
        total_timesteps=a.total_timesteps,
        learning_rate=a.lr, lr_schedule=a.lr_schedule, lr_min=a.lr_min, ent_coef=a.ent_coef,
        ent_coef_strategic=a.ent_coef_strategic, gamma=a.gamma,
        num_minibatches=a.num_minibatches, update_epochs=a.update_epochs,
        checkpoint_every=a.checkpoint_every, d_model=a.d_model, n_layers=a.n_layers,
        n_heads=a.n_heads, ff_dim=a.ff_dim, init_checkpoint=a.init_checkpoint,
        ref_checkpoint=a.ref_checkpoint, ref_kl_coef=a.ref_kl_coef,
        ref_kl_anneal_steps=a.ref_kl_anneal_steps, ref_kl_scope=a.ref_kl_scope,
        resume=a.resume, stop_file=a.stop_file, env=env,
    )
    if a.smoke:
        if a.name == "ppo":
            cfg.run_name = "smoke"
        cfg = smoke_config(cfg)
    return cfg


class StopOnSignal:
    """Stop after the current update on the first SIGINT / SIGTERM / SIGBREAK;
    a second SIGINT raises KeyboardInterrupt. (The stop file is checked by
    ``train`` itself.)

    One Ctrl+C can arrive twice: from the terminal and again from a wrapper
    such as ``uv run`` or ``timeout`` that forwards it. A second signal within
    ``repeat_window`` seconds of the first counts as the same request."""

    def __init__(self, repeat_window: float = 2.0):
        self.signalled = False
        self.first_at = 0.0
        self.repeat_window = repeat_window
        self._previous: dict[int, object] = {}

    def __enter__(self) -> "StopOnSignal":
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            sig = getattr(signal, name, None)
            if sig is not None:
                self._previous[sig] = signal.signal(sig, self._on_signal)
        return self

    def __exit__(self, *exc) -> None:
        for sig, handler in self._previous.items():
            signal.signal(sig, handler)
        self._previous.clear()

    def _on_signal(self, signum, frame) -> None:
        now = time.monotonic()
        if self.signalled:
            if signum == signal.SIGINT and now - self.first_at > self.repeat_window:
                raise KeyboardInterrupt
            return
        self.signalled, self.first_at = True, now
        print(f"signal {signum}: stopping after this update (Ctrl+C again to stop now)",
              flush=True)

    def __call__(self) -> bool:
        return self.signalled


def main(argv: list[str] | None = None) -> int:
    cfg = parse_args(argv)
    shown = {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.name != "env"}
    print("config:", json.dumps(shown, default=str))
    with StopOnSignal() as stop:
        summary = train(cfg, should_stop=stop)
    print(json.dumps(summary, indent=2, default=str))
    return EXIT_STOPPED if summary.get("stopped") else 0


if __name__ == "__main__":
    sys.exit(main())
