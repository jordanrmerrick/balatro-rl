"""Profile rollout collection, the part of PPO that plays the games.

Builds the envs and the model of a checkpoint (its architecture and env
settings), collects a few rollouts like training does, and prints the
throughput, the mean inference batch, and where the learner process spends
its time.

    uv run --extra rl python scripts/profile_rollout.py runs/g_E_gamma/latest.pt \
        --num-envs 64 --num-workers 8 --rollout-device cpu
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import time


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("checkpoint")
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--num-steps", type=int, default=128)
    ap.add_argument("--rollout-device", default="cpu")
    ap.add_argument("--async-min-batch", type=int, default=1)
    ap.add_argument("--rollout-threads", type=int, default=None)
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()

    import torch

    from balatro.rl.env import EnvSpec
    from balatro.rl.ppo import (
        PPOConfig,
        RolloutBuffer,
        RolloutCollector,
        RolloutPolicy,
        load_policy,
        make_vec_env,
        pick_device,
    )

    if a.rollout_threads:
        torch.set_num_threads(a.rollout_threads)
    model, payload = load_policy(a.checkpoint, device="cpu")
    device = pick_device(a.rollout_device)
    model = model.to(device).eval()
    env_cfg = dict(payload["config"]["env"])
    env_cfg["round_policy"] = "greedy"
    spec = EnvSpec(**{k: v for k, v in env_cfg.items() if k in EnvSpec.__dataclass_fields__})
    cfg = PPOConfig(
        num_envs=a.num_envs,
        num_workers=a.num_workers,
        vec_env="async",
        num_steps=a.num_steps,
        async_min_batch=a.async_min_batch,
        env=spec,
    )
    probe = spec.build()
    buf = RolloutBuffer(probe.observation_space, cfg.num_steps, cfg.num_envs)
    del probe
    envs = make_vec_env(cfg)
    try:
        col = RolloutCollector(
            envs, RolloutPolicy(model, device), buf, 0, min_batch=a.async_min_batch
        )
        col.collect(buf)  # warm up workers and kernels
        times = []
        for _ in range(3):
            t = time.perf_counter()
            col.collect(buf)
            times.append(time.perf_counter() - t)
        steps = cfg.num_envs * cfg.num_steps
        best = min(times)
        batches = col.forward_batches
        print(
            f"device {device}, {a.num_envs} envs, {a.num_workers} workers, torch threads "
            f"{torch.get_num_threads()}"
        )
        print(
            f"rollout: {steps / best:.0f} steps/s at best, {steps * 3 / sum(times):.0f} on "
            f"average; {len(batches)} forwards, mean batch {sum(batches) / len(batches):.1f}"
        )
        prof = cProfile.Profile()
        prof.enable()
        col.collect(buf)
        prof.disable()
        out = io.StringIO()
        pstats.Stats(prof, stream=out).sort_stats("tottime").print_stats(a.top)
        print(out.getvalue())
    finally:
        envs.close()


if __name__ == "__main__":
    main()
