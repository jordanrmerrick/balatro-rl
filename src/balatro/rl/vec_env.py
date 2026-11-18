"""Minimal vector envs for PPO (dict observations + action masks).

Both classes share one interface:

* ``reset(seed) -> (obs, masks)``
* ``step(actions) -> (obs, rewards, dones, masks, infos)``

``obs`` is a dict of stacked arrays ``[num_envs, ...]`` and ``masks`` is a bool
array ``[num_envs, ACTION_DIM]``. Finished envs reset automatically: the
returned obs/mask are the first ones of the next episode, and the finished
episode's stats are in ``infos[i]["episode"]``. ``dones`` is
``terminated or truncated``.
"""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Callable
from typing import Any

import numpy as np

EnvFn = Callable[[], Any]


def _stack(obs_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.stack([o[k] for o in obs_list]) for k in obs_list[0]}


class _EnvRunner:
    """Wraps one env with auto-reset."""

    def __init__(self, env):
        self.env = env

    def reset(self, seed: int | None):
        obs, info = self.env.reset(seed=seed)
        return obs, info["action_mask"]

    def step(self, action: int):
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        done = terminated or truncated
        out_info = {"episode": info["episode"]} if "episode" in info else {}
        if done:
            obs, info = self.env.reset()
        return obs, reward, done, info["action_mask"], out_info


class SyncVecEnv:
    def __init__(self, env_fns: list[EnvFn]):
        self.runners = [_EnvRunner(fn()) for fn in env_fns]
        self.num_envs = len(self.runners)

    def reset(self, seed: int = 0):
        res = [r.reset(seed + i) for i, r in enumerate(self.runners)]
        return _stack([o for o, _ in res]), np.stack([m for _, m in res])

    def step(self, actions):
        res = [r.step(a) for r, a in zip(self.runners, actions)]
        return self._collect(res)

    @staticmethod
    def _collect(res):
        obs = _stack([x[0] for x in res])
        rewards = np.asarray([x[1] for x in res], dtype=np.float32)
        dones = np.asarray([x[2] for x in res], dtype=bool)
        masks = np.stack([x[3] for x in res])
        infos = [x[4] for x in res]
        return obs, rewards, dones, masks, infos

    def close(self) -> None:
        pass


def _worker(remote, parent_remote, env_fns) -> None:
    parent_remote.close()
    runners = [_EnvRunner(fn()) for fn in env_fns]
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                remote.send([r.reset(s) for r, s in zip(runners, data)])
            elif cmd == "step":
                remote.send([r.step(a) for r, a in zip(runners, data)])
            elif cmd == "close":
                break
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        remote.close()


def _split(n: int, k: int) -> list[range]:
    """Split env indices 0..n-1 into k contiguous, near-equal groups."""
    k = max(1, min(k, n))
    base, extra = divmod(n, k)
    out, start = [], 0
    for i in range(k):
        size = base + (1 if i < extra else 0)
        out.append(range(start, start + size))
        start += size
    return out


class SubprocVecEnv:
    """Envs in worker processes, ``num_workers`` processes with several envs
    each (default: one env per process).

    Several envs per worker matters here: a macro step that starts a blind
    plays a whole round (~15 ms, p95 ~35 ms) while shop steps take ~0.1 ms, and
    every vector step waits for the slowest worker. A worker that steps several
    envs back to back averages that out, so throughput keeps growing with the
    env count instead of flattening at the slowest single step.

    ``env_fns`` must be picklable (use ``functools.partial(make_env, ...)``).
    Uses the ``spawn`` start method so it is safe next to torch/MPS in the
    parent. Results are identical to ``SyncVecEnv`` for any ``num_workers``."""

    def __init__(self, env_fns: list[EnvFn], start_method: str = "spawn",
                 num_workers: int | None = None):
        ctx = mp.get_context(start_method)
        self.num_envs = len(env_fns)
        self.groups = _split(self.num_envs, num_workers or self.num_envs)
        self.num_workers = len(self.groups)
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in self.groups])
        self.procs = []
        for work, remote, g in zip(work_remotes, self.remotes, self.groups):
            fns = [env_fns[i] for i in g]
            p = ctx.Process(target=_worker, args=(work, remote, fns), daemon=True)
            p.start()
            work.close()
            self.procs.append(p)
        self.closed = False

    def reset(self, seed: int = 0):
        for r, g in zip(self.remotes, self.groups):
            r.send(("reset", [seed + i for i in g]))
        res = [x for r in self.remotes for x in r.recv()]
        return _stack([o for o, _ in res]), np.stack([m for _, m in res])

    def step(self, actions):
        acts = [int(a) for a in actions]
        for r, g in zip(self.remotes, self.groups):
            r.send(("step", [acts[i] for i in g]))
        return SyncVecEnv._collect([x for r in self.remotes for x in r.recv()])
    def close(self) -> None:
        if self.closed:
            return
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self.closed = True
