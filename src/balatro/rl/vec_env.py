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


def _worker(remote, parent_remote, env_fn) -> None:
    parent_remote.close()
    runner = _EnvRunner(env_fn())
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                remote.send(runner.reset(data))
            elif cmd == "step":
                remote.send(runner.step(data))
            elif cmd == "close":
                break
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        remote.close()


class SubprocVecEnv:
    """One env per process. ``env_fns`` must be picklable (use
    ``functools.partial(make_env, ...)``). Uses the ``spawn`` start method so
    it is safe next to torch/MPS in the parent."""

    def __init__(self, env_fns: list[EnvFn], start_method: str = "spawn"):
        ctx = mp.get_context(start_method)
        self.num_envs = len(env_fns)
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in env_fns])
        self.procs = []
        for work, remote, fn in zip(work_remotes, self.remotes, env_fns):
            p = ctx.Process(target=_worker, args=(work, remote, fn), daemon=True)
            p.start()
            work.close()
            self.procs.append(p)
        self.closed = False

    def reset(self, seed: int = 0):
        for i, r in enumerate(self.remotes):
            r.send(("reset", seed + i))
        res = [r.recv() for r in self.remotes]
        return _stack([o for o, _ in res]), np.stack([m for _, m in res])

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", int(a)))
        return SyncVecEnv._collect([r.recv() for r in self.remotes])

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
