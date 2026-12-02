"""Minimal vector envs for PPO (dict observations + action masks).

Both classes share one interface:

* ``reset(seed) -> (obs, masks)``
* ``step(actions) -> (obs, rewards, dones, masks, infos)``

``obs`` is a dict of stacked arrays ``[num_envs, ...]`` and ``masks`` is a bool
array ``[num_envs, ACTION_DIM]``. Finished envs reset automatically: the
returned obs/mask are the first ones of the next episode, and the finished
episode's stats are in ``infos[i]["episode"]``. ``dones`` is
``terminated or truncated``.

:class:`AsyncVecEnv` has the same interface (lockstep ``step``) plus an
EnvPool-style ``send(env_ids, actions)`` / ``recv()`` / ``observe(env_ids)``
API, so a learner can act on whichever envs are ready instead of waiting for
the slowest one.
"""

from __future__ import annotations

import multiprocessing as mp
import signal
import traceback
from collections.abc import Callable, Sequence
from multiprocessing.connection import wait as wait_connections
from typing import Any, NamedTuple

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


def _ignore_interrupts() -> None:
    """Workers leave Ctrl+C to the learner, which stops the run cleanly and
    closes them (a console Ctrl+C reaches every process in the group)."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _worker(remote, parent_remote, env_fns) -> None:
    _ignore_interrupts()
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
        _close_workers(self.remotes, self.procs)
        self.closed = True


def _close_workers(remotes, procs) -> None:
    for r in remotes:
        try:
            r.send(("close", None))
        except (BrokenPipeError, EOFError, OSError):
            pass
    for p in procs:
        p.join(timeout=5)
        if p.is_alive():
            p.terminate()


# --------------------------------------------------------------------------- async pool


class StepResult(NamedTuple):
    """One finished env step from :meth:`AsyncVecEnv.recv`. The next obs and
    mask (after auto-reset) are read with :meth:`AsyncVecEnv.observe`."""

    env_id: int
    reward: float
    done: bool
    info: dict


_MASK_KEY = "__action_mask__"


class _SharedObs:
    """Per-env observation and mask rows in one shared byte buffer.

    Workers write env ``i``'s obs into row ``i`` and then send a small message;
    the learner reads the row after the message arrives. Large observations
    never go through the pipes (a pickled obs is bigger than the macOS socket
    buffer, so sending it would block the worker until the learner reads)."""

    def __init__(self, raw, layout: list[tuple[str, tuple[int, ...], str, int]], row_bytes: int,
                 num_envs: int):
        self.raw, self.layout, self.row_bytes, self.num_envs = raw, layout, row_bytes, num_envs
        mem = memoryview(raw).cast("B")
        self.views: dict[str, np.ndarray] = {}
        for key, shape, dtype, offset in layout:
            dt = np.dtype(dtype)
            inner = tuple(int(np.prod(shape[i + 1:], dtype=np.int64)) * dt.itemsize
                          for i in range(len(shape)))
            self.views[key] = np.ndarray((num_envs, *shape), dtype=dt, buffer=mem, offset=offset,
                                         strides=(row_bytes, *inner))

    @classmethod
    def allocate(cls, ctx, spaces: dict[str, Any], action_dim: int, num_envs: int) -> _SharedObs:
        layout, off = [], 0
        items = [(k, tuple(sp.shape), np.dtype(sp.dtype).str) for k, sp in spaces.items()]
        items.append((_MASK_KEY, (action_dim,), np.dtype(bool).str))
        for key, shape, dtype in items:
            layout.append((key, shape, dtype, off))
            nbytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
            off += -(-nbytes // 8) * 8  # keep every field 8-byte aligned
        raw = ctx.RawArray("B", max(1, off * num_envs))
        return cls(raw, layout, off, num_envs)

    def spec(self):
        """Arguments to rebuild the views in a worker (``raw`` is inherited)."""
        return self.raw, self.layout, self.row_bytes, self.num_envs

    def write(self, i: int, obs: dict[str, np.ndarray], mask: np.ndarray) -> None:
        for key, view in self.views.items():
            view[i] = mask if key == _MASK_KEY else obs[key]

    def read(self, env_ids) -> tuple[dict[str, np.ndarray], np.ndarray]:
        idx = np.asarray(env_ids, dtype=np.int64)
        obs = {k: v[idx] for k, v in self.views.items() if k != _MASK_KEY}
        return obs, self.views[_MASK_KEY][idx]


def _async_worker(remote, parent_remote, env_fns, env_ids, shared_spec) -> None:
    _ignore_interrupts()
    parent_remote.close()
    try:
        shared = _SharedObs(*shared_spec)
        runners = {i: _EnvRunner(fn()) for i, fn in zip(env_ids, env_fns)}
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                for i, seed in data:
                    shared.write(i, *runners[i].reset(seed))
                remote.send(("reset", [i for i, _ in data]))
            elif cmd == "step":
                # One message per env, sent as soon as that env is done, so the
                # learner can act on it while this worker steps the next one.
                for i, a in data:
                    obs, reward, done, mask, info = runners[i].step(a)
                    shared.write(i, obs, mask)
                    remote.send(("step", (i, float(reward), bool(done), info)))
            elif cmd == "close":
                break
    except (KeyboardInterrupt, EOFError):
        pass
    except Exception:  # noqa: BLE001 -- report any failure to the learner instead of hanging it
        try:
            remote.send(("error", traceback.format_exc()))
        except (BrokenPipeError, OSError):
            pass
    finally:
        remote.close()


class AsyncVecEnv:
    """EnvPool-style env pool: ``num_envs`` envs in ``num_workers`` processes
    (contiguous groups, see :attr:`groups`), stepped asynchronously.

    * ``send(env_ids, actions)`` queues one step for each listed env; a worker
      steps its envs in the order it receives them.
    * ``recv(min_results)`` blocks until at least ``min_results`` env steps
      have finished, then also returns every other finished step that is
      already available (arrival order).
    * ``observe(env_ids)`` reads the current obs/mask of envs (after
      auto-reset). Read an env's obs before sending its next action.

    ``reset``/``step`` give the lockstep interface of :class:`SyncVecEnv`,
    with identical results. Observations travel through shared memory; the
    pipes only carry actions, rewards, dones and episode infos. A worker
    exception is re-raised in the learner as ``RuntimeError``.

    ``env_fns`` must be picklable; ``env_fns[0]`` is also built once in this
    process to read the observation space."""

    def __init__(self, env_fns: list[EnvFn], num_workers: int | None = None,
                 start_method: str = "spawn"):
        ctx = mp.get_context(start_method)
        self.num_envs = len(env_fns)
        probe = env_fns[0]()
        self.shared = _SharedObs.allocate(ctx, dict(probe.observation_space.spaces),
                                          int(probe.action_space.n), self.num_envs)
        del probe
        self.groups = _split(self.num_envs, num_workers or self.num_envs)
        self.num_workers = len(self.groups)
        self.worker_of = np.zeros(self.num_envs, dtype=np.int64)
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in self.groups])
        self.procs = []
        for w, (work, remote, g) in enumerate(zip(work_remotes, self.remotes, self.groups)):
            self.worker_of[list(g)] = w
            fns = [env_fns[i] for i in g]
            p = ctx.Process(target=_async_worker,
                            args=(work, remote, fns, list(g), self.shared.spec()), daemon=True)
            p.start()
            work.close()
            self.procs.append(p)
        self.closed = False
        self.in_flight = np.zeros(self.num_envs, dtype=bool)

    # ------------------------------------------------------------ async API
    def send(self, env_ids: Sequence[int], actions: Sequence[int]) -> None:
        ids = [int(i) for i in env_ids]
        busy = [i for i in ids if self.in_flight[i]]
        if busy or len(set(ids)) != len(ids):
            raise RuntimeError(f"envs {busy or ids} already have a step in flight")
        per_worker: dict[int, list[tuple[int, int]]] = {}
        for i, a in zip(ids, actions):
            self.in_flight[i] = True
            per_worker.setdefault(int(self.worker_of[i]), []).append((i, int(a)))
        for w, items in per_worker.items():
            self.remotes[w].send(("step", items))

    def recv(self, min_results: int = 1) -> list[StepResult]:
        if min_results > int(self.in_flight.sum()):
            raise RuntimeError(f"waiting for {min_results} results with only "
                               f"{int(self.in_flight.sum())} steps in flight")
        out: list[StepResult] = []
        while True:
            # Drain everything already available, then block if still short.
            busy = [self.remotes[w] for w in np.unique(self.worker_of[self.in_flight])]
            timeout = 0 if len(out) >= min_results else None
            if not busy:
                break
            ready = wait_connections(busy, timeout=timeout)
            if not ready:
                break
            for conn in ready:
                while conn.poll():
                    out.append(self._result(conn.recv()))
        return out

    def observe(self, env_ids: Sequence[int]) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Copies of the current obs (dict of ``[len(env_ids), ...]``) and masks."""
        return self.shared.read(env_ids)

    def _result(self, msg) -> StepResult:
        kind, data = msg
        if kind == "error":
            self.close()
            raise RuntimeError(f"AsyncVecEnv worker failed:\n{data}")
        assert kind == "step", kind
        res = StepResult(*data)
        self.in_flight[res.env_id] = False
        return res

    # ------------------------------------------------------------ lockstep API
    def reset(self, seed: int = 0):
        if self.in_flight.any():
            raise RuntimeError("reset with steps in flight")
        for r, g in zip(self.remotes, self.groups):
            r.send(("reset", [(i, seed + i) for i in g]))
        for r in self.remotes:
            kind, data = r.recv()
            if kind == "error":
                self.close()
                raise RuntimeError(f"AsyncVecEnv worker failed:\n{data}")
        return self.observe(range(self.num_envs))

    def step(self, actions):
        self.send(range(self.num_envs), actions)
        res = self.recv(self.num_envs)
        by_id = {r.env_id: r for r in res}
        obs, masks = self.observe(range(self.num_envs))
        rewards = np.asarray([by_id[i].reward for i in range(self.num_envs)], dtype=np.float32)
        dones = np.asarray([by_id[i].done for i in range(self.num_envs)], dtype=bool)
        infos = [by_id[i].info for i in range(self.num_envs)]
        return obs, rewards, dones, masks, infos

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        _close_workers(self.remotes, self.procs)
