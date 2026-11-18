"""AsyncVecEnv: lockstep parity with SyncVecEnv, out-of-order send/recv per-env
trajectories, shared-memory observations, worker errors."""

from functools import partial

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("gymnasium")

from balatro.rl.env import make_env
from balatro.rl.layout import ACTION_DIM
from balatro.rl.vec_env import AsyncVecEnv, StepResult, SyncVecEnv


def _same_obs(a, b):
    return set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)


def test_async_lockstep_step_matches_sync():
    fns = [partial(make_env, max_episode_steps=30) for _ in range(5)]
    sync, pool = SyncVecEnv(fns), AsyncVecEnv(fns, num_workers=2)
    try:
        assert [list(g) for g in pool.groups] == [[0, 1, 2], [3, 4]]
        assert pool.worker_of.tolist() == [0, 0, 0, 1, 1]
        o1, m1 = sync.reset(seed=11)
        o2, m2 = pool.reset(seed=11)
        assert _same_obs(o1, o2) and np.array_equal(m1, m2)
        assert m2.shape == (5, ACTION_DIM) and m2.dtype == bool
        for k, v in o1.items():
            assert o2[k].dtype == v.dtype and o2[k].shape == v.shape, k
        rng = np.random.default_rng(0)
        dones = 0
        for _ in range(30):
            acts = [int(rng.choice(np.flatnonzero(m))) for m in m1]
            o1, r1, d1, m1, i1 = sync.step(acts)
            o2, r2, d2, m2, i2 = pool.step(acts)
            assert _same_obs(o1, o2) and np.array_equal(m1, m2)
            assert np.array_equal(r1, r2) and np.array_equal(d1, d2) and i1 == i2
            dones += int(d1.sum())
        assert dones > 0  # auto-reset was exercised
    finally:
        pool.close()
        pool.close()  # idempotent


def test_async_send_recv_keeps_each_env_trajectory():
    """Step envs out of order (different numbers of steps each, in arbitrary
    batches) and check every env against the same env stepped alone."""
    n, steps = 4, (9, 3, 6, 12)
    fns = [partial(make_env, max_episode_steps=8) for _ in range(n)]
    pool = AsyncVecEnv(fns, num_workers=2)
    rng = np.random.default_rng(5)
    traces = {i: [] for i in range(n)}  # (action, reward, done, obs scalars, mask)
    try:
        obs, masks = pool.reset(seed=100)
        cur = {i: ({k: v[i] for k, v in obs.items()}, masks[i]) for i in range(n)}
        done_steps = np.zeros(n, dtype=int)
        ready = set(range(n))
        while (done_steps < steps).any() or len(ready) < n:
            # act on a random subset of the ready envs that still have steps to take
            cand = sorted(i for i in ready if done_steps[i] < steps[i])
            pick = [i for i in cand if rng.random() < 0.6] or cand[:1]
            acts = [int(rng.choice(np.flatnonzero(cur[i][1]))) for i in pick]
            if pick:
                pool.send(pick, acts)
                for i, a in zip(pick, acts):
                    traces[i].append([a])
                ready -= set(pick)
                with pytest.raises(RuntimeError, match="in flight"):
                    pool.send(pick[:1], acts[:1])
            res = pool.recv(1)
            assert res and all(isinstance(r, StepResult) for r in res)
            ids = [r.env_id for r in res]
            o, m = pool.observe(ids)
            for j, r in enumerate(res):
                cur[r.env_id] = ({k: v[j] for k, v in o.items()}, m[j])
                traces[r.env_id][-1] += [r.reward, r.done, o["scalars"][j].copy(), m[j].copy(),
                                         "episode" in r.info]
                done_steps[r.env_id] += 1
                ready.add(r.env_id)
        assert not pool.in_flight.any()
    finally:
        pool.close()
    for i in range(n):
        env = make_env(max_episode_steps=8)
        env.reset(seed=100 + i)
        assert len(traces[i]) == steps[i]
        for a, reward, done, scalars, mask, has_ep in traces[i]:
            o, r, term, trunc, info = env.step(a)
            if term or trunc:
                o, info = env.reset()
            assert reward == r and done == (term or trunc) and has_ep == done
            assert np.array_equal(scalars, o["scalars"])
            assert np.array_equal(mask, info["action_mask"])


def test_async_recv_more_than_in_flight_raises():
    pool = AsyncVecEnv([partial(make_env) for _ in range(2)], num_workers=1)
    try:
        pool.reset(seed=0)
        with pytest.raises(RuntimeError, match="only 0 steps in flight"):
            pool.recv(1)
    finally:
        pool.close()


def test_async_worker_error_is_raised_in_learner():
    # max_round_actions=0: the first round the env plays raises RoundPolicyError.
    pool = AsyncVecEnv([partial(make_env, max_round_actions=0)], num_workers=1)
    try:
        _obs, masks = pool.reset(seed=0)
        from balatro.rl.layout import OFFSETS

        assert masks[0, OFFSETS["select_blind"]]
        pool.send([0], [OFFSETS["select_blind"]])
        with pytest.raises(RuntimeError, match="RoundPolicyError"):
            pool.recv(1)
    finally:
        pool.close()
