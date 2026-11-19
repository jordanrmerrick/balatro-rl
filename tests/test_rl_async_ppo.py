"""Async rollouts in PPO: per-env buffer correctness, determinism (async on/off),
sampling helpers, rollout device, new log columns."""

import csv
import math
from functools import partial

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from balatro.rl import layout as L
from balatro.rl.env import EnvSpec, make_env
from balatro.rl.model import BalatroPolicy
from balatro.rl.ppo import (
    ANTE_BUCKETS,
    LOG_FIELDS,
    PPOConfig,
    RolloutBuffer,
    RolloutCollector,
    RolloutPolicy,
    card_play_fraction,
    episode_stats,
    group_generator,
    load_policy,
    make_rollout_model,
    masked_entropy,
    masked_log_probs,
    obs_to_tensors,
    sync_weights,
    train,
)
from balatro.rl.vec_env import AsyncVecEnv, SyncVecEnv

TIMING = {"elapsed_s", "env_steps_per_s", "rollout_s", "update_s", "rollout_steps_per_s"}
CPU = torch.device("cpu")


def _tiny_cfg(tmp_path, **kw):
    cfg = PPOConfig(run_name="t", out_dir=str(tmp_path), device="cpu", num_envs=2,
                    vec_env="sync", num_steps=16, total_timesteps=64, num_minibatches=2,
                    update_epochs=2, d_model=32, n_layers=1, n_heads=2, ff_dim=64,
                    env=EnvSpec(max_episode_steps=40))
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _rows(run_dir):
    return list(csv.DictReader((run_dir / "log.csv").read_text().splitlines()))


def _same_rows(a, b):
    assert len(a) == len(b)
    for ra, rb in zip(a, b):
        for k in ra:
            if k not in TIMING:
                assert ra[k] == rb[k], (k, ra[k], rb[k])


def _same_weights(pa, pb):
    ma, mb = torch.load(pa, weights_only=False)["model"], torch.load(pb, weights_only=False)["model"]
    assert ma.keys() == mb.keys()
    assert all(torch.equal(ma[k], mb[k]) for k in ma)


def _tiny_model(vocab_size):
    torch.manual_seed(0)
    return BalatroPolicy(vocab_size, d_model=32, n_layers=1, n_heads=2, ff_dim=64).eval()


# --------------------------------------------------------------------------- collector


def test_async_collector_buffers_are_each_envs_own_trajectory():
    """Ready-batch async collection over two rollouts: replaying env i alone with
    the recorded actions reproduces its recorded obs, masks, dones and rewards,
    and the recorded logprob/value are the model's at that obs."""
    n, T, ep = 4, 10, 7
    fns = [partial(make_env, max_episode_steps=ep) for _ in range(n)]
    probe = make_env(max_episode_steps=ep)
    model = _tiny_model(len(probe.vocab.tokens))
    pool = AsyncVecEnv(fns, num_workers=2)
    rollouts = []
    try:
        buf = RolloutBuffer(probe.observation_space, T, n)
        col = RolloutCollector(pool, RolloutPolicy(model, CPU), buf, seed=3)
        for _ in range(2):
            episodes = col.collect()
            assert sum(col.forward_batches) == n * T
            rollouts.append((
                {k: v.copy() for k, v in buf.obs.items()}, buf.masks.copy(),
                buf.actions.copy(), buf.rewards.copy(), buf.dones.copy(),
                buf.logprobs.copy(), buf.values.copy(), len(episodes)))
        final_obs = {k: v.copy() for k, v in col.next_obs.items()}
        final_done = col.next_done.copy()
    finally:
        pool.close()
    assert sum(r[7] for r in rollouts) > 0  # episodes ended (and auto-reset) mid-rollout
    for i in range(n):
        env = make_env(max_episode_steps=ep)
        o, info = env.reset(seed=3 + i)
        done = 0.0
        for obs, masks, actions, rewards, dones, logprobs, values, _ in rollouts:
            for t in range(T):
                assert all(np.array_equal(obs[k][t, i], o[k]) for k in o), (i, t)
                assert np.array_equal(masks[t, i], info["action_mask"])
                assert dones[t, i] == done
                o, r, term, trunc, info = env.step(int(actions[t, i]))
                assert rewards[t, i] == np.float32(r)
                done = float(term or trunc)
                if done:
                    o, info = env.reset()
        assert all(np.array_equal(final_obs[k][i], o[k]) for k in o)
        assert final_done[i] == done
    obs, masks, actions, _, _, logprobs, values, _ = rollouts[1]
    flat = {k: torch.as_tensor(v.reshape(T * n, *v.shape[2:])) for k, v in obs.items()}
    with torch.no_grad():
        _, lp, _, v = model.get_action_and_value(flat, torch.as_tensor(masks.reshape(T * n, -1)),
                                                 torch.as_tensor(actions.reshape(-1)))
    assert np.allclose(lp.numpy(), logprobs.reshape(-1), atol=1e-4)
    assert np.allclose(v.numpy(), values.reshape(-1), atol=1e-5)


def test_deterministic_async_collector_matches_sync_with_one_worker():
    n, T = 3, 12
    fns = [partial(make_env, max_episode_steps=9) for _ in range(n)]
    probe = make_env()
    model = _tiny_model(len(probe.vocab.tokens))
    sync = SyncVecEnv(fns)
    pool = AsyncVecEnv(fns, num_workers=1)
    try:
        bufs = []
        for envs in (sync, pool):
            buf = RolloutBuffer(probe.observation_space, T, n)
            col = RolloutCollector(envs, RolloutPolicy(model, CPU), buf, seed=7,
                                   deterministic=True)
            col.collect()
            bufs.append(buf)
            if envs is pool:
                assert col.forward_batches == [n] * T  # one fixed group of all envs
    finally:
        pool.close()
    a, b = bufs
    for name in ("actions", "rewards", "dones", "logprobs", "values", "masks"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert all(np.array_equal(a.obs[k], b.obs[k]) for k in a.obs)


def test_ready_mode_min_batch_waits_for_enough_envs():
    n, T = 4, 6
    fns = [partial(make_env, max_episode_steps=9) for _ in range(n)]
    probe = make_env()
    pool = AsyncVecEnv(fns, num_workers=4)
    try:
        buf = RolloutBuffer(probe.observation_space, T, n)
        col = RolloutCollector(pool, RolloutPolicy(_tiny_model(len(probe.vocab.tokens)), CPU),
                               buf, seed=0, min_batch=n)
        col.collect()
    finally:
        pool.close()
    assert col.forward_batches == [n] * T


# --------------------------------------------------------------------------- determinism via train()


def test_train_async_deterministic_one_worker_equals_sync(tmp_path):
    sync = train(_tiny_cfg(tmp_path / "sync"))
    asy = train(_tiny_cfg(tmp_path / "async", vec_env="async", num_workers=1,
                          async_deterministic=True))
    assert sync["global_step"] == asy["global_step"] == 64
    _same_rows(_rows(tmp_path / "sync" / "t"), _rows(tmp_path / "async" / "t"))
    _same_weights(tmp_path / "sync" / "t" / "latest.pt", tmp_path / "async" / "t" / "latest.pt")


def test_train_async_deterministic_is_reproducible_with_two_workers(tmp_path):
    kw = {"vec_env": "async", "num_envs": 4, "num_workers": 2, "async_deterministic": True,
          "num_steps": 8, "total_timesteps": 64}
    train(_tiny_cfg(tmp_path / "a", **kw))
    train(_tiny_cfg(tmp_path / "b", **kw))
    ra, rb = _rows(tmp_path / "a" / "t"), _rows(tmp_path / "b" / "t")
    assert [int(r["global_step"]) for r in ra] == [32, 64]
    _same_rows(ra, rb)
    _same_weights(tmp_path / "a" / "t" / "latest.pt", tmp_path / "b" / "t" / "latest.pt")


def test_train_async_ready_mode_logs_new_columns(tmp_path):
    summary = train(_tiny_cfg(tmp_path, vec_env="async", num_envs=3, num_workers=2,
                              num_steps=16, total_timesteps=96))
    assert summary["global_step"] == 96 and summary["rollout_device"] == "cpu"
    rows = _rows(tmp_path / "t")
    assert list(rows[0]) == list(LOG_FIELDS)
    for r in rows:
        assert float(r["rollout_steps_per_s"]) > 0
        assert all(math.isfinite(float(r[k])) for k in ("policy_loss", "value_loss", "entropy"))
        assert float(r["card_play_frac"]) == 0.0  # policy round mode: no card slots
        assert r["ref_kl"] == "nan" and float(r["ref_kl_coef"]) == 0.0
        n_ep = int(r["episodes"])
        if n_ep:
            fracs = [float(r[k]) for k in ANTE_BUCKETS]
            assert math.isclose(sum(fracs), 1.0)
            assert all(round(f * n_ep, 6).is_integer() for f in fracs)
            assert int(r["episodes_won"]) <= n_ep
    assert sum(int(r["episodes"]) for r in rows) > 0


# --------------------------------------------------------------------------- helpers


def test_episode_stats_ante_histogram_and_wins():
    eps = [{"r": 1.0, "l": 3, "ante": a, "blinds_cleared": b, "won": w}
           for a, b, w in [(1, 0, False), (1, 1, False), (3, 7, False), (9, 24, True),
                           (12, 30, True)]]
    s = episode_stats(eps)
    assert s["episodes"] == 5 and s["episodes_won"] == 2 and s["win_rate"] == 0.4
    assert s["ep_ante_1"] == 0.4 and s["ep_ante_3"] == 0.2 and s["ep_ante_9plus"] == 0.4
    assert s["ep_ante_2"] == 0.0 and s["ep_ante_8"] == 0.0
    assert s["ep_ante_mean"] == pytest.approx(26 / 5) and s["ep_blinds_mean"] == 62 / 5
    empty = episode_stats([])
    assert empty["episodes"] == 0 and empty["episodes_won"] == 0
    assert all(math.isnan(empty[k]) for k in ANTE_BUCKETS)


def test_card_play_fraction_counts_card_slots():
    play0, disc_last = L.OFFSETS["play_subset"], L.OFFSETS["discard_subset"] + len(L.SUBSETS) - 1
    acts = np.array([[L.OFFSETS["select_blind"], play0], [disc_last, L.OFFSETS["leave_shop"]]])
    assert card_play_fraction(acts) == 0.5
    assert card_play_fraction(np.array([L.OFFSETS["discard_subset"]])) == 1.0
    assert card_play_fraction(np.arange(L.OFFSETS["play_subset"])) == 0.0
    assert card_play_fraction(np.array([L.OFFSETS["swap_joker"]])) == 0.0


def test_masked_helpers_match_model_get_action_and_value():
    env = make_env(max_episode_steps=30)
    obs_list, masks = [], []
    o, info = env.reset(seed=4)
    rng = np.random.default_rng(0)
    for _ in range(6):
        obs_list.append(o)
        masks.append(info["action_mask"])
        o, _, term, trunc, info = env.step(int(rng.choice(np.flatnonzero(info["action_mask"]))))
        if term or trunc:
            o, info = env.reset()
    obs = obs_to_tensors({k: np.stack([x[k] for x in obs_list]) for k in obs_list[0]}, CPU)
    mask = torch.as_tensor(np.stack(masks))
    model = _tiny_model(len(env.vocab.tokens))
    with torch.no_grad():
        logits, value = model(obs)
        logp = masked_log_probs(logits, mask)
        action = logp.argmax(-1)
        _, lp_ref, ent_ref, v_ref = model.get_action_and_value(obs, mask, action)
    assert torch.allclose(logp.gather(1, action[:, None]).squeeze(1), lp_ref, atol=1e-6)
    assert torch.allclose(masked_entropy(logp, mask), ent_ref, atol=1e-6)
    assert torch.equal(value, v_ref)


def test_rollout_policy_sampling_is_seeded_and_legal():
    env = make_env()
    o, info = env.reset(seed=0)
    obs = {k: np.repeat(v[None], 64, axis=0) for k, v in o.items()}
    mask = np.repeat(info["action_mask"][None], 64, axis=0)
    pol = RolloutPolicy(_tiny_model(len(env.vocab.tokens)), CPU)
    a1, lp1, v1 = pol.act(obs, mask, group_generator(0, 0))
    a2, lp2, v2 = pol.act(obs, mask, group_generator(0, 0))
    a3, _, _ = pol.act(obs, mask, group_generator(0, 1))
    assert np.array_equal(a1, a2) and np.array_equal(lp1, lp2) and np.array_equal(v1, v2)
    assert mask[np.arange(64), a1].all()
    assert len(set(a1.tolist())) > 1  # actually samples (several legal actions here)
    assert not np.array_equal(a1, a3)
    assert a1.dtype == np.int64 and lp1.dtype == np.float32 and (lp1 <= 0).all()


def test_rollout_model_copy_and_weight_sync():
    model = _tiny_model(20)
    assert make_rollout_model(model, CPU) is model
    sync_weights(model, model)  # no-op
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available for a cross-device copy")
    mps_model = model.to("mps")
    roll = make_rollout_model(mps_model, CPU)
    assert roll is not mps_model and next(roll.parameters()).device.type == "cpu"
    with torch.no_grad():
        for p in mps_model.parameters():
            p.add_(1.0)
    sync_weights(roll, mps_model)
    for (k, a), b in zip(roll.state_dict().items(), mps_model.state_dict().values()):
        assert torch.equal(a, b.cpu()), k


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_train_mps_update_cpu_rollout(tmp_path):
    summary = train(_tiny_cfg(tmp_path, device="mps", rollout_device="cpu"))
    assert summary["device"] == "mps" and summary["rollout_device"] == "cpu"
    assert summary["global_step"] == 64
    _model, payload = load_policy(tmp_path / "t" / "latest.pt")
    assert payload["config"]["rollout_device"] == "cpu"


# --------------------------------------------------------------------------- overlap update


def test_overlap_update_first_update_matches_serial_and_is_reproducible(tmp_path):
    kw = {"total_timesteps": 96}
    train(_tiny_cfg(tmp_path / "serial", **kw))
    train(_tiny_cfg(tmp_path / "o1", overlap_update=True, **kw))
    train(_tiny_cfg(tmp_path / "o2", overlap_update=True, **kw))
    serial, o1, o2 = (_rows(tmp_path / n / "t") for n in ("serial", "o1", "o2"))
    assert [r["policy_lag"] for r in serial] == ["0", "0", "0"]
    assert [r["policy_lag"] for r in o1] == ["0", "1", "1"]
    # Update 1 trains on the same first rollout; rollout 2 then differs (collected
    # with the initial weights instead of the updated ones).
    _same_rows(serial[:1], o1[:1])
    assert serial[1]["policy_loss"] != o1[1]["policy_loss"]
    _same_rows(o1, o2)
    _same_weights(tmp_path / "o1" / "t" / "latest.pt", tmp_path / "o2" / "t" / "latest.pt")


def test_overlap_update_runs_rollout_during_update(tmp_path, monkeypatch):
    """With a slow update and a slow rollout (sleeps), overlapping saves about
    one of them per update after the first."""
    import time

    from balatro.rl import ppo

    real_update, real_collect = ppo.ppo_update, ppo.RolloutCollector.collect
    delay = 0.4

    def slow_update(*a, **k):
        time.sleep(delay)
        return real_update(*a, **k)

    def slow_collect(self, *a, **k):
        time.sleep(delay)
        return real_collect(self, *a, **k)

    monkeypatch.setattr(ppo, "ppo_update", slow_update)
    monkeypatch.setattr(ppo.RolloutCollector, "collect", slow_collect)
    serial = train(_tiny_cfg(tmp_path / "s", total_timesteps=96))
    overlap = train(_tiny_cfg(tmp_path / "o", total_timesteps=96, overlap_update=True))
    assert serial["global_step"] == overlap["global_step"] == 96
    # 3 updates: serial ~ 6 delays, overlapped ~ 4 delays (+ the same real work).
    assert overlap["elapsed_s"] < serial["elapsed_s"] - 1.5 * delay


def test_rollout_threads_is_restored(tmp_path):
    before = torch.get_num_threads()
    train(_tiny_cfg(tmp_path, rollout_threads=1, total_timesteps=32))
    assert torch.get_num_threads() == before
