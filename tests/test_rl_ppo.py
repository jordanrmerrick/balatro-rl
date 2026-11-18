"""PPO smoke runs on CPU, vector envs and the training script."""

import csv
import importlib.util
from functools import partial
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from balatro.rl.env import EnvSpec, make_env
from balatro.rl.layout import ACTION_DIM
from balatro.rl.ppo import PPOConfig, load_policy, obs_to_tensors, pick_device, train
from balatro.rl.vec_env import SubprocVecEnv, SyncVecEnv

ROOT = Path(__file__).resolve().parents[1]


def _tiny_cfg(tmp_path, **kw):
    cfg = PPOConfig(run_name="t", out_dir=str(tmp_path), device="cpu", num_envs=2,
                    vec_env="sync", num_steps=16, total_timesteps=64, num_minibatches=2,
                    update_epochs=2, d_model=32, n_layers=1, n_heads=2, ff_dim=64,
                    env=EnvSpec(max_episode_steps=40))
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_two_update_ppo_smoke_on_cpu(tmp_path):
    cfg = _tiny_cfg(tmp_path)
    assert cfg.num_updates == 2 and cfg.batch_size == 32 and cfg.minibatch_size == 16
    summary = train(cfg)
    assert summary["updates"] == 2 and summary["global_step"] == 64
    assert summary["device"] == "cpu" and summary["env_steps_per_s"] > 0
    run_dir = tmp_path / "t"
    rows = list(csv.DictReader((run_dir / "log.csv").read_text().splitlines()))
    assert [int(r["update"]) for r in rows] == [1, 2]
    assert [int(r["global_step"]) for r in rows] == [32, 64]
    assert all(np.isfinite(float(r["policy_loss"])) and float(r["entropy"]) >= 0 for r in rows)
    assert int(rows[0]["episodes"]) > 0  # short greedy-policy runs finish within 16 steps
    assert (run_dir / "config.json").exists() and (run_dir / "ckpt_000002.pt").exists()
    model, payload = load_policy(run_dir / "latest.pt")
    assert payload["update"] == 2 and payload["global_step"] == 64
    env = make_env()
    assert payload["vocab"] == env.vocab.tokens
    obs, _info = env.reset(seed=0)
    batch = obs_to_tensors({k: v[None] for k, v in obs.items()}, torch.device("cpu"))
    logits, value = model(batch)
    assert logits.shape == (1, ACTION_DIM) and value.shape == (1,)


def test_ppo_is_deterministic_on_cpu(tmp_path):
    a = train(_tiny_cfg(tmp_path / "a", total_timesteps=32))
    b = train(_tiny_cfg(tmp_path / "b", total_timesteps=32))
    for k in ("policy_loss", "value_loss", "entropy", "ep_return_mean"):
        assert a["last"][k] == b["last"][k] or (np.isnan(a["last"][k]) and np.isnan(b["last"][k]))


import pytest


@pytest.mark.parametrize("n_envs,workers", [(2, None), (5, 2)])
def test_subproc_vec_env_matches_sync(n_envs, workers):
    fns = [partial(make_env, max_episode_steps=30) for _ in range(n_envs)]
    sync, sub = SyncVecEnv(fns), SubprocVecEnv(fns, num_workers=workers)
    try:
        o1, m1 = sync.reset(seed=11)
        o2, m2 = sub.reset(seed=11)
        assert np.array_equal(m1, m2) and all(np.array_equal(o1[k], o2[k]) for k in o1)
        assert m1.shape == (n_envs, ACTION_DIM) and o1["joker_ids"].shape == (n_envs, 10)
        rng = np.random.default_rng(0)
        done_seen = False
        for _ in range(25):
            acts = [int(rng.choice(np.flatnonzero(m))) for m in m1]
            o1, r1, d1, m1, i1 = sync.step(acts)
            o2, r2, d2, m2, i2 = sub.step(acts)
            assert np.array_equal(r1, r2) and np.array_equal(d1, d2) and np.array_equal(m1, m2)
            assert all(np.array_equal(o1[k], o2[k]) for k in o1)
            assert i1 == i2
            for d, info in zip(d1, i1):
                assert d == ("episode" in info)
                done_seen |= bool(d)
            assert m1.any(axis=1).all()  # auto-reset: always a legal action
        assert done_seen
    finally:
        sub.close()


def test_train_script_smoke(tmp_path):
    spec = importlib.util.spec_from_file_location("train_rl", ROOT / "scripts" / "train_rl.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = mod.parse_args(["--smoke", "--device", "cpu", "--vec-env", "sync",
                          "--out-dir", str(tmp_path)])
    assert cfg.run_name == "smoke" and cfg.num_updates == 2 and cfg.num_envs == 2
    assert mod.main(["--smoke", "--device", "cpu", "--vec-env", "sync",
                     "--out-dir", str(tmp_path)]) == 0
    log = (tmp_path / "smoke" / "log.csv").read_text().splitlines()
    assert len(list(csv.DictReader(log))) == 2


def test_pick_device():
    assert pick_device("cpu").type == "cpu"
    expected = "mps" if torch.backends.mps.is_available() else "cpu"
    assert pick_device("auto").type == expected
