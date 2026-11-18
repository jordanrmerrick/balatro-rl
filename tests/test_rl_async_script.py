"""scripts/train_rl.py: new flags, optional EnvSpec pass-through, async smoke."""

import csv
import importlib.util
from dataclasses import fields
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from balatro.rl.env import EnvSpec

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("train_rl", ROOT / "scripts" / "train_rl.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_new_flags_reach_the_config(script):
    cfg = script.parse_args([
        "--vec-env", "async", "--num-workers", "12", "--async-deterministic",
        "--async-min-batch", "8", "--rollout-device", "cpu", "--device", "cpu",
        "--init-checkpoint", "a.pt", "--ref-checkpoint", "b.pt", "--ref-kl-coef", "0.2",
        "--ref-kl-anneal-steps", "5000", "--ref-kl-scope", "all", "--rollout-threads", "2",
        "--overlap-update"])
    assert (cfg.rollout_threads, cfg.overlap_update) == (2, True)
    assert (cfg.vec_env, cfg.num_workers, cfg.async_deterministic, cfg.async_min_batch) == (
        "async", 12, True, 8)
    assert (cfg.rollout_device, cfg.device) == ("cpu", "cpu")
    assert (cfg.init_checkpoint, cfg.ref_checkpoint) == ("a.pt", "b.pt")
    assert (cfg.ref_kl_coef, cfg.ref_kl_anneal_steps, cfg.ref_kl_scope) == (0.2, 5000, "all")
    d = script.parse_args([])
    assert (d.vec_env, d.rollout_device, d.async_deterministic, d.ref_kl_scope) == (
        "subproc", "cpu", False, "round")
    assert d.init_checkpoint is None and d.ref_checkpoint is None and d.ref_kl_coef == 0.0
    assert d.rollout_threads is None and d.overlap_update is False


def test_ref_kl_coef_needs_ref_checkpoint(script):
    with pytest.raises(SystemExit):
        script.parse_args(["--ref-kl-coef", "0.1"])


def _has(name):
    return name in {f.name for f in fields(EnvSpec)}


def test_env_flags_reach_envspec(script):
    cfg = script.parse_args(["--round-mode", "agent", "--hand-progress-reward", "0.25",
                             "--ante-bonus-reward", "3", "--ante-bonus-scale", "ante"])
    e = cfg.env
    assert (e.round_mode, e.hand_progress_reward, e.ante_bonus_reward, e.ante_bonus_scale) == (
        "agent", 0.25, 3.0, "ante")
    assert e.max_episode_steps is None  # per-mode default in the env
    assert script.parse_args(["--max-episode-steps", "77"]).env.max_episode_steps == 77


def test_async_smoke_run(script, tmp_path):
    args = ["--smoke", "--device", "cpu", "--vec-env", "async", "--num-workers", "2",
            "--out-dir", str(tmp_path)]
    assert script.main(args) == 0
    rows = list(csv.DictReader((tmp_path / "smoke" / "log.csv").read_text().splitlines()))
    assert [int(r["global_step"]) for r in rows] == [64, 128]
    assert {"ep_ante_1", "ep_ante_9plus", "episodes_won", "card_play_frac",
            "rollout_steps_per_s", "ref_kl", "ep_return_mean"} <= set(rows[0])
