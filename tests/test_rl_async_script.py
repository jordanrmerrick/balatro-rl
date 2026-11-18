"""scripts/train_rl.py: new flags, optional EnvSpec pass-through, async smoke."""

import csv
import importlib.util
from dataclasses import dataclass, fields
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


@pytest.mark.parametrize("flag,value,field_names", [
    ("--round-mode", "agent", ("round_mode",)),
    ("--hand-progress-reward", "0.5", ("hand_progress_reward", "hand_progress")),
    ("--ante-bonus-reward", "2", ("ante_bonus_reward", "ante_bonus")),
])
def test_optional_env_fields_fail_clearly_when_envspec_lacks_them(script, capsys, flag, value,
                                                                  field_names):
    if any(_has(n) for n in field_names):
        pytest.skip("EnvSpec already has the field (rl_cardplay merged)")
    with pytest.raises(SystemExit, match=f"{flag} .*no field {field_names[0]}"):
        script.parse_args([flag, value])


def test_optional_env_fields_default_values_are_fine(script):
    cfg = script.parse_args(["--round-mode", "policy", "--hand-progress-reward", "0",
                             "--ante-bonus-reward", "0"])
    assert isinstance(cfg.env, EnvSpec)


def test_optional_env_fields_are_forwarded_when_envspec_has_them(script):
    @dataclass
    class NewSpec(EnvSpec):
        round_mode: str = "policy"
        hand_progress: float = 0.0
        ante_bonus_reward: float = 0.0

    p = script.argparse.Namespace(round_mode="agent", hand_progress_reward=0.25,
                                  ante_bonus_reward=3.0)
    kw = script.optional_env_kwargs(p, NewSpec)
    assert kw == {"round_mode": "agent", "hand_progress": 0.25, "ante_bonus_reward": 3.0}
    assert NewSpec(**kw).round_mode == "agent"
    # Defaults on a spec without the fields: nothing forwarded, no error.
    @dataclass
    class OldSpec:
        deck: str = ""

    q = script.argparse.Namespace(round_mode="policy", hand_progress_reward=0.0,
                                  ante_bonus_reward=0.0)
    assert script.optional_env_kwargs(q, OldSpec) == {}


def test_async_smoke_run(script, tmp_path):
    args = ["--smoke", "--device", "cpu", "--vec-env", "async", "--num-workers", "2",
            "--out-dir", str(tmp_path)]
    assert script.main(args) == 0
    rows = list(csv.DictReader((tmp_path / "smoke" / "log.csv").read_text().splitlines()))
    assert [int(r["global_step"]) for r in rows] == [64, 128]
    assert {"ep_ante_1", "ep_ante_9plus", "episodes_won", "card_play_frac",
            "rollout_steps_per_s", "ref_kl", "ep_return_mean"} <= set(rows[0])
