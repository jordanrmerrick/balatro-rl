"""Stopping a PPO run on request and resuming it from its checkpoint."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from balatro.rl.env import EnvSpec
from balatro.rl.ppo import PPOConfig, resume_mismatches, train, trim_log

ROOT = Path(__file__).resolve().parents[1]


def _cfg(out, **kw):
    cfg = PPOConfig(
        run_name="r",
        out_dir=str(out),
        device="cpu",
        num_envs=2,
        vec_env="sync",
        num_steps=16,
        total_timesteps=32 * 4,
        num_minibatches=2,
        update_epochs=1,
        d_model=32,
        n_layers=1,
        n_heads=2,
        ff_dim=64,
        checkpoint_every=100,
        env=EnvSpec(max_episode_steps=40),
    )
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _rows(run_dir):
    return list(csv.DictReader((run_dir / "log.csv").read_text().splitlines()))


def _stop_after(n):
    calls = []

    def should_stop():
        calls.append(1)
        return len(calls) >= n

    return should_stop


def test_stop_saves_checkpoint_and_resume_continues(tmp_path):
    cfg = _cfg(tmp_path)
    assert cfg.num_updates == 4
    s1 = train(cfg, should_stop=_stop_after(2))
    run_dir = tmp_path / "r"
    assert s1["stopped"] and not s1["complete"] and s1["last_update"] == 2
    payload = torch.load(run_dir / "latest.pt", weights_only=False)
    assert payload["update"] == 2 and payload["global_step"] == 64
    assert {"mb_rng", "torch_rng", "elapsed_s"} <= set(payload["resume"])
    assert [int(r["update"]) for r in _rows(run_dir)] == [1, 2]

    s2 = train(_cfg(tmp_path, resume=True))
    assert s2["start_update"] == 2 and s2["complete"] and not s2["stopped"]
    rows = _rows(run_dir)
    assert [int(r["update"]) for r in rows] == [1, 2, 3, 4]
    assert [int(r["global_step"]) for r in rows] == [32, 64, 96, 128]
    assert float(rows[3]["elapsed_s"]) >= float(rows[1]["elapsed_s"])
    config = json.loads((run_dir / "config.json").read_text())
    assert config["resumed_at"] == [2]
    assert torch.load(run_dir / "latest.pt", weights_only=False)["update"] == 4


def test_resumed_schedule_matches_uninterrupted_run(tmp_path):
    train(_cfg(tmp_path / "whole"))
    train(_cfg(tmp_path / "split"), should_stop=_stop_after(1))
    train(_cfg(tmp_path / "split", resume=True))
    whole, split = _rows(tmp_path / "whole" / "r"), _rows(tmp_path / "split" / "r")
    assert [r["lr"] for r in whole] == [r["lr"] for r in split]
    assert [r["global_step"] for r in whole] == [r["global_step"] for r in split]
    # Same rollouts until the stop, so the first update matches exactly.
    assert whole[0]["policy_loss"] == split[0]["policy_loss"]


def test_resume_restores_optimizer_and_rng(tmp_path, monkeypatch):
    train(_cfg(tmp_path), should_stop=_stop_after(1))
    saved = torch.load(tmp_path / "r" / "latest.pt", weights_only=False)
    seen = {}
    from balatro.rl import ppo

    real_update = ppo.ppo_update

    def spy(cfg, model, optimizer, buf, device, mb_rng, ref_model, kl_coef):
        if not seen:
            seen["mb_rng"] = mb_rng.bit_generator.state
            seen["step"] = next(iter(optimizer.state.values()))["step"].item()
        return real_update(cfg, model, optimizer, buf, device, mb_rng, ref_model, kl_coef)

    monkeypatch.setattr(ppo, "ppo_update", spy)
    train(_cfg(tmp_path, resume=True, total_timesteps=64))
    assert seen["mb_rng"] == saved["resume"]["mb_rng"]
    assert seen["step"] == next(iter(saved["optimizer"]["state"].values()))["step"].item()


def test_resume_without_checkpoint_starts_fresh(tmp_path):
    s = train(_cfg(tmp_path, resume=True, total_timesteps=64))
    assert s["start_update"] == 0 and s["complete"]
    assert [int(r["update"]) for r in _rows(tmp_path / "r")] == [1, 2]


def test_resume_of_finished_run_does_nothing(tmp_path):
    train(_cfg(tmp_path, total_timesteps=64))
    s = train(_cfg(tmp_path, resume=True, total_timesteps=64))
    assert s["complete"] and s["start_update"] == 2
    assert len(_rows(tmp_path / "r")) == 2


def test_resume_can_extend_a_run(tmp_path):
    train(_cfg(tmp_path, total_timesteps=64))
    s = train(_cfg(tmp_path, resume=True, total_timesteps=96))
    assert s["start_update"] == 2 and s["last_update"] == 3


def test_resume_refuses_changed_config(tmp_path):
    train(_cfg(tmp_path, total_timesteps=64))
    with pytest.raises(ValueError, match="learning_rate"):
        train(_cfg(tmp_path, resume=True, learning_rate=1e-3))
    saved = json.loads((tmp_path / "r" / "config.json").read_text())
    assert resume_mismatches(saved, _cfg(tmp_path, device="cuda", num_workers=3)) == []


def test_stop_file(tmp_path):
    stop = tmp_path / "STOP"
    stop.write_text("")
    s = train(_cfg(tmp_path, stop_file=str(stop)))
    assert s["stopped"] and s["last_update"] == 1


def test_trim_log_drops_rows_after_checkpoint(tmp_path):
    train(_cfg(tmp_path))
    log = tmp_path / "r" / "log.csv"
    assert trim_log(log, 2) == 2
    assert [int(r["update"]) for r in _rows(tmp_path / "r")] == [1, 2]
    assert trim_log(tmp_path / "missing.csv", 1) == 0


def test_train_script_exits_75_when_stopped_and_resumes(tmp_path):
    spec = importlib.util.spec_from_file_location("train_rl", ROOT / "scripts" / "train_rl.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    stop = tmp_path / "STOP"
    stop.write_text("")
    args = ["--smoke", "--device", "cpu", "--vec-env", "sync", "--out-dir", str(tmp_path)]
    assert mod.main([*args, "--stop-file", str(stop)]) == mod.EXIT_STOPPED
    stop.unlink()
    assert mod.main([*args, "--resume"]) == 0
    rows = _rows(tmp_path / "smoke")
    assert [int(r["update"]) for r in rows] == [1, 2]


def test_train_script_stop_file_from_env(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("train_rl", ROOT / "scripts" / "train_rl.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setenv("TRAIN_STOP_FILE", str(tmp_path / "STOP"))
    spec.loader.exec_module(mod)
    assert mod.parse_args(["--smoke"]).stop_file == str(tmp_path / "STOP")


def test_repeated_signal_is_one_request_then_a_hard_stop():
    import signal as sig

    spec = importlib.util.spec_from_file_location("train_rl", ROOT / "scripts" / "train_rl.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    stop = mod.StopOnSignal(repeat_window=60)
    stop._on_signal(sig.SIGINT, None)
    stop._on_signal(sig.SIGINT, None)  # the same Ctrl+C, forwarded by a wrapper
    assert stop()
    stop.first_at -= 120
    with pytest.raises(KeyboardInterrupt):
        stop._on_signal(sig.SIGINT, None)


def test_lr_schedules():
    from balatro.rl.ppo import lr_at

    lin = _cfg("x", learning_rate=1e-4)  # 4 updates
    assert [round(lr_at(lin, u), 12) for u in range(1, 5)] == [1e-4, 7.5e-5, 5e-5, 2.5e-5]
    cos = _cfg("x", learning_rate=1e-4, lr_schedule="cosine", lr_min=1e-5)
    lrs = [lr_at(cos, u) for u in range(1, 5)]
    assert lrs[0] == pytest.approx(1e-4) and lrs == sorted(lrs, reverse=True)
    assert lrs[2] == pytest.approx(1e-5 + 0.5 * 9e-5)  # halfway: the midpoint
    assert min(lrs) > 1e-5
    assert lr_at(_cfg("x", anneal_lr=False, learning_rate=3e-4), 3) == 3e-4
    with pytest.raises(ValueError):
        lr_at(_cfg("x", lr_schedule="step"), 1)


def test_resume_accepts_checkpoints_from_before_new_config_fields(tmp_path):
    from dataclasses import asdict

    saved = asdict(_cfg(tmp_path))
    del saved["lr_schedule"], saved["lr_min"], saved["env"]["allow_swap"]
    assert resume_mismatches(saved, _cfg(tmp_path)) == []
    assert resume_mismatches(saved, _cfg(tmp_path, lr_schedule="cosine")) != []


def test_deeper_model_starts_as_the_checkpoint(tmp_path):
    from balatro.rl.env import make_env
    from balatro.rl.ppo import build_model, init_from_checkpoint, load_policy, obs_to_tensors

    train(_cfg(tmp_path, total_timesteps=32))
    small, payload = load_policy(tmp_path / "r" / "latest.pt")
    deep = build_model(_cfg(tmp_path, n_layers=3), len(payload["vocab"]))
    report = init_from_checkpoint(deep, tmp_path / "r" / "latest.pt", payload["vocab"])
    assert report["deepened_layers"] == [1, 2] and not report["unexpected_keys"]
    env = make_env()
    obs, _ = env.reset(seed=3)
    batch = obs_to_tensors({k: v[None] for k, v in obs.items()}, torch.device("cpu"))
    small.eval(), deep.eval()
    with torch.no_grad():
        (l1, v1), (l2, v2) = small(batch), deep(batch)
    assert torch.allclose(l1, l2, atol=1e-5) and torch.allclose(v1, v2, atol=1e-5)


def test_a_partly_missing_layer_is_not_treated_as_new(tmp_path):
    from balatro.rl.ppo import build_model, deepen_as_identity

    model = build_model(_cfg(tmp_path, n_layers=2), 50)
    key = "encoder.layers.1.self_attn.out_proj.weight"
    before = model.state_dict()[key].clone()
    assert deepen_as_identity(model, [key]) == []
    assert torch.equal(model.state_dict()[key], before)
    whole = [k for k in model.state_dict() if k.startswith("encoder.layers.1.")]
    assert deepen_as_identity(model, whole) == [1]
    assert not model.state_dict()[key].any()
