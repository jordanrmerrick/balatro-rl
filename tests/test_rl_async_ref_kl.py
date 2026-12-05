"""Reference-policy KL term and --init-checkpoint."""

import csv
import math

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from balatro.rl import layout as L
from balatro.rl.env import EnvSpec, make_env
from balatro.rl.ppo import (
    PPOConfig,
    build_model,
    init_from_checkpoint,
    load_reference,
    masked_kl,
    masked_log_probs,
    ref_kl_coef_at,
    ref_kl_rows,
    train,
)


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


@pytest.fixture(scope="module")
def base_ckpt(tmp_path_factory):
    """A 1-update tiny checkpoint, used as init and reference."""
    out = tmp_path_factory.mktemp("base")
    train(_tiny_cfg(out, total_timesteps=32))
    return out / "t" / "latest.pt"


def test_ref_kl_coef_schedule():
    cfg = PPOConfig(ref_kl_coef=0.5, ref_kl_anneal_steps=1000)
    assert [ref_kl_coef_at(cfg, s) for s in (0, 250, 500, 1000, 5000)] == [
        0.5, 0.375, 0.25, 0.0, 0.0]
    assert ref_kl_coef_at(PPOConfig(ref_kl_coef=0.3, ref_kl_anneal_steps=0), 10**9) == 0.3


def test_masked_kl_exact_value():
    neg = -5.0  # masked slot: its logit must not matter
    mask = torch.tensor([[True, True, False]])
    logp = masked_log_probs(torch.tensor([[0.0, math.log(3.0), 7.0]]), mask)  # (1/4, 3/4)
    ref = masked_log_probs(torch.tensor([[0.0, 0.0, neg]]), mask)  # (1/2, 1/2)
    expected = 0.25 * math.log(0.25 / 0.5) + 0.75 * math.log(0.75 / 0.5)
    assert masked_kl(logp, ref, mask).item() == pytest.approx(expected, abs=1e-6)
    assert masked_kl(ref, ref, mask).item() == 0.0
    # KL(ref || pi) differs: the direction is KL(pi || pi_ref)
    assert masked_kl(ref, logp, mask).item() != pytest.approx(expected, abs=1e-3)


def test_ref_kl_rows_round_scope_uses_card_slots():
    masks = torch.zeros((3, L.ACTION_DIM), dtype=torch.bool)
    masks[0, L.OFFSETS["select_blind"]] = True
    masks[1, L.OFFSETS["play_subset"] + 5] = True
    masks[2, L.OFFSETS["discard_subset"] + 636] = True
    masks[2, L.OFFSETS["leave_shop"]] = True
    assert ref_kl_rows(masks, "round").tolist() == [False, True, True]
    assert ref_kl_rows(masks, "all").tolist() == [True, True, True]
    with pytest.raises(ValueError, match="ref_kl_scope"):
        ref_kl_rows(masks, "shop")


def test_init_and_ref_from_same_checkpoint_with_zero_lr(tmp_path, base_ckpt):
    """lr=0: the model stays at the init weights, so KL to the same ref is 0 (up to
    float noise: the frozen ref runs in eval mode, the trained model in train mode)."""
    summary = train(_tiny_cfg(tmp_path, learning_rate=0.0, init_checkpoint=str(base_ckpt),
                              ref_checkpoint=str(base_ckpt), ref_kl_coef=1.0,
                              ref_kl_scope="all"))
    assert summary["init_report"] == {"missing_keys": [], "unexpected_keys": [],
                                     "widened_keys": [], "deepened_layers": []}
    rows = _rows(tmp_path / "t")
    assert [float(r["ref_kl"]) for r in rows] == pytest.approx([0.0, 0.0], abs=1e-6)
    a = torch.load(base_ckpt, weights_only=False)["model"]
    b = torch.load(tmp_path / "t" / "latest.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_ref_kl_is_logged_annealed_and_pulls_toward_ref(tmp_path, base_ckpt):
    kw = {"learning_rate": 3e-3, "anneal_lr": False, "ent_coef": 0.0,
          "init_checkpoint": str(base_ckpt), "ref_checkpoint": str(base_ckpt),
          "ref_kl_scope": "all", "total_timesteps": 96}
    train(_tiny_cfg(tmp_path / "free", ref_kl_coef=0.0, **kw))
    train(_tiny_cfg(tmp_path / "held", ref_kl_coef=20.0, ref_kl_anneal_steps=64, **kw))
    free, held = _rows(tmp_path / "free" / "t"), _rows(tmp_path / "held" / "t")
    assert [float(r["ref_kl_coef"]) for r in held] == [20.0, 10.0, 0.0]
    assert [float(r["ref_kl_coef"]) for r in free] == [0.0, 0.0, 0.0]
    kl_free = [float(r["ref_kl"]) for r in free]
    kl_held = [float(r["ref_kl"]) for r in held]
    assert all(math.isfinite(k) and k >= 0 for k in kl_free + kl_held)
    assert kl_free[0] > 0  # the policy moves away from the reference within an update
    assert kl_held[0] < kl_free[0] and kl_held[1] < kl_free[1]


def test_round_scope_without_card_states_logs_nan(tmp_path, base_ckpt):
    # Policy round mode: the agent never sees a card slot, so nothing is in scope.
    train(_tiny_cfg(tmp_path, ref_checkpoint=str(base_ckpt), ref_kl_coef=1.0,
                    total_timesteps=32))
    (row,) = _rows(tmp_path / "t")
    assert row["ref_kl"] == "nan" and float(row["ref_kl_coef"]) == 1.0


def _vocab():
    return list(make_env().vocab.tokens)


def test_init_reports_missing_and_unexpected_keys(tmp_path, base_ckpt):
    payload = torch.load(base_ckpt, weights_only=False)
    dropped = "value_head.2.bias"
    del payload["model"][dropped]
    payload["model"]["extra_head.weight"] = torch.zeros(3)
    path = tmp_path / "edited.pt"
    torch.save(payload, path)
    model = build_model(_tiny_cfg(tmp_path), len(_vocab()))
    before = model.state_dict()[dropped].clone()
    report = init_from_checkpoint(model, path, _vocab())
    assert report == {"missing_keys": [dropped], "unexpected_keys": ["extra_head.weight"],
                      "widened_keys": [], "deepened_layers": []}
    assert torch.equal(model.state_dict()[dropped], before)
    key = "global_head.weight"
    assert torch.equal(model.state_dict()[key], payload["model"][key])


def test_init_and_ref_fail_clearly_on_vocab_mismatch(tmp_path, base_ckpt):
    payload = torch.load(base_ckpt, weights_only=False)
    payload["vocab"] = payload["vocab"][:5] + ["j_not_a_joker"] + payload["vocab"][6:]
    path = tmp_path / "other_vocab.pt"
    torch.save(payload, path)
    model = build_model(_tiny_cfg(tmp_path), len(_vocab()))
    with pytest.raises(ValueError, match=r"init-checkpoint .*vocabulary mismatch.*index 5"):
        init_from_checkpoint(model, path, _vocab())
    with pytest.raises(ValueError, match=r"ref-checkpoint .*vocabulary mismatch"):
        load_reference(path, _vocab(), torch.device("cpu"))
    with pytest.raises(ValueError, match="vocabulary mismatch"):
        train(_tiny_cfg(tmp_path / "run", init_checkpoint=str(path)))


def test_init_fails_clearly_on_architecture_mismatch(tmp_path, base_ckpt):
    model = build_model(_tiny_cfg(tmp_path, d_model=64, n_heads=2), len(_vocab()))
    with pytest.raises(ValueError, match=r"shape\(s\) differ .*'d_model': 32"):
        init_from_checkpoint(model, base_ckpt, _vocab())
