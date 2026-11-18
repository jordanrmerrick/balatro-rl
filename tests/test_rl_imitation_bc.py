"""Behaviour cloning: dataset from replayed traces, training, checkpoints, evaluation."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from balatro import actions as A
from balatro.engine import legal_actions, new_run, step
from balatro.policy import GreedyRoundPolicy
from balatro.rl import imitation as I
from balatro.rl import layout as L
from balatro.rl import traces as T
from balatro.rl.obs import Vocab, encode
from balatro.rl.ppo import load_policy
from balatro.search import evaluate as E
from balatro.state import Phase

ROOT = Path(__file__).resolve().parents[1]
TINY = {"d_model": 32, "n_layers": 1, "n_heads": 2, "ff_dim": 64}


@pytest.fixture(scope="module")
def trace_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("traces")
    T.write_traces(d / "a.jsonl.gz", [T.play_teacher_game(s, samples=2, max_actions=40)
                                      for s in (11, 12)])
    T.write_traces(d / "b.jsonl.gz", [T.play_teacher_game(13, samples=2, max_actions=40)])
    return d


@pytest.fixture(scope="module")
def dataset(trace_dir):
    return I.build_dataset(trace_dir)


@pytest.fixture(scope="module")
def trained(tmp_path_factory, dataset):
    out = tmp_path_factory.mktemp("bc")
    cfg = I.BCConfig(run_name="t", out_dir=str(out), device="cpu", epochs=40, batch_size=8, max_grad_norm=10.0,
                     learning_rate=5e-3, warmup_steps=2, val_frac=0.34, **TINY)
    return cfg, I.train_bc(cfg, dataset)


def _teacher_states(trace_dir):
    out = []
    for t in T.load_traces(trace_dir):
        for run, a, is_teacher in T.replay(t):
            if is_teacher:
                out.append((t["seed"], encode(run, Vocab.from_registries()),
                            L.build_mask(legal_actions(run))[0], L.slot_of(a)))
    return out


# ---------------------------------------------------------------- dataset

def test_dataset_matches_replayed_teacher_states(trace_dir, dataset):
    expected = _teacher_states(trace_dir)
    st = dataset.stats
    assert st["games"] == 3 and st["replay_mismatches"] == 0
    assert st["states"] == len(dataset) == len(expected) > 20
    assert st["skipped_no_slot"] == st["skipped_masked"] == 0
    assert st["states"] + st["strategic_actions"] == sum(
        len(t["actions"]) for t in T.load_traces(trace_dir))
    assert dataset.mask.shape == (len(dataset), L.ACTION_DIM) and dataset.mask.dtype == bool
    assert dataset.mask[np.arange(len(dataset)), dataset.target].all()
    assert dataset.target.min() >= L.OFFSETS["play_subset"]
    for i, (seed, obs, mask, slot) in enumerate(expected):
        assert dataset.game[i] == seed and dataset.target[i] == slot
        assert np.array_equal(dataset.mask[i], mask)
        for k, v in obs.items():
            assert np.array_equal(dataset.obs[k][i], v), k
    assert dataset.vocab == Vocab.from_registries().tokens
    assert (dataset.obs["round"][:, 0] == 1.0).all()  # every state is in a round


def test_dataset_max_states_and_skip_counts(trace_dir, dataset, monkeypatch):
    small = I.build_dataset(trace_dir, max_states=7)
    assert len(small) == 7 and small.stats["states"] == 7 and small.stats["games"] == 1
    assert np.array_equal(small.target, dataset.target[:7])
    n_discards = int((dataset.target >= L.OFFSETS["discard_subset"]).sum())
    assert n_discards > 0
    real = L.slot_of
    monkeypatch.setattr(L, "slot_of", lambda a: None if isinstance(a, A.Discard) else real(a))
    no_disc = I.build_dataset(trace_dir)
    assert no_disc.stats["skipped_no_slot"] == n_discards
    assert len(no_disc) == len(dataset) - n_discards
    assert (no_disc.target < L.OFFSETS["discard_subset"]).all()


def test_dataset_drops_traces_that_do_not_replay(tmp_path, trace_dir, dataset):
    traces = list(T.load_traces(trace_dir))
    traces[1]["final"]["money"] += 5
    T.write_traces(tmp_path / "x.jsonl.gz", traces)
    ds = I.build_dataset(tmp_path)
    assert ds.stats["replay_mismatches"] == 1 and ds.stats["games"] == 2
    assert sorted(set(ds.game.tolist())) == [11, 13]
    assert len(ds) == int((dataset.game != 12).sum())


def test_npz_cache_round_trip(tmp_path, dataset):
    p = I.save_dataset(dataset, tmp_path / "c.npz")
    back = I.load_dataset(p)
    assert back.vocab == dataset.vocab and back.stats == dataset.stats
    for name in ("mask", "target", "game"):
        assert np.array_equal(getattr(back, name), getattr(dataset, name))
    assert set(back.obs) == set(dataset.obs)
    for k, v in dataset.obs.items():
        assert back.obs[k].dtype == v.dtype and np.array_equal(back.obs[k], v)
    # A cache written by an older encoder (different keys/shapes) is refused.
    stale = I.BCDataset({k: v for k, v in dataset.obs.items() if k != "draw_pile"},
                        dataset.mask, dataset.target, dataset.game, dataset.vocab)
    I.save_dataset(stale, tmp_path / "stale.npz")
    with pytest.raises(ValueError, match="rebuild"):
        I.load_dataset(tmp_path / "stale.npz")


def test_split_by_game_is_disjoint(dataset):
    tr, va = I.split_by_game(dataset, 0.34, seed=0)
    assert len(tr) + len(va) == len(dataset) and not set(tr) & set(va)
    g_tr, g_va = set(dataset.game[tr].tolist()), set(dataset.game[va].tolist())
    assert len(g_va) == 1 and len(g_tr) == 2 and not g_tr & g_va
    _tr2, va2 = I.split_by_game(dataset, 0.34, seed=0)
    assert np.array_equal(va, va2)


def test_lr_schedule_values():
    cfg = I.BCConfig(learning_rate=1e-3, warmup_steps=10, min_lr_frac=0.1)
    assert I.lr_at(0, 110, cfg) == pytest.approx(1e-4)
    assert I.lr_at(9, 110, cfg) == pytest.approx(1e-3)
    assert I.lr_at(10, 110, cfg) == pytest.approx(1e-3)
    assert I.lr_at(60, 110, cfg) == pytest.approx(1e-4 + 0.9e-3 * 0.5)
    assert I.lr_at(110, 110, cfg) == pytest.approx(1e-4)


# ---------------------------------------------------------------- training

def test_bc_loss_goes_down_and_logs(trained, dataset):
    _cfg, summary = trained
    rows = list(csv.DictReader((Path(summary["run_dir"]) / "bc_log.csv").open()))
    assert [int(r["epoch"]) for r in rows] == list(range(41))
    assert set(rows[0]) == set(I.BC_LOG_FIELDS)
    first, last = float(rows[1]["train_loss"]), float(rows[-1]["train_loss"])
    assert last < first - 1.0  # 6.03 -> 4.44 on this data
    assert float(rows[-1]["train_acc"]) > float(rows[1]["train_acc"])
    # 30 training states overfit, so validation loss turns up; best.pt is the
    # checkpoint of the epoch with the lowest validation loss.
    val = [float(r["val_loss"]) for r in rows[1:]]
    best_epoch = 1 + int(np.argmin(val))
    run_dir = Path(summary["run_dir"])
    assert summary["best_val_loss"] == min(val)
    assert (run_dir / "best.pt").read_bytes() == (
        run_dir / f"ckpt_{best_epoch:06d}.pt").read_bytes()
    acc = [float(r["val_acc"]) for r in rows[1:]]
    acc_epoch = 1 + int(np.argmax(acc))
    assert summary["best_val_acc"] == max(acc)
    assert (run_dir / "best_acc.pt").read_bytes() == (
        run_dir / f"ckpt_{acc_epoch:06d}.pt").read_bytes()
    meta = json.loads((Path(summary["run_dir"]) / "bc_config.json").read_text())
    assert meta["train_games"] == 2 and meta["val_games"] == 1
    assert meta["train_states"] + meta["val_states"] == len(dataset)


def test_bc_checkpoint_is_ppo_format(trained, dataset):
    cfg, summary = trained
    run_dir = Path(summary["run_dir"])
    assert {p.name for p in run_dir.glob("*.pt")} >= {"latest.pt", "best.pt", "best_acc.pt",
                                                 "ckpt_000040.pt"}
    model, payload = load_policy(run_dir / "latest.pt")
    assert set(payload) == {"model", "optimizer", "config", "vocab", "update", "global_step"}
    assert payload["vocab"] == dataset.vocab and payload["update"] == 40
    assert payload["config"]["d_model"] == 32 and payload["config"]["n_layers"] == 1
    assert payload["global_step"] == summary["steps"]
    # PPO's optimizer (Adam over model.parameters()) accepts the saved state.
    torch.optim.Adam(model.parameters(), lr=1e-4, eps=1e-5).load_state_dict(payload["optimizer"])
    # The reloaded model reproduces the logged final validation loss.
    _tr, va = I.split_by_game(dataset, cfg.val_frac, cfg.seed)
    v = I.evaluate_bc(model, I._torch_data(dataset), va, torch.device("cpu"))
    assert v["loss"] == pytest.approx(summary["last"]["val_loss"], rel=1e-5)


def test_bc_training_is_deterministic_on_cpu(tmp_path, dataset):
    cfg = I.BCConfig(run_name="a", out_dir=str(tmp_path), device="cpu", epochs=2,
                     batch_size=16, warmup_steps=1, val_frac=0.34, **TINY)
    s1 = I.train_bc(cfg, dataset)
    cfg.run_name = "b"
    s2 = I.train_bc(cfg, dataset)
    assert s1["last"]["train_loss"] == s2["last"]["train_loss"]
    assert s1["last"]["val_loss"] == s2["last"]["val_loss"]


# ---------------------------------------------------------------- evaluation

def test_eval_driver_matches_search_evaluate():
    I._EVAL_POLICY = GreedyRoundPolicy(seed=4)
    try:
        got = I._eval_run(4)
    finally:
        I._EVAL_POLICY = None
    want = E.play_run(4, "greedy")
    assert (got.seed, got.ante, got.won, got.blinds_cleared, got.decisions) == (
        want.seed, want.ante, want.won, want.blinds_cleared, want.decisions)


def test_model_round_policy_is_legal_and_ignores_pile_order(trained):
    _, summary = trained
    policy = I.load_round_policy(Path(summary["run_dir"]) / "best.pt")
    run = new_run(seed=21)
    step(run, A.SelectBlind())
    a = policy.act(run)
    assert a in legal_actions(run) and isinstance(a, (A.PlayHand, A.Discard))
    run.round.draw_pile.reverse()
    assert policy.act(run) == a
    for _ in range(30):
        if run.phase is not Phase.ROUND:
            break
        a = policy.act(run)
        assert a in legal_actions(run)
        step(run, a)


def test_evaluate_round_play_parallel_matches_serial(trained):
    _, summary = trained
    ckpt = Path(summary["run_dir"]) / "best.pt"
    s1 = I.evaluate_round_play(ckpt, seeds=[0, 1, 2], workers=1)
    s2 = I.evaluate_round_play(ckpt, seeds=3, workers=2)
    assert s1["runs"] == s2["runs"] == 3
    for k in ("ante_reached", "blinds_cleared_total", "decisions", "mean_ante"):
        assert s1[k] == s2[k]
    assert s1["teacher_reference"] == {"blinds_cleared_mean": 3.38, "mean_ante": 1.81}
    assert "vs 3.38" in I.format_comparison(s1)


def test_train_bc_script_end_to_end(tmp_path, trace_dir):
    spec = importlib.util.spec_from_file_location("train_bc", ROOT / "scripts" / "train_bc.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cache = tmp_path / "c.npz"
    args = ["--traces", str(trace_dir), "--cache", str(cache), "--out-dir", str(tmp_path),
            "--name", "s", "--device", "cpu", "--epochs", "1", "--batch-size", "32",
            "--d-model", "32", "--n-layers", "1", "--n-heads", "2", "--ff-dim", "64",
            "--eval-seeds", "2", "--eval-workers", "1"]
    assert mod.main(args) == 0 and cache.exists()
    for name in ("best", "best_acc"):
        ev = json.loads((tmp_path / "s" / f"eval_{name}.json").read_text())
        assert ev["runs"] == 2 and ev["policy"] == f"bc:{tmp_path / 's' / name}.pt"
    # Second call loads the cache instead of rebuilding (no --traces needed).
    assert mod.main([a for a in args if a not in ("--traces", str(trace_dir))]
                    + ["--name", "s2", "--eval-seeds", "0"]) == 0
    assert (tmp_path / "s2" / "best.pt").exists()
