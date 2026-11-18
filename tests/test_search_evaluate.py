import pytest

from balatro.search import evaluate as ev


def test_play_run_is_deterministic_and_counts():
    a = ev.play_run(1, "greedy_discard")
    b = ev.play_run(1, "greedy_discard")
    assert (a.ante, a.blinds_cleared, a.decisions) == (b.ante, b.blinds_cleared, b.decisions)
    # Without a shop the plain deck cannot win; blinds cleared map to the ante.
    assert not a.won
    assert a.ante == 1 + a.blinds_cleared // 3
    assert a.decisions > 0 and a.decision_seconds > 0


def test_summarize_numbers():
    results = [
        ev.RunResult(0, 1, False, 2, 10, 1.0),
        ev.RunResult(1, 2, False, 4, 30, 3.0),
        ev.RunResult(2, 9, True, 24, 60, 6.0),
    ]
    s = ev.summarize("x", results)
    assert s["ante_reached"] == {1: 1, 2: 1, 9: 1}
    assert s["blinds_cleared_total"] == 30 and s["blinds_cleared_mean"] == 10
    assert s["win_rate"] == pytest.approx(1 / 3)
    assert s["mean_decision_seconds"] == pytest.approx(0.1)
    assert "win rate: 0.333" in ev.format_summary(s)


def test_make_policy_rejects_unknown():
    with pytest.raises(ValueError):
        ev.make_policy("nope")


def test_cli_runs_inline(capsys):
    ev.main(["--policy", "greedy", "--seeds", "2", "--workers", "1"])
    out = capsys.readouterr().out
    assert "policy: greedy  runs: 2" in out and "ms/decision" in out


def test_workers_are_capped(monkeypatch):
    seen = {}

    class FakePool:
        def __init__(self, n):
            seen["n"] = n

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, xs, chunksize=1):
            return [fn(x) for x in xs]

    class FakeCtx:
        def Pool(self, n):
            return FakePool(n)

    monkeypatch.setattr(ev.mp, "get_context", lambda name: FakeCtx())
    res = ev.evaluate("random", [0, 1], workers=16)
    assert seen["n"] == ev.MAX_WORKERS == 4 and len(res) == 2
