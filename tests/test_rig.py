"""The remote training rig, end to end on one machine: a local store, a local
git repository with a fake training script, and a real agent running real
processes (pausing, resuming, cancelling, freezing, auto-pause, recovery)."""

import json
import shutil
import subprocess
import sys
import textwrap
import time

import pytest

psutil = pytest.importorskip("psutil")

from rig import jobs as J
from rig.agent import Agent
from rig.config import AgentConfig, AutoPause, parse_config
from rig.control import read_control, read_status, update_control
from rig.store import LocalStore, create_json, get_json, put_json
from rig.submit import (
    auto_inputs,
    fetch,
    list_job_ids,
    request,
    status_lines,
    submit,
    train_rl_defaults,
)

pytestmark = pytest.mark.skipif(
    shutil.which("uv") is None or shutil.which("git") is None, reason="needs uv and git"
)

FAKE_TRAIN = textwrap.dedent("""
    import argparse, csv, json, os, sys, time
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("--name", default="fake")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--updates", type=int, default=4)
    p.add_argument("--sleep", type=float, default=0.05)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--fail", action="store_true")
    p.add_argument("--ignore-stop", action="store_true")
    p.add_argument("--need", default=None)
    p.add_argument("--init-checkpoint", default=None)
    a = p.parse_args()
    if a.need:
        assert Path(a.need).read_text() == "weights", "input missing"
    run = Path(a.out_dir) / a.name
    run.mkdir(parents=True, exist_ok=True)
    ckpt = run / "latest.pt"
    start = json.loads(ckpt.read_text())["update"] if a.resume and ckpt.exists() else 0
    log = run / "log.csv"
    new = not log.exists()
    stop = os.environ.get("TRAIN_STOP_FILE")
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["update", "global_step", "win_rate"])
        for u in range(start + 1, a.updates + 1):
            time.sleep(a.sleep)
            w.writerow([u, u * 100, u / 100])
            f.flush()
            ckpt.write_text(json.dumps({"update": u}))
            if a.fail and u == 2:
                sys.exit(3)
            if stop and Path(stop).exists() and not a.ignore_stop and u < a.updates:
                print("stopping at", u, flush=True)
                sys.exit(75)
    print("done", flush=True)
""")


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")
    (root / "scripts").mkdir()
    (root / "scripts" / "train_rl.py").write_text(FAKE_TRAIN)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "fake"\nversion = "0.1.0"\nrequires-python = ">=3.12"\n'
        "dependencies = []\n"
    )
    (root / ".gitignore").write_text("runs/\n")
    subprocess.run(["uv", "lock", "--offline"], cwd=root, check=True, capture_output=True)
    for cmd in (
        ["git", "init", "-q"],
        ["git", "add", "-A"],
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-q",
            "-m",
            "fake",
        ],
    ):
        subprocess.run(cmd, cwd=root, check=True, capture_output=True)
    (root / "runs" / "base").mkdir(parents=True)
    (root / "runs" / "base" / "init.pt").write_text("weights")
    return root


@pytest.fixture
def store(tmp_path):
    return LocalStore(tmp_path / "store")


def agent_for(tmp_path, store, repo, detectors=(), awake=None, **kw):
    cfg = AgentConfig(
        name="pc",
        allowed_repos=[str(repo)],
        poll_seconds=0,
        heartbeat_seconds=0,
        sync_seconds=0,
        log_sync_seconds=0,
        pause_timeout_seconds=10,
        job_priority="normal",
        auto_pause=AutoPause(steam_games=False, resume_after_seconds=0.3),
    )
    for k, v in kw.items():
        setattr(cfg, k, v)
    return Agent(
        cfg,
        store,
        tmp_path / "home",
        detectors=list(detectors),
        gpu=lambda: "",
        awake=awake or (lambda on: None),
    )


def queue(store, repo, name="job", args=(), **kw):
    return submit(
        store,
        repo,
        str(repo),
        name,
        ["python", "scripts/train_rl.py", "--name", name, *args],
        extras=[],
        check_pushed=False,
        **kw,
    )


def state_of(store, job_id):
    return get_json(store, J.state_key(job_id)) or {}


def drive(agent, until, timeout=60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        agent.tick()
        if until():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out; agent: {agent.mode}")


def eventually(pred, timeout=5.0):
    """Signals are delivered asynchronously: wait for the process to show it."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return False


def is_state(store, job_id, *states):
    return lambda: state_of(store, job_id).get("state") in states


def rows(store, job_id, name="job"):
    data = store.get_bytes(J.files_prefix(job_id) + f"runs/{name}/log.csv")
    return [ln.split(",")[0] for ln in data.decode().splitlines()[1:]]


# ------------------------------------------------------------------------ units
def test_validate_rejects_unsafe_specs(repo):
    good = J.JobSpec(
        id="20260101-000000-x",
        repo="o/r",
        commit="a" * 40,
        command=["python", "scripts/train_rl.py", "--x"],
    )
    J.validate(good, ["o/r"])
    bad = [
        {"repo": "evil/r"},
        {"commit": "abc"},
        {"command": ["bash", "-c", "x"]},
        {"command": ["python", "../x.py"]},
        {"command": ["python", "scripts/../x.py"]},
        {"command": ["python", "-c", "print(1)"]},
        {"inputs": {"../x": "0" * 64}},
        {"inputs": {"runs/x.pt": "nothex"}},
        {"outputs": ["/etc/*"]},
        {"env": {"PATH": "x"}},
        {"env": {"UV_INDEX": "x"}},
        {"env": {"lower": "x"}},
        {"extras": ["--all"]},
    ]
    for change in bad:
        spec = J.JobSpec(**{**good.to_json(), **change})
        with pytest.raises((ValueError, TypeError)):
            J.validate(spec, ["o/r"])


def test_local_store_create_is_exclusive(store):
    assert create_json(store, "jobs/a/claim.json", {"worker": "x"})
    assert not create_json(store, "jobs/a/claim.json", {"worker": "y"})
    assert get_json(store, "jobs/a/claim.json") == {"worker": "x"}
    put_json(store, "jobs/a/job.json", {})
    assert store.list("jobs/") == ["jobs/a/claim.json", "jobs/a/job.json"]
    with pytest.raises(ValueError):
        store.get_bytes("../outside")


def test_config_parsing(monkeypatch):
    monkeypatch.setenv("RIG_S3_SECRET_ACCESS_KEY", "s3cret")
    cfg = parse_config(
        {
            "store": {"type": "s3", "bucket": "b", "access_key_id": "id"},
            "agent": {"name": "home", "auto_pause": {"processes": ["game.exe"]}},
        }
    )
    assert cfg.store["secret_access_key"] == "s3cret" and cfg.store["access_key_id"] == "id"
    assert cfg.agent.name == "home" and cfg.agent.auto_pause.processes == ["game.exe"]
    assert cfg.agent.auto_pause.steam_games


def test_train_rl_defaults_and_auto_inputs(repo):
    cmd, outs, prog = train_rl_defaults(
        ["python", "scripts/train_rl.py", "--name", "g", "--out-dir", "o"]
    )
    assert cmd[-1] == "--resume" and prog == "o/g/log.csv"
    assert outs == ["o/g/latest.pt", "o/g/*.json", "o/g/log.csv"]
    found = auto_inputs(
        repo,
        [
            "python",
            "scripts/train_rl.py",
            "--init-checkpoint",
            "runs/base/init.pt",
            "--x",
            "scripts/train_rl.py",
        ],
    )
    assert found == ["runs/base/init.pt"]  # tracked files stay out


def test_local_control_file(tmp_path):
    assert read_control(tmp_path).accepting and not read_control(tmp_path).paused
    update_control(tmp_path, "test", paused=True, frozen=True)
    assert read_control(tmp_path).paused and read_control(tmp_path).frozen
    update_control(tmp_path, "test", paused=False)
    c = read_control(tmp_path)
    assert not c.paused and not c.frozen and c.by == "test"


# ------------------------------------------------------------------ end to end
def test_job_runs_and_reports(tmp_path, store, repo):
    spec = queue(
        store, repo, args=["--need", "runs/base/init.pt", "--init-checkpoint", "runs/base/init.pt"]
    )
    assert spec.inputs and "--resume" in spec.command
    agent = agent_for(tmp_path, store, repo, heartbeat_seconds=3600)
    drive(agent, is_state(store, spec.id, J.SUCCEEDED))
    st = state_of(store, spec.id)
    assert st["worker"] == "pc" and st["progress"]["update"] == "4"
    assert len(st["runs"]) == 1 and st["runs"][0]["exit_code"] == 0
    assert rows(store, spec.id) == ["1", "2", "3", "4"]
    assert b"done" in store.get_bytes(J.log_key(spec.id))
    assert get_json(store, J.worker_key("pc"))["mode"].startswith("idle")
    from rig.submit import find_job

    assert find_job(store, "JOB") == spec.id  # any unique part, any case
    got = fetch(store, spec.id, tmp_path / "fetched")
    assert sorted(p.name for p in got) == ["latest.pt", "log.csv"]
    text = "\n".join(status_lines(store))
    assert "pc: online" in text and f"{spec.id}  succeeded" in text


def test_local_pause_and_resume(tmp_path, store, repo):
    spec = queue(store, repo, args=["--updates", "40", "--sleep", "0.1"])
    agent = agent_for(tmp_path, store, repo)
    drive(
        agent, lambda: int((state_of(store, spec.id).get("progress") or {}).get("update", 0)) >= 2
    )
    update_control(agent.home, "test", paused=True)
    drive(agent, is_state(store, spec.id, J.PAUSED))
    st = state_of(store, spec.id)
    assert st["pause_reason"] == "local" and st["runs"][0]["exit_code"] == J.EXIT_STOPPED
    assert read_status(agent.home)["mode"] == "paused by you"
    paused_at = int(st["progress"]["update"])
    for _ in range(5):  # stays paused
        agent.tick()
    assert state_of(store, spec.id)["state"] == J.PAUSED
    update_control(agent.home, "test", paused=False)
    drive(agent, is_state(store, spec.id, J.SUCCEEDED), timeout=90)
    assert len(state_of(store, spec.id)["runs"]) == 2
    assert rows(store, spec.id) == [str(u) for u in range(1, 41)]  # resumed, nothing lost
    assert paused_at < 40


def test_remote_pause_resume_and_cancel(tmp_path, store, repo):
    a = queue(store, repo, "a", args=["--updates", "60", "--sleep", "0.1"])
    agent = agent_for(tmp_path, store, repo)
    drive(agent, is_state(store, a.id, J.RUNNING))
    request(store, a.id, paused=True)
    drive(agent, is_state(store, a.id, J.PAUSED))
    assert state_of(store, a.id)["pause_reason"] == "remote"
    for _ in range(5):
        agent.tick()
    assert state_of(store, a.id)["state"] == J.PAUSED and agent.current is None
    request(store, a.id, paused=False)
    drive(agent, is_state(store, a.id, J.RUNNING))
    request(store, a.id, cancel=True)
    drive(agent, is_state(store, a.id, J.CANCELLED))
    assert agent.current is None


def test_not_accepting_leaves_queue_alone(tmp_path, store, repo):
    spec = queue(store, repo)
    agent = agent_for(tmp_path, store, repo)
    update_control(agent.home, "test", accepting=False)
    for _ in range(10):
        agent.tick()
    assert state_of(store, spec.id)["state"] == J.QUEUED
    assert read_status(agent.home)["mode"] == "idle, not accepting new jobs"
    update_control(agent.home, "test", accepting=True)
    drive(agent, is_state(store, spec.id, J.SUCCEEDED))


def test_auto_pause_while_a_game_runs(tmp_path, store, repo):
    game = {"on": False}
    spec = queue(store, repo, args=["--updates", "40", "--sleep", "0.1"])
    agent = agent_for(
        tmp_path, store, repo, detectors=[lambda: "game.exe running" if game["on"] else None]
    )
    drive(agent, is_state(store, spec.id, J.RUNNING))
    game["on"] = True
    drive(agent, is_state(store, spec.id, J.PAUSED))
    assert state_of(store, spec.id)["pause_reason"] == "auto: game.exe running"
    assert read_status(agent.home)["mode"] == "paused: game.exe running"
    game["on"] = False
    drive(agent, is_state(store, spec.id, J.SUCCEEDED), timeout=90)


def test_stop_timeout_kills_and_resumes_later(tmp_path, store, repo):
    spec = queue(store, repo, args=["--updates", "400", "--sleep", "0.05", "--ignore-stop"])
    agent = agent_for(tmp_path, store, repo, pause_timeout_seconds=0.5)
    drive(agent, is_state(store, spec.id, J.RUNNING))
    update_control(agent.home, "test", paused=True)
    drive(agent, is_state(store, spec.id, J.PAUSED))
    assert "killed" in state_of(store, spec.id)["message"]


def test_failed_job_reports_exit_code(tmp_path, store, repo):
    spec = queue(store, repo, args=["--fail"])
    agent = agent_for(tmp_path, store, repo)
    drive(agent, is_state(store, spec.id, J.FAILED))
    assert state_of(store, spec.id)["message"].startswith("exit code 3")


def test_refuses_repository_not_allowed(tmp_path, store, repo):
    spec = queue(store, repo)
    agent = agent_for(tmp_path, store, repo, allowed_repos=["someone/else"])
    drive(agent, is_state(store, spec.id, J.FAILED))
    assert "refused" in state_of(store, spec.id)["message"]


def test_priority_then_age(tmp_path, store, repo):
    low = queue(store, repo, "low")
    time.sleep(1.1)  # distinct job ids
    high = queue(store, repo, "high", priority=5)
    agent = agent_for(tmp_path, store, repo)
    drive(agent, is_state(store, high.id, J.SUCCEEDED, J.RUNNING, J.PREPARING))
    assert state_of(store, low.id)["state"] == J.QUEUED
    drive(agent, is_state(store, low.id, J.SUCCEEDED))


def test_restart_marks_running_job_interrupted_and_resumes(tmp_path, store, repo):
    spec = queue(store, repo, args=["--updates", "8"])
    put_json(store, J.state_key(spec.id), {"state": J.RUNNING, "worker": "pc", "runs": [{}]})
    create_json(store, J.claim_key(spec.id), {"worker": "pc"})
    agent = agent_for(tmp_path, store, repo)
    agent.tick()
    assert state_of(store, spec.id)["pause_reason"] == "interrupted" or state_of(store, spec.id)[
        "state"
    ] in (J.PREPARING, J.RUNNING)
    drive(agent, is_state(store, spec.id, J.SUCCEEDED))


def test_cancel_before_it_runs(tmp_path, store, repo):
    spec = queue(store, repo)
    request(store, spec.id, cancel=True)
    agent = agent_for(tmp_path, store, repo)
    drive(agent, is_state(store, spec.id, J.CANCELLED))
    assert "before it ran" in state_of(store, spec.id)["message"]
    assert list_job_ids(store) == [spec.id]


@pytest.mark.skipif(sys.platform == "win32", reason="checks POSIX process status")
def test_freeze_suspends_the_job(tmp_path, store, repo):
    spec = queue(store, repo, args=["--updates", "200", "--sleep", "0.05"])
    agent = agent_for(tmp_path, store, repo)
    drive(agent, is_state(store, spec.id, J.RUNNING))
    update_control(agent.home, "test", frozen=True)
    agent.tick()
    proc = psutil.Process(agent.current.proc.pid)
    assert eventually(lambda: proc.status() == psutil.STATUS_STOPPED)
    assert agent.describe(read_control(agent.home)).startswith("frozen")
    update_control(agent.home, "test", frozen=False)
    agent.tick()
    assert eventually(lambda: proc.status() != psutil.STATUS_STOPPED)
    request(store, spec.id, cancel=True)
    drive(agent, is_state(store, spec.id, J.CANCELLED))


def test_shutdown_pauses_the_running_job(tmp_path, store, repo):
    spec = queue(store, repo, args=["--updates", "100", "--sleep", "0.05"])
    agent = agent_for(tmp_path, store, repo)
    drive(agent, is_state(store, spec.id, J.RUNNING))
    agent.shutdown()
    st = state_of(store, spec.id)
    assert st["state"] == J.PAUSED and st["pause_reason"] == "agent stopped"
    assert (
        json.loads(
            (agent.home / "jobs" / spec.id / "work" / "runs" / "job" / "latest.pt").read_text()
        )["update"]
        >= 1
    )


def test_restart_kills_orphaned_job_process(tmp_path, store, repo):
    spec = queue(store, repo, args=["--updates", "400", "--sleep", "0.05", "--ignore-stop"])
    agent = agent_for(tmp_path, store, repo)
    drive(agent, is_state(store, spec.id, J.RUNNING))
    orphan = psutil.Process(agent.current.proc.pid)
    del agent  # the agent "dies" with its job still running
    agent2 = agent_for(tmp_path, store, repo)
    agent2.tick()
    orphan.wait(timeout=10)
    assert not orphan.is_running()
    request(store, spec.id, cancel=True)
    drive(agent2, is_state(store, spec.id, J.CANCELLED))


def test_quit_flag_stops_the_agent_loop(tmp_path, store, repo):
    import threading

    spec = queue(store, repo, args=["--updates", "200", "--sleep", "0.05"])
    agent = agent_for(tmp_path, store, repo)
    drive(agent, is_state(store, spec.id, J.RUNNING))
    stop = threading.Event()
    loop = threading.Thread(target=agent.run_forever, args=(stop, 0.05))
    loop.start()
    update_control(agent.home, "test", quit=True)
    loop.join(timeout=60)
    assert not loop.is_alive()
    assert state_of(store, spec.id)["pause_reason"] == "agent stopped"
    agent_for(tmp_path, store, repo)  # a new agent clears the flag
    assert not read_control(agent.home).quit


def test_keeps_the_pc_awake_only_while_a_job_runs(tmp_path, store, repo):
    calls = []
    spec = queue(store, repo)
    agent = agent_for(tmp_path, store, repo, awake=calls.append, keep_awake="while_training")
    drive(agent, is_state(store, spec.id, J.SUCCEEDED))
    agent.tick()
    assert calls == [True, False]


def test_keeps_the_pc_awake_while_accepting_jobs(tmp_path, store, repo):
    calls = []
    agent = agent_for(tmp_path, store, repo, awake=calls.append)  # default: while_accepting
    agent.tick()
    assert calls == [True]  # idle but available
    update_control(agent.home, "test", accepting=False)
    agent.tick()
    assert calls == [True, False]  # not accepting: the PC may sleep
    update_control(agent.home, "test", accepting=True, paused=True)
    agent.tick()
    assert calls == [True, False]  # paused: still may sleep
    update_control(agent.home, "test", paused=False)
    agent.tick()
    assert calls == [True, False, True]


def test_cli_splits_the_job_command_at_double_dash():
    from rig.cli import parse_cli

    a = parse_cli(
        [
            "submit",
            "g_D",
            "--priority",
            "3",
            "--input",
            "runs/x.pt",
            "--",
            "python",
            "scripts/train_rl.py",
            "--name",
            "g_D",
            "--priority",
            "9",
        ]
    )
    assert a.name == "g_D" and a.priority == 3 and a.input == ["runs/x.pt"]
    assert a.command == ["python", "scripts/train_rl.py", "--name", "g_D", "--priority", "9"]
    assert parse_cli(["status"]).command == []


def test_find_job_prefers_an_exact_name(store):
    from rig.submit import find_job

    for job_id in (
        "20260101-000000-cal_w8",
        "20260101-000001-cal_w8_gpu",
        "20260101-000002-cal_w8_gpu_b16",
        "20260102-000000-cal_w8_gpu",
    ):
        put_json(store, J.job_key(job_id), {})
    assert find_job(store, "cal_w8_gpu") == "20260102-000000-cal_w8_gpu"  # newest of that name
    assert find_job(store, "b16") == "20260101-000002-cal_w8_gpu_b16"
    with pytest.raises(SystemExit):
        find_job(store, "cal")


def test_schedule_windows():
    from rig.schedule import Schedule, parse_hours

    def at(h, m=0, wday=0):
        return time.struct_time((2026, 12, 7, h, m, 0, wday, 341, -1))

    day = Schedule(hours="09:00-20:00")
    assert not day.allows(at(8, 59)) and day.allows(at(9)) and day.allows(at(19, 59))
    assert not day.allows(at(20)) and day.start == "09:00"
    night = Schedule(hours="22:00-06:00", days=["fri"])
    assert night.allows(at(23, wday=4)) and night.allows(at(5, wday=5))  # Fri night into Sat
    assert not night.allows(at(23, wday=5)) and not night.allows(at(12, wday=4))
    assert Schedule().allows(at(3)) and parse_hours("") is None
    for bad in ("9-20", "09:00", "25:00-26:00", "10:00-10:00"):
        with pytest.raises(ValueError):
            parse_hours(bad)
    with pytest.raises(ValueError):
        Schedule(hours="09:00-20:00", days=["funday"])


def test_training_hours_pause_sleep_and_resume(tmp_path, store, repo):
    from rig.schedule import Schedule

    t0 = time.time()
    base = [time.mktime((2026, 12, 7, 10, 0, 0, 0, 0, -1))]

    def clock():
        return base[0] + (time.time() - t0)

    def jump_to(h, m, day=7):
        base[0] = time.mktime((2026, 12, day, h, m, 0, 0, 0, -1)) - (time.time() - t0)

    slept, awake, idle = [], [], [3600.0]
    spec = queue(store, repo, args=["--updates", "60", "--sleep", "0.1"])
    cfg = AgentConfig(
        name="pc",
        allowed_repos=[str(repo)],
        poll_seconds=0,
        heartbeat_seconds=0,
        sync_seconds=0,
        log_sync_seconds=0,
        pause_timeout_seconds=10,
        job_priority="normal",
        auto_pause=AutoPause(steam_games=False),
        schedule=Schedule(hours="09:00-20:00", sleep_outside=True),
    )
    wake = []
    agent = Agent(
        cfg,
        store,
        tmp_path / "home",
        detectors=[],
        gpu=lambda: "",
        clock=clock,
        awake=awake.append,
        idle=lambda: idle[0],
        sleeper=lambda: slept.append(1),
        wake_task=lambda start: wake.append(start) or "ok",
    )
    drive(agent, is_state(store, spec.id, J.RUNNING))
    assert wake == ["09:00"] and awake[-1] is True
    jump_to(20, 1)  # the evening: the job saves and pauses, and the PC may sleep
    drive(agent, is_state(store, spec.id, J.PAUSED))
    assert state_of(store, spec.id)["pause_reason"] == "schedule: outside 09:00-20:00"
    agent.tick()
    assert slept == [1] and awake[-1] is False
    for _ in range(5):
        agent.tick()
    assert slept == [1] and state_of(store, spec.id)["state"] == J.PAUSED  # sleeps once
    jump_to(9, 1, day=8)  # next morning: it resumes by itself
    drive(agent, is_state(store, spec.id, J.SUCCEEDED), timeout=90)
    assert rows(store, spec.id)[-1] == "60"


def test_does_not_sleep_while_someone_uses_the_pc(tmp_path, store, repo):
    from rig.schedule import Schedule

    slept = []
    cfg = AgentConfig(
        name="pc",
        allowed_repos=[str(repo)],
        poll_seconds=0,
        heartbeat_seconds=0,
        auto_pause=AutoPause(steam_games=False),
        schedule=Schedule(hours="09:00-09:01", sleep_outside=True, wake_at_start=False),
    )
    night = time.mktime((2026, 12, 7, 23, 0, 0, 0, 0, -1))
    idle = [60.0]
    agent = Agent(
        cfg,
        store,
        tmp_path / "home",
        detectors=[],
        gpu=lambda: "",
        clock=lambda: night,
        awake=lambda on: None,
        idle=lambda: idle[0],
        sleeper=lambda: slept.append(1),
    )
    agent.tick()
    assert not slept and agent.mode.startswith("outside training hours")
    idle[0] = 16 * 60
    agent.tick()
    assert slept == [1]
