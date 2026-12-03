"""``rig``: submit and steer training jobs, or run the agent on the training PC.

Submitting side::

    rig submit g_D -- python scripts/train_rl.py --name g_D --round-mode agent ...
    rig status                 # workers and jobs
    rig logs <job> [-f]
    rig pause|resume|cancel <job>
    rig fetch <job>            # output files into this repository

Training PC::

    rig agent run              # the agent (with a tray icon on Windows)
    rig agent pause|resume     # save and stop the job / let it run again
    rig agent freeze|unfreeze  # suspend the job at once / continue it
    rig agent accept on|off    # take new jobs or not
    rig agent stop             # save the job and exit the agent
    rig agent status
    rig agent doctor           # check the config, store, uv and GPU

A job id can be shortened to any unique part of it.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

from . import jobs as J
from .config import config_path, load_config, rig_home
from .store import get_json, make_store


def _store(args):
    cfg = load_config(Path(args.config) if args.config else None)
    return cfg, make_store(cfg.store)


# ------------------------------------------------------------------ submitting
def cmd_submit(args) -> int:
    from .submit import repo_root, submit

    cfg, store = _store(args)
    command = args.command
    if not command:
        raise SystemExit("give the command after --, e.g. -- python scripts/train_rl.py ...")
    env = dict(kv.split("=", 1) for kv in args.env)
    root = repo_root(Path.cwd())
    repo = args.repo or cfg.submit.get("repo", "jordanrmerrick/balatro-rl")
    spec = submit(
        store,
        root,
        repo,
        args.name,
        command,
        ref=args.ref,
        inputs=args.input,
        outputs=args.output,
        progress=args.progress,
        env=env,
        extras=args.extra or ["rl"],
        priority=args.priority,
        note=args.note,
        check_pushed=not args.no_push_check,
        auto=not args.no_auto_inputs,
    )
    print(f"queued {spec.id} at {spec.commit[:12]}")
    print("  command: " + " ".join(spec.command))
    for rel in spec.inputs:
        print(f"  input:   {rel}")
    print("  outputs: " + ", ".join(spec.outputs))
    return 0


def cmd_status(args) -> int:
    from .submit import dumps, find_job, job_summary, status_lines

    _cfg, store = _store(args)
    if args.job:
        print(dumps(job_summary(store, find_job(store, args.job))))
        return 0
    print("\n".join(status_lines(store, limit=args.limit)))
    return 0


def cmd_logs(args) -> int:
    from .submit import find_job

    _cfg, store = _store(args)
    job_id = find_job(store, args.job)
    shown = b""
    while True:
        data = store.get_bytes(J.log_key(job_id)) or b""
        if not args.follow:
            text = data.decode(errors="replace").splitlines()
            print("\n".join(text[-args.tail :] if args.tail else text))
            return 0
        if data.startswith(shown):
            sys.stdout.write(data[len(shown) :].decode(errors="replace"))
        else:  # the uploaded tail moved on: show the new tail
            sys.stdout.write(data[-4000:].decode(errors="replace"))
        sys.stdout.flush()
        shown = data
        state = (get_json(store, J.state_key(job_id)) or {}).get("state")
        if state in J.FINAL:
            return 0
        time.sleep(15)


def cmd_request(args) -> int:
    from .submit import find_job, request

    _cfg, store = _store(args)
    job_id = find_job(store, args.job)
    changes = {"pause": {"paused": True}, "resume": {"paused": False}, "cancel": {"cancel": True}}[
        args.action
    ]
    request(store, job_id, **changes)
    print(f"{args.action} requested for {job_id}; the agent acts on it within a minute")
    return 0


def cmd_fetch(args) -> int:
    from .submit import fetch, find_job, repo_root

    _cfg, store = _store(args)
    job_id = find_job(store, args.job)
    dest = Path(args.dest) if args.dest else repo_root(Path.cwd())
    got = fetch(store, job_id, dest)
    for p in got:
        print(p)
    print(f"{len(got)} file(s) from {job_id}")
    return 0


# ----------------------------------------------------------------------- agent
def cmd_agent_run(args) -> int:
    from .agent import Agent
    from .control import read_control

    cfg, store = _store(args)
    home = rig_home()
    agent = Agent(cfg.agent, store, home)
    stop = threading.Event()
    if sys.platform == "win32" and not args.no_tray:
        from .tray import run_tray

        run_tray(agent, stop)
        return 0
    print(f"agent {cfg.agent.name} running; home {home}; Ctrl+C saves the job and stops")
    try:
        last = ""
        while not stop.is_set() and not read_control(home).quit:
            agent.tick()
            if agent.mode != last:
                print(time.strftime("%H:%M:%S"), agent.mode, flush=True)
                last = agent.mode
            stop.wait(2)
    except KeyboardInterrupt:
        print("stopping: the running job saves first")
    agent.shutdown()
    return 0


def cmd_agent_control(args) -> int:
    from .control import read_control, update_control

    home = rig_home()
    a = args.action
    if a == "pause":
        update_control(home, "cli", paused=True)
    elif a == "resume":
        update_control(home, "cli", paused=False)
    elif a == "freeze":
        update_control(home, "cli", frozen=True)
    elif a == "unfreeze":
        update_control(home, "cli", frozen=False)
    elif a == "accept":
        update_control(home, "cli", accepting=args.value == "on")
    elif a == "stop":
        update_control(home, "cli", quit=True)
        print("the agent saves its job and exits within a few minutes")
    c = read_control(home)
    print(
        f"accepting new jobs: {'yes' if c.accepting else 'no'}; "
        f"paused: {'yes' if c.paused else 'no'}; frozen: {'yes' if c.frozen else 'no'}"
    )
    return 0


def cmd_agent_status(args) -> int:
    from .control import read_control, read_status

    home = rig_home()
    c, s = read_control(home), read_status(home)
    age = time.time() - float(s.get("updated_at", 0)) if s else None
    alive = age is not None and age < 30
    print(
        f"agent: {'running' if alive else 'not running'}" + (f"; {s.get('mode')}" if alive else "")
    )
    print(
        f"accepting new jobs: {'yes' if c.accepting else 'no'}; "
        f"paused: {'yes' if c.paused else 'no'}; frozen: {'yes' if c.frozen else 'no'}"
    )
    if alive and s.get("auto_pause"):
        print(f"auto-paused: {s['auto_pause']}")
    return 0


def cmd_agent_doctor(args) -> int:
    import uuid

    from .agent import gpu_summary
    from .runner import find_uv

    ok = True
    path = Path(args.config) if args.config else config_path()
    print(f"config: {path} ({'found' if path.exists() else 'MISSING'})")
    if not path.exists():
        return 1
    cfg, store = _store(args)
    print(f"agent name: {cfg.agent.name}; home: {rig_home()}")
    print(f"allowed repositories: {', '.join(cfg.agent.allowed_repos)}")
    key = f"doctor/{cfg.agent.name}-{uuid.uuid4().hex[:8]}"
    try:
        store.put_bytes(key, b"ok")
        assert store.get_bytes(key) == b"ok"
        store.delete(key)
        print(f"store: {cfg.store.get('type')} reachable, read/write ok")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"store: FAILED ({exc})")
    try:
        print(f"uv: {find_uv()}")
    except FileNotFoundError as exc:
        ok = False
        print(f"uv: MISSING ({exc})")
    gpu = gpu_summary()
    print(f"gpu: {gpu or 'nvidia-smi not found (CUDA jobs will fall back to the CPU)'}")
    return 0 if ok else 1


# ------------------------------------------------------------------------ main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rig", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", help="config file (default: $RIG_CONFIG or the per-user file)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("submit", help="queue a job")
    s.add_argument("name", help="short name, part of the job id; the command follows --")
    s.add_argument("--ref", default="HEAD", help="commit to run (must be on GitHub)")
    s.add_argument("--repo", help="owner/name (default: [submit] repo in the config)")
    s.add_argument(
        "--input",
        action="append",
        default=[],
        help="file to send along, by path in the repository (repeatable)",
    )
    s.add_argument(
        "--output",
        action="append",
        default=[],
        help="glob of files to send back (repeatable; train_rl.py has defaults)",
    )
    s.add_argument("--progress", help="CSV whose last row is the job's progress")
    s.add_argument("--env", action="append", default=[], help="KEY=VALUE for the job")
    s.add_argument("--extra", action="append", help="uv extra to install (default: rl)")
    s.add_argument("--priority", type=int, default=0, help="higher runs first")
    s.add_argument("--note", default="")
    s.add_argument(
        "--no-push-check", action="store_true", help="don't check that the commit is on GitHub"
    )
    s.add_argument(
        "--no-auto-inputs",
        action="store_true",
        help="don't send untracked files named in the command",
    )
    s.set_defaults(func=cmd_submit)

    s = sub.add_parser("status", help="workers and jobs, or one job in full")
    s.add_argument("job", nargs="?")
    s.add_argument("--limit", type=int, default=20)
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("logs", help="a job's output")
    s.add_argument("job")
    s.add_argument("--tail", type=int, default=60)
    s.add_argument("-f", "--follow", action="store_true")
    s.set_defaults(func=cmd_logs)

    for action, text in (
        ("pause", "ask the agent to save and stop a job"),
        ("resume", "let a paused job run again"),
        ("cancel", "stop a job for good"),
    ):
        s = sub.add_parser(action, help=text)
        s.add_argument("job")
        s.set_defaults(func=cmd_request, action=action)

    s = sub.add_parser("fetch", help="download a job's output files")
    s.add_argument("job")
    s.add_argument("--dest", help="folder (default: this repository's root)")
    s.set_defaults(func=cmd_fetch)

    a = sub.add_parser("agent", help="the agent on the training machine")
    asub = a.add_subparsers(dest="agent_cmd", required=True)
    r = asub.add_parser("run", help="run the agent")
    r.add_argument("--no-tray", action="store_true", help="console only (no tray icon)")
    r.set_defaults(func=cmd_agent_run)
    for action in ("pause", "resume", "freeze", "unfreeze", "stop"):
        asub.add_parser(action).set_defaults(func=cmd_agent_control, action=action)
    acc = asub.add_parser("accept", help="take new jobs (on) or not (off)")
    acc.add_argument("value", choices=("on", "off"))
    acc.set_defaults(func=cmd_agent_control, action="accept")
    asub.add_parser("status").set_defaults(func=cmd_agent_status)
    asub.add_parser("doctor").set_defaults(func=cmd_agent_doctor)
    return p


def parse_cli(argv: list[str] | None = None) -> argparse.Namespace:
    """Everything after the first ``--`` is the job's command (``rig submit``)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    command: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, command = argv[:i], argv[i + 1 :]
    args = build_parser().parse_args(argv)
    args.command = command
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_cli(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
