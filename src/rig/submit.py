"""The submitting side: queue jobs, watch them, steer them, fetch their outputs."""

from __future__ import annotations

import getpass
import hashlib
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import jobs as J
from .code import is_local_repo
from .store import Store, create_json, get_json, put_json


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def repo_root(start: Path) -> Path:
    return Path(git("rev-parse", "--show-toplevel", cwd=start))


def resolve_commit(root: Path, ref: str) -> str:
    return git("rev-parse", f"{ref}^{{commit}}", cwd=root)


def commit_on_github(repo: str, sha: str) -> bool:
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/commits/{sha}",
        headers={"User-Agent": "balatro-rig", "Accept": "application/vnd.github+json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status == 200
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 422):
            return False
        raise


def tracked(root: Path, rel: str) -> bool:
    return (
        subprocess.run(
            ["git", "ls-files", "--error-unmatch", rel], cwd=root, capture_output=True, check=False
        ).returncode
        == 0
    )


def upload_blob(store: Store, path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    sha = h.hexdigest()
    if store.get_bytes(J.blob_key(sha) + ".meta") is None:
        store.upload_file(J.blob_key(sha), path)
        put_json(store, J.blob_key(sha) + ".meta", {"name": path.name, "size": path.stat().st_size})
    return sha


def _flag(args: list[str], name: str, default: str | None = None) -> str | None:
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def train_rl_defaults(command: list[str]) -> tuple[list[str], list[str], str]:
    """For ``scripts/train_rl.py``: always ``--resume`` (so pauses resume), and
    the run folder's checkpoint, config, log and evaluations as outputs."""
    args = list(command)
    if "--resume" not in args:
        args.append("--resume")
    name = _flag(args, "--name", "ppo")
    out = _flag(args, "--out-dir", "runs")
    run = f"{out}/{name}"
    return args, [f"{run}/latest.pt", f"{run}/*.json", f"{run}/log.csv"], f"{run}/log.csv"


def auto_inputs(root: Path, command: list[str]) -> list[str]:
    """Arguments naming files in the repository that git does not track
    (checkpoints, data): the agent machine needs them sent along."""
    found = []
    for a in command[2:]:
        if a.startswith("-") or "/" not in a.replace("\\", "/"):
            continue
        try:
            rel = J.safe_relpath(a)
        except ValueError:
            continue
        p = root / rel
        if p.is_file() and not tracked(root, rel):
            found.append(rel)
    return found


def submit(
    store: Store,
    root: Path,
    repo: str,
    name: str,
    command: list[str],
    *,
    ref: str = "HEAD",
    inputs: list[str] = (),
    outputs: list[str] = (),
    progress: str | None = None,
    env: dict[str, str] | None = None,
    extras: list[str] = ("rl",),
    priority: int = 0,
    note: str = "",
    check_pushed: bool = True,
    auto: bool = True,
) -> J.JobSpec:
    if not command or command[0] != "python":
        command = ["python", *command]
    commit = resolve_commit(root, ref)
    if check_pushed and not is_local_repo(repo) and not commit_on_github(repo, commit):
        raise SystemExit(f"commit {commit[:12]} is not on GitHub ({repo}): push it first")
    outs, prog = list(outputs), progress
    if command[1:2] == ["scripts/train_rl.py"]:
        command, default_outs, default_prog = train_rl_defaults(command)
        outs = outs or default_outs
        prog = prog or default_prog
    in_paths = list(dict.fromkeys([*inputs, *(auto_inputs(root, command) if auto else [])]))
    input_map = {}
    for rel in in_paths:
        rel = J.safe_relpath(rel)
        input_map[rel] = upload_blob(store, root / rel)
    spec = J.JobSpec(
        id=J.new_job_id(name),
        repo=repo,
        commit=commit,
        command=command,
        inputs=input_map,
        outputs=outs,
        progress=prog,
        env=dict(env or {}),
        extras=list(extras),
        priority=priority,
        note=note,
        submitted_by=f"{getpass.getuser()}@{socket.gethostname()}",
    )
    J.validate(spec)
    if not create_json(store, J.job_key(spec.id), spec.to_json()):
        raise SystemExit(f"job {spec.id} already exists")
    put_json(store, J.state_key(spec.id), {"state": J.QUEUED, "updated_at": time.time()})
    return spec


def request(store: Store, job_id: str, **changes: Any) -> dict[str, Any]:
    if get_json(store, J.job_key(job_id)) is None:
        raise SystemExit(f"no job {job_id}")
    req = get_json(store, J.requests_key(job_id)) or {}
    req.update(changes, updated_at=time.time())
    put_json(store, J.requests_key(job_id), req)
    return req


def find_job(store: Store, prefix: str) -> str:
    """A job by its id, its name (the part after the timestamp; the newest job
    of that name), or any part of the id that only one job has."""
    ids = list_job_ids(store)
    if prefix in ids:
        return prefix
    want = prefix.lower()
    named = [i for i in ids if i.split("-", 2)[-1] == want]
    if named:
        return named[-1]
    hits = [i for i in ids if want in i]
    if len(hits) == 1:
        return hits[0]
    raise SystemExit(
        f"{len(hits)} jobs match {prefix!r}" + (": " + ", ".join(hits) if hits else "")
    )


def list_job_ids(store: Store) -> list[str]:
    return sorted(
        {
            k.split("/")[1]
            for k in store.list("jobs/")
            if k.count("/") == 2 and k.endswith("/job.json")
        }
    )


def job_summary(store: Store, job_id: str) -> dict[str, Any]:
    spec = get_json(store, J.job_key(job_id)) or {}
    state = get_json(store, J.state_key(job_id)) or {}
    req = get_json(store, J.requests_key(job_id)) or {}
    return {"id": job_id, "spec": spec, "state": state, "requests": req}


def fmt_age(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 90:
        return f"{seconds}s"
    if seconds < 5400:
        return f"{seconds // 60}m"
    if seconds < 172800:
        return f"{seconds // 3600}h"
    return f"{seconds // 86400}d"


def progress_text(p: dict[str, Any] | None) -> str:
    if not p:
        return ""
    bits = []
    for key, label in (
        ("update", "upd"),
        ("global_step", "steps"),
        ("win_rate", "win"),
        ("ep_ante_mean", "ante"),
        ("env_steps_per_s", "sps"),
    ):
        v = p.get(key)
        if v in (None, "", "nan"):
            continue
        try:
            f = float(v)
        except ValueError:
            continue
        if key == "win_rate":
            bits.append(f"{label} {f:.1%}")
        elif key in ("ep_ante_mean",):
            bits.append(f"{label} {f:.2f}")
        else:
            bits.append(f"{label} {int(f):,}")
    return ", ".join(bits)


def status_lines(store: Store, now: float | None = None, limit: int = 20) -> list[str]:
    now = now or time.time()
    lines = ["WORKERS"]
    workers = [k for k in store.list("workers/") if k.endswith(".json")]
    if not workers:
        lines.append("  (none has reported yet)")
    for key in workers:
        w = get_json(store, key) or {}
        age = now - float(w.get("updated_at", 0))
        online = "online" if age < 180 else f"offline (last seen {fmt_age(age)} ago)"
        lines.append(f"  {w.get('worker', key)}: {online}; {w.get('mode', '?')}")
        if w.get("gpu"):
            lines.append(f"    {w['gpu']}")
    lines.append("JOBS")
    ids = list_job_ids(store)[-limit:]
    if not ids:
        lines.append("  (none)")
    for job_id in ids:
        s = job_summary(store, job_id)
        st, req = s["state"], s["requests"]
        state = st.get("state", "?")
        flags = []
        if req.get("cancel") and state not in J.FINAL:
            flags.append("cancel requested")
        elif req.get("paused") and state not in J.FINAL and state != J.PAUSED:
            flags.append("pause requested")
        if state == J.PAUSED and st.get("pause_reason"):
            flags.append(str(st["pause_reason"]))
        extra = f" [{'; '.join(flags)}]" if flags else ""
        prog = progress_text(st.get("progress"))
        age = fmt_age(now - float(st.get("updated_at", now)))
        lines.append(f"  {job_id}  {state}{extra}  {prog}  ({age} ago)".rstrip())
        if state == J.FAILED and st.get("message"):
            lines.append("    " + st["message"].splitlines()[0])
    return lines


def fetch(store: Store, job_id: str, dest: Path) -> list[Path]:
    prefix = J.files_prefix(job_id)
    got = []
    for key in store.list(prefix):
        rel = J.safe_relpath(key[len(prefix) :])
        target = dest / rel
        if store.download_file(key, target):
            got.append(target)
    return got


def dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, default=str)
