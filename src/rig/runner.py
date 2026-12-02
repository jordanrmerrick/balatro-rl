"""One job on the training machine: its folder, environment and process.

Folder ``<rig home>/jobs/<id>/``:

* ``work/``: the repository at the job's commit, plus its inputs and outputs
  (the job's working directory, so ``runs/<name>/`` lands here).
* ``job.log``: the job's output, environment setup included.
* ``STOP``: created to ask the job to save and stop (``TRAIN_STOP_FILE``).
* ``uploaded.json``: which output files were sent to the store already.

Python environments are shared between jobs with the same ``uv.lock`` and
extras (``<rig home>/envs/<hash>/``), so torch is installed once.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import jobs as J
from .code import fetch_code
from .store import Store

IS_WINDOWS = sys.platform == "win32"
LOG_UPLOAD_LIMIT = 4 * 1024 * 1024  # bytes of log sent to the store (the tail)


def find_uv() -> str:
    found = shutil.which("uv")
    if found:
        return found
    for cand in (
        Path.home() / ".local" / "bin" / ("uv.exe" if IS_WINDOWS else "uv"),
        Path.home() / ".cargo" / "bin" / ("uv.exe" if IS_WINDOWS else "uv"),
    ):
        if cand.exists():
            return str(cand)
    raise FileNotFoundError("uv not found: install it from https://docs.astral.sh/uv/")


def env_python(env_dir: Path) -> Path:
    return env_dir / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def last_csv_row(path: Path) -> dict[str, str] | None:
    """The header and last line of a CSV, read without loading all of it."""
    try:
        with open(path, "rb") as f:
            header = f.readline().decode(errors="replace")
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 65536))
            tail = f.read().decode(errors="replace").splitlines()
    except FileNotFoundError:
        return None
    lines = [ln for ln in tail if ln.strip()]
    if not header.strip() or len(lines) < 1 or lines[-1] == header.strip():
        return None
    rows = list(csv.DictReader(io.StringIO(header + lines[-1] + "\n")))
    return rows[0] if rows else None


def _priority_flags(priority: str) -> int:
    if not IS_WINDOWS:
        return 0
    return {
        "normal": 0,
        "below_normal": subprocess.BELOW_NORMAL_PRIORITY_CLASS,
        "idle": subprocess.IDLE_PRIORITY_CLASS,
    }.get(priority, 0)


def _nice(priority: str) -> int:
    return {"normal": 0, "below_normal": 10, "idle": 19}.get(priority, 0)


def process_tree(pid: int) -> list[Any]:
    import psutil

    try:
        root = psutil.Process(pid)
        return [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return []


class JobRun:
    def __init__(
        self,
        spec: J.JobSpec,
        home: Path,
        store: Store,
        *,
        token: str = "",
        priority: str = "below_normal",
    ):
        self.spec = spec
        self.home = Path(home)
        self.store = store
        self.token = token
        self.priority = priority
        self.dir = self.home / "jobs" / spec.id
        self.work = self.dir / "work"
        self.log_path = self.dir / "job.log"
        self.stop_file = self.dir / "STOP"
        self.proc: subprocess.Popen | None = None
        self.log_handle = None
        self.stop_requested_at: float | None = None
        self.killed = False
        self.frozen = False
        self._uploaded_path = self.dir / "uploaded.json"
        self._log_sent = -1

    # ------------------------------------------------------------- preparation
    def log(self, msg: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"[rig {stamp}] {msg}\n")

    def env_dir(self) -> Path:
        h = hashlib.sha256()
        h.update((self.work / "uv.lock").read_bytes() if (self.work / "uv.lock").exists() else b"")
        h.update(",".join(sorted(self.spec.extras)).encode())
        h.update(sys.platform.encode())
        return self.home / "envs" / h.hexdigest()[:16]

    def prepare(self) -> None:
        """Code, inputs and Python environment; safe to call again."""
        self.dir.mkdir(parents=True, exist_ok=True)
        if not self.work.exists():
            self.log(f"fetching {self.spec.repo} at {self.spec.commit[:12]}")
            fetch_code(
                self.spec.repo,
                self.spec.commit,
                self.work,
                self.home / "cache" / "code",
                token=self.token,
            )
        blob_cache = self.home / "cache" / "blobs"
        for rel, sha in self.spec.inputs.items():
            dest = self.work / J.safe_relpath(rel)
            if dest.exists():
                continue
            cached = blob_cache / sha
            if not cached.exists():
                self.log(f"downloading input {rel}")
                if not self.store.download_file(J.blob_key(sha), cached):
                    raise FileNotFoundError(f"input {rel}: blob {sha[:12]} is not in the store")
                if sha256_file(cached) != sha:
                    cached.unlink()
                    raise ValueError(f"input {rel}: content does not match its hash")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cached, dest)
        env_dir = self.env_dir()
        cmd = [find_uv(), "sync", "--frozen", "--no-dev", "--no-install-project"]
        for extra in self.spec.extras:
            cmd += ["--extra", extra]
        self.log(f"python environment {env_dir.name}: {' '.join(cmd[1:])}")
        env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(env_dir)}
        env.pop("VIRTUAL_ENV", None)
        with open(self.log_path, "ab") as out:
            subprocess.run(
                cmd,
                cwd=self.work,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                check=True,
                creationflags=_no_window(),
            )

    # ------------------------------------------------------------------ process
    def start(self) -> None:
        self.stop_file.unlink(missing_ok=True)
        self.stop_requested_at, self.killed, self.frozen = None, False, False
        python = env_python(self.env_dir())
        cmd = [str(python), *self.spec.command[1:]]
        env = {
            **os.environ,
            **self.spec.env,
            J.STOP_FILE_ENV: str(self.stop_file),
            "PYTHONPATH": str(self.work / "src"),
            "PYTHONUNBUFFERED": "1",
        }
        env.pop("VIRTUAL_ENV", None)
        self.log("starting: " + " ".join(self.spec.command))
        self.log_handle = open(self.log_path, "ab")  # noqa: SIM115 -- open while the job runs
        kwargs: dict[str, Any] = {}
        if IS_WINDOWS:
            kwargs["creationflags"] = (
                subprocess.CREATE_NEW_PROCESS_GROUP | _no_window() | _priority_flags(self.priority)
            )
        else:
            kwargs["start_new_session"] = True
        self.proc = subprocess.Popen(
            cmd,
            cwd=self.work,
            env=env,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            **kwargs,
        )
        self._write_pid()
        if not IS_WINDOWS and _nice(self.priority):
            try:
                os.setpriority(os.PRIO_PROCESS, self.proc.pid, _nice(self.priority))
            except OSError:
                pass

    def _write_pid(self) -> None:
        assert self.proc is not None
        try:
            import psutil

            created = psutil.Process(self.proc.pid).create_time()
        except Exception:  # noqa: BLE001 -- gone already, or no psutil
            created = None
        (self.dir / "pid.json").write_text(json.dumps({"pid": self.proc.pid, "created": created}))

    def kill_orphan(self) -> bool:
        """Kill this job's process left over from an agent that died (same PID
        and start time as recorded), so it never runs twice. True if killed."""
        try:
            rec = json.loads((self.dir / "pid.json").read_text())
            import psutil

            proc = psutil.Process(rec["pid"])
            if rec.get("created") is None or abs(proc.create_time() - rec["created"]) > 1:
                return False
        except Exception:  # noqa: BLE001 -- no record, no such process, or no psutil
            return False
        for p in reversed(process_tree(proc.pid)):
            with contextlib.suppress(Exception):
                p.kill()
        self.log("killed a copy of this job left running by a previous agent")
        return True

    def poll(self) -> int | None:
        if self.proc is None:
            return None
        rc = self.proc.poll()
        if rc is not None and self.log_handle is not None:
            self.log_handle.close()
            self.log_handle = None
        return rc

    def request_stop(self, now: float) -> None:
        if self.frozen:
            self.unfreeze()
        if self.stop_requested_at is None:
            self.stop_file.write_text(f"stop requested at {time.ctime(now)}\n")
            self.stop_requested_at = now
            self.log("stop requested: the job saves after its current update")

    def kill(self) -> None:
        """Kill the job and every process it started."""
        if self.proc is None or self.proc.poll() is not None:
            return
        self.killed = True
        self.log("killing the job")
        try:
            procs = process_tree(self.proc.pid)
        except ImportError:
            procs = []
        if procs:
            for p in reversed(procs):
                with contextlib.suppress(Exception):  # already gone
                    p.kill()
        elif IS_WINDOWS:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(self.proc.pid)],
                capture_output=True,
                check=False,
                creationflags=_no_window(),
            )
        else:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass

    def freeze(self) -> None:
        if self.proc is None or self.proc.poll() is not None or self.frozen:
            return
        for p in process_tree(self.proc.pid):
            with contextlib.suppress(Exception):
                p.suspend()
        self.frozen = True
        self.log("frozen")

    def unfreeze(self) -> None:
        if self.proc is None or not self.frozen:
            return
        for p in process_tree(self.proc.pid):
            with contextlib.suppress(Exception):
                p.resume()
        self.frozen = False
        self.log("unfrozen")

    # ------------------------------------------------------------------ syncing
    def _uploaded(self) -> dict[str, list[int]]:
        try:
            return json.loads(self._uploaded_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def output_files(self) -> list[tuple[str, Path]]:
        seen: dict[str, Path] = {}
        for pattern in self.spec.outputs:
            for p in sorted(self.work.glob(pattern)):
                if p.is_file() and not p.name.endswith((".tmp", ".part")):
                    seen[p.relative_to(self.work).as_posix()] = p
        return sorted(seen.items())

    def sync_outputs(self) -> list[str]:
        """Upload output files that changed since the last upload."""
        done = self._uploaded()
        sent = []
        for rel, path in self.output_files():
            try:
                st = path.stat()
            except FileNotFoundError:
                continue
            sig = [st.st_size, st.st_mtime_ns]
            if done.get(rel) == sig:
                continue
            self.store.upload_file(J.files_prefix(self.spec.id) + rel, path)
            done[rel] = sig
            sent.append(rel)
        if sent:
            self._uploaded_path.write_text(json.dumps(done, indent=1))
        return sent

    def sync_log(self) -> None:
        try:
            size = self.log_path.stat().st_size
        except FileNotFoundError:
            return
        if size == self._log_sent:
            return
        with open(self.log_path, "rb") as f:
            if size > LOG_UPLOAD_LIMIT:
                f.seek(size - LOG_UPLOAD_LIMIT)
            data = f.read()
        self.store.put_bytes(J.log_key(self.spec.id), data)
        self._log_sent = size

    def progress(self) -> dict[str, str] | None:
        return last_csv_row(self.work / self.spec.progress) if self.spec.progress else None

    def log_tail(self, lines: int = 20) -> str:
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - 16384))
                return "\n".join(f.read().decode(errors="replace").splitlines()[-lines:])
        except FileNotFoundError:
            return ""


def _no_window() -> int:
    return subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0
