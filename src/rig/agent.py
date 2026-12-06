"""The agent on the training machine: takes jobs, runs one at a time, pauses.

Each :meth:`Agent.tick` (every ~2 s):

1. Reads local control (``control.json``: accepting, paused, frozen) and the
   auto-pause checks (a Steam game or a listed program running).
2. Manages the running job: freezes or unfreezes it, asks it to save and stop
   when it should pause (local, auto or remote), kills it if it doesn't stop
   in time, records how it ended.
3. When idle and allowed to run, resumes its own paused job or claims the next
   queued one (highest priority, then oldest) if ``accepting`` is on.
4. Uploads logs, progress and outputs, and a heartbeat for ``rig status``.

Local control always wins: the store can pause, resume or cancel a job, but
cannot make the machine run anything while it is paused or not accepting.
"""

from __future__ import annotations

import contextlib
import sys
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import __version__
from . import jobs as J
from .config import AgentConfig
from .control import read_control, read_status, update_control, write_status
from .runner import JobRun
from .schedule import ensure_wake_task, sleep_pc, user_idle_seconds
from .store import Store, create_json, get_json, put_json

Detector = Callable[[], str | None]


def steam_game_running() -> str | None:
    """``"Steam game <app id>"`` while Steam reports a running game (Windows)."""
    if sys.platform != "win32":
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
            app, _ = winreg.QueryValueEx(key, "RunningAppID")
    except OSError:
        return None
    return f"Steam game {app}" if app else None


def process_detector(names: list[str]) -> Detector:
    wanted = {n.lower() for n in names}

    def detect() -> str | None:
        import psutil

        for p in psutil.process_iter(["name"]):
            name = (p.info.get("name") or "").lower()
            if name in wanted:
                return f"{name} running"
        return None

    return detect


def default_detectors(cfg: AgentConfig) -> list[Detector]:
    out: list[Detector] = []
    if cfg.auto_pause.steam_games:
        out.append(steam_game_running)
    if cfg.auto_pause.processes:
        out.append(process_detector(cfg.auto_pause.processes))
    return out


def keep_awake(on: bool) -> None:
    """Keep Windows from sleeping while a job runs (the display may still turn
    off). Applies to the calling thread until it is called again."""
    if sys.platform != "win32":
        return
    import ctypes

    es_continuous, es_system_required = 0x80000000, 0x00000001
    flags = es_continuous | (es_system_required if on else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def gpu_summary() -> str:
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if not exe:
        return ""
    try:
        out = subprocess.run(
            [
                exe,
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""
    parts = [p.strip() for p in out.splitlines()[0].split(",")] if out else []
    if len(parts) == 4:
        return f"{parts[0]}: {parts[1]}% busy, {parts[2]}/{parts[3]} MiB"
    return out


class Agent:
    def __init__(
        self,
        cfg: AgentConfig,
        store: Store,
        home: Path,
        *,
        detectors: list[Detector] | None = None,
        clock: Callable[[], float] = time.time,
        gpu: Callable[[], str] = gpu_summary,
        awake: Callable[[bool], None] = keep_awake,
        idle: Callable[[], float | None] = user_idle_seconds,
        sleeper: Callable[[], None] = sleep_pc,
        wake_task: Callable[[str], str] = ensure_wake_task,
    ):
        self.cfg, self.store, self.home, self.clock = cfg, store, Path(home), clock
        self.detectors = default_detectors(cfg) if detectors is None else detectors
        self.gpu = gpu
        self.awake = awake
        self._awake = False
        self.idle, self.sleeper, self.wake_task = idle, sleeper, wake_task
        self.off_hours = False  # outside the schedule's hours
        self._slept = False  # already put the PC to sleep this off period
        self._wake_task_set = False
        self.home.mkdir(parents=True, exist_ok=True)
        self.current: JobRun | None = None
        self.state: dict[str, Any] = {}
        self.why_stop: str | None = None  # why the running job is being stopped
        self.prep_thread: threading.Thread | None = None
        self.prep_error: str | None = None
        self.auto_reason: str | None = None  # auto-pause in force
        self.quiet_since: float | None = None
        self._final: set[str] = set()
        self._last = {"poll": -1e18, "heartbeat": -1e18, "log": -1e18, "sync": -1e18}
        self._gpu_text = ""
        self.mode = "starting"
        self._recovered = False
        if read_control(self.home).quit:
            update_control(self.home, "agent", quit=False)

    # ------------------------------------------------------------------ helpers
    def _due(self, what: str, every: float, now: float) -> bool:
        if now - self._last[what] >= every:
            self._last[what] = now
            return True
        return False

    def _save_state(self, **changes: Any) -> None:
        assert self.current is not None
        self.state.update(changes, worker=self.cfg.name, updated_at=self.clock())
        put_json(self.store, J.state_key(self.current.spec.id), self.state)

    def _requests(self, job_id: str) -> dict[str, Any]:
        return get_json(self.store, J.requests_key(job_id)) or {}

    def job_ids(self) -> list[str]:
        ids = []
        for key in self.store.list("jobs/"):
            parts = key.split("/")
            if len(parts) == 3 and parts[2] == "job.json":
                ids.append(parts[1])
        return ids

    def recover(self) -> None:
        """After a restart (reboot, crash): jobs this agent was running are
        paused, and any of their processes still alive are killed."""
        for job_id in self.job_ids():
            state = get_json(self.store, J.state_key(job_id)) or {}
            if state.get("worker") == self.cfg.name and state.get("state") in J.ACTIVE:
                spec_raw = get_json(self.store, J.job_key(job_id))
                if spec_raw is not None:
                    JobRun(J.JobSpec.from_json(spec_raw), self.home, self.store).kill_orphan()
                state.update(
                    state=J.PAUSED,
                    pause_reason="interrupted",
                    updated_at=self.clock(),
                    message="the agent restarted while this job was running",
                )
                put_json(self.store, J.state_key(job_id), state)

    # --------------------------------------------------------------------- tick
    def tick(self) -> None:
        now = self.clock()
        if not self._recovered:
            self.recover()
            self._recovered = True
        control = read_control(self.home)
        self._check_auto_pause(now)
        sched = self.cfg.schedule
        self.off_hours = not sched.allows(time.localtime(now))
        if not self.off_hours:
            self._slept = False
        local_pause = control.paused or self.auto_reason is not None or self.off_hours
        if self.current is not None:
            self._manage_current(now, control, local_pause)
        if (
            self.current is None
            and not local_pause
            and self._due("poll", self.cfg.poll_seconds, now)
        ):
            self._start_next(now, control.accepting)
        self._report(now, control)
        self._maybe_sleep(control)

    def _maybe_sleep(self, control) -> None:
        """Outside training hours, with the job stopped: put the PC to sleep
        once nobody has used it for a while (and no game runs)."""
        sched = self.cfg.schedule
        if not (sched.sleep_outside and sched.window):
            return
        if not self._wake_task_set and sched.wake_at_start:
            self._wake_task_set = True
            self._log(self.wake_task(sched.start))
        if not self.off_hours or self._slept or self.current is not None or self.auto_reason:
            return
        idle = self.idle()
        if idle is None or idle < sched.idle_minutes * 60:
            return
        self._slept = True
        self._log(f"outside {sched.hours}: putting the PC to sleep (idle {idle / 60:.0f} min)")
        self.mode = f"asleep until {sched.start}"
        with contextlib.suppress(Exception):
            put_json(
                self.store,
                J.worker_key(self.cfg.name),
                {**read_status(self.home), "mode": self.mode, "updated_at": self.clock()},
            )
        self.sleeper()

    def _log(self, msg: str) -> None:
        with contextlib.suppress(OSError), (self.home / "agent.log").open("a") as f:
            f.write(f"{time.ctime()} {msg}\n")

    def _check_auto_pause(self, now: float) -> None:
        reason = None
        for detect in self.detectors:
            try:
                reason = detect()
            except Exception:  # noqa: BLE001 -- a broken check must not stop the agent
                reason = None
            if reason:
                break
        if reason:
            self.auto_reason, self.quiet_since = reason, None
        elif self.auto_reason is not None:
            if self.quiet_since is None:
                self.quiet_since = now
            elif now - self.quiet_since >= self.cfg.auto_pause.resume_after_seconds:
                self.auto_reason, self.quiet_since = None, None

    # ---------------------------------------------------------- the current job
    def _manage_current(self, now: float, control, local_pause: bool) -> None:
        run = self.current
        assert run is not None
        job_id = run.spec.id
        if self.prep_thread is not None:
            if self.prep_thread.is_alive():
                return
            self.prep_thread = None
            if self.prep_error is not None:
                self._finish(J.FAILED, message="setup failed: " + self.prep_error)
                return
            if local_pause or self.why_stop:
                self._finish(J.PAUSED, pause_reason=self.why_stop or self._local_reason(control))
                return
            run.start()
            runs = [*self.state.get("runs", []), {"start": now}]
            self._save_state(
                state=J.RUNNING,
                runs=runs,
                message="",
                pause_reason=None,
                started_at=self.state.get("started_at") or now,
            )
            return

        rc = run.poll()
        if rc is None:
            if self._due("poll", self.cfg.poll_seconds, now):
                req = self._requests(job_id)
                if req.get("cancel"):
                    run.kill()
                    rc = run.poll()
                elif req.get("paused") and not self.why_stop:
                    self.why_stop = "remote"
            if rc is None:
                if control.frozen and not local_pause and not self.why_stop:
                    run.freeze()
                elif run.frozen and not control.frozen:
                    run.unfreeze()
                if local_pause and not self.why_stop:
                    self.why_stop = self._local_reason(control)
                if self.why_stop and run.stop_requested_at is None:
                    run.request_stop(now)
                    self._save_state(state=J.PAUSING, pause_reason=self.why_stop)
                elif (
                    run.stop_requested_at is not None
                    and now - run.stop_requested_at > self.cfg.pause_timeout_seconds
                ):
                    run.kill()
                    rc = run.poll()
        if rc is None:
            self._sync(now)
            return
        self._ended(rc)

    def _local_reason(self, control) -> str:
        if self.auto_reason:
            return f"auto: {self.auto_reason}"
        if self.off_hours and not control.paused:
            return f"schedule: outside {self.cfg.schedule.hours}"
        return "local"

    def _ended(self, rc: int) -> None:
        run = self.current
        assert run is not None
        req = self._requests(run.spec.id)
        runs = list(self.state.get("runs", []))
        if runs:
            runs[-1].update(end=self.clock(), exit_code=rc)
        self.state["runs"] = runs
        if req.get("cancel"):
            self._finish(J.CANCELLED, message="cancelled")
        elif rc == 0:
            self._finish(J.SUCCEEDED, finished_at=self.clock(), message="")
        elif rc == J.EXIT_STOPPED or (run.stop_requested_at is not None and run.killed):
            note = (
                " (killed after the stop timeout; resumes from its last save)" if run.killed else ""
            )
            self._finish(J.PAUSED, pause_reason=self.why_stop or "job", message="paused" + note)
        else:
            self._finish(
                J.FAILED, finished_at=self.clock(), message=f"exit code {rc}\n{run.log_tail()}"
            )

    def _finish(self, state: str, **changes: Any) -> None:
        run = self.current
        assert run is not None
        try:
            run.sync_outputs()
            run.sync_log()
        except Exception as exc:  # noqa: BLE001 -- record the state even if an upload fails
            run.log(f"upload failed: {exc}")
        progress = run.progress()
        if progress is not None:
            changes["progress"] = progress
        if state == J.PAUSED:
            changes.setdefault("message", "paused")
        self._save_state(state=state, **changes)
        if state in J.FINAL:
            self._final.add(run.spec.id)
        run.log(f"job {state}")
        self.current, self.why_stop = None, None
        self._last["heartbeat"] = -1e18  # report the change on this tick

    def _sync(self, now: float) -> None:
        run = self.current
        assert run is not None
        if self._due("log", self.cfg.log_sync_seconds, now):
            try:
                run.sync_log()
                progress = run.progress()
                if progress is not None and progress != self.state.get("progress"):
                    self._save_state(progress=progress)
            except Exception as exc:  # noqa: BLE001 -- the store may be briefly unreachable
                run.log(f"log upload failed: {exc}")
        if self._due("sync", self.cfg.sync_seconds, now):
            try:
                run.sync_outputs()
            except Exception as exc:  # noqa: BLE001
                run.log(f"output upload failed: {exc}")

    # ------------------------------------------------------------- next job
    def _candidates(self, accepting: bool) -> tuple[list, list]:
        mine, queued = [], []
        for job_id in self.job_ids():
            if job_id in self._final:
                continue
            state = get_json(self.store, J.state_key(job_id)) or {"state": J.QUEUED}
            s = state.get("state")
            if s in J.FINAL:
                self._final.add(job_id)
                continue
            spec_raw = get_json(self.store, J.job_key(job_id))
            if spec_raw is None:
                continue
            spec = J.JobSpec.from_json(spec_raw)
            req = self._requests(job_id)
            entry = (-spec.priority, spec.created_at, job_id, spec, state, req)
            if state.get("worker") == self.cfg.name and s == J.PAUSED:
                if req.get("cancel"):
                    mine.insert(0, entry)  # mark it cancelled first
                elif not req.get("paused"):
                    mine.append(entry)
            elif s == J.QUEUED and "worker" not in state:
                if req.get("cancel"):
                    queued.insert(0, entry)  # mark it cancelled; that runs nothing
                elif accepting and not req.get("paused"):
                    queued.append(entry)

        def order(e):
            return (not e[5].get("cancel"), *e[:3])

        return sorted(mine, key=order), sorted(queued, key=order)

    def _start_next(self, now: float, accepting: bool) -> None:
        mine, queued = self._candidates(accepting)
        for _p, _c, job_id, spec, state, req in [*mine, *queued]:
            if state.get("worker") != self.cfg.name and not self._claim(job_id, now):
                continue
            self.current = JobRun(
                spec,
                self.home,
                self.store,
                token=self.cfg.github_token,
                priority=self.cfg.job_priority,
            )
            self.state = dict(state)
            if req.get("cancel"):
                self._finish(J.CANCELLED, message="cancelled before it ran")
                continue
            try:
                J.validate(spec, self.cfg.allowed_repos)
            except ValueError as exc:
                self._finish(J.FAILED, message=f"refused: {exc}")
                continue
            self.why_stop = None
            self._save_state(state=J.PREPARING, message="setting up code and environment")
            self.prep_error = None
            self.prep_thread = threading.Thread(target=self._prepare, daemon=True)
            self.prep_thread.start()
            return

    def _claim(self, job_id: str, now: float) -> bool:
        if create_json(self.store, J.claim_key(job_id), {"worker": self.cfg.name, "at": now}):
            return True
        claim = get_json(self.store, J.claim_key(job_id)) or {}
        return claim.get("worker") == self.cfg.name

    def _prepare(self) -> None:
        assert self.current is not None
        try:
            self.current.prepare()
        except Exception as exc:  # noqa: BLE001 -- reported as the job's failure
            self.prep_error = f"{exc}"
            self.current.log("setup failed:\n" + traceback.format_exc())

    # ------------------------------------------------------------------ report
    def describe(self, control) -> str:
        run = self.current
        if run is not None:
            name = run.spec.id
            if self.prep_thread is not None:
                return f"setting up {name}"
            if run.frozen:
                return f"frozen: {name}"
            if run.stop_requested_at is not None:
                return f"saving and pausing {name}"
            p = self.state.get("progress") or {}
            bits = []
            if p.get("update"):
                bits.append(f"update {p['update']}")
            if p.get("win_rate") not in (None, "", "nan"):
                try:
                    bits.append(f"win {float(p['win_rate']):.0%}")
                except ValueError:
                    pass
            return f"running {name}" + (f" ({', '.join(bits)})" if bits else "")
        if control.paused:
            return "paused by you"
        if self.auto_reason:
            return f"paused: {self.auto_reason}"
        if self.off_hours:
            return (
                f"outside training hours ({self.cfg.schedule.hours}), back at "
                f"{self.cfg.schedule.start}"
            )
        return "idle, waiting for jobs" if control.accepting else "idle, not accepting new jobs"

    def _report(self, now: float, control) -> None:
        self.mode = self.describe(control)
        training = self.current is not None and not (self.current.frozen and control.frozen)
        available = control.accepting and not control.paused and not self.off_hours
        busy = {
            "while_training": training,
            "while_accepting": training or available,
            "never": False,
        }.get(self.cfg.keep_awake, training)
        if busy != self._awake:
            with contextlib.suppress(Exception):
                self.awake(busy)
            self._awake = busy
        status = {
            "worker": self.cfg.name,
            "version": __version__,
            "mode": self.mode,
            "accepting": control.accepting,
            "paused": control.paused,
            "frozen": control.frozen,
            "auto_pause": self.auto_reason,
            "job": self.current.spec.id if self.current else None,
            "progress": self.state.get("progress") if self.current else None,
            "updated_at": now,
        }
        write_status(self.home, status)
        if self._due("heartbeat", self.cfg.heartbeat_seconds, now):
            self._gpu_text = self.gpu()
            # Offline: keep running and report next time.
            with contextlib.suppress(Exception):
                put_json(self.store, J.worker_key(self.cfg.name), {**status, "gpu": self._gpu_text})

    # -------------------------------------------------------------------- loop
    def shutdown(self, timeout: float | None = None) -> None:
        """Pause the running job (save and stop) before the agent exits."""
        run = self.current
        if run is None:
            if self._awake:
                with contextlib.suppress(Exception):
                    self.awake(False)
                self._awake = False
            return
        if self.prep_thread is not None:
            self.prep_thread.join()
            self.prep_thread = None
            self._finish(J.PAUSED, pause_reason="agent stopped")
            return
        self.why_stop = "agent stopped"
        run.request_stop(self.clock())
        deadline = time.time() + (timeout or self.cfg.pause_timeout_seconds)
        while run.poll() is None and time.time() < deadline:
            time.sleep(1)
        if run.poll() is None:
            run.kill()
        self._ended(run.poll() if run.poll() is not None else -9)

    def run_forever(self, stop: threading.Event, tick_seconds: float = 2.0) -> None:
        while not stop.is_set():
            if read_control(self.home).quit:
                stop.set()
                break
            try:
                self.tick()
            except Exception:  # noqa: BLE001 -- log and keep going (e.g. network down)
                (self.home / "agent.log").open("a").write(
                    time.ctime() + "\n" + traceback.format_exc() + "\n"
                )
            stop.wait(tick_seconds)
        self.shutdown()
