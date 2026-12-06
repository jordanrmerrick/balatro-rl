"""Training hours: when the agent may run jobs, and putting the PC to sleep outside them.

``[agent.schedule]`` in the config:

* ``hours = "09:00-20:00"``: local time; ``""`` means any time. A window may
  cross midnight (``"22:00-06:00"``).
* ``days = ["mon", "tue", ...]``: the days a window starts on; empty means
  every day.
* ``sleep_outside = true``: when the window ends and the job has stopped, put
  the PC to sleep, but only once nobody has touched the keyboard or mouse for
  ``idle_minutes`` and no game is running. Once per evening: wake it yourself
  and it stays awake.
* ``wake_at_start = true``: with ``sleep_outside``, a Windows wake timer (a
  scheduled task) wakes the PC at the start time.

The Windows parts (idle time, sleep, wake task) do nothing elsewhere.
"""

from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass, field

DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
WAKE_TASK = "Balatro rig wake"


@dataclass
class Schedule:
    hours: str = ""
    days: list[str] = field(default_factory=list)
    sleep_outside: bool = False
    idle_minutes: float = 15.0
    wake_at_start: bool = True

    def __post_init__(self):
        self.window = parse_hours(self.hours)
        bad = [d for d in self.days if d.lower()[:3] not in DAYS]
        if bad:
            raise ValueError(f"schedule days: unknown {bad} (use mon, tue, ... sun)")
        self.day_set = {DAYS.index(d.lower()[:3]) for d in self.days}

    @property
    def start(self) -> str:
        return self.hours.split("-")[0].strip() if self.window else ""

    def allows(self, t: time.struct_time) -> bool:
        """Whether jobs may run at local time ``t``."""
        if self.window is None:
            return True
        lo, hi = self.window
        m = t.tm_hour * 60 + t.tm_min
        day, yesterday = t.tm_wday, (t.tm_wday - 1) % 7
        ok_day = lambda d: not self.day_set or d in self.day_set
        if lo < hi:
            return ok_day(day) and lo <= m < hi
        return (m >= lo and ok_day(day)) or (m < hi and ok_day(yesterday))


def parse_hours(text: str) -> tuple[int, int] | None:
    """``"09:00-20:00"`` -> minutes since midnight (540, 1200); ``""`` -> None."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        a, b = (part.strip() for part in text.split("-"))
        lo, hi = (int(x.split(":")[0]) * 60 + int(x.split(":")[1]) for x in (a, b))
    except (ValueError, IndexError):
        raise ValueError(f"schedule hours must look like '09:00-20:00', got {text!r}") from None
    if not (0 <= lo < 1440 and 0 <= hi <= 1440) or lo == hi:
        raise ValueError(f"schedule hours out of range: {text!r}")
    return lo, hi


# ------------------------------------------------------------------ Windows
def _no_window() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def user_idle_seconds() -> float | None:
    """Seconds since the last keyboard or mouse input (Windows), else None."""
    if sys.platform != "win32":
        return None
    import ctypes

    class LastInput(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

    info = LastInput()
    info.cbSize = ctypes.sizeof(info)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        return None
    ticks = ctypes.windll.kernel32.GetTickCount() & 0xFFFFFFFF
    return ((ticks - info.dwTime) & 0xFFFFFFFF) / 1000.0


def sleep_pc() -> None:
    """Put Windows to sleep, with wake timers allowed (for the morning wake)."""
    if sys.platform != "win32":
        return
    import ctypes

    ctypes.windll.powrprof.SetSuspendState(False, False, False)


def ensure_wake_task(start: str) -> str:
    """Create or update a daily scheduled task that wakes the PC at ``start``
    (local ``HH:MM``), and allow wake timers in the current power plan.
    Returns what happened, for the agent's log."""
    if sys.platform != "win32":
        return "not Windows: no wake task"
    script = (
        "$a = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument '/c exit'; "
        f"$t = New-ScheduledTaskTrigger -Daily -At '{start}'; "
        "$s = New-ScheduledTaskSettingsSet -WakeToRun -AllowStartIfOnBatteries "
        "-DontStopIfGoingOnBatteries; "
        f"Register-ScheduledTask -TaskName '{WAKE_TASK}' -Action $a -Trigger $t -Settings $s "
        "-Force | Out-Null"
    )
    out = []
    for cmd in (
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        ["powercfg", "/setacvalueindex", "SCHEME_CURRENT", "SUB_SLEEP", "RTCWAKE", "1"],
        ["powercfg", "/setactive", "SCHEME_CURRENT"],
    ):
        try:
            r = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
                creationflags=_no_window(),
            )
            out.append(f"{cmd[0]}: {'ok' if r.returncode == 0 else r.stderr.strip()[:200]}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            out.append(f"{cmd[0]}: {exc}")
    return f"wake task at {start}: " + "; ".join(out)
