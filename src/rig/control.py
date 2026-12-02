"""Local control of the agent on the training machine.

The tray icon and ``rig agent pause|resume|accept|freeze`` write
``control.json`` in the rig home; the agent reads it every couple of seconds
and writes what it is doing to ``status.json`` next to it. Nothing listens on
the network: local control is files only, and it always wins over requests
from the store.

* ``accepting``: take new jobs from the queue when idle.
* ``paused``: run nothing; a running job saves and stops (it resumes later).
* ``frozen``: suspend the running job's processes at once, without saving.
  They keep their memory; unfreezing continues exactly where they were.
* ``quit``: the agent saves and stops its job, then exits (``rig agent stop``,
  used by the installer before an update). Cleared when the agent starts.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .store import _atomic_write


@dataclass
class Control:
    accepting: bool = True
    paused: bool = False
    frozen: bool = False
    quit: bool = False
    updated_at: float = 0.0
    by: str = ""


def control_file(home: Path) -> Path:
    return Path(home) / "control.json"


def status_file(home: Path) -> Path:
    return Path(home) / "status.json"


def read_control(home: Path) -> Control:
    try:
        raw = json.loads(control_file(home).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return Control()
    known = Control.__dataclass_fields__
    return Control(**{k: v for k, v in raw.items() if k in known})


def update_control(home: Path, by: str, **changes: bool) -> Control:
    c = read_control(home)
    for k, v in changes.items():
        if k not in ("accepting", "paused", "frozen", "quit"):
            raise KeyError(k)
        setattr(c, k, bool(v))
    if changes.get("paused") is False:
        c.frozen = False  # resuming also unfreezes
    c.updated_at, c.by = time.time(), by
    _atomic_write(control_file(home), json.dumps(asdict(c), indent=1).encode())
    return c


def read_status(home: Path) -> dict[str, Any]:
    try:
        return json.loads(status_file(home).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write_status(home: Path, status: dict[str, Any]) -> None:
    _atomic_write(status_file(home), json.dumps(status, indent=1, default=str).encode())
