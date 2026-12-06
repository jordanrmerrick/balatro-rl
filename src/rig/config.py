"""Where the rig keeps its config and state, and how the config is read.

* Config file: ``$RIG_CONFIG``, else ``%APPDATA%\\balatro-rig\\config.toml`` on
  Windows and ``~/.config/balatro-rig/config.toml`` elsewhere.
* Agent state (jobs, environments, control file): ``$RIG_HOME``, else
  ``%LOCALAPPDATA%\\balatro-rig`` on Windows and ``~/.local/share/balatro-rig``.
* Store secrets can come from the environment instead of the file:
  ``RIG_S3_ACCESS_KEY_ID`` and ``RIG_S3_SECRET_ACCESS_KEY``.
"""

from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schedule import Schedule

IS_WINDOWS = sys.platform == "win32"


def config_path() -> Path:
    if os.environ.get("RIG_CONFIG"):
        return Path(os.environ["RIG_CONFIG"])
    if IS_WINDOWS:
        return Path(os.environ.get("APPDATA", Path.home())) / "balatro-rig" / "config.toml"
    return Path.home() / ".config" / "balatro-rig" / "config.toml"


def rig_home() -> Path:
    if os.environ.get("RIG_HOME"):
        return Path(os.environ["RIG_HOME"])
    if IS_WINDOWS:
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "balatro-rig"
    return Path.home() / ".local" / "share" / "balatro-rig"


@dataclass
class AutoPause:
    """Pause on its own while the PC is busy with something else."""

    steam_games: bool = True  # while Steam reports a running game
    processes: list[str] = field(default_factory=list)  # e.g. ["eldenring.exe"]
    resume_after_seconds: float = 120.0  # quiet time before the job resumes


@dataclass
class AgentConfig:
    name: str = "rig"
    allowed_repos: list[str] = field(default_factory=lambda: ["jordanrmerrick/balatro-rl"])
    poll_seconds: float = 20.0
    heartbeat_seconds: float = 30.0
    sync_seconds: float = 300.0  # output upload interval while a job runs
    log_sync_seconds: float = 30.0
    pause_timeout_seconds: float = 180.0  # then the job is killed (resumes from its last save)
    job_priority: str = "below_normal"  # "normal" | "below_normal" | "idle"
    # Keep Windows from sleeping: "while_accepting" (whenever the agent runs with
    # "Accept new jobs" on, or a job runs), "while_training" (only while a job
    # runs) or "never". The screen can still turn off.
    keep_awake: str = "while_accepting"
    github_token: str = ""  # only needed for private repositories
    auto_pause: AutoPause = field(default_factory=AutoPause)
    schedule: Schedule = field(default_factory=Schedule)


@dataclass
class Config:
    store: dict[str, Any]
    agent: AgentConfig
    submit: dict[str, Any]
    path: Path | None = None


def load_config(path: Path | None = None) -> Config:
    path = path or config_path()
    if not path.exists():
        raise SystemExit(f"no rig config at {path}; see docs/RIG.md (or set RIG_CONFIG)")
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return parse_config(raw, path)


def parse_config(raw: dict[str, Any], path: Path | None = None) -> Config:
    store = dict(raw.get("store", {}))
    if store.get("type") == "s3":
        store.setdefault("access_key_id", os.environ.get("RIG_S3_ACCESS_KEY_ID"))
        store.setdefault("secret_access_key", os.environ.get("RIG_S3_SECRET_ACCESS_KEY"))
    a = dict(raw.get("agent", {}))
    auto = AutoPause(**a.pop("auto_pause", {}))
    schedule = Schedule(**a.pop("schedule", {}))
    agent = AgentConfig(**a, auto_pause=auto, schedule=schedule)
    return Config(store=store, agent=agent, submit=dict(raw.get("submit", {})), path=path)
