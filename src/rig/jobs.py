"""Job specs, job states and the store's key layout.

Store layout (one writer per object):

====================================  =========  ===========================================
key                                   writer     what
====================================  =========  ===========================================
``jobs/<id>/job.json``                submitter  the spec (:class:`JobSpec`), written once
``jobs/<id>/requests.json``           submitter  what the submitter wants: paused, cancelled
``jobs/<id>/claim.json``              agent      created once by the agent that takes the job
``jobs/<id>/state.json``              agent      state, progress, runs (queued at submit)
``jobs/<id>/log.txt``                 agent      the job's output so far
``jobs/<id>/files/<path>``            agent      output files, by path in the job's folder
``blobs/<sha256>``                    submitter  input files, by content hash
``workers/<name>.json``               agent      heartbeat: mode, current job, GPU
====================================  =========  ===========================================
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Any

QUEUED, PREPARING, RUNNING, PAUSING, PAUSED = "queued", "preparing", "running", "pausing", "paused"
SUCCEEDED, FAILED, CANCELLED = "succeeded", "failed", "cancelled"
ACTIVE = frozenset({PREPARING, RUNNING, PAUSING})
FINAL = frozenset({SUCCEEDED, FAILED, CANCELLED})

# Exit code of a job that stopped on request and can resume (scripts/train_rl.py).
EXIT_STOPPED = 75
STOP_FILE_ENV = "TRAIN_STOP_FILE"

_SCRIPT = re.compile(r"^scripts/[A-Za-z0-9_][A-Za-z0-9_./-]*\.py$")
_ENV_KEY = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_RESERVED_ENV = frozenset(
    {"PATH", "PYTHONPATH", "PYTHONHOME", STOP_FILE_ENV, "VIRTUAL_ENV", "SYSTEMROOT", "COMSPEC"}
)
_SHA = re.compile(r"^[0-9a-f]{40}$")
_BLOB = re.compile(r"^[0-9a-f]{64}$")
_NAME = re.compile(r"[^a-z0-9_-]+")


def job_key(job_id: str) -> str:
    return f"jobs/{job_id}/job.json"


def state_key(job_id: str) -> str:
    return f"jobs/{job_id}/state.json"


def requests_key(job_id: str) -> str:
    return f"jobs/{job_id}/requests.json"


def claim_key(job_id: str) -> str:
    return f"jobs/{job_id}/claim.json"


def log_key(job_id: str) -> str:
    return f"jobs/{job_id}/log.txt"


def files_prefix(job_id: str) -> str:
    return f"jobs/{job_id}/files/"


def blob_key(sha256: str) -> str:
    return f"blobs/{sha256}"


def worker_key(name: str) -> str:
    return f"workers/{name}.json"


def new_job_id(name: str, now: float | None = None) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now or time.time()))
    slug = _NAME.sub("-", name.lower()).strip("-")[:40] or "job"
    return f"{stamp}-{slug}"


def safe_relpath(path: str) -> str:
    """A relative ``/`` path inside the job folder (no ``..``, drive or ``\\``)."""
    p = PurePosixPath(path)
    if (
        not path
        or "\\" in path
        or ":" in path
        or p.is_absolute()
        or any(part in ("", ".", "..") for part in p.parts)
    ):
        raise ValueError(f"not a safe relative path: {path!r}")
    return p.as_posix()


@dataclass
class JobSpec:
    """What to run. ``command`` is ``["python", "scripts/<x>.py", *args]``: the
    agent runs that script from ``repo`` at ``commit`` with the job's own
    Python environment, in a fresh copy of the code."""

    id: str
    repo: str  # "owner/name" on GitHub (a local git directory in tests)
    commit: str  # full 40-character SHA
    command: list[str]
    inputs: dict[str, str] = field(default_factory=dict)  # path -> sha256 of a blob
    outputs: list[str] = field(default_factory=list)  # glob patterns, relative paths
    progress: str | None = None  # a CSV whose last row is reported as progress
    env: dict[str, str] = field(default_factory=dict)
    extras: list[str] = field(default_factory=lambda: ["rl"])  # uv extras to install
    priority: int = 0  # higher runs first
    note: str = ""
    created_at: float = field(default_factory=time.time)
    submitted_by: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> JobSpec:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def validate(spec: JobSpec, allowed_repos: list[str] | None = None) -> None:
    """Raise ``ValueError`` unless the spec is something an agent may run."""
    if not spec.id or _NAME.sub("", spec.id.replace("-", "")) != spec.id.replace("-", ""):
        raise ValueError(f"bad job id {spec.id!r}")
    if allowed_repos is not None and spec.repo not in allowed_repos:
        raise ValueError(f"repository {spec.repo!r} is not in this agent's allowed_repos")
    if not _SHA.match(spec.commit):
        raise ValueError(f"commit must be a full 40-character SHA, got {spec.commit!r}")
    cmd = spec.command
    if len(cmd) < 2 or cmd[0] != "python" or not _SCRIPT.match(cmd[1]) or ".." in cmd[1]:
        raise ValueError("command must be ['python', 'scripts/<name>.py', ...]")
    if not all(isinstance(a, str) for a in cmd):
        raise ValueError("command arguments must be strings")
    for path, sha in spec.inputs.items():
        safe_relpath(path)
        if not _BLOB.match(sha):
            raise ValueError(f"input {path!r}: bad sha256 {sha!r}")
    for pattern in spec.outputs:
        safe_relpath(pattern.replace("*", "x").replace("?", "x"))
    if spec.progress is not None:
        safe_relpath(spec.progress)
    for k, v in spec.env.items():
        if not _ENV_KEY.match(k) or k in _RESERVED_ENV or k.startswith("UV_"):
            raise ValueError(f"environment variable {k!r} may not be set by a job")
        if not isinstance(v, str):
            raise TypeError(f"environment variable {k!r} must be a string")
    for extra in spec.extras:
        if not re.match(r"^[a-z0-9][a-z0-9_-]*$", extra):
            raise ValueError(f"bad extra {extra!r}")
