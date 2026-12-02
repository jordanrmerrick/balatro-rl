"""Getting a job's code: the repository at one commit, as plain files.

GitHub repositories come as a tarball (no git needed on the training machine);
public ones need no token. A local git directory (tests) is exported with
``git archive``. Tarballs are cached by commit.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path


def is_local_repo(repo: str) -> bool:
    p = Path(repo)
    return p.is_absolute() and (p / ".git").exists()


def _github_tarball(repo: str, commit: str, token: str) -> bytes:
    if token:
        url = f"https://api.github.com/repos/{repo}/tarball/{commit}"
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    else:
        url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
        headers = {}
    req = urllib.request.Request(url, headers={"User-Agent": "balatro-rig", **headers})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def _extract(data: bytes, dest: Path, strip_top: bool) -> None:
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        members = []
        for m in tar.getmembers():
            if m.name in ("pax_global_header",) or m.type == tarfile.XGLTYPE:
                continue
            if strip_top:
                parts = m.name.split("/", 1)
                if len(parts) < 2 or not parts[1]:
                    continue
                m.name = parts[1]
            members.append(m)
        tar.extractall(dest, members=members, filter="data")


def fetch_code(repo: str, commit: str, dest: Path, cache_dir: Path, token: str = "") -> None:
    """Fill ``dest`` (which must not exist yet) with ``repo`` at ``commit``."""
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    tmp = dest.with_name(dest.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        if is_local_repo(repo):
            data = subprocess.run(
                ["git", "-C", repo, "archive", "--format=tar", commit],
                check=True,
                capture_output=True,
            ).stdout
            _extract(data, tmp, strip_top=False)
        else:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cached = cache_dir / f"{repo.replace('/', '__')}__{commit}.tar.gz"
            if not cached.exists():
                part = cached.with_suffix(".part")
                part.write_bytes(_github_tarball(repo, commit, token))
                part.replace(cached)
            _extract(cached.read_bytes(), tmp, strip_top=True)
        tmp.replace(dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
