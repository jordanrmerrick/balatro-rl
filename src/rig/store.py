"""The shared store: a key/value space both the submitter and the agent reach.

Keys are ``/``-separated paths such as ``jobs/<id>/job.json``. Two backends:

* :class:`LocalStore`: a directory (tests, or two processes on one machine).
* :class:`S3Store`: any S3-compatible bucket (AWS S3, Cloudflare R2,
  Backblaze B2, MinIO) through ``boto3``.

Every object has one writer (see ``docs/RIG.md``), so the only operation that
needs to be atomic across machines is :meth:`Store.create` (claiming a job).
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Protocol


class Store(Protocol):
    def get_bytes(self, key: str) -> bytes | None: ...
    def put_bytes(self, key: str, data: bytes) -> None: ...
    def create(self, key: str, data: bytes) -> bool: ...
    def list(self, prefix: str) -> list[str]: ...
    def delete(self, key: str) -> None: ...
    def upload_file(self, key: str, path: Path) -> None: ...
    def download_file(self, key: str, path: Path) -> bool: ...


def get_json(store: Store, key: str) -> Any:
    data = store.get_bytes(key)
    return None if data is None else json.loads(data)


def put_json(store: Store, key: str, value: Any) -> None:
    store.put_bytes(key, json.dumps(value, indent=1, sort_keys=True).encode())


def create_json(store: Store, key: str, value: Any) -> bool:
    return store.create(key, json.dumps(value, indent=1, sort_keys=True).encode())


def _check_key(key: str) -> str:
    parts = key.split("/")
    if not key or key.startswith("/") or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"bad store key {key!r}")
    return key


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class LocalStore:
    """A directory: ``key`` is the file ``root/key``."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / _check_key(key)

    def get_bytes(self, key: str) -> bytes | None:
        try:
            return self._path(key).read_bytes()
        except FileNotFoundError:
            return None

    def put_bytes(self, key: str, data: bytes) -> None:
        _atomic_write(self._path(key), data)

    def create(self, key: str, data: bytes) -> bool:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return True

    def list(self, prefix: str) -> list[str]:
        base = self.root / prefix if prefix else self.root
        if not base.exists():
            return []
        out = []
        for p in base.rglob("*"):
            if p.is_file() and not p.name.startswith("."):
                out.append(p.relative_to(self.root).as_posix())
        return sorted(out)

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def upload_file(self, key: str, path: Path) -> None:
        _atomic_write(self._path(key), Path(path).read_bytes())

    def download_file(self, key: str, path: Path) -> bool:
        data = self.get_bytes(key)
        if data is None:
            return False
        _atomic_write(Path(path), data)
        return True


class S3Store:
    """An S3-compatible bucket, optionally under a key prefix."""

    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        endpoint_url: str | None = None,
        region: str | None = None,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
    ):
        import boto3
        from botocore.config import Config

        self.bucket = bucket
        self.prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint_url or None,
            region_name=region or None,
            aws_access_key_id=access_key_id or None,
            aws_secret_access_key=secret_access_key or None,
            config=Config(
                retries={"max_attempts": 5, "mode": "standard"},
                connect_timeout=20,
                read_timeout=120,
            ),
        )
        self._conditional_put = True

    def _k(self, key: str) -> str:
        return self.prefix + _check_key(key)

    @staticmethod
    def _missing(exc: Exception) -> bool:
        code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
        return code in ("NoSuchKey", "404", "NotFound")

    def get_bytes(self, key: str) -> bytes | None:
        try:
            return self.client.get_object(Bucket=self.bucket, Key=self._k(key))["Body"].read()
        except self.client.exceptions.NoSuchKey:
            return None
        except Exception as exc:
            if self._missing(exc):
                return None
            raise

    def put_bytes(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=self._k(key), Body=data)

    def create(self, key: str, data: bytes) -> bool:
        if self._conditional_put:
            try:
                self.client.put_object(
                    Bucket=self.bucket, Key=self._k(key), Body=data, IfNoneMatch="*"
                )
                return True
            except Exception as exc:
                code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
                if code in ("PreconditionFailed", "412", "ConditionalRequestConflict"):
                    return False
                if code not in ("NotImplemented", "501", "InvalidArgument"):
                    raise
                self._conditional_put = False  # the service has no conditional writes
        # Without conditional writes this is check-then-put: fine for one agent.
        if self.get_bytes(key) is not None:
            return False
        self.put_bytes(key, data)
        return True

    def list(self, prefix: str) -> list[str]:
        out = []
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=self.prefix + prefix
        )
        for page in pages:
            for obj in page.get("Contents", []):
                out.append(obj["Key"][len(self.prefix) :])
        return sorted(out)

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=self._k(key))

    def upload_file(self, key: str, path: Path) -> None:
        self.client.upload_file(str(path), self.bucket, self._k(key))

    def download_file(self, key: str, path: Path) -> bool:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.part")
        try:
            self.client.download_file(self.bucket, self._k(key), str(tmp))
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            if self._missing(exc):
                return False
            raise
        os.replace(tmp, path)
        return True


def make_store(cfg: dict[str, Any]) -> Store:
    """Build the store described by a config's ``[store]`` table."""
    kind = cfg.get("type", "local")
    if kind == "local":
        return LocalStore(cfg["path"])
    if kind == "s3":
        return S3Store(
            bucket=cfg["bucket"],
            prefix=cfg.get("prefix", "rig"),
            endpoint_url=cfg.get("endpoint_url"),
            region=cfg.get("region"),
            access_key_id=cfg.get("access_key_id"),
            secret_access_key=cfg.get("secret_access_key"),
        )
    raise ValueError(f"unknown store type {kind!r} (expected 'local' or 's3')")
