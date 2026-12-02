"""The S3 store against moto's fake S3 (no network)."""

import pytest

pytest.importorskip("boto3")
moto = pytest.importorskip("moto")

from rig.store import S3Store, create_json, get_json, make_store, put_json


@pytest.fixture
def s3(monkeypatch):
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(k, "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with moto.mock_aws():
        store = S3Store("bucket", prefix="rig", region="us-east-1")
        store.client.create_bucket(Bucket="bucket")
        yield store


def test_get_put_list_delete(s3):
    assert s3.get_bytes("jobs/a/job.json") is None
    put_json(s3, "jobs/a/job.json", {"x": 1})
    put_json(s3, "jobs/b/job.json", {"x": 2})
    s3.put_bytes("workers/pc.json", b"{}")
    assert get_json(s3, "jobs/a/job.json") == {"x": 1}
    assert s3.list("jobs/") == ["jobs/a/job.json", "jobs/b/job.json"]
    keys = s3.client.list_objects_v2(Bucket="bucket")["Contents"]
    assert all(k["Key"].startswith("rig/") for k in keys)  # everything under the prefix
    s3.delete("jobs/a/job.json")
    assert s3.list("jobs/") == ["jobs/b/job.json"]


def test_create_is_exclusive(s3):
    assert create_json(s3, "jobs/a/claim.json", {"worker": "x"})
    assert not create_json(s3, "jobs/a/claim.json", {"worker": "y"})
    assert get_json(s3, "jobs/a/claim.json") == {"worker": "x"}


def test_files(s3, tmp_path):
    src = tmp_path / "ckpt.pt"
    src.write_bytes(b"\0" * 100_000)
    s3.upload_file("jobs/a/files/runs/x/latest.pt", src)
    out = tmp_path / "out" / "latest.pt"
    assert s3.download_file("jobs/a/files/runs/x/latest.pt", out)
    assert out.read_bytes() == src.read_bytes()
    assert not s3.download_file("jobs/a/files/missing.pt", tmp_path / "missing.pt")
    assert not (tmp_path / "missing.pt").exists()


def test_make_store_builds_s3(s3):
    store = make_store({"type": "s3", "bucket": "bucket", "prefix": "rig", "region": "us-east-1"})
    assert isinstance(store, S3Store) and store.prefix == "rig/"
    with pytest.raises(ValueError):
        make_store({"type": "ftp"})
