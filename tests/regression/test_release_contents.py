"""Distribution policy rejects runtime state, unknown members and credentials."""

import importlib.util
import io
import tarfile
import zipfile
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "release_check", Path(__file__).resolve().parents[2] / "scripts/release_check.py"
)
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


def archives(directory, extra=None):
    with zipfile.ZipFile(directory / "chronorag-0.1.0-py3-none-any.whl", "w") as wheel:
        wheel.writestr("chronorag/py.typed", "")
        if extra:
            wheel.writestr(*extra)
    with tarfile.open(directory / "chronorag-0.1.0.tar.gz", "w:gz") as source:
        info = tarfile.TarInfo("chronorag-0.1.0/src/chronorag/py.typed")
        info.size = 0
        source.addfile(info, io.BytesIO(b""))


@pytest.mark.parametrize(
    "name", [".env", "auth-token", "data/private.txt", "../escape.py", "chronorag/sources.sqlite3"]
)
def test_unexpected_release_members_rejected(tmp_path, name):
    archives(tmp_path, (name, "private fixture text"))
    with pytest.raises(ValueError, match="member"):
        CHECK.audit(tmp_path)


def test_credentials_rejected(tmp_path):
    archives(tmp_path, ("chronorag/config.py", "token='gsk_" + "x" * 40 + "'"))
    with pytest.raises(ValueError, match="credential"):
        CHECK.audit(tmp_path)


def test_fixture_drift_rejected(tmp_path):
    archives(tmp_path)
    with tarfile.open(tmp_path / "chronorag-0.1.0.tar.gz", "w:gz") as source:
        info = tarfile.TarInfo("chronorag-0.1.0/experiments/fixtures/engineering-v1.json")
        info.size = 2
        source.addfile(info, io.BytesIO(b"{}"))
    with pytest.raises(ValueError, match="fingerprint"):
        CHECK.audit(tmp_path)


def test_source_symlinks_rejected(tmp_path):
    archives(tmp_path)
    with tarfile.open(tmp_path / "chronorag-0.1.0.tar.gz", "w:gz") as source:
        info = tarfile.TarInfo("chronorag-0.1.0/src/chronorag/py.typed")
        info.type = tarfile.SYMTYPE
        info.linkname = "../../private"
        source.addfile(info)
    with pytest.raises(ValueError, match="source member"):
        CHECK.audit(tmp_path)


def test_archive_allowlist_and_fingerprints(tmp_path):
    archives(tmp_path)
    result = CHECK.audit(tmp_path)
    assert result["audit"] == "passed"
    assert len(result["artifacts"]) == 2
    assert all(len(record["sha256"]) == 64 for record in result["artifacts"])
