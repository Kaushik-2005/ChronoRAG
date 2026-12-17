"""Audit distribution contents or smoke-test an installed wheel. Standard library only."""

import argparse
import hashlib
import importlib.metadata
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

FIXTURE_SHA256 = "561ea9b6c0483aa2183fbeb4e8a6e4f2cbb519a5b5d1e23dcfdb9e754d071b8a"


def allowed(name: str, wheel: bool) -> bool:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        return False
    if wheel:
        if re.fullmatch(
            r"chronorag-[0-9.]+\.dist-info/(METADATA|WHEEL|entry_points.txt|RECORD)", name
        ):
            return True
    else:
        parts = name.split("/", 1)
        if len(parts) != 2 or re.fullmatch(r"chronorag-[0-9.]+", parts[0]) is None:
            return False
        name = parts[1]
        if name in {
            ".gitignore",
            "README.md",
            "pyproject.toml",
            "uv.lock",
            "PKG-INFO",
            "experiments/configs/smoke.toml",
            "experiments/configs/answers.toml",
            "experiments/profile_retrieval.py",
            "experiments/fixtures/engineering-v1.json",
            "scripts/release_check.py",
        }:
            return True
        if name.startswith("src/"):
            name = name[4:]
    return (
        name.startswith("chronorag/")
        or name.startswith("apps/codeatlas/")
        or name == "apps/__init__.py"
    ) and (name.endswith(".py") or name == "chronorag/py.typed")


def audit(directory: Path) -> dict[str, object]:
    archives = sorted([*directory.glob("*.whl"), *directory.glob("*.tar.gz")])
    if len(archives) != 2 or sum(p.suffix == ".whl" for p in archives) != 1:
        raise ValueError("require exactly one wheel and one source archive")
    results = []
    for archive in archives:
        if archive.stat().st_size > 67_108_864:
            raise ValueError("release archive exceeds 64 MiB")
        wheel = archive.suffix == ".whl"
        members: dict[str, bytes] = {}
        if wheel:
            with zipfile.ZipFile(archive) as handle:
                for item in handle.infolist():
                    if item.is_dir():
                        continue
                    if item.file_size > 2_097_152 or not allowed(item.filename, True):
                        raise ValueError("unexpected or oversized wheel member: " + item.filename)
                    if item.filename in members:
                        raise ValueError("duplicate archive member")
                    members[item.filename] = handle.read(item)
        else:
            with tarfile.open(archive) as handle:
                for entry in handle:
                    if entry.isdir():
                        continue
                    if (
                        not entry.isfile()
                        or entry.size > 2_097_152
                        or not allowed(entry.name, False)
                    ):
                        raise ValueError("unexpected or oversized source member: " + entry.name)
                    content = handle.extractfile(entry)
                    if content is None or entry.name in members:
                        raise ValueError("invalid archive member")
                    members[entry.name] = content.read()
        if not members or len(members) > 512 or sum(map(len, members.values())) > 16_777_216:
            raise ValueError("release contents exceed the allowed size")
        for name, content in members.items():
            if re.search(
                rb"(?:gsk_|ghp_|github_pat_)[A-Za-z0-9_]{20,}|"
                rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
                content,
            ):
                raise ValueError("credential-like content in release member: " + name)
            if (
                name.endswith("experiments/fixtures/engineering-v1.json")
                and hashlib.sha256(content).hexdigest() != FIXTURE_SHA256
            ):
                raise ValueError("release benchmark fixture differs from its approved fingerprint")
        suffix = "chronorag/py.typed"
        if not any(name.endswith(suffix) for name in members):
            raise ValueError("missing typed package marker")
        results.append(
            {
                "file": archive.name,
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "members": len(members),
            }
        )
    return {"schema_version": 1, "audit": "passed", "artifacts": results}


def smoke() -> dict[str, object]:
    import chronorag
    from apps.codeatlas.application import load_manifest
    from apps.codeatlas.extraction import relations
    from apps.codeatlas.fixture import create
    from chronorag.contracts.budgets import ExecutionBudget
    from chronorag.contracts.models import Query

    root = Path(chronorag.__file__).resolve()
    if not root.is_relative_to(Path(sys.prefix).resolve()):
        raise ValueError("smoke requires a wheel installed in a clean virtual environment")
    for module in ("chronorag.cli", "apps.codeatlas"):
        result = subprocess.run(
            [sys.executable, "-I", "-m", module, "--help"], capture_output=True, timeout=30
        )
        if result.returncode or b"usage:" not in result.stdout:
            raise ValueError("installed CLI help failed")
    invalid = subprocess.run(
        [sys.executable, "-I", "-m", "chronorag.cli", "retrieve", " ", "--collection", "demo"],
        capture_output=True,
        timeout=30,
    )
    if (
        invalid.returncode != 2
        or invalid.stdout
        or json.loads(invalid.stderr)["code"] != "invalid_input"
    ):
        raise ValueError("installed CLI error contract failed")
    Query("smoke", "demo", "source", budget=ExecutionBudget())
    with tempfile.TemporaryDirectory() as temporary:
        manifest = load_manifest(create(Path(temporary) / "fixture"))
        if len(manifest.revisions) != 2 or not relations("a.py", "import b\n", {"a.py", "b.py"}):
            raise ValueError("installed CodeAtlas fixture/static extraction failed")
    return {
        "schema_version": 1,
        "smoke": "passed",
        "version": importlib.metadata.version("chronorag"),
        "python": sys.version.split()[0],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--artifacts", type=Path)
    group.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(json.dumps(smoke() if args.smoke else audit(args.artifacts), sort_keys=True))
