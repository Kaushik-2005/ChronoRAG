"""Build an isolated synthetic Git fixture. Never modify the user's repository."""

import json
import os
import subprocess
from pathlib import Path

from chronorag.errors import ContractError


def create(directory: Path) -> Path:
    directory = directory.resolve()
    if directory.exists():
        raise ContractError("fixture destination must not exist")
    directory.mkdir(parents=True)
    repository = directory / "repository"
    repository.mkdir()
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    environment.update(
        GIT_AUTHOR_NAME="CodeAtlas Fixture",
        GIT_AUTHOR_EMAIL="fixture@example.invalid",
        GIT_COMMITTER_NAME="CodeAtlas Fixture",
        GIT_COMMITTER_EMAIL="fixture@example.invalid",
        GIT_AUTHOR_DATE="2020-01-01T00:00:00Z",
        GIT_COMMITTER_DATE="2020-01-01T00:00:00Z",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
    )

    def command(*args: str, data: bytes | None = None) -> str:
        result = subprocess.run(
            ["git", "-C", str(repository), *args],
            input=data,
            capture_output=True,
            env=environment,
            timeout=10,
            check=True,
        )
        return result.stdout.decode().strip()

    command("init", "--quiet", "--object-format=sha1")
    files = {
        "gateway.py": "import redis_store\n\ndef lookup():\n    return redis_store.read()\n",
        "redis_store.py": "def read():\n    return 'redis'\n",
        "hydra_store.py": "def read():\n    return 'hydra'\n",
        "issue.txt": (
            "Issue 1: Replace the cache backend to support graph retrieval. See Decision 1.\n"
        ),
        "pull.txt": (
            "Pull request 1 implements Decision 1 by changing gateway.py to import hydra_store.\n"
        ),
        "decision.txt": (
            "Decision 1: Use HydraDB for graph retrieval. Preserve source provenance.\n"
        ),
    }
    revisions = []
    parent = None
    for index, date in enumerate(("2020-01-01T00:00:00Z", "2024-01-01T00:00:00Z")):
        if index:
            files["gateway.py"] = (
                "import hydra_store\n\ndef lookup():\n    return hydra_store.read()\n"
            )
        entries = []
        for path, content in sorted(files.items()):
            blob = command("hash-object", "-w", "--stdin", data=content.encode())
            entries.append(f"100644 blob {blob}\t{path}\n")
        tree = command("mktree", data="".join(entries).encode())
        environment.update(GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
        commit = command(
            "commit-tree",
            tree,
            *(["-p", parent] if parent else []),
            data=f"Snapshot {index + 1}\n".encode(),
        )
        revisions.append({"commit": commit, "valid_from": date})
        parent = commit
    manifest = {
        "schema_version": 1,
        "repository": "repository",
        "repository_id": "synthetic-codeatlas",
        "paths": sorted(files),
        "revisions": revisions,
        "declarations": [
            {
                "source": "decision.txt",
                "subject": "decision:1",
                "predicate": "EXPLAINS",
                "object": "gateway.py",
            },
            {
                "source": "issue.txt",
                "subject": "issue:1",
                "predicate": "TRACKS",
                "object": "decision:1",
            },
            {
                "source": "pull.txt",
                "subject": "pull:1",
                "predicate": "IMPLEMENTS",
                "object": "decision:1",
            },
        ],
    }
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path
