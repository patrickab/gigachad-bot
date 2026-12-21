""".githooks/pre-commit against a scratch repository whose API type generator is a fake."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tests.shell import REPOSITORY, fake_command

GENERATED = "src/frontend/lib/client/generated/openapi.ts"
SCHEMA = "src/backend/schema.txt"

# Stands in for openapi-typescript: the "types" are a copy of the backend's schema file.
FAKE_GENERATOR = """
[[ $1 == --check ]] || exit 2
cmp -s ../backend/schema.txt lib/client/generated/openapi.ts && exit 0
echo ' ✘  Generated types are not up-to-date!'
exit 1
"""


def _git(repository: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(repository), *arguments], text=True, capture_output=True, check=False)


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """A repository with the hook active, a fake generator and committed, current types."""
    shutil.copytree(REPOSITORY / ".githooks", tmp_path / ".githooks")
    frontend = tmp_path / "src/frontend"
    (frontend / "node_modules/.bin").mkdir(parents=True)
    fake_command(frontend / "node_modules/.bin", "openapi-typescript", FAKE_GENERATOR)
    (frontend / "package.json").write_text('{"scripts": {"openapi:generate": "node_modules/.bin/openapi-typescript"}}')
    (tmp_path / ".venv/bin").mkdir(parents=True)
    (tmp_path / ".venv/bin/python3").symlink_to(sys.executable)
    (tmp_path / "src/backend").mkdir()
    (tmp_path / SCHEMA).write_text("v1\n")
    (tmp_path / GENERATED).parent.mkdir(parents=True)
    (tmp_path / GENERATED).write_text("v1\n")
    (tmp_path / ".gitignore").write_text("node_modules/\n.venv/\n")
    for command in (
        ["init", "-q"],
        ["config", "user.email", "test@example.com"],
        ["config", "user.name", "test"],
        ["config", "core.hooksPath", ".githooks"],
        ["add", "-A"],
        ["commit", "-qm", "initial"],
    ):
        assert _git(tmp_path, *command).returncode == 0
    return tmp_path


def _commit(repository: Path, *paths: str) -> subprocess.CompletedProcess[str]:
    _git(repository, "add", *paths)
    return _git(repository, "commit", "-qm", "change")


def test_refuses_backend_change_with_stale_types(repository: Path):
    (repository / SCHEMA).write_text("v2\n")

    done = _commit(repository, SCHEMA)

    assert done.returncode != 0
    assert "npm --prefix src/frontend run openapi:generate" in done.stderr
    assert _git(repository, "rev-list", "--count", "HEAD").stdout.strip() == "1"


def test_allows_backend_change_with_current_types(repository: Path):
    (repository / SCHEMA).write_text("v2\n")
    (repository / GENERATED).write_text("v2\n")

    assert _commit(repository, SCHEMA, GENERATED).returncode == 0


def test_skips_commit_outside_schema_sources(repository: Path):
    (repository / GENERATED).write_text("stale\n")
    (repository / "README.md").write_text("docs\n")

    assert _commit(repository, "README.md").returncode == 0


def test_never_blocks_without_node_modules(repository: Path):
    shutil.rmtree(repository / "src/frontend/node_modules")
    (repository / SCHEMA).write_text("v2\n")

    assert _commit(repository, SCHEMA).returncode == 0
