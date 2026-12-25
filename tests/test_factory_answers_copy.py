"""scripts/sync-factory-answers.sh: the frontend's copies of what packages/agent-factory publishes.

Runs a copy of the script in a small checkout whose package is a stand-in.
"""

from pathlib import Path
import shutil
import subprocess

import pytest

from tests.shell import REPOSITORY

SCRIPT = "scripts/sync-factory-answers.sh"
PACKAGE = "packages/agent-factory/src"
COPIES = "src/frontend/lib/factory-answers"
SOURCES = {
    f"{PACKAGE}/answers.ts": "export type Answer = string;\n",
    f"{PACKAGE}/answer-samples.ts": 'export const SAMPLE = "answer";\n',
    f"{PACKAGE}/detail-text.ts": 'export const HEADING = "detail";\n',
    f"{PACKAGE}/cli.ts": 'console.log(JSON.stringify({ "tasks.list": {} }));\n',
}


def sync(checkout: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", SCRIPT, *arguments], cwd=checkout, text=True, capture_output=True, check=False)


def files_of(checkout: Path) -> dict[Path, str]:
    return {path: path.read_text() for path in checkout.rglob("*") if path.is_file()}


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A checkout with fresh copies."""
    for name, content in SOURCES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(content)
    (tmp_path / COPIES).mkdir(parents=True)
    (tmp_path / SCRIPT).parent.mkdir()
    shutil.copy(REPOSITORY / SCRIPT, tmp_path / SCRIPT)
    written = sync(tmp_path)
    assert written.returncode == 0, written.stderr
    return tmp_path


def test_fresh_copies_pass_the_check(checkout) -> None:
    check = sync(checkout, "--check")

    assert check.returncode == 0, check.stdout + check.stderr


@pytest.mark.parametrize(
    ("changed", "stale_copy"),
    [
        (f"{PACKAGE}/answers.ts", "answers.ts"),
        (f"{PACKAGE}/answer-samples.ts", "answer-samples.ts"),
        (f"{PACKAGE}/detail-text.ts", "detail-text.ts"),
        (f"{PACKAGE}/cli.ts", "actions.json"),
        (f"{COPIES}/answers.ts", "answers.ts"),
        (f"{COPIES}/actions.json", "actions.json"),
        (f"{PACKAGE}/cli.ts", "action-names.ts"),
        (f"{COPIES}/action-names.ts", "action-names.ts"),
    ],
)
def test_the_check_names_a_stale_copy_and_writes_nothing_until_a_sync_repairs_it(checkout, changed, stale_copy) -> None:
    if changed.endswith("cli.ts"):
        (checkout / changed).write_text('console.log(JSON.stringify({ "tasks.get": {} }));\n')
    else:
        with (checkout / changed).open("a") as changed_file:
            changed_file.write("\n")
    files_before = files_of(checkout)

    check = sync(checkout, "--check")

    assert check.returncode == 1
    assert f"{COPIES}/{stale_copy} is stale" in check.stdout
    assert files_of(checkout) == files_before

    assert sync(checkout).returncode == 0
    assert sync(checkout, "--check").returncode == 0
