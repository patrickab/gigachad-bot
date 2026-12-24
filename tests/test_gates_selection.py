"""Which steps and tests factory/gates.sh selects for a change, read from its dry run, and how it judges flaky tests.

Runs in a committed copy of this working tree, so the import graph and the selected test files are the real ones.
"""

from collections.abc import Callable, Iterator
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from tests.shell import REPOSITORY, environment_with

STEPS = "lint|types|python|frontend|genai-host|packages|openapi|desktop"
STEP_OUTPUT = re.compile(rf"^-- ({STEPS})\n(.*?)(?=^-- [a-z-]+$|^all passed)", re.M | re.S)
BROAD_SUITE_FILES = 40


def git(directory: Path, *arguments: str) -> str:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    return subprocess.run(["git", *identity, *arguments], cwd=directory, text=True, capture_output=True, check=True).stdout


@pytest.fixture(scope="module")
def repository_copy(tmp_path_factory: pytest.TempPathFactory) -> Path:
    copy = tmp_path_factory.mktemp("gates") / "repository"
    for name in git(REPOSITORY, "ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0"):
        source = REPOSITORY / name
        if name and source.is_file():
            (copy / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(source, copy / name)
    git(copy, "init", "-q", "-b", "master")
    git(copy, "add", "-A")
    git(copy, "commit", "-q", "-m", "base")
    (copy / "node_modules").symlink_to(REPOSITORY / "node_modules")
    (copy / ".venv").symlink_to(sys.prefix)
    return copy


def gates_result(repository: Path, *arguments: str, **variables: str) -> subprocess.CompletedProcess[str]:
    """A finished run with an empty home: no secrets, so no database."""
    home = repository.parent / "home"
    home.mkdir(exist_ok=True)
    environment = environment_with(home, HOME=str(home), FACTORY_SLOT_HELD="1", **variables)
    command = ["bash", "factory/gates.sh", *arguments]
    return subprocess.run(command, cwd=repository, env=environment, text=True, capture_output=True, check=False)


def run_gates(repository: Path, *arguments: str) -> str:
    """The output of a passing run."""
    run = gates_result(repository, *arguments)
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout


@pytest.fixture
def selected_steps(repository_copy: Path) -> Iterator[Callable[..., dict[str, str]]]:
    """`selected_steps(path, *arguments)`: the commands per step for a change of file *path*."""

    def select(path: str, *arguments: str) -> dict[str, str]:
        with (repository_copy / path).open("a") as changed_file:
            changed_file.write("\n")
        return dict(STEP_OUTPUT.findall(run_gates(repository_copy, "--dry-run", *arguments)))

    yield select
    git(repository_copy, "checkout", "-q", ".")
    git(repository_copy, "clean", "-fdq")


def pytest_files(python_step: str) -> set[str]:
    return set(re.findall(r"tests/\S+\.py", python_step))


def test_a_changed_module_runs_the_tests_that_import_it_or_read_the_sources(selected_steps) -> None:
    selected = pytest_files(selected_steps("src/lib/git_diff.py", "--affected")["python"])

    reading_the_sources = {"tests/test_engine_choice.py", "tests/test_desktop_origin.py", "tests/test_jupyter.py"}
    assert {"tests/test_git_diff.py"} | reading_the_sources <= selected
    assert "tests/test_text_merge.py" not in selected
    assert len(selected) < BROAD_SUITE_FILES


@pytest.mark.parametrize("path", ["tests/conftest.py", "pyproject.toml", "db/schema/0001_postgres_storage.sql"])
def test_a_change_the_import_graph_cannot_judge_runs_every_python_test(selected_steps, path) -> None:
    python_step = selected_steps(path, "--affected")["python"]

    assert "-m pytest" in python_step
    assert pytest_files(python_step) == set()


def test_a_test_helper_is_never_handed_to_pytest(selected_steps) -> None:
    selected = pytest_files(selected_steps("tests/fakes.py", "--affected")["python"])

    assert selected
    assert all(Path(path).name.startswith("test_") for path in selected)


def test_affected_checks_types_and_openapi_but_neither_lint_nor_a_size(selected_steps) -> None:
    steps = selected_steps("packages/agent-factory/README.md", "--affected")

    assert "openapi:generate" in steps["openapi"]
    assert "tsc" in steps["types"]
    assert steps["packages"].count("bun run types") == len(list((REPOSITORY / "packages").glob("*/package.json")))
    assert "lint" not in steps
    assert not re.search(r"readme-size|bun run gates", steps["packages"])


@pytest.mark.parametrize(
    ("changed", "steps"),
    [
        (["src/lib/git_diff.py", "tests/fakes.py"], set()),
        (["src/lib/git_diff.py", "tests/test_gates_selection.py", "tests/test_deleted.py"], {"python"}),
        (["packages/agent-factory/src/task/gates.test.ts"], {"packages"}),
        (["packages/agent-factory/src/scenarios/scenarios-wave.test.ts"], set()),
    ],
)
def test_a_wave_task_runs_only_the_test_files_it_changed(repository_copy, tmp_path, changed, steps) -> None:
    changed_list = tmp_path / "changed"
    changed_list.write_text("".join(f"{path}\n" for path in changed))
    run = gates_result(repository_copy, "--affected", "--reuse", "--dry-run", FACTORY_OWN_TESTS="1", FACTORY_CHANGED=str(changed_list))
    assert run.returncode == 0, run.stdout + run.stderr
    selected = dict(STEP_OUTPUT.findall(run.stdout))
    assert set(selected) == steps
    if "python" in steps:
        assert pytest_files(selected["python"]) == {"tests/test_gates_selection.py"}


def test_affected_builds_the_desktop_app_for_a_changed_platform_module(selected_steps) -> None:
    steps = selected_steps("src/frontend/lib/platform/desktop.ts", "--affected")

    assert "desktop" in steps


def test_a_package_imported_by_name_runs_the_tests_of_its_users(selected_steps) -> None:
    steps = selected_steps("packages/harness-bridge/src/contract.ts", "--affected")

    assert "engine.test.ts" in steps["genai-host"]


def test_a_package_runs_the_test_files_on_disk(repository_copy, selected_steps) -> None:
    """An untracked test file runs, a deleted one is not handed to bun."""
    (repository_copy / "packages/harness-bridge/test/places/merge.test.ts").unlink()

    steps = selected_steps("packages/harness-bridge/test/places/new.test.ts", "--affected")

    assert "./test/places/new.test.ts" in steps["packages"]
    assert "./test/places/merge.test.ts" not in steps["packages"]


def test_a_change_of_no_known_part_checks_every_package(selected_steps) -> None:
    assert "packages/memory-store" in selected_steps("pyproject.toml", "--changed")["packages"]


@pytest.mark.parametrize(
    ("fixed_path", "is_reused"),
    [("src/frontend/lib/domain/edgeRouting.ts", True), ("src/lib/text_merge.py", False), ("factory/gates.sh", False)],
)
def test_a_pass_is_reused_until_a_file_the_step_reads_changes(repository_copy, selected_steps, fixed_path, is_reused) -> None:
    """A named test, the only step quick enough to really run; the dry run records no pass."""
    run_gates(repository_copy, "--reuse", "tests/test_text_merge.py")

    after_fix = selected_steps(fixed_path, "--reuse", "tests/test_text_merge.py")["python"]
    whole_step = selected_steps(fixed_path, "--reuse", "python")["python"]

    assert ("skipped" in after_fix) == is_reused
    assert "-m pytest" in whole_step


# An error between tests, which bun's --retry does not repeat, in the first run only.
FLAKY_TEST = """
import { test } from "bun:test";
import { existsSync, writeFileSync } from "node:fs";
const marker = `${import.meta.dir}/has-run`;
if (!existsSync(marker)) {
  writeFileSync(marker, "");
  throw new Error("first run");
}
test("passes", () => {});
"""
FAILING_TEST = 'import { test } from "bun:test";\ntest("fails", () => { throw new Error("always"); });\n'
EXITING_TEST = 'import { test } from "bun:test";\ntest("exits", () => process.exit(1));\n'


@pytest.fixture
def sample_package(repository_copy: Path) -> Iterator[Path]:
    """A package whose a.test.ts is flaky."""
    package = repository_copy / "packages/sample"
    package.mkdir()
    (package / "package.json").write_text('{"scripts": {\n"test": "bun test"\n}}')
    (package / "a.test.ts").write_text(FLAKY_TEST)
    yield package
    shutil.rmtree(package)


def test_a_package_test_file_that_passes_alone_is_flaky(repository_copy, sample_package) -> None:
    output = run_gates(repository_copy, "packages/sample:test")

    assert re.search(r"^flaky: .*packages/sample/a\.test\.ts$", output, re.M)


def test_a_package_test_file_that_fails_again_is_all_the_rerun_line_names(repository_copy, sample_package) -> None:
    (sample_package / "b.test.ts").write_text(FAILING_TEST)

    run = gates_result(repository_copy, "packages/sample:test")

    assert run.returncode == 1
    assert run.stderr.splitlines()[-1] == "rerun: factory/gates.sh packages/sample/b.test.ts"


def test_a_flaky_file_does_not_hide_a_run_that_broke_off(repository_copy, sample_package) -> None:
    (sample_package / "b.test.ts").write_text(EXITING_TEST)

    run = gates_result(repository_copy, "packages/sample:test")

    assert run.returncode == 1
    assert "packages/sample:test" in run.stderr.splitlines()[-1]
