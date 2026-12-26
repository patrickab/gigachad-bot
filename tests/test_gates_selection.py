"""Which steps and tests factory/gates.sh selects for a change, read from its dry run, how it judges flaky tests, which
skipped tests it names, that a run leaves nothing behind, what it takes from the machine file and the main checkout, how
it books cores, the test times a full run records, and that ty and the import rules refuse what they are there for.

Runs in a committed copy of this working tree, so the import graph and the selected test files are the real ones. Only
the TypeScript outside READ_TYPESCRIPT is emptied there: no test may expect an import in it.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

import pytest

from tests.shell import REPOSITORY, environment_with, fake_command
from tests.support.processes import still_running

STEPS = "lint|types|python|frontend|genai-host|packages|openapi|c4|desktop"
STEP_OUTPUT = re.compile(rf"^-- ({STEPS})\n(.*?)(?=^-- [a-z-]+$|^all passed)", re.M | re.S)
# The TypeScript whose imports a test here asks about. Parsing the rest would take most of this file's time.
READ_TYPESCRIPT = ("genai-host/", "packages/machine-settings/")
IMPORT_GRAPH_COMMAND = "packages/memory-store/ts/repo_map/cli.ts"
EMPTY_MODULE = "export {};\n"
ANSWERS_COPY_CHECK = "scripts/sync-factory-answers.sh --check"
BROAD_SUITE_FILES = 40
RUN_START_SECONDS = 120
CLEAN_UP_SECONDS = 30

PYTEST_SAMPLE = "tests/test_skipping.py"
SKIPPING_PYTEST = """
import pytest

@pytest.fixture
def tool() -> None: pytest.skip("no tool")

def test_runs() -> None: pass
def test_first(tool) -> None: pass
@pytest.mark.parametrize("case", ["a - b"])
def test_second(tool, case) -> None: pass
@pytest.mark.skipif(True, reason="no network")
def test_third() -> None: pass
"""


def git(directory: Path, *arguments: str) -> str:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    return subprocess.run(["git", *identity, *arguments], cwd=directory, text=True, capture_output=True, check=True).stdout


@pytest.fixture(scope="module")
def repository_copy(tmp_path_factory: pytest.TempPathFactory) -> Path:
    copy = tmp_path_factory.mktemp("gates") / "repository"
    # No step reads the documentation, half of the repository's files.
    listed_files = ["ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", ".", ":!.docs"]
    for name in git(REPOSITORY, *listed_files).split("\0"):
        source = REPOSITORY / name
        if name and source.is_file():
            (copy / name).parent.mkdir(parents=True, exist_ok=True)
            if source.suffix in {".ts", ".tsx"} and not name.startswith(READ_TYPESCRIPT):
                (copy / name).write_text(EMPTY_MODULE)
            else:
                shutil.copy(source, copy / name)
    (copy / PYTEST_SAMPLE).write_text(SKIPPING_PYTEST)
    git(copy, "init", "-q", "-b", "master")
    git(copy, "add", "-A")
    git(copy, "commit", "-q", "-m", "base")
    (copy / "node_modules").symlink_to(REPOSITORY / "node_modules")
    (copy / ".venv").symlink_to(sys.prefix)
    return copy


def gates_result(repository: Path, *arguments: str, **variables: str) -> subprocess.CompletedProcess[str]:
    """A finished run with an empty home and a Docker without images, so it starts no database.

    The import graph's command is this repository's, as the copy's is emptied. It parses without workers: each costs more
    CPU time to start than it saves here. The number of test workers is given: reading it from the machine file starts
    another bun.
    """
    home = repository.parent / "home"
    home.mkdir(exist_ok=True)
    fake_command(home, "docker", "echo 'No such image' >&2; exit 1")
    bun = f"""
        [[ $1 != {IMPORT_GRAPH_COMMAND} ]] || set -- {REPOSITORY}/"$@"
        REPO_MAP_PARSE_WORKERS=0 exec {shutil.which("bun")} "$@"
    """
    if not (home / "bun").exists():  # `recorded_runners` has one of its own
        fake_command(home, "bun", bun)
    environment = environment_with(home, **{"HOME": str(home), "FACTORY_SLOT_HELD": "1", "FACTORY_TEST_JOBS": "2", **variables})
    command = ["bash", "factory/gates.sh", *arguments]
    return subprocess.run(command, cwd=repository, env=environment, text=True, capture_output=True, check=False)


def run_gates(repository: Path, *arguments: str, **variables: str) -> str:
    """The output of a passing run."""
    run = gates_result(repository, *arguments, **variables)
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout


def run_own_tests(repository: Path, changed_tests: list[str], **variables: str) -> subprocess.CompletedProcess[str]:
    """A finished run as at the merge of a wave's task that changed *changed_tests*: it repeats what fails."""
    changed_list = repository.parent / "changed"
    changed_list.write_text("".join(f"{path}\n" for path in changed_tests))
    return gates_result(repository, "--affected", FACTORY_OWN_TESTS="1", FACTORY_CHANGED=str(changed_list), **variables)


def change_files(repository: Path, *paths: str) -> None:
    for path in paths:
        with (repository / path).open("a") as changed_file:
            changed_file.write("\n")


def undo_changes(repository: Path) -> None:
    git(repository, "checkout", "-q", ".")
    git(repository, "clean", "-fdq")


@pytest.fixture
def selected_steps(repository_copy: Path) -> Iterator[Callable[..., dict[str, str]]]:
    """`selected_steps(path, *arguments)`: the commands per step for a change of file *path*."""

    def select(path: str, *arguments: str) -> dict[str, str]:
        change_files(repository_copy, path)
        return dict(STEP_OUTPUT.findall(run_gates(repository_copy, "--dry-run", *arguments)))

    yield select
    undo_changes(repository_copy)


@pytest.fixture(scope="module")
def steps_of_changes_in_three_parts(repository_copy: Path) -> dict[str, str]:
    """The commands per step for a change of a Python test helper, a package and a platform module of the frontend.

    One run for three facts: each part is judged for itself, and starting the import graph is most of a run's cost.
    """
    paths = ["tests/support/stores.py", "packages/harness-bridge/src/contract.ts", "src/frontend/lib/platform/desktop.ts"]
    change_files(repository_copy, *paths)
    try:
        return dict(STEP_OUTPUT.findall(run_gates(repository_copy, "--dry-run", "--affected")))
    finally:
        undo_changes(repository_copy)


def pytest_files(python_step: str) -> set[str]:
    return set(re.findall(r"(?:src/lib/\w+/)?tests/\S+\.py", python_step))


def every_package() -> list[str]:
    return sorted(str(path.parent.relative_to(REPOSITORY)) for path in REPOSITORY.glob("packages/*/package.json"))


def type_checked_packages(output: str) -> list[str]:
    """The package of every type check in *output*, repeated ones included."""
    return sorted(re.findall(r"^-- (packages/\S+)\nbun run types$", output, re.M))


def test_a_changed_module_runs_the_tests_that_import_it_or_read_the_sources(selected_steps) -> None:
    selected = pytest_files(selected_steps("src/lib/host_files/git_diff.py", "--affected")["python"])

    reading_the_sources = {"tests/test_desktop_origin.py", "tests/test_jupyter.py"}
    assert {"tests/test_git_diff.py"} | reading_the_sources <= selected
    assert "src/lib/foundation/tests/test_text_merge.py" not in selected
    assert len(selected) < BROAD_SUITE_FILES


@pytest.mark.parametrize("path", ["conftest.py", "pyproject.toml", "db/schema/0001_postgres_storage.sql"])
def test_a_change_the_import_graph_cannot_judge_runs_every_python_test(selected_steps, path) -> None:
    python_step = selected_steps(path, "--affected")["python"]

    assert "-m pytest" in python_step
    assert pytest_files(python_step) == set()


PACKAGE_TEST = "src/lib/sample_base/tests/test_leaf.py"
USING_PACKAGE_TEST = "src/lib/sample_user/tests/test_user.py"
UNRELATED_PACKAGE_TEST = "src/lib/sample_other/tests/test_other.py"
JOINING_TEST = "tests/test_sample_join.py"
PYTHON_PACKAGE_FILES = {
    "src/lib/sample_base/__init__.py": "",
    "src/lib/sample_base/pyproject.toml": "",
    "src/lib/sample_base/leaf.py": "LEAF = 1\n",
    PACKAGE_TEST: "from lib.sample_base import leaf\ndef test_leaf(): assert leaf.LEAF\n",
    "src/lib/sample_user/__init__.py": "",
    "src/lib/sample_user/user.py": "from lib.sample_base.leaf import LEAF\n",
    USING_PACKAGE_TEST: "import lib.sample_user.user\n",
    "src/lib/sample_other/__init__.py": "",
    "src/lib/sample_other/other.py": "OTHER = 1\n",
    UNRELATED_PACKAGE_TEST: "from lib.sample_other.other import OTHER\n",
    JOINING_TEST: "from lib.sample_base.leaf import LEAF\n",
}


@pytest.fixture
def python_packages(repository_copy: Path) -> Iterator[None]:
    """Three packages in folders of src/lib with tests of their own, committed: the import graph judges no untracked file."""
    for name, content in PYTHON_PACKAGE_FILES.items():
        (repository_copy / name).parent.mkdir(parents=True, exist_ok=True)
        (repository_copy / name).write_text(content)
    git(repository_copy, "add", "-A")
    git(repository_copy, "commit", "-q", "-m", "packages")
    yield
    git(repository_copy, "reset", "-q", "--hard", "HEAD~")


def test_a_changed_module_of_a_package_runs_its_tests_and_those_of_its_users(python_packages, selected_steps) -> None:
    selected = pytest_files(selected_steps("src/lib/sample_base/leaf.py", "--affected")["python"])

    assert {PACKAGE_TEST, USING_PACKAGE_TEST, JOINING_TEST} <= selected
    assert UNRELATED_PACKAGE_TEST not in selected
    assert len(selected) < BROAD_SUITE_FILES


@pytest.mark.parametrize(
    ("path", "steps"),
    [
        ("src/lib/sample_base/pyproject.toml", {"lint", "types", "python", "openapi"}),
        (PACKAGE_TEST, {"lint", "python"}),
        ("conftest.py", {"lint", "python"}),
    ],
    ids=["manifest", "test", "root conftest"],
)
def test_a_change_beside_the_modules_of_a_package_reaches_only_python_steps(python_packages, selected_steps, path, steps) -> None:
    selected = selected_steps(path, "--changed")

    assert set(selected) == steps
    assert pytest_files(selected["python"]) == set()
    if "types" in steps:
        assert TY in selected["types"]
        assert "tsc" not in selected["types"]


def test_a_test_file_and_a_node_id_of_a_package_are_run_as_named(repository_copy, python_packages) -> None:
    node_id = f"{PACKAGE_TEST}::test_leaf"

    python_step = dict(STEP_OUTPUT.findall(run_gates(repository_copy, "--dry-run", node_id, UNRELATED_PACKAGE_TEST)))["python"]

    assert {node_id, UNRELATED_PACKAGE_TEST} <= set(python_step.split())
    assert "== python: passed" in run_gates(repository_copy, node_id)


def test_a_wave_task_runs_the_package_test_it_changed(repository_copy, python_packages) -> None:
    run = run_own_tests(repository_copy, ["src/lib/sample_base/leaf.py", PACKAGE_TEST])

    assert run.returncode == 0, run.stdout + run.stderr
    assert "== python: passed" in run.stdout


def test_a_test_helper_is_never_handed_to_pytest(steps_of_changes_in_three_parts) -> None:
    selected = pytest_files(steps_of_changes_in_three_parts["python"])

    assert selected
    assert all(Path(path).name.startswith("test_") for path in selected)


def test_affected_checks_types_and_openapi_but_neither_lint_nor_a_size(selected_steps) -> None:
    steps = selected_steps("packages/agent-factory/README.md", "--affected")

    assert "openapi:generate" in steps["openapi"]
    assert ANSWERS_COPY_CHECK in steps["openapi"]
    assert "tsc" in steps["types"]
    assert type_checked_packages(steps["types"]) == every_package()
    assert type_checked_packages(steps["packages"]) == []
    assert "lint" not in steps
    assert not re.search(r"bun run gates", steps["packages"])


@pytest.mark.parametrize(
    "path", ["packages/agent-factory/src/answers.ts", "src/frontend/lib/factory-answers/actions.json"], ids=["source", "copy"]
)
def test_a_change_of_the_factory_answers_or_their_copy_compares_them(selected_steps, path) -> None:
    steps = selected_steps(path, "--changed", "openapi")

    assert ANSWERS_COPY_CHECK in steps["openapi"]


def test_the_gate_after_a_coders_turn_checks_the_types_of_a_changed_package(selected_steps) -> None:
    steps = selected_steps("packages/agent-factory/src/base/config.ts", "--changed", "lint", "types")

    assert type_checked_packages(steps["types"]) == ["packages/agent-factory"]
    assert "checked: genai-host pi-extensions packages/agent-factory" in steps["types"].splitlines()


def test_a_change_of_harness_bridge_checks_the_frontend_that_compiles_against_it(selected_steps) -> None:
    steps = selected_steps("packages/harness-bridge/src/contract.ts", "--changed", "types")

    checked = next(line for line in steps["types"].splitlines() if line.startswith("checked: "))
    assert "frontend" in checked.split()


def test_a_changed_package_also_has_the_types_of_its_dependents_checked(selected_steps) -> None:
    steps = selected_steps("packages/harness-bridge/src/contract.ts", "--changed", "types", "packages")

    assert type_checked_packages(steps["types"]) == ["packages/agent-factory", "packages/harness-bridge"]
    assert "packages/agent-factory" not in steps["packages"]


@pytest.mark.parametrize(
    "arguments", [[], ["packages"], ["types", "packages/memory-store:types"]], ids=["full", "packages alone", "named twice"]
)
def test_a_run_checks_the_types_of_each_package_once(repository_copy, arguments) -> None:
    output = run_gates(repository_copy, "--dry-run", *arguments)

    assert type_checked_packages(output) == every_package()


def test_a_pass_that_left_the_types_to_the_types_step_does_not_count_without_it(repository_copy, sample_package) -> None:
    (sample_package / "package.json").write_text('{"scripts": {\n"types": "exit 1"\n}}')
    target = "packages/sample:types"

    with_types_step = gates_result(repository_copy, "--changed", "--reuse", "types", target)
    alone = gates_result(repository_copy, "--reuse", target)

    assert "== packages: passed" in with_types_step.stdout
    assert "-- failed: packages/sample:types" in with_types_step.stdout
    assert alone.returncode == 1


def test_the_full_run_leaves_the_factory_scenarios_to_its_release(repository_copy) -> None:
    packages_step = run_gates(repository_copy, "--dry-run", "packages")

    assert "./src/task/gates.test.ts" in packages_step
    assert "src/scenarios/" not in packages_step


@pytest.mark.parametrize(
    ("changed", "steps"),
    [
        (["src/lib/host_files/git_diff.py", "tests/support/stores.py"], set()),
        (["src/lib/host_files/git_diff.py", "tests/test_gates_selection.py", "tests/test_deleted.py"], {"python"}),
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


def test_affected_builds_the_desktop_app_for_a_changed_platform_module(steps_of_changes_in_three_parts) -> None:
    assert "desktop" in steps_of_changes_in_three_parts


def test_a_package_imported_by_name_runs_the_tests_of_its_users(steps_of_changes_in_three_parts) -> None:
    assert "engine.test.ts" in steps_of_changes_in_three_parts["genai-host"]


def test_a_package_runs_the_test_files_on_disk(repository_copy, selected_steps) -> None:
    """An untracked test file runs, a deleted one is not handed to bun."""
    (repository_copy / "packages/harness-bridge/test/places/merge.test.ts").unlink()

    steps = selected_steps("packages/harness-bridge/test/places/new.test.ts", "--affected")

    assert "./test/places/new.test.ts" in steps["packages"]
    assert "./test/places/merge.test.ts" not in steps["packages"]


@pytest.mark.parametrize("mode", ["--changed", "--affected"])
def test_a_change_to_the_diagram_service_checks_its_types_and_runs_its_tests_and_the_python_tests_that_start_it(
    selected_steps, mode
) -> None:
    steps = selected_steps("src/c4/workspace.ts", mode)

    assert "tsc --noEmit -p src/c4" in steps["types"]
    assert "node --test" in steps["c4"]
    assert "-m pytest" in steps["python"]
    assert not {"frontend", "genai-host"} & set(steps)


def test_a_change_of_no_known_part_checks_every_package(selected_steps) -> None:
    assert "packages/memory-store" in selected_steps("pyproject.toml", "--changed")["packages"]


TY = "-m ty check"
IMPORT_RULES = "lint_imports_command()"


# The import graph judges no `__init__.py`, so the --affected runs do not start it.
@pytest.mark.parametrize(
    ("path", "mode"),
    [
        ("src/lib/foundation/text_merge.py", "--changed"),
        ("src/backend/__init__.py", "--affected"),
        ("pyproject.toml", "--changed"),
        ("pyproject.toml", "--affected"),
    ],
)
def test_a_change_of_a_python_source_runs_ty_and_the_import_rules(selected_steps, path, mode) -> None:
    steps = selected_steps(path, mode)

    assert TY in steps["types"]
    assert "".join(steps.values()).count(IMPORT_RULES) == 1
    assert IMPORT_RULES in steps["types"]


@pytest.mark.parametrize(
    ("typescript_paths", "projects"),
    [([], ""), (["src/frontend/lib/domain/edgeRouting.ts"], " frontend"), (["pi-extensions/files.ts"], " pi-extensions")],
    ids=["python alone", "with the frontend", "with an extension"],
)
def test_a_python_change_checks_only_the_typescript_projects_it_also_touches(
    repository_copy, selected_steps, typescript_paths, projects
) -> None:
    change_files(repository_copy, *typescript_paths)

    steps = selected_steps("src/lib/foundation/text_merge.py", "--changed")

    assert {"lint", "types", "python", "openapi"} <= set(steps)
    assert TY in steps["types"]
    assert f"checked: src/lib src/backend{projects}" in steps["types"].splitlines()
    assert ("tsc" in steps["types"]) == bool(projects)


@pytest.mark.parametrize("mode", ["--changed", "--affected"])
def test_a_change_of_the_type_baseline_runs_only_ty(selected_steps, mode) -> None:
    steps = selected_steps("ty-baseline.json", mode)

    assert set(steps) == {"types"}
    ty_command, checked = steps["types"].strip().splitlines()  # so without the import rules
    assert TY in ty_command
    assert checked == "checked: src/lib src/backend"


@pytest.mark.parametrize(
    ("path", "mode"),
    [("src/frontend/lib/domain/edgeRouting.ts", "--changed"), ("packages/agent-factory/README.md", "--affected")],
)
def test_a_change_without_python_runs_neither_ty_nor_the_import_rules(selected_steps, path, mode) -> None:
    steps = selected_steps(path, mode)

    assert "tsc" in steps["types"]
    assert TY not in steps["types"]
    assert IMPORT_RULES not in "".join(steps.values())


def test_a_change_of_the_explorers_units_runs_the_python_tests_that_read_them(selected_steps) -> None:
    steps = selected_steps("packages/memory-store/ts/repo_map/deploy/repo-map-explorer.service", "--changed")

    assert set(steps) == {"packages", "types", "genai-host", "python"}


# More than a summary holds.
MANY_ERRORS = 60


@pytest.fixture
def failing_typescript(repository_copy: Path) -> Iterator[None]:
    """Packages whose TypeScript compiler finds many errors, whatever it checks."""
    root_packages, frontend_packages = repository_copy / "node_modules", repository_copy / "src/frontend/node_modules"
    linked_packages = root_packages.readlink()
    root_packages.unlink()
    for packages in (root_packages, frontend_packages):
        (packages / "typescript-7/bin").mkdir(parents=True)
        errors = f"printf 'lib/x.ts(%s,1): error TS2322: planted\\n' {{1..{MANY_ERRORS}}}; exit 2"
        fake_command(packages / "typescript-7/bin", "tsc", errors)
    yield
    shutil.rmtree(root_packages)
    shutil.rmtree(frontend_packages)
    root_packages.symlink_to(linked_packages)


def test_a_failed_types_step_names_python_and_typescript_errors(repository_copy, failing_typescript) -> None:
    module = repository_copy / "src/lib/foundation/text_merge.py"
    first_call = len(module.read_text().splitlines()) + 2
    with module.open("a") as source:
        source.write("def _planted(argument: str) -> None: ...\n" + "_planted()\n" * MANY_ERRORS)

    change_files(repository_copy, "src/frontend/lib/domain/edgeRouting.ts")

    run = gates_result(repository_copy, "--changed", "types")
    undo_changes(repository_copy)

    assert run.returncode == 1
    assert f"src/lib/foundation/text_merge.py:{first_call}:1: error[missing-argument]" in run.stdout
    assert "lib/x.ts(1,1): error TS2322" in run.stdout


def test_a_failed_types_step_names_the_imports_that_break_a_rule(repository_copy) -> None:
    """`disk_files` imports `foundation.text_merge`: the import back closes a cycle, and their packages do not allow it."""
    with (repository_copy / "src/lib/foundation/text_merge.py").open("a") as source:
        source.write("from backend.sync import planted\nfrom lib.host_files.disk_files import planted\n")

    run = gates_result(repository_copy, "--changed", "types")
    undo_changes(repository_copy)

    assert run.returncode == 1
    assert "backend may import lib, never the reverse BROKEN" in run.stdout
    assert "- lib.foundation.text_merge -> backend.sync (l." in run.stdout
    assert "no import cycles BROKEN" in run.stdout
    assert "- .foundation -> .host_files (1 import)" in run.stdout
    assert "packages of src/lib BROKEN" in run.stdout
    assert "- lib.foundation.text_merge -> lib.host_files.disk_files (l." in run.stdout


def test_a_change_to_the_machine_settings_runs_the_python_tests_that_read_them(repository_copy, selected_steps) -> None:
    changed = selected_steps("packages/machine-settings/src/reader.ts", "--changed")
    affected = selected_steps("packages/machine-settings/src/reader.ts", "--affected")

    assert "-m pytest" in changed["python"]
    assert "packages/machine-settings" in changed["packages"]
    assert "tests/test_gates_selection.py" in pytest_files(affected["python"])
    assert "./test/machineSettings.test.ts" in affected["packages"]


@pytest.mark.parametrize("mode", ["--changed", "--affected"])
def test_a_change_to_the_machine_settings_script_runs_every_python_and_package_test(selected_steps, mode) -> None:
    steps = selected_steps("scripts/machine-settings.sh", mode)

    assert "-m pytest" in steps["python"]
    assert pytest_files(steps["python"]) == set()
    assert "./test/machineSettings.test.ts" in steps["packages"]


@pytest.fixture(scope="module")
def passed_run(repository_copy: Path) -> str:
    """The output of the run that recorded PYTEST_SAMPLE's pass on the committed files. A named test is the only step
    quick enough to really run."""
    return run_gates(repository_copy, "--reuse", PYTEST_SAMPLE)


@pytest.mark.parametrize(
    ("fixed_path", "is_reused"),
    [
        ("src/desktop/build.rs", True),
        ("src/lib/foundation/text_merge.py", False),
        ("factory/gates.sh", False),
        # Read by the Python tests that run the factory's CLI or select from the whole tree.
        ("packages/agent-factory/src/cli.ts", False),
        ("src/frontend/lib/domain/edgeRouting.ts", False),
    ],
)
def test_a_pass_is_reused_until_a_file_the_step_reads_changes(selected_steps, passed_run, fixed_path, is_reused) -> None:
    after_fix = selected_steps(fixed_path, "--reuse", PYTEST_SAMPLE)["python"]

    assert ("passed on these files before" in after_fix) == is_reused


def test_a_pass_does_not_count_for_other_installed_python_packages(repository_copy, passed_run, tmp_path) -> None:
    """The main checkout's packages follow uv.lock only after the landing."""
    package = tmp_path / "newer-1.0.dist-info"
    package.mkdir()
    (package / "METADATA").write_text("Metadata-Version: 2.1\nName: newer\nVersion: 1.0\n")
    environment = repository_copy / ".venv"
    installed = environment.readlink()
    environment.unlink()
    (environment / "bin").mkdir(parents=True)
    python = environment / "bin/python3"
    python.write_text(f'#!/bin/sh\nPYTHONPATH="{tmp_path}:$PYTHONPATH" exec {installed}/bin/python3 "$@"\n')
    python.chmod(0o755)
    try:
        output = run_gates(repository_copy, "--dry-run", "--reuse", PYTEST_SAMPLE)
    finally:
        shutil.rmtree(environment)
        environment.symlink_to(installed)

    assert "passed on these files before" not in output


@pytest.mark.parametrize(
    "reason",
    [
        "POSTGRES_TEST_DATABASE_URL is required for Postgres-backed tests",
        "the packages of the C4 service (node_modules/@likec4) are missing",
    ],
)
def test_a_pass_without_a_service_its_tests_need_is_not_reused(repository_copy, reason) -> None:
    sample = "tests/test_needs_service.py"
    (repository_copy / sample).write_text(f'import pytest\n\ndef test_service() -> None: pytest.skip("{reason}")\n')
    try:
        run_gates(repository_copy, "--reuse", sample)
        output = run_gates(repository_copy, "--dry-run", "--reuse", sample)
    finally:
        undo_changes(repository_copy)

    assert "passed on these files before" not in output


def test_a_pass_does_not_count_for_another_node_version(repository_copy, passed_run) -> None:
    home = repository_copy.parent / "home"
    fake_command(home, "node", "echo v0.0.1")
    try:
        output = run_gates(repository_copy, "--dry-run", "--reuse", PYTEST_SAMPLE)
    finally:
        (home / "node").unlink()

    assert "passed on these files before" not in output


def test_a_pass_is_not_recorded_when_a_file_changed_during_the_run(repository_copy) -> None:
    sample, changed = "tests/test_changes_a_file.py", repository_copy / "db/added_by_test.sql"
    (repository_copy / sample).write_text(f"def test_adds() -> None: open({str(changed)!r}, 'w').close()\n")
    try:
        run_gates(repository_copy, "--reuse", sample)
        changed.unlink()
        output = run_gates(repository_copy, "--dry-run", "--reuse", sample)
    finally:
        undo_changes(repository_copy)

    assert "passed on these files before" not in output


def test_a_reused_pass_keeps_its_age(repository_copy, passed_run) -> None:
    """Else a pass that is reused every day would never expire."""
    passes = list((repository_copy / ".git/check-passed").glob("*-python"))
    yesterday = time.time() - 86400
    for recorded in passes:
        os.utime(recorded, (yesterday, yesterday))

    output = run_gates(repository_copy, "--reuse", PYTEST_SAMPLE)

    assert "passed before on these files" in output
    assert passes
    assert all(recorded.stat().st_mtime < yesterday + 60 for recorded in passes)


def test_the_answer_copies_are_compared_again_after_a_change_of_a_package_the_factory_imports(repository_copy) -> None:
    """The openapi step runs the factory's CLI. Its key alone is computed: the real step costs seconds."""
    changed = ["packages/harness-bridge/src/schema/index.ts", "src/frontend/lib/x.ts", "explorations/a/findings.jsonl"]
    inputs = subprocess.run(
        ["bash", "-c", """
            eval "$(sed -n '/^set_reached_steps() {/,/^}/p;/^step_inputs() {/,/^}/p;/^SHARED_INPUTS=/p' factory/gates.sh)"
            all_steps=(openapi)
            step_inputs openapi
        """],
        cwd=repository_copy, input="".join(f"1\t{path}\n" for path in changed), text=True, capture_output=True, check=True,
    ).stdout

    assert inputs == f"1\t{changed[0]}\n"


def test_a_pass_of_one_test_does_not_count_for_the_whole_step(repository_copy, passed_run) -> None:
    output = run_gates(repository_copy, "--dry-run", "--reuse", "python")

    assert "-m pytest" in dict(STEP_OUTPUT.findall(output))["python"]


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
    assert run.stderr.splitlines()[-2] == "rerun: factory/gates.sh packages/sample/b.test.ts"


@pytest.mark.parametrize(
    ("workers", "rerun_target"),
    [("1", "packages/sample:test"), ("2", "packages/sample/b.test.ts")],
    ids=["the only worker: the run broke off", "one of two workers: the other files ran"],
)
def test_a_flaky_file_does_not_hide_one_that_ends_its_worker(repository_copy, sample_package, workers, rerun_target) -> None:
    (sample_package / "b.test.ts").write_text(EXITING_TEST)

    run = gates_result(repository_copy, "packages/sample:test", FACTORY_TEST_JOBS=workers)

    assert run.returncode == 1
    [rerun_line] = [line for line in run.stderr.splitlines() if line.startswith("rerun: ")]
    assert rerun_target in rerun_line.split()


SEES_NO_MACHINE_FILE_TEST = """
import { expect, test } from "bun:test";
test("reads no machine file", () => {
  const settings = Bun.spawnSync(["../../scripts/machine-settings.sh", "--json"]);
  expect(JSON.parse(settings.stdout.toString()).cores.source).toBe("hardware");
});
"""


@pytest.fixture
def machine_file(tmp_path: Path) -> Path:
    """A machine file of four cores, where XDG_CONFIG_HOME=tmp_path has it."""
    path = tmp_path / "gigachad-bot/machine.yaml"
    path.parent.mkdir()
    path.write_text("cores: 4\n")
    return path


@pytest.mark.parametrize("variable", ["GIGACHAD_MACHINE_FILE", "XDG_CONFIG_HOME"])
def test_a_run_takes_its_workers_from_the_machine_file_its_tests_do_not_see(
    repository_copy, sample_package, machine_file, variable
) -> None:
    (sample_package / "a.test.ts").write_text(SEES_NO_MACHINE_FILE_TEST)
    caller = {"GIGACHAD_MACHINE_FILE": str(machine_file), "FACTORY_TEST_JOBS": ""}
    if variable == "XDG_CONFIG_HOME":
        # Empty counts as not set: tests/__init__.py names a file, which would win.
        caller |= {"GIGACHAD_MACHINE_FILE": "", "XDG_CONFIG_HOME": str(machine_file.parents[1])}

    assert "--parallel=3 " in run_gates(repository_copy, "--dry-run", "packages/sample:test", **caller)
    run_gates(repository_copy, "packages/sample:test", **caller)


def test_a_refused_machine_file_is_a_broken_environment_unless_the_workers_are_booked(
    repository_copy, sample_package, machine_file
) -> None:
    machine_file.write_text("cores: many\n")
    arguments = ["--dry-run", "packages/sample:test"]

    run = gates_result(repository_copy, *arguments, GIGACHAD_MACHINE_FILE=str(machine_file), FACTORY_TEST_JOBS="")
    booked = gates_result(repository_copy, *arguments, GIGACHAD_MACHINE_FILE=str(machine_file), FACTORY_TEST_JOBS="2")

    assert run.returncode == 75
    assert run.stderr.splitlines()[-1].startswith(f"{machine_file}: cores: ")
    assert booked.returncode == 0


@pytest.fixture
def genai_host_samples(repository_copy: Path) -> Iterator[Path]:
    """A folder of genai-host whose a.test.ts is flaky."""
    samples = repository_copy / "genai-host/samples"
    samples.mkdir()
    (samples / "a.test.ts").write_text(FLAKY_TEST)
    yield samples
    shutil.rmtree(samples)


def test_a_genai_host_test_file_that_passes_alone_is_flaky(repository_copy, genai_host_samples) -> None:
    output = run_own_tests(repository_copy, ["genai-host/samples/a.test.ts"]).stdout

    assert re.search(r"^flaky: .*genai-host/samples/a\.test\.ts$", output, re.M)


@pytest.mark.parametrize("failing_test", [FAILING_TEST, EXITING_TEST], ids=["fails", "exits"])
def test_genai_host_test_files_that_fail_again_are_all_the_rerun_line_names(repository_copy, genai_host_samples, failing_test) -> None:
    """The second one to run again is named too, also when it exits without naming a failure."""
    (genai_host_samples / "b.test.ts").write_text(FAILING_TEST)
    (genai_host_samples / "c.test.ts").write_text(failing_test)
    samples = [f"genai-host/samples/{name}.test.ts" for name in "abc"]

    run = run_own_tests(repository_copy, samples)

    assert run.returncode == 1
    assert run.stderr.splitlines()[-2] == f"rerun: factory/gates.sh {samples[1]} {samples[2]}"


SKIPPING_BUN = """
import { describe, test } from "bun:test";
test("fails", () => { throw new Error("always"); });
describe("group", () => { test.skip("off", () => {}); });
"""
SKIPPING_VITEST = """
import { describe, test } from "vitest";
test("runs", () => {});
describe("group", () => { test.skip("off", () => {}); });
"""
SKIPPING_NODE = """
import { test } from "node:test";
test("runs", () => {});
test("off (really)", { skip: "no layout" }, () => {});
test("silent", { skip: true }, () => {});
"""
PASSING_BUN = 'import { test } from "bun:test";\ntest("runs", () => {});\n'


@contextmanager
def sample_tests(repository: Path, samples: dict[str, str]) -> Iterator[None]:
    """The test files *samples*, by path, and what the frontend's runner needs."""
    frontend_packages = repository / "src/frontend/node_modules"
    frontend_packages.symlink_to(REPOSITORY / "src/frontend/node_modules")
    for path, source in samples.items():
        (repository / path).write_text(source)
    yield
    for path in [frontend_packages, *(repository / sample for sample in samples)]:
        path.unlink()


@pytest.fixture
def skipping_tests(repository_copy: Path) -> Iterator[list[str]]:
    """A test file per step: all but genai-host's skip tests, the package's fails too."""
    samples = {
        "src/frontend/skipping.test.ts": SKIPPING_VITEST,
        "genai-host/skipping.test.ts": PASSING_BUN,
        "packages/memory-store/skipping.test.ts": SKIPPING_BUN,
        "src/c4/skipping.test.ts": SKIPPING_NODE,
    }
    with sample_tests(repository_copy, samples):
        yield [PYTEST_SAMPLE, *samples]


def test_skipped_tests_are_named_with_their_reason_below_a_passed_or_failed_step(repository_copy, skipping_tests) -> None:
    run = gates_result(repository_copy, *skipping_tests)

    assert run.returncode == 1
    verdicts = run.stdout.split("\n-- python\n")[0]
    skipped_by_step = {
        step: re.findall(r"^skipped: (.*)$", lines, re.M)
        for step, lines in re.findall(r"^== (\S+): (?:passed|failed)\n((?:(?!==).*\n?)*)", verdicts, re.M)
    }
    assert skipped_by_step == {
        "python": [
            f"2 tests (no tool): {PYTEST_SAMPLE} > test_first, {PYTEST_SAMPLE} > test_second[a - b]",
            f"1 test (no network): {PYTEST_SAMPLE} > test_third",
        ],
        "frontend": ["1 test: src/frontend/skipping.test.ts > group > off"],
        "genai-host": [],
        "packages": ["1 test: packages/memory-store/skipping.test.ts > group > off"],
        "c4": ["1 test (no layout): off (really)", "1 test: silent"],
    }


CASES_SOURCE = """
import {{ describe, test }} from "{module}";
import {{ appendFileSync }} from "node:fs";
const record = (name) => () => appendFileSync(`${{process.env.HOME}}/events`, `${{name}}\\n`);
test("adds", record("top"));
test("never adds", record("longer"));
test("adds (a|b).* [1] $", record("pattern"));
describe("group", () => {{
  test("adds", record("in group"));
  test("fails", () => {{ record("fails")(); throw new Error("always"); }});
  test.skip("off", () => {{}});
}});
"""
BUN_CASES, VITEST_CASES = "genai-host/cases.test.ts", "src/frontend/cases.test.ts"
BUN_AND_VITEST = pytest.mark.parametrize("path", [BUN_CASES, VITEST_CASES], ids=["bun", "vitest"])


@pytest.fixture
def case_files(repository_copy: Path) -> Iterator[None]:
    """The same cases for bun and for vitest, each recording that it ran."""
    samples = {BUN_CASES: CASES_SOURCE.format(module="bun:test"), VITEST_CASES: CASES_SOURCE.format(module="vitest")}
    (repository_copy.parent / "home/events").unlink(missing_ok=True)
    with sample_tests(repository_copy, samples):
        yield
    (repository_copy.parent / "home/events").unlink(missing_ok=True)


@BUN_AND_VITEST
@pytest.mark.parametrize(
    ("case", "ran"),
    [("group > adds", ["in group"]), ("adds", ["top", "in group"]), ("adds (a|b).* [1] $", ["pattern"]), ("group > off", [])],
)
def test_a_named_case_runs_alone_its_name_taken_literally(repository_copy, case_files, path, case, ran) -> None:
    output = run_gates(repository_copy, f"{path}::{case}")

    assert run_events(repository_copy) == ran
    skipped = re.findall(r"^skipped: .*$", output, re.M)
    assert skipped == ([f"skipped: 1 test: {path} > group > off"] if case.endswith("off") else [])


@BUN_AND_VITEST
def test_a_failed_case_is_all_the_rerun_line_names(repository_copy, case_files, path) -> None:
    run = gates_result(repository_copy, f"{path}::adds", f"{path}::group > fails")

    assert run.returncode == 1
    assert run.stderr.splitlines()[-1] == f"rerun: factory/gates.sh {path}::group\\ \\>\\ fails"
    assert run_events(repository_copy) == ["top", "in group", "fails"]


@BUN_AND_VITEST
@pytest.mark.parametrize("case", ["add", "adds.*", "group adds"])
def test_a_name_that_matches_no_case_fails_and_names_file_and_case(repository_copy, case_files, tmp_path, path, case) -> None:
    report = tmp_path / "report"

    run = gates_result(repository_copy, f"{path}::{case}", FACTORY_TEST_REPORT=str(report))

    assert run.returncode == 1
    assert f'no such case: {path} has no case named "{case}"' in run.stdout
    assert run_events(repository_copy) == []
    assert not report.exists()


@BUN_AND_VITEST
def test_a_case_of_a_file_that_does_not_load_fails_with_its_error(repository_copy, case_files, path) -> None:
    (repository_copy / path).write_text('import "./missing";\n')

    run = gates_result(repository_copy, f"{path}::adds")

    assert run.returncode == 1
    assert "./missing" in run.stdout
    assert "no such case" not in run.stdout


SLOW_BUN = 'import { test } from "bun:test";\ntest("slow", () => Bun.sleep(3000));\n'
SLOW_VITEST = 'import { test } from "vitest";\ntest("slow", () => new Promise((end) => setTimeout(end, 3000)));\n'
SLOW_PYTEST = "import time\n\ndef test_slow() -> None: time.sleep(3)\n"
LIMITED_TESTS = {"packages/sample/a.test.ts": SLOW_BUN, "src/frontend/slow.test.ts": SLOW_VITEST, "tests/test_slow.py": SLOW_PYTEST}


@pytest.fixture
def slow_tests(repository_copy, sample_package) -> Iterator[None]:
    """A test of 3 s per runner; a preload and vitest's configuration set default limits that let it pass."""
    (sample_package / "bunfig.toml").write_text('[test]\npreload = ["./preload.ts"]\n')
    (sample_package / "preload.ts").write_text('import { setDefaultTimeout } from "bun:test";\nsetDefaultTimeout(30_000);\n')
    config = repository_copy / "src/frontend/vitest.config.ts"
    emptied_config = config.read_text()
    config.write_text("export default { test: { testTimeout: 15_000 } };\n")
    bun_test = sample_package / "a.test.ts"
    bun_test.write_text(SLOW_BUN)
    with sample_tests(repository_copy, {path: source for path, source in LIMITED_TESTS.items() if "sample" not in path}):
        yield
    config.write_text(emptied_config)


@pytest.mark.parametrize("path", LIMITED_TESTS, ids=["bun", "vitest", "pytest"])
def test_a_named_runs_limit_beats_the_default_ones(repository_copy, slow_tests, path) -> None:
    limited = gates_result(repository_copy, "--timeout", "1", path)

    assert limited.returncode == 1
    assert "timed out" in limited.stdout
    run_gates(repository_copy, "--timeout", "20", path)


def test_the_limit_reaches_every_pytest_worker(repository_copy, slow_tests) -> None:
    run = gates_result(repository_copy, "--timeout", "1", "tests/test_slow.py", PYTEST_SAMPLE)

    assert run.returncode == 1
    assert "timed out after 1 s" in run.stdout


@pytest.mark.parametrize(
    "arguments",
    [
        ["--again", "python"],
        ["--timeout", "5", "--affected"],
        ["--again", "--changed", PYTEST_SAMPLE],
        ["--timeout", "0", PYTEST_SAMPLE],
    ],
    ids=" ".join,
)
def test_options_of_a_named_run_are_refused_without_one(repository_copy, arguments) -> None:
    run = gates_result(repository_copy, *arguments)

    assert run.returncode == 2
    assert arguments[0] in run.stderr


def test_the_report_holds_every_named_test_with_its_outcome(repository_copy, case_files, tmp_path) -> None:
    report = tmp_path / "report"
    failing_function = "tests/test_reported.py::test_fails"
    outcomes = {
        PYTEST_SAMPLE: "passed",
        failing_function: "failed",
        f"{BUN_CASES}::adds": "passed",
        f"{BUN_CASES}::group > fails": "failed",
        VITEST_CASES: "failed",
    }
    (repository_copy / "tests/test_reported.py").write_text("def test_fails() -> None: assert False\n")

    first = gates_result(repository_copy, *outcomes, FACTORY_TEST_REPORT=str(report))
    written = report.read_text()
    report.unlink()
    second = gates_result(repository_copy, *outcomes, FACTORY_TEST_REPORT=str(report))
    (repository_copy / "tests/test_reported.py").unlink()

    assert written == "".join(f"{outcome}\t{name}\n" for name, outcome in outcomes.items())
    assert (first.returncode, second.returncode) == (1, 1)
    assert "--again" in second.stderr
    assert not report.exists()


@BUN_AND_VITEST
def test_a_test_named_twice_runs_and_is_reported_once(repository_copy, case_files, tmp_path, path) -> None:
    report = tmp_path / "report"
    named = [f"{path}::group > fails", PYTEST_SAMPLE]

    gates_result(repository_copy, *named, *named, FACTORY_TEST_REPORT=str(report))

    assert run_events(repository_copy) == ["fails"]
    assert report.read_text() == f"failed\t{named[0]}\npassed\t{named[1]}\n"


def test_a_run_nobody_named_tests_for_writes_no_report(repository_copy, genai_host_samples, tmp_path) -> None:
    report = tmp_path / "report"

    run_own_tests(repository_copy, ["genai-host/samples/a.test.ts"], FACTORY_TEST_REPORT=str(report))
    run_gates(repository_copy, "packages/machine-settings:types", FACTORY_TEST_REPORT=str(report))

    assert not report.exists()


def test_a_reused_pass_still_names_its_skipped_tests(repository_copy, passed_run) -> None:
    reusing_run = run_gates(repository_copy, "--reuse", PYTEST_SAMPLE)

    assert "passed before on these files" in reusing_run
    first, reused = (re.findall(r"^skipped: .*$", output, re.M) for output in (passed_run, reusing_run))
    assert first == reused != []


def install_layout_package(packages: Path, origin: str) -> None:
    """A package `layout` in node_modules folder *packages* whose value and type are *origin*."""
    (packages / "layout").mkdir(parents=True)
    (packages / "layout/package.json").write_text('{"name": "layout", "type": "module", "exports": "./index.js"}')
    (packages / "layout/index.js").write_text(f'export default "{origin}"')
    (packages / "layout/index.d.ts").write_text(f'declare const origin: "{origin}"\nexport default origin\n')


@pytest.fixture
def root_packages(repository_copy: Path) -> Iterator[Path]:
    """The root's node_modules as a folder of its own, with a package `layout` beside what the types step needs."""
    packages = repository_copy / "node_modules"
    linked_packages = packages.readlink()
    packages.unlink()
    install_layout_package(packages, "root")
    for name in ("typescript-7", "@typescript", "@types", "undici-types"):
        (packages / name).symlink_to(linked_packages / name)
    yield packages
    shutil.rmtree(packages)
    packages.symlink_to(linked_packages)


C4_PACKAGE_TEST = """
import layout from "layout"
const origin: "root" = layout
if (String(origin) !== "root") throw new Error(origin)
"""


@pytest.mark.parametrize("arguments", [("src/c4/packages.test.ts",), ("--changed", "types")], ids=["c4", "types"])
def test_a_worktree_takes_the_diagram_services_packages_from_the_root_install(
    repository_copy, root_packages, tmp_path, arguments
) -> None:
    worktree = tmp_path / "worktree"
    git(repository_copy, "worktree", "add", "-q", "--detach", str(worktree))
    packages_of_npm = worktree / "src/c4/node_modules"
    install_layout_package(packages_of_npm, "npm")
    (packages_of_npm / ".package-lock.json").touch()
    (worktree / "src/c4/packages.test.ts").write_text(C4_PACKAGE_TEST)

    run = gates_result(worktree, *arguments)

    is_shadowed = packages_of_npm.exists()
    git(repository_copy, "worktree", "remove", "--force", str(worktree))
    assert run.returncode == 0, run.stdout + run.stderr
    assert not is_shadowed


@pytest.mark.parametrize("arguments", [("src/c4/packages.test.ts",), ("--changed", "types")], ids=["c4", "types"])
def test_the_main_checkout_takes_the_diagram_services_packages_from_the_root_install(
    repository_copy, root_packages, arguments
) -> None:
    packages_of_npm = repository_copy / "src/c4/node_modules"
    install_layout_package(packages_of_npm, "npm")
    (packages_of_npm / ".package-lock.json").touch()
    sample = repository_copy / "src/c4/packages.test.ts"
    sample.write_text(C4_PACKAGE_TEST)

    run = gates_result(repository_copy, *arguments)

    sample.unlink()
    is_shadowed = packages_of_npm.exists()
    shutil.rmtree(packages_of_npm, ignore_errors=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert not is_shadowed


@pytest.mark.parametrize("arguments", [("src/c4/packages.test.ts",), ("--changed", "types")], ids=["c4", "types"])
def test_a_missing_root_install_is_a_broken_environment_for_the_diagram_service(repository_copy, root_packages, arguments) -> None:
    absent_packages = root_packages.rename(repository_copy.parent / "absent_node_modules")
    sample = repository_copy / "src/c4/packages.test.ts"
    sample.write_text(C4_PACKAGE_TEST)

    run = gates_result(repository_copy, *arguments)

    sample.unlink()
    absent_packages.rename(root_packages)
    assert run.returncode == 75, run.stdout + run.stderr


PYTEST_TIMES = """
import time

def test_fast() -> None: pass

class TestGroup:
    def test_slow(self) -> None: time.sleep(0.3)
"""
BUN_TIMES = """
import { describe, test } from "bun:test";
describe("group", () => {
  test("fast", () => {});
  test("slow", () => Bun.sleep(300));
});
"""


@pytest.fixture(scope="module")
def timed_run(repository_copy: Path) -> Iterator[Path]:
    """The check-logs folder of a full run of two suites that hold one test file each."""
    for suite, pattern in (("tests", "test_*.py"), ("src/lib", "test_*.py"), ("genai-host", "*.test.ts")):
        for test_file in (repository_copy / suite).rglob(pattern):
            test_file.unlink()
    (repository_copy / "tests/test_times.py").write_text(PYTEST_TIMES)
    for name in "ab":  # two files, so that bun really runs them in parallel
        (repository_copy / f"genai-host/{name}.test.ts").write_text(BUN_TIMES)
    try:
        run_gates(repository_copy, "python", "genai-host")
    finally:
        undo_changes(repository_copy)
    [record] = (repository_copy / ".git/check-logs").glob("*/times-python.json")
    yield record.parent


def test_a_full_run_records_the_time_of_every_test_slowest_first(repository_copy, timed_run) -> None:
    report = run_gates(repository_copy, "--times", timed_run.name)

    tests = re.findall(r" s  (\S+ > .+)$", report, re.M)
    assert tests[:2] == ["tests/test_times.py > TestGroup::test_slow", "tests/test_times.py > test_fast"]
    assert set(tests[2:4]) == {"genai-host/a.test.ts > group > slow", "genai-host/b.test.ts > group > slow"}
    assert set(tests[4:]) == {"genai-host/a.test.ts > group > fast", "genai-host/b.test.ts > group > fast"}


def test_a_missing_report_of_one_suite_leaves_the_times_of_the_others(repository_copy, timed_run) -> None:
    damaged_run = shutil.copytree(timed_run, timed_run.with_name("damaged"))
    (damaged_run / "times-python.xml").unlink()

    report = run_gates(repository_copy, "--times", damaged_run.name)

    shutil.rmtree(damaged_run)
    assert "times-python: unreadable" in report
    assert "genai-host/a.test.ts > group > slow" in report


@pytest.mark.parametrize("exit_code", [0, 3])
def test_a_record_that_cannot_be_written_keeps_the_suites_exit_code(tmp_path, exit_code) -> None:
    record = tmp_path / "missing-folder/times-python.json"
    measure = [sys.executable, REPOSITORY / "factory/suite_times.py", "measure", record, "python", "1"]
    suite = ["sh", "-c", f"exit {exit_code}"]

    assert subprocess.run([*measure, *suite], capture_output=True, check=False).returncode == exit_code


def test_runs_of_single_tests_push_no_test_times_out_of_the_kept_logs(repository_copy, sample_package) -> None:
    check_logs = repository_copy / ".git/check-logs"
    shutil.rmtree(check_logs, ignore_errors=True)  # the runs of the tests before are newer than the planted ones
    timed, *narrow = [check_logs / f"20200101-0000{number:02}-1" for number in range(26)]
    for age, run in enumerate([*reversed(narrow), timed], start=1):
        run.mkdir(parents=True)
        (run / ("times-python.json" if run == timed else "python")).touch()
        os.utime(run, (time.time() - age * 60,) * 2)

    (sample_package / "a.test.ts").write_text(PASSING_BUN)
    run_gates(repository_copy, "packages/sample/a.test.ts")

    assert timed.exists()
    assert not narrow[0].exists()
    assert narrow[-1].exists()
    shutil.rmtree(timed)


# Leaves a process in a session of its own, then ends or waits to be killed, as its file name says.
OWNED_RUN_TEST = """
import os, subprocess, tempfile, time
from pathlib import Path

def test_runs() -> None:
    process = subprocess.Popen(["sleep", "600"], start_new_session=True)
    started = Path(os.environ["HOME"]) / "started"
    started.with_suffix(".part").write_text(f"{process.pid} {tempfile.mkdtemp()} {os.environ['POSTGRES_TEST_DATABASE_URL']}")
    started.with_suffix(".part").rename(started)
    if "killed" in Path(__file__).name:
        time.sleep(600)
"""


def run_containers(temp_dir: Path) -> list[str]:
    """The containers of the runs whose temp folder lies in *temp_dir*."""
    command = ["docker", "ps", "--all", "--filter", "label=gigachad-gates", "--format", '{{.Label "gigachad-gates"}}']
    folders = subprocess.run(command, text=True, capture_output=True, check=True).stdout.split()
    return [folder for folder in folders if folder.startswith(f"{temp_dir}/")]


def postgres_image() -> str:
    """The image compose.yaml names, which gates.sh starts its database from."""
    return re.search(r"^\s*image:\s*(postgres:\S+)", (REPOSITORY / "compose.yaml").read_text(), re.M).group(1)


def has_postgres_image() -> bool:
    command = ["docker", "image", "inspect", postgres_image()]
    return shutil.which("docker") is not None and subprocess.run(command, capture_output=True, check=False).returncode == 0


def wait_for(is_met: Callable[[], bool], seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while not is_met() and time.monotonic() < deadline:
        time.sleep(0.1)
    return is_met()


@pytest.mark.parametrize("end", ["ended", "killed"])
def test_a_run_leaves_no_folder_process_or_container(repository_copy, tmp_path, end) -> None:
    has_docker = has_postgres_image()
    temp_dir, home = tmp_path / "temp", tmp_path / "home"
    temp_dir.mkdir()
    home.mkdir()
    sample = repository_copy / f"tests/test_run_is_{end}.py"
    sample.write_text(OWNED_RUN_TEST)
    environment = {**os.environ, "HOME": str(home), "TMPDIR": str(temp_dir), "FACTORY_SLOT_HELD": "1"}
    environment.pop("POSTGRES_TEST_DATABASE_URL", None)
    command = ["bash", "factory/gates.sh", f"tests/{sample.name}"]
    run = subprocess.Popen(command, cwd=repository_copy, env=environment, start_new_session=True, stdout=subprocess.DEVNULL)
    started = home / "started"
    try:
        assert wait_for(started.exists, RUN_START_SECONDS)
        if end == "ended":
            assert run.wait(CLEAN_UP_SECONDS) == 0
            assert not list(temp_dir.iterdir()), "the run ends only once its folder is gone"
        else:
            assert len(run_containers(temp_dir) if has_docker else [""]) == 1
            os.killpg(run.pid, signal.SIGKILL)
    finally:
        if run.poll() is None:
            os.killpg(run.pid, signal.SIGKILL)
        run.wait()
        sample.unlink()

    process_id, step_folder, database_url = started.read_text().split(" ")
    assert Path(step_folder).is_relative_to(temp_dir)
    assert bool(database_url) == has_docker
    assert wait_for(lambda: not list(temp_dir.iterdir()), CLEAN_UP_SECONDS)
    assert not still_running([int(process_id)], CLEAN_UP_SECONDS)
    assert not has_docker or not run_containers(temp_dir)


BOOKED_CORES = 3
# Records what it was asked for, then runs the command on its cores.
FAKE_SLOT = f"""
[[ $1 == slot ]] || {{ echo "factory slot"; exit; }}
[[ $2 == --use && $4 == -- ]] || exit 2
echo "slot $3 $GIGACHAD_MACHINE_FILE" >>"$HOME/events"
shift 4
printf '%s\\n' "$@" >"$HOME/slot-command"
FACTORY_TEST_JOBS={BOOKED_CORES} FACTORY_SLOT_HELD=1 exec "$@"
"""


def run_events(repository: Path) -> list[str]:
    """What the fake commands of the last run recorded, in order."""
    events = repository.parent / "home/events"
    return events.read_text().splitlines() if events.exists() else []


@pytest.fixture(scope="module")
def install_factory(repository_copy: Path) -> Iterator[Callable[[str], None]]:
    """`install_factory(body)`: put a fake `factory` on the runs' PATH and forget earlier events."""
    home = repository_copy.parent / "home"
    home.mkdir(exist_ok=True)

    def install(body: str) -> None:
        (home / "events").unlink(missing_ok=True)
        fake_command(home, "factory", body)

    yield install
    (home / "factory").unlink(missing_ok=True)


def test_factory_slot_books_by_the_machine_file_its_command_does_not_see(
    repository_copy, sample_package, machine_file, install_factory
) -> None:
    (sample_package / "a.test.ts").write_text(SEES_NO_MACHINE_FILE_TEST)
    install_factory(FAKE_SLOT)

    run_gates(repository_copy, "packages/sample:test", FACTORY_SLOT_HELD="", GIGACHAD_MACHINE_FILE=str(machine_file))

    assert run_events(repository_copy) == [f"slot probe {machine_file}"]
    # The core budget names a command by its first two words after `env NAME=value ...`.
    words = (repository_copy.parent / "home/slot-command").read_text().splitlines()
    if words[0] == "env":
        words = [word for word in words[1:] if not re.match(r"[A-Za-z_]\w*=", word)]
    assert words[:2] == ["bash", "factory/gates.sh"]


@contextmanager
def recorded_runners(home: Path) -> Iterator[None]:
    """Record the start, with its arguments, and the end of every `node` and `bun test`."""
    record = """
        echo "start $*" >>"$HOME/events"
        {real} "$@"; code=$?
        echo "end" >>"$HOME/events"; exit $code
    """
    bun = shutil.which("bun")
    fake_command(home, "node", record.format(real=shutil.which("node")))
    fake_command(home, "bun", f'[[ $1 == test ]] || exec {bun} "$@"\n{record.format(real=bun)}')
    yield
    (home / "node").unlink()
    (home / "bun").unlink()


WORKER_COUNT_PYTEST = """
import os
from pathlib import Path

def test_runs() -> None:
    with (Path(os.environ["HOME"]) / "events").open("a") as events:
        events.write(f"pytest workers={os.environ.get('PYTEST_XDIST_WORKER_COUNT')}\\n")
"""


@pytest.fixture(scope="module")
def booked_run_events(repository_copy: Path, install_factory) -> list[str]:
    """The events of a run of every test step, each on tests of its own, on the cores of a fake `factory slot`."""
    samples = {
        "tests/test_first_sample.py": WORKER_COUNT_PYTEST,
        "tests/test_second_sample.py": WORKER_COUNT_PYTEST,
        "src/frontend/sample.test.ts": PASSING_BUN.replace("bun:test", "vitest"),
        "genai-host/sample.test.ts": PASSING_BUN,
        "packages/memory-store/sample.test.ts": PASSING_BUN,
        "src/c4/sample.test.ts": PASSING_BUN.replace("bun:test", "node:test"),
    }
    install_factory(FAKE_SLOT)
    with sample_tests(repository_copy, samples), recorded_runners(repository_copy.parent / "home"):
        run_gates(repository_copy, *samples, FACTORY_SLOT_HELD="", GIGACHAD_MACHINE_FILE="")
    return run_events(repository_copy)


def test_a_run_of_several_test_steps_books_once_before_any_step(booked_run_events) -> None:
    assert [event.split()[0] for event in booked_run_events].count("slot") == 1
    assert booked_run_events[0].split() == ["slot", "probe"]


def test_every_test_runner_gets_exactly_the_booked_cores_as_workers(booked_run_events) -> None:
    workers = re.findall(r"(?:pytest workers|--maxWorkers|--parallel|--test-concurrency)=(\S+)", "\n".join(booked_run_events))

    assert workers == [str(BOOKED_CORES)] * 6  # two of them the Python files'


# Refuses to run the booked command: which cores a run asks for is known by then.
REFUSING_SLOT = """
[[ $1 == slot ]] || { echo "factory slot"; exit; }
echo "slot $3" >>"$HOME/events"
echo "factory: refused" >&2
exit 127
"""


@pytest.mark.parametrize(
    ("arguments", "bookings"),
    [
        (["python"], ["slot suite"]),
        (["frontend", "lint"], ["slot suite"]),
        (["packages"], ["slot suite"]),
        (["packages/agent-factory:test"], ["slot suite"]),
        (["genai-host"], ["slot probe"]),
        (["src/lib/foundation/tests/test_text_merge.py::test_name"], ["slot probe"]),
        (["packages/agent-factory/src/task/gates.test.ts"], ["slot probe"]),
        (["lint"], []),
        (["types", "packages/memory-store:types"], []),
        (["--dry-run", "python"], []),
    ],
    ids=" ".join,
)
def test_a_run_books_a_suite_for_most_of_a_large_suite_and_nothing_without_tests(
    repository_copy, install_factory, arguments, bookings
) -> None:
    install_factory(REFUSING_SLOT)

    run = gates_result(repository_copy, *arguments, FACTORY_SLOT_HELD="")

    assert run_events(repository_copy) == bookings
    if bookings:
        assert (run.returncode, run.stderr.splitlines()[-1]) == (75, "factory: refused")


@pytest.mark.parametrize(("path", "use"), [("tests/support/stores.py", "suite"), ("src/lib/foundation/text_merge.py", "probe")])
def test_an_affected_run_books_a_suite_when_it_reaches_most_of_one(repository_copy, install_factory, path, use) -> None:
    python_tests = sorted((repository_copy / "tests").glob("test_*.py"))
    if use == "suite":
        for test_file in python_tests[: len(python_tests) * 2 // 3]:
            test_file.write_text(f"import tests.support.stores\n{test_file.read_text()}")
        git(repository_copy, "commit", "-qam", "most tests import the stores")
    with (repository_copy / path).open("a") as changed_file:
        changed_file.write("\n")
    install_factory(REFUSING_SLOT)

    gates_result(repository_copy, "--affected", FACTORY_SLOT_HELD="")

    git(repository_copy, "checkout", "-q", ".")
    if use == "suite":
        git(repository_copy, "reset", "-q", "--hard", "HEAD~1")
    assert run_events(repository_copy) == [f"slot {use}"]


def test_booked_steps_that_break_off_never_pass(repository_copy, install_factory) -> None:
    install_factory('[[ $1 == slot ]] || { echo "factory slot"; exit; }\nexit 0')

    run = gates_result(repository_copy, "src/lib/foundation/tests/test_text_merge.py", FACTORY_SLOT_HELD="")

    assert run.returncode == 75
    assert "all passed" not in run.stdout


def test_a_run_inside_a_booked_one_books_nothing(repository_copy, install_factory) -> None:
    install_factory(REFUSING_SLOT)

    run_gates(repository_copy, "src/lib/foundation/tests/test_text_merge.py", FACTORY_SLOT_HELD="1", FACTORY_TEST_JOBS="2")

    assert run_events(repository_copy) == []


def test_without_factory_slot_the_workers_come_from_the_machine_file(
    repository_copy, genai_host_samples, machine_file, install_factory
) -> None:
    (genai_host_samples / "a.test.ts").write_text(PASSING_BUN)
    install_factory('echo "usage: factory <action>"')
    with recorded_runners(repository_copy.parent / "home"):
        variables = {"FACTORY_SLOT_HELD": "", "FACTORY_TEST_JOBS": "", "GIGACHAD_MACHINE_FILE": str(machine_file)}
        run_gates(repository_copy, "genai-host/samples/a.test.ts", **variables)

    [started, _] = run_events(repository_copy)
    assert "--parallel=3 " in started


SEES_NO_CALLER_TEST = """
import { expect, test } from "bun:test";
test("sees no caller", () => {
  expect(process.env.PI_SESSION_ID).toBeUndefined();
  expect(process.env.FACTORY_TEST_REPORT).toBeUndefined();
});
test("fails", () => { throw new Error("always"); });
"""
# As `factory slot` does: records whose run it is, and gives the command a report file of its own.
REPORTING_SLOT = """
[[ $1 == slot ]] || { echo "factory slot"; exit; }
echo "slot of $PI_SESSION_ID" >>"$HOME/events"
shift 4
code=0
FACTORY_TEST_JOBS=1 FACTORY_SLOT_HELD=1 FACTORY_TEST_REPORT="$HOME/report" "$@" || code=$?
cat "$HOME/report" >>"$HOME/events"; rm "$HOME/report"
exit "$code"
"""


def test_a_booked_run_reports_to_its_slot_and_a_stored_answer_books_nothing(
    repository_copy, genai_host_samples, install_factory
) -> None:
    path = "genai-host/samples/a.test.ts"
    (genai_host_samples / "a.test.ts").write_text(SEES_NO_CALLER_TEST)
    install_factory(REPORTING_SLOT)
    arguments = [f"{path}::sees no caller", f"{path}::fails"]

    runs = [gates_result(repository_copy, *arguments, FACTORY_SLOT_HELD="", PI_SESSION_ID="session-1") for _ in range(2)]

    assert [run.returncode for run in runs] == [1, 1]
    assert "--again" in runs[1].stderr
    assert run_events(repository_copy) == ["slot of session-1", f"passed\t{arguments[0]}", f"failed\t{arguments[1]}"]
