"""Which steps factory/gates.sh runs for a change, when it reuses a pass, and what type errors or packages fail it."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import pytest

from tests.shell import REPOSITORY, fake_command
from tests.support.gates import (
    PYTEST_SAMPLE,
    gates_result,
    git,
    passed_run_fixture,  # noqa: F401
    repository_copy_fixture,  # noqa: F401
    run_gates,
    run_own_tests,
    sample_package_fixture,  # noqa: F401
    undo_changes,
)

STEPS = "lint|types|python|frontend|genai-host|packages|openapi|c4|desktop"
STEP_OUTPUT = re.compile(rf"^-- ({STEPS})\n(.*?)(?=^-- [a-z-]+$|^all passed)", re.M | re.S)
ANSWERS_COPY_CHECK = "scripts/sync-factory-answers.sh --check"
BROAD_SUITE_FILES = 40


def change_files(repository: Path, *paths: str) -> None:
    for path in paths:
        with (repository / path).open("a") as changed_file:
            changed_file.write("\n")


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
    # One run for three facts: each part is judged for itself, and starting the import graph is most of a run's cost.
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


@pytest.mark.parametrize("narrowing", ["lint", "tests/test_gates_selection.py", "--changed", "--affected"])
def test_the_desktop_addition_is_refused_on_a_narrowed_run(repository_copy: Path, narrowing: str) -> None:
    assert gates_result(repository_copy, "--dry-run", "--with-changed-desktop", narrowing).returncode == 2


def test_a_changed_module_runs_the_tests_that_import_it_or_read_the_sources(selected_steps) -> None:
    selected = pytest_files(selected_steps("src/lib/host_files/git_diff.py", "--affected")["python"])

    reading_the_sources = {"tests/test_desktop_origin.py", "tests/test_jupyter.py"}
    assert {"tests/test_git_diff.py"} | reading_the_sources <= selected
    assert "src/lib/foundation/tests/test_text_merge.py" not in selected
    assert len(selected) < BROAD_SUITE_FILES


@pytest.mark.parametrize("path", ["conftest.py", "pyproject.toml", "db/schema/0057_schema.sql"])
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
    """Three packages in folders of src/lib with tests of their own, committed."""
    for name, content in PYTHON_PACKAGE_FILES.items():
        (repository_copy / name).parent.mkdir(parents=True, exist_ok=True)
        (repository_copy / name).write_text(content)
    # The import graph judges no untracked file.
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
        ("perf/recorder.py", {"lint", "types", "python", "packages", "genai-host"}),
    ],
    ids=["manifest", "test", "root conftest", "performance recorder"],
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
    run = run_own_tests(repository_copy, [PACKAGE_TEST])

    assert run.returncode == 0, run.stdout + run.stderr
    assert "== python: passed" in run.stdout


def test_a_test_helper_is_never_handed_to_pytest(steps_of_changes_in_three_parts) -> None:
    selected = pytest_files(steps_of_changes_in_three_parts["python"])

    assert selected
    assert all(Path(path).name.startswith("test_") for path in selected)


@pytest.mark.parametrize("mode", ["--changed", "--affected"])
def test_the_changelog_every_landing_writes_reaches_no_step(selected_steps, mode) -> None:
    assert selected_steps("CHANGELOG.md", mode) == selected_steps("README.md", mode) == {}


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


FACTORY_SCHEMAS = "packages/agent-factory/src/answer-schemas.ts"
GENAI_HOST_SCHEMAS = "genai-host/src/answer-schemas.ts"
FACTORY_MODELS = "src/lib/factory_client/generated_models.py"
GENAI_HOST_MODELS = "src/lib/model_access/generated_models.py"
GENERATED_TYPES = "packages/agent-factory/src/generated-answers.ts"


@pytest.mark.parametrize("path", [FACTORY_SCHEMAS, GENAI_HOST_SCHEMAS, FACTORY_MODELS, GENAI_HOST_MODELS, GENERATED_TYPES])
def test_a_change_of_an_answer_schema_or_a_file_generated_from_it_compares_them(selected_steps, path) -> None:
    assert ANSWERS_COPY_CHECK in selected_steps(path, "--changed")["openapi"]


def test_the_gate_after_a_coders_turn_checks_the_types_of_a_changed_package(selected_steps) -> None:
    steps = selected_steps("packages/agent-factory/src/base/config.ts", "--changed", "lint", "types")

    assert type_checked_packages(steps["types"]) == ["packages/agent-factory"]
    assert "checked: genai-host pi-extensions packages/agent-factory" in steps["types"].splitlines()


def test_a_changed_agent_definition_runs_the_tests_of_the_factory_package(selected_steps) -> None:
    steps = selected_steps("agents/scout.md", "--changed")

    assert set(steps) == {"packages", "openapi"}
    assert set(re.findall(r"^-- (packages/\S+)$", steps["packages"], re.M)) == {"packages/agent-factory"}
    assert "bun test" in steps["packages"]


def test_a_changed_contract_of_the_agents_checks_everything_that_compiles_or_loads_it(selected_steps) -> None:
    steps = selected_steps("agents/contracts/index.ts", "--changed")

    assert set(steps) == {"types", "genai-host", "packages", "openapi"}
    importers = ["packages/agent-factory", "packages/memory-store"]
    assert set(re.findall(r"^-- (packages/\S+)$", steps["packages"], re.M)) == set(importers)
    assert type_checked_packages(steps["types"]) == [*importers, "packages/merge-queue"]
    assert "checked: genai-host pi-extensions" in steps["types"]


@pytest.mark.parametrize("mode", ["--changed", "--affected"])
@pytest.mark.parametrize("cases", ["fuzzyCases.json", "piModelCases.json"])
def test_a_change_of_cases_the_two_languages_share_runs_the_tests_of_both(selected_steps, cases, mode) -> None:
    steps = selected_steps(f"src/frontend/lib/__tests__/{cases}", mode)

    assert {"python", "frontend"} <= set(steps)
    assert pytest_files(steps["python"]) == set()


def test_a_change_of_harness_bridge_checks_the_frontend_that_compiles_against_it(selected_steps) -> None:
    steps = selected_steps("packages/harness-bridge/src/contract.ts", "--changed", "types")

    checked = next(line for line in steps["types"].splitlines() if line.startswith("checked: "))
    assert "frontend" in checked.split()


def test_a_changed_package_also_has_the_types_of_its_dependents_checked(selected_steps) -> None:
    steps = selected_steps("packages/harness-bridge/src/contract.ts", "--changed", "types", "packages")

    dependents = ["packages/agent-catalogues", "packages/agent-factory"]
    assert type_checked_packages(steps["types"]) == [*dependents, "packages/harness-bridge"]
    assert not any(dependent in steps["packages"] for dependent in dependents)


@pytest.mark.parametrize(
    "arguments", [[], ["packages"], ["types", "packages/memory-store:types"]], ids=["full", "packages alone", "named twice"]
)
def test_a_run_checks_the_types_of_each_package_once(repository_copy, arguments) -> None:
    output = run_gates(repository_copy, "--dry-run", *arguments)

    assert type_checked_packages(output) == every_package()


def test_a_pass_that_left_the_types_to_the_types_step_does_not_count_without_it(repository_copy, sample_package) -> None:
    (sample_package / "package.json").write_text('{"scripts": {\n"types": "exit 1"\n}}')
    target = "packages/sample:types"

    with fake_typescript(repository_copy, "exit 0"):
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
        (["src/frontend/lib/domain/edgeRouting.ts", "tests/support/stores.py"], set()),
        (["src/frontend/lib/domain/edgeRouting.ts", "tests/test_gates_selection.py", "tests/test_deleted.py"], {"python"}),
        (["packages/agent-factory/src/task/gates.test.ts"], {"packages"}),
        (["packages/agent-factory/src/scenarios/scenarios-wave.test.ts"], set()),
    ],
)
def test_a_wave_task_runs_only_the_test_files_it_changed(repository_copy, changed, steps) -> None:
    run = run_own_tests(repository_copy, changed, "--reuse", "--dry-run")
    assert run.returncode == 0, run.stdout + run.stderr
    selected = dict(STEP_OUTPUT.findall(run.stdout))
    assert set(selected) == steps
    if "python" in steps:
        assert pytest_files(selected["python"]) == {"tests/test_gates_selection.py"}


API_TYPES_CHECK = "openapi:generate -- --check"
MANIFESTS_CHECK = "tests/test_package_manifests.py"


@pytest.mark.parametrize(
    ("changed", "checks"),
    [
        (["src/backend/routes/files.py"], [API_TYPES_CHECK, MANIFESTS_CHECK]),
        (["src/lib/host_files/git_diff.py"], [API_TYPES_CHECK, MANIFESTS_CHECK]),
        (["src/lib/host_files/pyproject.toml"], [MANIFESTS_CHECK]),
        (["pyproject.toml"], [MANIFESTS_CHECK]),
        (["packages/agent-factory/src/answers.ts"], [ANSWERS_COPY_CHECK]),
        (["packages/harness-bridge/src/contract.ts"], [ANSWERS_COPY_CHECK]),
        ([FACTORY_SCHEMAS], [ANSWERS_COPY_CHECK]),
        ([GENAI_HOST_SCHEMAS], [ANSWERS_COPY_CHECK]),
        ([GENERATED_TYPES], [ANSWERS_COPY_CHECK]),
        ([FACTORY_MODELS], [API_TYPES_CHECK, ANSWERS_COPY_CHECK, MANIFESTS_CHECK]),
        ([GENAI_HOST_MODELS], [API_TYPES_CHECK, ANSWERS_COPY_CHECK, MANIFESTS_CHECK]),
        (["src/frontend/lib/factory-answers/actions.json"], [ANSWERS_COPY_CHECK]),
        (["agents/scout.md"], [ANSWERS_COPY_CHECK]),
        (["src/frontend/lib/client/generated/openapi.ts"], [API_TYPES_CHECK]),
        (["src/frontend/components/ui/BoardColumn.tsx"], []),
        (["packages/agent-factory/src/task/gates.test.ts"], []),
        (["src/lib/foundation/tests/test_text_merge.py"], []),
        ([".docs/agent-factory.md"], []),
        (["src/config.py", "packages/agent-factory/src/answers.ts"], [API_TYPES_CHECK, ANSWERS_COPY_CHECK, MANIFESTS_CHECK]),
    ],
    ids=" ".join,
)
def test_a_wave_task_checks_the_generated_files_and_manifests_its_paths_can_break(repository_copy, changed, checks) -> None:
    run = run_own_tests(repository_copy, changed, "--dry-run")

    assert run.returncode == 0, run.stdout + run.stderr
    assert [check for check in (API_TYPES_CHECK, ANSWERS_COPY_CHECK, MANIFESTS_CHECK) if check in run.stdout] == checks


def test_a_wave_tasks_pass_of_one_comparison_does_not_count_for_the_whole_step(repository_copy) -> None:
    changed = ["src/frontend/lib/factory-answers/actions.json"]
    (repository_copy / "scripts/sync-factory-answers.sh").write_text("exit 0\n")
    try:
        first_run = run_own_tests(repository_copy, changed, "--reuse")
        same_run = run_own_tests(repository_copy, changed, "--reuse", "--dry-run")
        whole_step = run_gates(repository_copy, "--dry-run", "--reuse", "openapi")
    finally:
        undo_changes(repository_copy)

    assert "== openapi: passed" in first_run.stdout
    assert "passed on these files before" in same_run.stdout
    assert API_TYPES_CHECK in whole_step
    assert ANSWERS_COPY_CHECK in whole_step


def test_affected_builds_the_desktop_app_for_a_changed_platform_module(steps_of_changes_in_three_parts) -> None:
    assert "desktop" in steps_of_changes_in_three_parts


def test_a_package_imported_by_name_runs_the_tests_of_its_users(steps_of_changes_in_three_parts) -> None:
    assert "engine.test.ts" in steps_of_changes_in_three_parts["genai-host"]


def test_a_package_runs_the_test_files_on_disk(repository_copy, selected_steps) -> None:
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


@pytest.mark.parametrize("mode", ["--changed", "--affected"])
def test_a_change_of_the_typescript_recorder_checks_the_packages_that_depend_on_it(selected_steps, mode) -> None:
    steps = selected_steps("perf/recorder.ts", mode)

    assert "test/pi/perfRecords.test.ts" in steps["packages"]
    assert "packages/harness-bridge" in type_checked_packages(steps["types"])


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
    [([], ""), (["src/frontend/lib/domain/edgeRouting.ts"], " frontend"), (["pi-extensions/files.ts"], " genai-host pi-extensions")],
    ids=["python alone", "with the frontend", "with an extension"],
)
def test_a_python_change_checks_only_the_typescript_projects_it_also_touches(
    repository_copy, selected_steps, typescript_paths, projects
) -> None:
    change_files(repository_copy, *typescript_paths)

    steps = selected_steps("src/lib/foundation/text_merge.py", "--changed")

    assert {"lint", "types", "python", "openapi"} <= set(steps)
    assert TY in steps["types"]
    assert f"checked: src/lib src/backend perf{projects}" in steps["types"].splitlines()
    assert ("tsc" in steps["types"]) == bool(projects)


@pytest.mark.parametrize("mode", ["--changed", "--affected"])
def test_a_change_of_the_type_baseline_runs_only_ty(selected_steps, mode) -> None:
    steps = selected_steps("ty-baseline.json", mode)

    assert set(steps) == {"types"}
    ty_command, checked = steps["types"].strip().splitlines()  # so without the import rules
    assert TY in ty_command
    assert checked == "checked: src/lib src/backend perf"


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


EXPLORER_ZOOM = "packages/memory-store/apps/repo-map-explorer/page/zoom.ts"
EXPLORER_STYLES = "packages/memory-store/ts/repo_map/visualize/styles.css"


@pytest.mark.parametrize(
    ("path", "mode", "frontend_tests"),
    [
        (EXPLORER_ZOOM, "--changed", "--changed"),
        (EXPLORER_ZOOM, "--affected", "lib/platform/__tests__/platform.test.ts"),
        (EXPLORER_STYLES, "--changed", "every"),
        (EXPLORER_STYLES, "--affected", "every"),
    ],
)
def test_a_change_of_the_explorers_zoom_or_styles_runs_the_frontend_tests_that_read_them(
    selected_steps, path, mode, frontend_tests
) -> None:
    steps = selected_steps(path, mode)

    assert "vitest run" in steps["frontend"]
    if frontend_tests == "every":
        assert not re.search(r"--changed|\.test\.", steps["frontend"])
    else:
        assert frontend_tests in steps["frontend"]
    assert re.search(r"^-- packages/memory-store$", steps["packages"], re.M)


def test_a_change_of_the_explorers_zoom_checks_the_frontend_that_compiles_against_it(selected_steps) -> None:
    steps = selected_steps(EXPLORER_ZOOM, "--changed", "types")

    checked = next(line for line in steps["types"].splitlines() if line.startswith("checked: "))
    assert "frontend" in checked.split()


@pytest.mark.parametrize(
    ("path", "projects"),
    [("src/c4/wire.ts", "frontend c4"), ("src/c4/layout.ts", "frontend c4"), ("src/c4/workspace.ts", "c4")],
)
def test_a_change_of_the_diagram_service_checks_the_frontend_only_for_files_it_compiles_against(
    selected_steps, path, projects
) -> None:
    steps = selected_steps(path, "--changed", "types")

    assert f"checked: {projects}" in steps["types"].splitlines()


FULL_RUN_STEPS = set(STEPS.split("|")) - {"desktop"}


def without_temporary_names(steps: dict[str, str]) -> dict[str, str]:
    return {step: re.sub(r"\b(gates|tmp)\.\w+", r"\1", commands) for step, commands in steps.items()}


@pytest.mark.parametrize(
    ("path", "desktop_steps"),
    [("src/desktop/build.rs", {"desktop"}), ("db/schema/0001_postgres_storage.sql", set())],
    ids=["reaching the app", "not reaching the app"],
)
def test_with_changed_desktop_adds_only_a_reached_desktop_build_to_the_full_run(selected_steps, path, desktop_steps) -> None:
    steps = without_temporary_names(selected_steps(path, "--with-changed-desktop"))
    # Appends to the same file again, so both runs see the same change.
    full_run = without_temporary_names(selected_steps(path))
    second_gate = selected_steps(path, "--changed", "--reuse", "desktop")

    assert set(steps) == FULL_RUN_STEPS | desktop_steps
    assert set(second_gate) == desktop_steps
    assert {step: steps[step] for step in FULL_RUN_STEPS} == full_run


DESKTOP_BUILD_TOOLS = ["npm", "mise", "pkg-config"]


@pytest.fixture
def faked_desktop_build(repository_copy: Path) -> Iterator[None]:
    """A change that reaches the app, a desktop build of fake tools, and a full run of no other step."""
    home = repository_copy.parent / "home"
    home.mkdir(exist_ok=True)
    for tool in DESKTOP_BUILD_TOOLS:
        fake_command(home, tool, "exit 0")
    frontend_packages = repository_copy / "src/frontend/node_modules"
    link_installed_packages(frontend_packages, REPOSITORY / "src/frontend/node_modules")
    script = repository_copy / "factory/gates.sh"
    script.write_text(re.sub(r"^all_steps=\(.*\)$", "all_steps=()", script.read_text(), flags=re.M))
    change_files(repository_copy, "src/desktop/build.rs")
    yield
    undo_changes(repository_copy)
    shutil.rmtree(frontend_packages)
    for tool in DESKTOP_BUILD_TOOLS:
        (home / tool).unlink()
    for recorded_pass in (repository_copy / ".git/check-passed").glob("*-desktop"):
        recorded_pass.unlink()


SECOND_GATE = ("--changed", "--reuse", "desktop")
ONE_CALL = ("--with-changed-desktop", "--reuse")


@pytest.mark.parametrize(
    ("recording_call", "skipping_call"),
    [(SECOND_GATE, ONE_CALL), (ONE_CALL, SECOND_GATE)],
    ids=["second gate to one call", "one call to second gate"],
)
def test_a_desktop_pass_counts_for_the_other_call(repository_copy, faked_desktop_build, recording_call, skipping_call) -> None:
    recording_run = run_gates(repository_copy, *recording_call)
    skipping_run = run_gates(repository_copy, *skipping_call)

    assert "== desktop: passed\n" in recording_run
    assert "== desktop: passed before on these files" in skipping_run


# More than a summary holds.
MANY_ERRORS = 60


def link_installed_packages(packages: Path, installed: Path, *besides: str) -> None:
    """A whole install in folder *packages*: links to each package of *installed*, *besides* excepted."""
    packages.mkdir(parents=True)
    for package in installed.iterdir():
        is_state_of_a_tool = package.name.startswith(".") and package.name != ".bin"
        if not is_state_of_a_tool and package.name not in besides:
            (packages / package.name).symlink_to(package)


@contextmanager
def fake_typescript(repository_copy: Path, body: str) -> Iterator[None]:
    """Packages whose TypeScript compiler does what *body* says, whatever it checks."""
    root_packages, frontend_packages = repository_copy / "node_modules", repository_copy / "src/frontend/node_modules"
    linked_packages = root_packages.readlink()
    root_packages.unlink()
    for packages in (root_packages, frontend_packages):
        link_installed_packages(packages, REPOSITORY / packages.relative_to(repository_copy), "typescript-7")
        (packages / "typescript-7/bin").mkdir(parents=True)
        (packages / "typescript-7/package.json").write_text("{}")
        fake_command(packages / "typescript-7/bin", "tsc", body)
    yield
    shutil.rmtree(root_packages)
    shutil.rmtree(frontend_packages)
    root_packages.symlink_to(linked_packages)


@pytest.fixture
def failing_typescript(repository_copy: Path) -> Iterator[None]:
    with fake_typescript(repository_copy, f"printf 'lib/x.ts(%s,1): error TS2322: planted\\n' {{1..{MANY_ERRORS}}}; exit 2"):
        yield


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
    with (repository_copy / "src/lib/foundation/text_merge.py").open("a") as source:
        # `disk_files` imports `foundation.text_merge`: the import back closes a cycle their packages do not allow.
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


TEST_RUN_FOLDER = "packages/machine-settings/src/test-run-folder.ts"


def packages_with_a_test_run(packages_step: str) -> set[str]:
    return set(re.findall(r"^-- (packages/\S+)\nbun test", packages_step, re.M))


@pytest.mark.parametrize("mode", ["--changed", "--affected"])
def test_a_change_of_the_common_bun_preload_runs_the_tests_of_every_folder_that_loads_it(selected_steps, mode) -> None:
    configurations = REPOSITORY.glob("packages/*/bunfig.toml")
    preload = Path(TEST_RUN_FOLDER).name
    preloading_packages = {str(path.parent.relative_to(REPOSITORY)) for path in configurations if preload in path.read_text()}

    steps = selected_steps(TEST_RUN_FOLDER, mode)

    assert len(preloading_packages) > 1
    assert preloading_packages <= packages_with_a_test_run(steps["packages"])
    assert "bun test" in steps["genai-host"]


def test_a_change_no_preload_loads_runs_the_tests_of_its_own_package(selected_steps) -> None:
    steps = selected_steps("packages/machine-settings/src/reader.ts", "--changed")

    assert packages_with_a_test_run(steps["packages"]) == {"packages/machine-settings"}


@pytest.mark.parametrize("mode", ["--changed", "--affected"])
def test_a_change_to_the_machine_settings_script_runs_every_python_and_package_test(selected_steps, mode) -> None:
    steps = selected_steps("scripts/machine-settings.sh", mode)

    assert "-m pytest" in steps["python"]
    assert pytest_files(steps["python"]) == set()
    assert "./test/machineSettings.test.ts" in steps["packages"]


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


def test_without_a_snapshot_of_the_files_every_step_runs_and_the_reason_is_shown(repository_copy, passed_run) -> None:
    unreadable = repository_copy / "unreadable.txt"
    unreadable.write_text("")
    unreadable.chmod(0)
    try:
        run = gates_result(repository_copy, "--dry-run", "--reuse", PYTEST_SAMPLE)
    finally:
        unreadable.unlink()

    assert run.returncode == 0, run.stdout + run.stderr
    assert "unreadable.txt" in run.stderr
    assert "passed on these files before" not in run.stdout


def test_a_pass_does_not_count_for_other_installed_python_packages(repository_copy, passed_run, tmp_path) -> None:
    # The main checkout's packages follow uv.lock only after the landing.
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
    # Else a pass that is reused every day would never expire.
    passes = list((repository_copy / ".git/check-passed").glob("*-python"))
    yesterday = time.time() - 86400
    for recorded in passes:
        os.utime(recorded, (yesterday, yesterday))

    output = run_gates(repository_copy, "--reuse", PYTEST_SAMPLE)

    assert "passed before on these files" in output
    assert passes
    assert all(recorded.stat().st_mtime < yesterday + 60 for recorded in passes)


def test_the_answer_copies_are_compared_again_after_a_change_of_a_package_the_factory_imports(repository_copy) -> None:
    # The step's key alone is computed: running openapi costs seconds.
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


def install_layout_package(packages: Path, origin: str) -> None:
    """A package `layout` in node_modules folder *packages* whose value and type are *origin*."""
    (packages / "layout").mkdir(parents=True)
    (packages / "layout/package.json").write_text('{"name": "layout", "type": "module", "exports": "./index.js"}')
    (packages / "layout/index.js").write_text(f'export default "{origin}"')
    (packages / "layout/index.d.ts").write_text(f'declare const origin: "{origin}"\nexport default origin\n')


@pytest.fixture
def root_packages(repository_copy: Path) -> Iterator[Path]:
    """The root's node_modules as a folder of its own, with a package `layout` beside the installed ones."""
    packages = repository_copy / "node_modules"
    linked_packages = packages.readlink()
    packages.unlink()
    link_installed_packages(packages, linked_packages)
    install_layout_package(packages, "root")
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


def empty_package(package: Path) -> None:
    package.unlink()
    package.mkdir()


def install_former_version(package: Path) -> None:
    empty_package(package)
    (package / "package.json").write_text('{"version": "0.0.1"}')


@pytest.fixture
def worktree(repository_copy: Path, tmp_path: Path) -> Iterator[Path]:
    """A worktree with a whole install of its own, whose change reaches the diagram service's types alone."""
    worktree = tmp_path / "worktree"
    git(repository_copy, "worktree", "add", "-q", "--detach", str(worktree))
    link_installed_packages(worktree / "node_modules", REPOSITORY / "node_modules")
    change_files(worktree, "src/c4/server.ts")
    yield worktree
    git(repository_copy, "worktree", "remove", "--force", str(worktree))


def fake_install(worktree: Path, body: str) -> None:
    """Lets `bun install` of a run in *worktree* do what *body* says."""
    home = worktree.parent / "home"
    home.mkdir()
    fake_command(home, "bun", f'[[ $1 == install ]] || exec {shutil.which("bun")} "$@"\n{body}')


PACKAGE_FAULTS = pytest.mark.parametrize(
    ("package", "damage"),
    [("typescript-7", empty_package), ("zod", Path.unlink), ("merge-queue", Path.unlink)],
    ids=["emptied package", "absent package", "missing workspace link"],
)


@PACKAGE_FAULTS
def test_a_worktree_repairs_an_incomplete_install(worktree, package, damage) -> None:
    damaged = worktree / "node_modules" / package
    damage(damaged)
    fake_install(worktree, f"rm -rf {damaged}; ln -s {REPOSITORY}/node_modules/{package} {damaged}")

    run = gates_result(worktree, "--changed", "types")

    assert run.returncode == 0, run.stdout + run.stderr
    assert (damaged / "package.json").is_file()


@PACKAGE_FAULTS
@pytest.mark.parametrize("install", ["exit 1", "exit 0"], ids=["failed install", "install without effect"])
def test_an_incomplete_install_nothing_repairs_is_a_broken_environment(worktree, package, damage, install) -> None:
    damage(worktree / "node_modules" / package)
    fake_install(worktree, install)

    run = gates_result(worktree, "--changed", "types")

    assert run.returncode == 75, run.stdout + run.stderr
    assert f"node_modules/{package}" in run.stdout
    assert "bun install --frozen-lockfile`" in run.stdout


@PACKAGE_FAULTS
def test_the_main_checkout_reports_an_incomplete_install_and_leaves_it(repository_copy, root_packages, package, damage) -> None:
    damage(root_packages / package)
    change_files(repository_copy, "src/c4/server.ts")

    run = gates_result(repository_copy, "--changed", "types")
    undo_changes(repository_copy)

    assert run.returncode == 75, run.stdout + run.stderr
    assert f"node_modules/{package}" in run.stdout
    assert "packages.lock bun install --frozen-lockfile`" in run.stdout
    assert not (root_packages / package / "package.json").exists()


@pytest.mark.parametrize("has_main_same_version", [False, True], ids=["copied before main's install", "main past the lockfile"])
def test_a_worktree_installs_when_its_copy_is_older_than_the_main_checkouts(
    worktree, root_packages, has_main_same_version
) -> None:
    install_former_version(worktree / "node_modules/zod")
    if has_main_same_version:
        install_former_version(root_packages / "zod")
    fake_install(worktree, 'touch "$HOME/installed"')

    run = gates_result(worktree, "--changed", "types")

    assert run.returncode == 0, run.stdout + run.stderr
    assert (worktree.parent / "home/installed").exists() != has_main_same_version
