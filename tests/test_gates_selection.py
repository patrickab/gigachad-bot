"""Which steps factory/gates.sh runs for a change, when it reuses a pass, and what type errors or packages fail it."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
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


@pytest.fixture(scope="module")
def selected_steps(repository_copy: Path) -> Callable[..., dict[str, str]]:
    """`selected_steps(paths, *arguments)`: the commands per step for a change of the files *paths*, one path or a tuple.

    Starting the script is nearly all of this file's time, so tests that ask the same share one run.
    """

    @cache
    def select(paths: str | tuple[str, ...], *arguments: str) -> dict[str, str]:
        change_files(repository_copy, *((paths,) if isinstance(paths, str) else paths))
        try:
            return dict(STEP_OUTPUT.findall(run_gates(repository_copy, "--dry-run", *arguments)))
        finally:
            undo_changes(repository_copy)

    return select


PYTHON_MODULE = "src/lib/foundation/text_merge.py"
PACKAGE_MODULE = "src/lib/sample_base/leaf.py"
FRONTEND_MODULE = "src/frontend/lib/domain/edgeRouting.ts"
HARNESS_CONTRACT = "packages/harness-bridge/src/contract.ts"
SETTINGS_READER = "packages/machine-settings/src/reader.ts"
DIAGRAM_SERVICE = "src/c4/workspace.ts"
DATABASE_SCHEMA = "db/schema/0057_schema.sql"
EXPLORER_ZOOM = "packages/memory-store/apps/repo-map-explorer/page/zoom.ts"
EXPLORER_STYLES = "packages/memory-store/ts/repo_map/visualize/styles.css"

# Changes that share a run: a test may only ask for what no other path of its tuple reaches.
HELPER_SETTINGS_AND_PLATFORM = ("tests/support/stores.py", SETTINGS_READER, "src/frontend/lib/platform/desktop.ts")
MODULE_AND_ZOOM = (PACKAGE_MODULE, EXPLORER_ZOOM)
DIAGRAM_SERVICE_AND_STYLES = (DIAGRAM_SERVICE, EXPLORER_STYLES)
CONFTEST_AND_FACTORY_README = ("conftest.py", "packages/agent-factory/README.md")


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


@pytest.mark.parametrize(
    "paths", [CONFTEST_AND_FACTORY_README, DATABASE_SCHEMA], ids=["root conftest", "database schema"]
)
def test_a_change_the_import_graph_cannot_judge_runs_every_python_test(selected_steps, paths) -> None:
    python_step = selected_steps(paths, "--affected")["python"]

    assert "-m pytest" in python_step
    assert pytest_files(python_step) == set()


PACKAGE_TEST = "src/lib/sample_base/tests/test_leaf.py"
USING_PACKAGE_TEST = "src/lib/sample_user/tests/test_user.py"
UNRELATED_PACKAGE_TEST = "src/lib/sample_other/tests/test_other.py"
JOINING_TEST = "tests/test_sample_join.py"
PYTHON_PACKAGE_FILES = {
    "src/lib/sample_base/__init__.py": "",
    "src/lib/sample_base/pyproject.toml": "",
    PACKAGE_MODULE: "LEAF = 1\n",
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


def test_a_changed_module_runs_the_tests_that_import_it_and_those_that_read_the_sources(python_packages, selected_steps) -> None:
    selected = pytest_files(selected_steps(MODULE_AND_ZOOM, "--affected")["python"])

    reading_the_sources = "tests/test_jupyter.py"
    assert {PACKAGE_TEST, USING_PACKAGE_TEST, JOINING_TEST, reading_the_sources} <= selected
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


def test_a_test_helper_is_never_handed_to_pytest(selected_steps) -> None:
    selected = pytest_files(selected_steps(HELPER_SETTINGS_AND_PLATFORM, "--affected")["python"])

    test_using_the_helper = "src/lib/assistant/tests/test_image_paths.py"
    assert test_using_the_helper in selected
    assert all(Path(path).name.startswith("test_") for path in selected)


@pytest.mark.parametrize("mode", ["--changed", "--affected"])
def test_the_changelog_every_landing_writes_reaches_no_step(selected_steps, mode) -> None:
    assert selected_steps(("CHANGELOG.md", "README.md"), mode) == {}


def test_affected_checks_types_and_openapi_but_neither_lint_nor_a_size(selected_steps) -> None:
    steps = selected_steps(CONFTEST_AND_FACTORY_README, "--affected")

    assert "openapi:generate" in steps["openapi"]
    assert ANSWERS_COPY_CHECK in steps["openapi"]
    assert "tsc" in steps["types"]
    assert type_checked_packages(steps["types"]) == every_package()
    assert type_checked_packages(steps["packages"]) == []
    assert "lint" not in steps
    assert not re.search(r"bun run gates", steps["packages"])


FACTORY_SCHEMAS = "packages/agent-factory/src/answer-schemas.ts"
GENAI_HOST_SCHEMAS = "genai-host/src/answer-schemas.ts"
FRONTEND_ANSWERS = "src/frontend/lib/factory-answers/actions.json"
CHECKED_ANSWER_TYPES = "src/frontend/lib/domain/brainstorm.ts"


# One path per pattern of the script. The generated models are Python modules like any other.
@pytest.mark.parametrize("path", [FACTORY_SCHEMAS, GENAI_HOST_SCHEMAS, FRONTEND_ANSWERS, CHECKED_ANSWER_TYPES, PYTHON_MODULE])
def test_a_change_of_an_answer_schema_or_a_file_generated_from_it_compares_them(selected_steps, path) -> None:
    assert ANSWERS_COPY_CHECK in selected_steps(path, "--changed")["openapi"]


def test_a_changed_package_has_its_types_checked(selected_steps) -> None:
    steps = selected_steps(FACTORY_SCHEMAS, "--changed")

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


def test_a_change_of_cases_the_two_languages_share_runs_the_tests_of_both(selected_steps) -> None:
    steps = selected_steps("src/frontend/lib/__tests__/fuzzyCases.json", "--changed")

    assert {"python", "frontend"} <= set(steps)
    assert pytest_files(steps["python"]) == set()


@pytest.mark.parametrize("path", [HARNESS_CONTRACT, EXPLORER_ZOOM])
def test_a_change_of_a_package_module_the_frontend_compiles_against_checks_its_types(selected_steps, path) -> None:
    steps = selected_steps(path, "--changed")

    checked = next(line for line in steps["types"].splitlines() if line.startswith("checked: "))
    assert "frontend" in checked.split()


def test_a_changed_package_also_has_the_types_of_its_dependents_checked(selected_steps) -> None:
    steps = selected_steps(HARNESS_CONTRACT, "--changed")

    dependents = ["packages/agent-catalogues", "packages/agent-factory"]
    assert type_checked_packages(steps["types"]) == [*dependents, "packages/harness-bridge"]
    assert not any(dependent in steps["packages"] for dependent in dependents)


UNCHANGED = ()


@pytest.mark.parametrize(
    "arguments", [[], ["packages"], ["types", "packages/memory-store:types"]], ids=["full", "packages alone", "named twice"]
)
def test_a_run_checks_the_types_of_each_package_once(selected_steps, arguments) -> None:
    steps = selected_steps(UNCHANGED, *arguments)

    assert type_checked_packages("".join(steps.values())) == every_package()


def test_a_pass_that_left_the_types_to_the_types_step_does_not_count_without_it(repository_copy, sample_package) -> None:
    (sample_package / "package.json").write_text('{"scripts": {\n"types": "exit 1"\n}}')
    target = "packages/sample:types"

    with fake_typescript(repository_copy, "exit 0"):
        with_types_step = gates_result(repository_copy, "--changed", "--reuse", "types", target)
    alone = gates_result(repository_copy, "--reuse", target)

    assert "== packages: passed" in with_types_step.stdout
    assert "-- failed: packages/sample:types" in with_types_step.stdout
    assert alone.returncode == 1


def test_the_full_run_leaves_the_factory_scenarios_to_its_release(selected_steps) -> None:
    packages_step = selected_steps(UNCHANGED)["packages"]

    assert "./src/task/gates.test.ts" in packages_step
    assert "src/scenarios/" not in packages_step


NO_TESTS_OF_A_WAVE_TASK = [
    FRONTEND_MODULE,
    "tests/support/stores.py",
    "tests/test_deleted.py",
    "packages/agent-factory/src/scenarios/scenarios-wave.test.ts",
]


def test_a_wave_task_runs_only_the_test_files_it_changed(repository_copy) -> None:
    own_tests = ["tests/test_gates_selection.py", "packages/agent-factory/src/task/gates.test.ts"]
    run = run_own_tests(repository_copy, [*NO_TESTS_OF_A_WAVE_TASK, *own_tests], "--reuse", "--dry-run")

    assert run.returncode == 0, run.stdout + run.stderr
    selected = dict(STEP_OUTPUT.findall(run.stdout))
    assert set(selected) == {"python", "packages"}
    assert pytest_files(selected["python"]) == {"tests/test_gates_selection.py"}
    assert re.findall(r"\S+\.test\.ts", selected["packages"]) == ["./src/task/gates.test.ts"]


def test_a_wave_task_without_a_test_of_its_own_runs_no_step(repository_copy) -> None:
    run = run_own_tests(repository_copy, NO_TESTS_OF_A_WAVE_TASK, "--reuse", "--dry-run")

    assert run.returncode == 0, run.stdout + run.stderr
    assert STEP_OUTPUT.findall(run.stdout) == []


API_TYPES_CHECK = "openapi:generate -- --check"
MANIFESTS_CHECK = "tests/test_package_manifests.py"


FACTORY_TESTS = {f"packages/agent-factory/src/{name}.test.ts" for name in ("area-order", "pi/no-core-import", "answers")}
CONTRACT_TESTS = {
    f"packages/agent-factory/src/agents/{name}.test.ts" for name in ("agent-contracts", "role-child", "tool-server")
}
PLUGIN_TESTS = {"packages/memory-store/ts/plugin-kit.test.ts"}
DEPLOY_TESTS = {"tests/test_deploy_units.py"}
ANSWERS_COPY_TESTS = {"tests/test_factory_answers_copy.py"}
HOVER_CONTROL_TESTS = {"src/frontend/__tests__/hiddenUntilHover.test.ts"}


def selected_test_files(output: str) -> set[str]:
    """The test files the dry run *output* runs, the manifests' aside."""
    steps = dict(STEP_OUTPUT.findall(output))
    python_step = steps.get("python", "")
    frontend_files = {f"src/frontend/{file}" for file in re.findall(r"__tests__/\S+\.test\.ts", steps.get("frontend", ""))}
    package_runs = re.findall(r"^-- (packages/\S+)\n(bun test .*)$", output, re.M)
    package_files = {f"{package}/{file}" for package, command in package_runs for file in re.findall(r" \./(\S+)", command)}
    return (pytest_files(python_step) | package_files | frontend_files) - {MANIFESTS_CHECK}


@pytest.mark.parametrize(
    ("changed", "checks", "tests"),
    [
        (["src/backend/routes/files.py"], [API_TYPES_CHECK, MANIFESTS_CHECK], set()),
        (["src/lib/host_files/git_diff.py"], [API_TYPES_CHECK, MANIFESTS_CHECK], set()),
        (["src/lib/host_files/pyproject.toml"], [MANIFESTS_CHECK], set()),
        (["pyproject.toml"], [MANIFESTS_CHECK], set()),
        ([HARNESS_CONTRACT], [ANSWERS_COPY_CHECK], set()),
        ([GENAI_HOST_SCHEMAS], [ANSWERS_COPY_CHECK], set()),
        (["src/lib/factory_client/generated_models.py"], [API_TYPES_CHECK, ANSWERS_COPY_CHECK, MANIFESTS_CHECK], set()),
        ([FRONTEND_ANSWERS], [ANSWERS_COPY_CHECK], set()),
        ([CHECKED_ANSWER_TYPES], [ANSWERS_COPY_CHECK], set()),
        (["agents/scout.md"], [ANSWERS_COPY_CHECK], set()),
        (["src/frontend/lib/client/generated/openapi.ts"], [API_TYPES_CHECK], set()),
        (
            [
                "src/frontend/components/ui/BoardColumn.tsx",
                "packages/agent-factory/src/task/gates.test.ts",
                "src/lib/foundation/tests/test_text_merge.py",
                ".docs/agent-factory.md",
            ],
            [],
            HOVER_CONTROL_TESTS,
        ),
        (["src/frontend/app/globals.css"], [], HOVER_CONTROL_TESTS),
        (["src/config.py", FACTORY_SCHEMAS], [API_TYPES_CHECK, ANSWERS_COPY_CHECK, MANIFESTS_CHECK], FACTORY_TESTS),
        (["packages/agent-factory/src/task/gates.ts"], [ANSWERS_COPY_CHECK], FACTORY_TESTS),
        (["packages/agent-factory/src/answer-shapes.json"], [], FACTORY_TESTS),
        (["packages/agent-factory/package.json"], [], FACTORY_TESTS),
        (["agents/contracts/coder-done.ts"], [ANSWERS_COPY_CHECK], CONTRACT_TESTS),
        (["packages/memory-store/ts/changelog/git.ts"], [ANSWERS_COPY_CHECK], PLUGIN_TESTS),
        (["deploy/gigachad-bot.service"], [], DEPLOY_TESTS),
        (["packages/memory-store/ts/repo_map/deploy/run-repo-map-explorer.sh"], [], DEPLOY_TESTS),
        (["run-backend.sh"], [], DEPLOY_TESTS),
        (["run-preview-gate.sh"], [], DEPLOY_TESTS),
        (["scripts/machine-settings.sh"], [], DEPLOY_TESTS),
        ([SETTINGS_READER], [ANSWERS_COPY_CHECK], DEPLOY_TESTS),
        (["src/lib/foundation/addresses.py"], [API_TYPES_CHECK, MANIFESTS_CHECK], DEPLOY_TESTS),
        (["tests/shell.py"], [], DEPLOY_TESTS),
        (["scripts/sync-factory-answers.sh"], [ANSWERS_COPY_CHECK], ANSWERS_COPY_TESTS),
        (["packages/agent-factory/scripts/generate-models.ts"], [ANSWERS_COPY_CHECK], ANSWERS_COPY_TESTS),
    ],
    ids=lambda value: " ".join(value) if isinstance(value, list) else "",
)
def test_a_wave_task_checks_what_its_paths_can_break_beside_its_own_tests(repository_copy, changed, checks, tests) -> None:
    run = run_own_tests(repository_copy, changed, "--dry-run")

    assert run.returncode == 0, run.stdout + run.stderr
    assert [check for check in (API_TYPES_CHECK, ANSWERS_COPY_CHECK, MANIFESTS_CHECK) if check in run.stdout] == checks
    assert selected_test_files(run.stdout) - set(changed) == tests


def test_a_wave_tasks_pass_of_one_comparison_does_not_count_for_the_whole_step(repository_copy) -> None:
    changed = [FRONTEND_ANSWERS]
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


def test_affected_builds_the_desktop_app_for_a_changed_platform_module(selected_steps) -> None:
    assert "desktop" in selected_steps(HELPER_SETTINGS_AND_PLATFORM, "--affected")


def test_a_package_imported_by_name_runs_the_tests_of_its_users(selected_steps) -> None:
    assert "engine.test.ts" in selected_steps(HELPER_SETTINGS_AND_PLATFORM, "--affected")["genai-host"]


def test_a_package_runs_the_test_files_on_disk(repository_copy, selected_steps) -> None:
    (repository_copy / "packages/harness-bridge/test/places/merge.test.ts").unlink()

    steps = selected_steps("packages/harness-bridge/test/places/new.test.ts", "--affected")

    assert "./test/places/new.test.ts" in steps["packages"]
    assert "./test/places/merge.test.ts" not in steps["packages"]


@pytest.mark.parametrize(
    ("paths", "mode"), [(DIAGRAM_SERVICE, "--changed"), (DIAGRAM_SERVICE_AND_STYLES, "--affected")], ids=["changed", "affected"]
)
def test_a_change_to_the_diagram_service_checks_its_types_and_runs_its_tests_and_the_python_tests_that_start_it(
    selected_steps, paths, mode
) -> None:
    steps = selected_steps(paths, mode)

    assert "tsc --noEmit -p src/c4" in steps["types"]
    assert "node --test" in steps["c4"]
    assert "-m pytest" in steps["python"]


def test_a_change_to_the_diagram_service_runs_no_tests_of_the_frontend_or_genai_host(selected_steps) -> None:
    assert not {"frontend", "genai-host"} & set(selected_steps(DIAGRAM_SERVICE, "--changed"))


def test_a_change_of_the_typescript_recorder_checks_the_packages_that_depend_on_it(selected_steps) -> None:
    steps = selected_steps("perf/recorder.ts", "--changed")

    assert "test/pi/perfRecords.test.ts" in steps["packages"]
    assert "packages/harness-bridge" in type_checked_packages(steps["types"])


NO_KNOWN_PART = [("pyproject.toml", "--changed"), ("scripts/machine-settings.sh", "--affected")]


@pytest.mark.parametrize(("path", "mode"), NO_KNOWN_PART)
def test_a_change_of_no_known_part_runs_every_python_and_package_test(selected_steps, path, mode) -> None:
    steps = selected_steps(path, mode)

    assert "-m pytest" in steps["python"]
    assert pytest_files(steps["python"]) == set()
    assert packages_with_a_test_run(steps["packages"]) == set(every_package())


TY = "-m ty check"
IMPORT_RULES = "lint_imports_command()"


@pytest.mark.parametrize(
    ("paths", "mode"),
    [(PYTHON_MODULE, "--changed"), (MODULE_AND_ZOOM, "--affected"), *NO_KNOWN_PART],
    ids=["changed module", "affected module", "changed manifest", "affected script"],
)
def test_a_change_of_a_python_source_runs_ty_and_the_import_rules(python_packages, selected_steps, paths, mode) -> None:
    steps = selected_steps(paths, mode)

    assert TY in steps["types"]
    assert "".join(steps.values()).count(IMPORT_RULES) == 1
    assert IMPORT_RULES in steps["types"]


@pytest.mark.parametrize(
    ("paths", "projects"),
    [(PYTHON_MODULE, ""), ((PYTHON_MODULE, "pi-extensions/files.ts"), " genai-host pi-extensions")],
    ids=["python alone", "with an extension"],
)
def test_a_python_change_checks_only_the_typescript_projects_it_also_touches(selected_steps, paths, projects) -> None:
    steps = selected_steps(paths, "--changed")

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


def test_a_change_of_the_frontend_alone_checks_no_other_typescript_project(selected_steps) -> None:
    assert "checked: frontend" in selected_steps(FRONTEND_MODULE, "--changed")["types"].splitlines()


@pytest.mark.parametrize(
    ("paths", "mode"), [(FRONTEND_MODULE, "--changed"), (CONFTEST_AND_FACTORY_README, "--affected")], ids=["changed", "affected"]
)
def test_a_change_without_a_python_source_runs_neither_ty_nor_the_import_rules(selected_steps, paths, mode) -> None:
    steps = selected_steps(paths, mode)

    assert "tsc" in steps["types"]
    assert TY not in steps["types"]
    assert IMPORT_RULES not in "".join(steps.values())


def test_a_change_of_the_explorers_units_runs_the_python_tests_that_read_them(selected_steps) -> None:
    steps = selected_steps("packages/memory-store/ts/repo_map/deploy/repo-map-explorer.service", "--changed")

    assert set(steps) == {"packages", "types", "genai-host", "python"}


@pytest.mark.parametrize(
    ("paths", "mode", "frontend_tests"),
    [
        (EXPLORER_ZOOM, "--changed", "--changed"),
        (MODULE_AND_ZOOM, "--affected", "lib/platform/__tests__/platform.test.ts"),
        (EXPLORER_STYLES, "--changed", "every"),
        (DIAGRAM_SERVICE_AND_STYLES, "--affected", "every"),
    ],
    ids=["changed zoom", "affected zoom", "changed styles", "affected styles"],
)
def test_a_change_of_the_explorers_zoom_or_styles_runs_the_frontend_tests_that_read_them(
    python_packages, selected_steps, paths, mode, frontend_tests
) -> None:
    steps = selected_steps(paths, mode)

    assert "vitest run" in steps["frontend"]
    if frontend_tests == "every":
        assert not re.search(r"--changed|\.test\.", steps["frontend"])
    else:
        assert frontend_tests in steps["frontend"]
    assert re.search(r"^-- packages/memory-store$", steps["packages"], re.M)


@pytest.mark.parametrize("module", ["repo-map/canvas-lib.ts", "wheelGestures.ts", "twoFingerGesture.ts"])
def test_a_change_of_a_frontend_module_the_explorer_imports_checks_its_package(selected_steps, module) -> None:
    steps = selected_steps(f"src/frontend/lib/{module}", "--changed")

    assert set(steps) == {"lint", "types", "frontend", "packages"}
    assert re.search(r"^-- packages/memory-store$", steps["packages"], re.M)


@pytest.mark.parametrize("folder", ["", "notes/", "visualize/"])
def test_a_change_of_the_repo_maps_data_shapes_checks_the_frontends_types(selected_steps, folder) -> None:
    steps = selected_steps(f"packages/memory-store/ts/repo_map/{folder}types.ts", "--changed")

    assert re.search(r"^checked: frontend\b", steps["types"], re.M)


@pytest.mark.parametrize(
    ("path", "projects"),
    [("src/c4/wire.ts", "frontend c4"), ("src/c4/layout.ts", "frontend c4"), (DIAGRAM_SERVICE, "c4")],
)
def test_a_change_of_the_diagram_service_checks_the_frontend_only_for_files_it_compiles_against(
    selected_steps, path, projects
) -> None:
    steps = selected_steps(path, "--changed")

    assert f"checked: {projects}" in steps["types"].splitlines()


FULL_RUN_STEPS = set(STEPS.split("|")) - {"desktop"}


def without_temporary_names(steps: dict[str, str]) -> dict[str, str]:
    return {step: re.sub(r"\b(gates|tmp)\.\w+", r"\1", commands) for step, commands in steps.items()}


@pytest.mark.parametrize(
    ("path", "desktop_steps"),
    [("src/desktop/build.rs", {"desktop"}), (DATABASE_SCHEMA, set())],
    ids=["reaching the app", "not reaching the app"],
)
def test_with_changed_desktop_adds_only_a_reached_desktop_build_to_the_full_run(selected_steps, path, desktop_steps) -> None:
    steps = without_temporary_names(selected_steps(path, "--with-changed-desktop"))
    full_run = without_temporary_names(selected_steps(UNCHANGED))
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


def test_a_change_to_the_machine_settings_runs_the_python_tests_that_read_them(selected_steps) -> None:
    changed = selected_steps(SETTINGS_READER, "--changed")
    affected = selected_steps(HELPER_SETTINGS_AND_PLATFORM, "--affected")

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
    steps = selected_steps(SETTINGS_READER, "--changed")

    assert packages_with_a_test_run(steps["packages"]) == {"packages/machine-settings"}


@pytest.mark.parametrize(
    ("fixed_path", "is_reused"),
    [
        ("src/desktop/build.rs", True),
        (PYTHON_MODULE, False),
        ("factory/gates.sh", False),
        # Reaches no Python step, but Python tests select from the whole tree.
        (FRONTEND_MODULE, False),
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
    fake_command(environment / "bin", "python3", f'PYTHONPATH="{tmp_path}:$PYTHONPATH" exec {installed}/bin/python3 "$@"')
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


EMPTIED_PACKAGE, ABSENT_PACKAGE, UNLINKED_WORKSPACE_PACKAGE = "typescript-7", "zod", "merge-queue"
DAMAGED_PACKAGES = [EMPTIED_PACKAGE, ABSENT_PACKAGE, UNLINKED_WORKSPACE_PACKAGE]


def damage_install(packages: Path) -> None:
    empty_package(packages / EMPTIED_PACKAGE)
    (packages / ABSENT_PACKAGE).unlink()
    (packages / UNLINKED_WORKSPACE_PACKAGE).unlink()


def assert_every_fault_is_named(output: str) -> None:
    """Each kind of fault, so that none hides behind another of the same install."""
    assert [package for package in DAMAGED_PACKAGES if f"node_modules/{package}" not in output] == []


def test_a_worktree_repairs_an_incomplete_install(worktree) -> None:
    packages = worktree / "node_modules"
    damage_install(packages)
    links = [f"rm -rf {packages / name}; ln -s {REPOSITORY}/node_modules/{name} {packages / name}" for name in DAMAGED_PACKAGES]
    fake_install(worktree, "\n".join(links))

    run = gates_result(worktree, "--changed", "types")

    assert run.returncode == 0, run.stdout + run.stderr
    assert all((packages / name / "package.json").is_file() for name in DAMAGED_PACKAGES)


@pytest.mark.parametrize("install", ["exit 1", "exit 0"], ids=["failed install", "install without effect"])
def test_an_incomplete_install_nothing_repairs_is_a_broken_environment(worktree, install) -> None:
    damage_install(worktree / "node_modules")
    fake_install(worktree, install)

    run = gates_result(worktree, "--changed", "types")

    assert run.returncode == 75, run.stdout + run.stderr
    assert_every_fault_is_named(run.stdout)
    assert "bun install --frozen-lockfile`" in run.stdout


def test_the_main_checkout_reports_an_incomplete_install_and_leaves_it(repository_copy, root_packages) -> None:
    damage_install(root_packages)
    change_files(repository_copy, "src/c4/server.ts")

    run = gates_result(repository_copy, "--changed", "types")
    undo_changes(repository_copy)

    assert run.returncode == 75, run.stdout + run.stderr
    assert_every_fault_is_named(run.stdout)
    assert "packages.lock bun install --frozen-lockfile`" in run.stdout
    assert not any((root_packages / name / "package.json").exists() for name in DAMAGED_PACKAGES)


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
