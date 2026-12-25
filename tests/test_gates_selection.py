"""Which steps and tests factory/gates.sh selects for a change, read from its dry run, how it judges flaky tests, which
skipped tests it names, that a run leaves nothing behind, what it takes from the machine file and the main checkout, and
the test times a full run records.

Runs in a committed copy of this working tree, so the import graph and the selected test files are the real ones. Only
the sources of UNREAD_PARTS are emptied there: no test may expect an import between them.
"""

from collections.abc import Callable, Iterator
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

import pytest

from tests.conftest import still_running
from tests.shell import REPOSITORY, environment_with, fake_command

STEPS = "lint|types|python|frontend|genai-host|packages|openapi|c4|desktop"
STEP_OUTPUT = re.compile(rf"^-- ({STEPS})\n(.*?)(?=^-- [a-z-]+$|^all passed)", re.M | re.S)
# Half of the repository's code, whose imports no test here asks about: parsing it would take most of this file's time.
UNREAD_PARTS = ("src/frontend/", "packages/agent-factory/")
EMPTY_MODULE = "export {};\n"
BROAD_SUITE_FILES = 40
RUN_START_SECONDS = 120
CLEAN_UP_SECONDS = 30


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
            if name.startswith(UNREAD_PARTS) and source.suffix in {".ts", ".tsx"}:
                (copy / name).write_text(EMPTY_MODULE)
            else:
                shutil.copy(source, copy / name)
    git(copy, "init", "-q", "-b", "master")
    git(copy, "add", "-A")
    git(copy, "commit", "-q", "-m", "base")
    (copy / "node_modules").symlink_to(REPOSITORY / "node_modules")
    (copy / ".venv").symlink_to(sys.prefix)
    return copy


def gates_result(repository: Path, *arguments: str, **variables: str) -> subprocess.CompletedProcess[str]:
    """A finished run with an empty home and a Docker without images, so it starts no database.

    The import graph is parsed without workers: each costs more CPU time to start than it saves here.
    """
    home = repository.parent / "home"
    home.mkdir(exist_ok=True)
    fake_command(home, "docker", "echo 'No such image' >&2; exit 1")
    fake_command(home, "bun", f'REPO_MAP_PARSE_WORKERS=0 exec {shutil.which("bun")} "$@"')
    environment = environment_with(home, **{"HOME": str(home), "FACTORY_SLOT_HELD": "1", **variables})
    command = ["bash", "factory/gates.sh", *arguments]
    return subprocess.run(command, cwd=repository, env=environment, text=True, capture_output=True, check=False)


def run_gates(repository: Path, *arguments: str, **variables: str) -> str:
    """The output of a passing run."""
    run = gates_result(repository, *arguments, **variables)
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

    reading_the_sources = {"tests/test_desktop_origin.py", "tests/test_jupyter.py"}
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
    assert not re.search(r"bun run gates", steps["packages"])


def test_the_full_run_leaves_the_factory_scenarios_to_its_release(repository_copy) -> None:
    packages_step = run_gates(repository_copy, "--dry-run", "packages")

    assert "./src/task/gates.test.ts" in packages_step
    assert "src/scenarios/" not in packages_step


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


@pytest.mark.parametrize("mode", ["--changed", "--affected"])
def test_a_change_to_the_diagram_service_runs_its_tests_and_the_python_tests_that_start_it(selected_steps, mode) -> None:
    steps = selected_steps("src/c4/workspace.ts", mode)

    assert "node --test" in steps["c4"]
    assert "-m pytest" in steps["python"]
    assert not {"frontend", "genai-host"} & set(steps)


def test_a_change_of_no_known_part_checks_every_package(selected_steps) -> None:
    assert "packages/memory-store" in selected_steps("pyproject.toml", "--changed")["packages"]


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
def passed_test(repository_copy: Path) -> str:
    """A test whose pass on the committed files is recorded. A named test is the only step quick enough to really run."""
    test_file = "tests/test_text_merge.py"
    run_gates(repository_copy, "--reuse", test_file)
    return test_file


@pytest.mark.parametrize(
    ("fixed_path", "is_reused"),
    [("src/frontend/lib/domain/edgeRouting.ts", True), ("src/lib/text_merge.py", False), ("factory/gates.sh", False)],
)
def test_a_pass_is_reused_until_a_file_the_step_reads_changes(selected_steps, passed_test, fixed_path, is_reused) -> None:
    after_fix = selected_steps(fixed_path, "--reuse", passed_test)["python"]

    assert ("skipped" in after_fix) == is_reused


def test_a_pass_of_one_test_does_not_count_for_the_whole_step(repository_copy, passed_test) -> None:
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
    assert run.stderr.splitlines()[-1] == "rerun: factory/gates.sh packages/sample/b.test.ts"


@pytest.mark.parametrize(
    ("workers", "rerun_target"),
    [("1", "packages/sample:test"), ("2", "packages/sample/b.test.ts")],
    ids=["the only worker: the run broke off", "one of two workers: the other files ran"],
)
def test_a_flaky_file_does_not_hide_one_that_ends_its_worker(repository_copy, sample_package, workers, rerun_target) -> None:
    (sample_package / "b.test.ts").write_text(EXITING_TEST)

    run = gates_result(repository_copy, "packages/sample:test", FACTORY_TEST_JOBS=workers)

    assert run.returncode == 1
    assert rerun_target in run.stderr.splitlines()[-1].split()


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
    caller = {"GIGACHAD_MACHINE_FILE": str(machine_file)}
    if variable == "XDG_CONFIG_HOME":
        # Empty counts as not set: tests/__init__.py names a file, which would win.
        caller = {"GIGACHAD_MACHINE_FILE": "", "XDG_CONFIG_HOME": str(machine_file.parents[1])}

    assert "--parallel=3 " in run_gates(repository_copy, "--dry-run", "packages/sample:test", **caller)
    run_gates(repository_copy, "packages/sample:test", **caller)


def test_factory_slot_books_by_the_machine_file_its_command_does_not_see(repository_copy, sample_package, machine_file) -> None:
    (sample_package / "a.test.ts").write_text(SEES_NO_MACHINE_FILE_TEST)
    seen_by_slot = machine_file.with_name("seen-by-slot")
    slot_command = machine_file.with_name("slot-command")
    home = repository_copy.parent / "home"
    home.mkdir(exist_ok=True)
    slot = f"""
        [[ $1 == slot ]] || {{ echo "factory slot"; exit; }}
        echo "$GIGACHAD_MACHINE_FILE" >{seen_by_slot}
        shift 2
        printf '%s\\n' "$@" >{slot_command}
        exec "$@"
    """
    fake_command(home, "factory", slot)

    run_gates(repository_copy, "packages/sample:test", FACTORY_SLOT_HELD="", GIGACHAD_MACHINE_FILE=str(machine_file))

    (home / "factory").unlink()
    assert seen_by_slot.read_text().strip() == str(machine_file)
    # The core budget names a command by what follows `env NAME=value ...`: an option of env would become the name.
    env, *words = slot_command.read_text().splitlines()
    command_words = [word for word in words[: words.index("bun")] if not re.match(r"[A-Za-z_]\w*=", word)]
    assert (env, command_words) == ("env", [])


def test_a_refused_machine_file_is_a_broken_environment_unless_the_workers_are_booked(
    repository_copy, sample_package, machine_file
) -> None:
    machine_file.write_text("cores: many\n")
    arguments = ["--dry-run", "packages/sample:test"]

    run = gates_result(repository_copy, *arguments, GIGACHAD_MACHINE_FILE=str(machine_file))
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
    output = run_gates(repository_copy, "genai-host/samples/a.test.ts")

    assert re.search(r"^flaky: .*genai-host/samples/a\.test\.ts$", output, re.M)


@pytest.mark.parametrize("failing_test", [FAILING_TEST, EXITING_TEST], ids=["fails", "exits"])
def test_genai_host_test_files_that_fail_again_are_all_the_rerun_line_names(repository_copy, genai_host_samples, failing_test) -> None:
    """The second one to run again is named too, also when it exits without naming a failure."""
    (genai_host_samples / "b.test.ts").write_text(FAILING_TEST)
    (genai_host_samples / "c.test.ts").write_text(failing_test)
    samples = [f"genai-host/samples/{name}.test.ts" for name in "abc"]

    run = gates_result(repository_copy, *samples, FACTORY_TEST_JOBS="2")

    assert run.returncode == 1
    assert run.stderr.splitlines()[-1] == f"rerun: factory/gates.sh {samples[1]} {samples[2]}"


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


@pytest.fixture
def skipping_tests(repository_copy: Path) -> Iterator[list[str]]:
    """A test file per step: all but genai-host's skip tests, the package's fails too."""
    samples = {
        "tests/test_skipping.py": SKIPPING_PYTEST,
        "src/frontend/skipping.test.ts": SKIPPING_VITEST,
        "genai-host/skipping.test.ts": PASSING_BUN,
        "packages/memory-store/skipping.test.ts": SKIPPING_BUN,
        "src/c4/skipping.test.ts": SKIPPING_NODE,
    }
    links = [repository_copy / "src/frontend/node_modules", repository_copy / "src/c4/node_modules"]
    links[0].symlink_to(REPOSITORY / "src/frontend/node_modules")
    links[1].symlink_to(repository_copy)  # the sample imports no package
    for path, source in samples.items():
        (repository_copy / path).write_text(source)
    yield list(samples)
    for path in [*links, *(repository_copy / sample for sample in samples)]:
        path.unlink()


def test_skipped_tests_are_named_with_their_reason_below_a_passed_or_failed_step(repository_copy, skipping_tests) -> None:
    run = gates_result(repository_copy, *skipping_tests)

    assert run.returncode == 1
    verdicts = run.stdout.split("\n-- python\n")[0]
    skipped_by_step = {
        step: re.findall(r"^skipped: (.*)$", lines, re.M)
        for step, lines in re.findall(r"^== (\S+): (?:passed|failed)\n((?:(?!==).*\n?)*)", verdicts, re.M)
    }
    python_file = "tests/test_skipping.py"
    assert skipped_by_step == {
        "python": [
            f"2 tests (no tool): {python_file} > test_first, {python_file} > test_second[a - b]",
            f"1 test (no network): {python_file} > test_third",
        ],
        "frontend": ["1 test: src/frontend/skipping.test.ts > group > off"],
        "genai-host": [],
        "packages": ["1 test: packages/memory-store/skipping.test.ts > group > off"],
        "c4": ["1 test (no layout): off (really)", "1 test: silent"],
    }


def test_a_reused_pass_still_names_its_skipped_tests(repository_copy) -> None:
    sample = repository_copy / "tests/test_skipping.py"
    sample.write_text(SKIPPING_PYTEST)
    outputs = [run_gates(repository_copy, "--reuse", "tests/test_skipping.py") for _ in range(2)]
    sample.unlink()

    assert "passed before on these files" in outputs[1]
    first, reused = (re.findall(r"^skipped: .*$", output, re.M) for output in outputs)
    assert first == reused != []


def test_a_worktree_takes_the_diagram_services_packages_from_the_main_checkout(repository_copy, tmp_path) -> None:
    packages = repository_copy / "src/c4/node_modules"
    (packages / "layout").mkdir(parents=True)
    (packages / "layout/index.js").write_text('module.exports = "main checkout"')
    worktree = tmp_path / "worktree"
    git(repository_copy, "worktree", "add", "-q", "--detach", str(worktree))
    (worktree / "src/c4/packages.test.ts").write_text('import layout from "layout";\nif (layout !== "main checkout") throw layout;\n')

    run = gates_result(worktree, "src/c4/packages.test.ts", FACTORY_TEST_JOBS="1")

    in_main_checkout = sorted(path.name for path in packages.rglob("*"))
    git(repository_copy, "worktree", "remove", "--force", str(worktree))
    shutil.rmtree(packages)
    assert run.returncode == 0, run.stdout + run.stderr
    assert in_main_checkout == ["index.js", "layout"]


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
    for suite, pattern in (("tests", "test_*.py"), ("genai-host", "*.test.ts")):
        for test_file in (repository_copy / suite).rglob(pattern):
            test_file.unlink()
    (repository_copy / "tests/conftest.py").unlink()  # its imports cost every worker a second, and no test here needs it
    (repository_copy / "tests/test_times.py").write_text(PYTEST_TIMES)
    for name in "ab":  # two files, so that bun really runs them in parallel
        (repository_copy / f"genai-host/{name}.test.ts").write_text(BUN_TIMES)
    try:
        run_gates(repository_copy, "python", "genai-host", FACTORY_TEST_JOBS="2")
    finally:
        git(repository_copy, "checkout", "-q", ".")
        git(repository_copy, "clean", "-fdq")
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
    timed, *narrow = [check_logs / f"20200101-0000{number:02}-1" for number in range(26)]
    for age, run in enumerate([*reversed(narrow), timed], start=1):
        run.mkdir(parents=True)
        (run / ("times-python.json" if run == timed else "python")).touch()
        os.utime(run, (time.time() - age * 60,) * 2)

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
