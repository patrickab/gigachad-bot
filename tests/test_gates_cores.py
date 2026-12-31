"""How many cores factory/gates.sh takes for its test runners, from the machine file or by booking them with `factory slot`."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
import re
import shutil

import pytest

from tests.shell import fake_command
from tests.support.gates import (
    PASSING_BUN,
    gates_result,
    genai_host_samples_fixture,  # noqa: F401
    git,
    repository_copy_fixture,  # noqa: F401
    run_events,
    run_gates,
    sample_package_fixture,  # noqa: F401
    sample_tests,
)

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


BOOKED_CORES = 3
FAKE_SLOT = f"""
[[ $1 == slot ]] || {{ echo "factory slot"; exit; }}
[[ $2 == --use && $4 == -- ]] || exit 2
echo "slot $3 $GIGACHAD_MACHINE_FILE" >>"$HOME/events"
shift 4
printf '%s\\n' "$@" >"$HOME/slot-command"
FACTORY_TEST_JOBS={BOOKED_CORES} FACTORY_SLOT_HELD=1 exec "$@"
"""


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
    words = (repository_copy.parent / "home/slot-command").read_text().splitlines()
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


BUN_STUB = """
for argument in "$@"; do [[ $argument != --parallel=* ]] || echo "${PWD##*/} ${argument#*=}" >>"$HOME/events"; done
echo "Ran 1 test across 1 file."
"""


@pytest.fixture
def large_run_workers(repository_copy: Path) -> Iterator[Callable[[int], dict[str, int]]]:
    """`large_run_workers(cores)`: the workers each suite gets in a full run of python and all packages on so many cores."""
    home = repository_copy.parent / "home"
    sample = "tests/test_first_sample.py"
    second_sample = "tests/test_second_sample.py"

    def workers(cores: int) -> dict[str, int]:
        (home / "events").unlink(missing_ok=True)
        run_gates(repository_copy, "python", "packages", FACTORY_TEST_JOBS=str(cores))
        events = "\n".join(run_events(repository_copy))
        return {suite: int(count) for suite, count in re.findall(r"^(pytest|agent-factory)(?: workers=| )(\d+)$", events, re.M)}

    with sample_tests(repository_copy, dict.fromkeys([sample, second_sample], WORKER_COUNT_PYTEST)):
        # The python step in full runs what `testpaths` names.
        (repository_copy / "pyproject.toml").write_text(f'[tool.pytest.ini_options]\ntestpaths = ["{sample}", "{second_sample}"]\n')
        home.mkdir(exist_ok=True)
        fake_command(home, "bun", BUN_STUB)
        yield workers
        (home / "bun").unlink()
        git(repository_copy, "checkout", "-q", "pyproject.toml")


@pytest.mark.parametrize(("cores", "workers"), [(2, 2), (3, 2), (5, 3), (12, 7)])
def test_the_long_suites_of_a_large_run_share_the_cores_but_get_more_than_one_worker(large_run_workers, cores, workers) -> None:
    assert large_run_workers(cores) == {"pytest": workers, "agent-factory": workers}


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


@pytest.mark.parametrize(("path", "use"), [("tests/support/stores.py", "suite"), ("src/lib/foundation/llm_json.py", "probe")])
def test_an_affected_run_books_a_suite_when_it_reaches_most_of_one(repository_copy, install_factory, path, use) -> None:
    python_tests = sorted([*repository_copy.glob("tests/test_*.py"), *repository_copy.glob("src/lib/*/tests/test_*.py")])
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
