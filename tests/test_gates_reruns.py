"""What factory/gates.sh reruns itself and tells the agent factory, and how it answers a failed named test again."""

from collections.abc import Callable
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from xdist.scheduler import LoadFileScheduling

import conftest
from factory.test_progress import finished_files, pytest_share
from tests.shell import REPOSITORY, environment_with, fake_command
from tests.support.gates import BUN_STUB
from tests.support.git import git
from tests.support.processes import still_running

SCRIPT_FILES = [
    "factory/gates.sh",
    "factory/suite_times.py",
    "factory/test_progress.py",
    "deploy/lib.sh",
    "deploy/addresses.json",
    "compose.yaml",
]
CLEAN_UP_SECONDS = 30
TRAILER_MARK = "gate-reruns: "
UNUSED_PLUGINS_OFF = "-p no:langsmith_plugin -p no:anyio -p no:asyncio"

PASSING_PYTEST = "def test_passes() -> None: pass\n"
FAILING_PYTEST = "def test_fails() -> None: assert False\n"
# Fails in the first run only.
FLAKY_PYTEST = """
from pathlib import Path

def test_flaky() -> None:
    marker = Path(__file__).with_suffix(".ran")
    has_run = marker.exists()
    marker.touch()
    assert has_run
"""
FAILING_BUN = 'import { test } from "bun:test";\ntest("fails", () => { throw new Error("always"); });\n'
EXITING_BUN = 'import { test } from "bun:test";\ntest("exits", () => process.exit(1));\n'

# Answers call N with the file `vitest-N` of the home folder, and fails when that holds text.
VITEST_STUB = """
echo "$*" >>"$HOME/vitest-calls"
output="$HOME/vitest-$(wc -l <"$HOME/vitest-calls")"
cat "$output"
[[ ! -s $output ]]
"""
FRONTEND_FILES = [f"lib/__tests__/{name}.test.ts" for name in "abc"]
A_AND_B_FAILED = f"""
 FAIL  {FRONTEND_FILES[0]} > group > first
 FAIL  {FRONTEND_FILES[0]} > second
AssertionError: expected 1 to be 2
 FAIL  {FRONTEND_FILES[1]} [ {FRONTEND_FILES[1]} ]
"""
B_FAILED = f" FAIL  {FRONTEND_FILES[1]} [ {FRONTEND_FILES[1]} ]\n"
UNHANDLED_ERROR = "Vitest caught 1 unhandled error during the test run.\nError: thrown late\n"
UNHANDLED_ERROR_IN_C = f'{UNHANDLED_ERROR}This error originated in "{FRONTEND_FILES[2]}" test file. It does not mean\n'


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """A small repository that holds only what the script reads."""
    repository = tmp_path / "repository"
    for name in SCRIPT_FILES:
        (repository / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPOSITORY / name, repository / name)
    vitest_folder = repository / "src/frontend/node_modules/.bin"
    for folder in [vitest_folder, *(repository / name for name in ("src/desktop", "tests", "genai-host", "node_modules", "packages"))]:
        folder.mkdir(parents=True)
    fake_command(vitest_folder, "vitest", VITEST_STUB)
    for name in FRONTEND_FILES:
        (repository / "src/frontend" / name).parent.mkdir(parents=True, exist_ok=True)
        (repository / "src/frontend" / name).touch()
    (repository / ".venv").symlink_to(sys.prefix)
    (repository / ".gitignore").write_text("__pycache__\nnode_modules\n.venv\n")
    # Loading the installed plugins, which no test here uses, is most of what a run of pytest costs.
    (repository / "pyproject.toml").write_text(f"[tool.pytest.ini_options]\naddopts = '{UNUSED_PLUGINS_OFF}'\n")
    git(repository, "init", "-q", "-b", "master")
    git(repository, "add", "-A")
    return repository


@pytest.fixture
def home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    fake_command(home, "docker", "echo 'No such image' >&2; exit 1")
    fake_command(home, "npm", "exit 1")
    return home


def gates_run(repository: Path, home: Path, *arguments: str, **variables: str) -> tuple[int, list[str]]:
    """The exit code and the output lines of a run, stdout and stderr in the order they were written."""
    slot = {"FACTORY_SLOT_HELD": "1", "FACTORY_TEST_JOBS": "1", "POSTGRES_TEST_DATABASE_URL": ""}
    environment = environment_with(home, HOME=str(home), **(slot | variables))
    command = ["bash", "factory/gates.sh", *arguments]
    run = subprocess.run(command, cwd=repository, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    # A test may print bytes that are no UTF-8.
    return run.returncode, run.stdout.decode(errors="replace").splitlines()


def has_trailer(output: list[str]) -> bool:
    return any(line.startswith(TRAILER_MARK) for line in output)


def trailer(output: list[str]) -> dict[str, list[str]]:
    assert output[-1].startswith(TRAILER_MARK), "\n".join(output)
    return json.loads(output[-1].removeprefix(TRAILER_MARK))


def answer_vitest(home: Path, *outputs: str) -> None:
    for number, output in enumerate(outputs, start=1):
        (home / f"vitest-{number}").write_text(output)


def vitest_calls(home: Path) -> list[list[str]]:
    """The test files each vitest call names."""
    calls = (home / "vitest-calls").read_text().splitlines()
    return [[word for word in call.split() if word.endswith(".test.ts")] for call in calls]


def test_a_test_that_fails_again_is_named_in_the_last_line_below_the_rerun_line(repository, home) -> None:
    (repository / "tests/test_sample.py").write_text(FAILING_PYTEST + FLAKY_PYTEST)

    exit_code, output = gates_run(repository, home, "python")

    assert exit_code == 1
    assert output[-2] == "rerun: factory/gates.sh tests/test_sample.py::test_fails"
    assert trailer(output) == {"flaky": ["tests/test_sample.py::test_flaky"], "reran": ["tests/test_sample.py::test_fails"]}


def test_the_python_step_runs_and_reruns_the_tests_of_packages_too(repository, home) -> None:
    (repository / "pyproject.toml").write_text('[tool.pytest.ini_options]\ntestpaths = ["tests", "src/lib/*/tests"]\n')
    folders = ["tests", "src/lib/first/tests", "src/lib/second/tests"]
    for folder in folders:
        (repository / folder).mkdir(parents=True, exist_ok=True)
        (repository / folder / f"test_{Path(folder).parent.name or 'app'}.py").write_text(FAILING_PYTEST + FLAKY_PYTEST)
    files = ["src/lib/first/tests/test_first.py", "src/lib/second/tests/test_second.py", "tests/test_app.py"]

    _, output = gates_run(repository, home, "python")

    rerun = output[-2].removeprefix("rerun: factory/gates.sh ")
    assert sorted(rerun.split()) == [f"{file}::test_fails" for file in files]
    assert sorted(trailer(output)["flaky"]) == [f"{file}::test_flaky" for file in files]


def test_a_test_that_passes_on_its_rerun_is_flaky_and_the_run_passes(repository, home) -> None:
    (repository / "tests/test_sample.py").write_text(FLAKY_PYTEST)

    exit_code, output = gates_run(repository, home, "python")

    assert exit_code == 0
    assert "flaky: passed when run again alone: tests/test_sample.py::test_flaky" in output
    assert trailer(output) == {"flaky": ["tests/test_sample.py::test_flaky"], "reran": []}


def test_a_failed_step_whose_rerun_cannot_end_differently_is_named_by_itself(repository, home) -> None:
    (repository / "genai-host/a.test.ts").write_text(FAILING_BUN)

    exit_code, output = gates_run(repository, home, "openapi", "genai-host")

    assert exit_code == 1
    assert trailer(output) == {"flaky": [], "reran": ["openapi", "genai-host/a.test.ts"]}


@pytest.mark.parametrize(
    ("step", "path", "source"),
    [
        ("c4", "src/c4/a.test.ts", 'throw new Error("always");\n'),
        ("genai-host", "genai-host/b.test.ts", EXITING_BUN),
        ("python", "tests/test_broken.py", "import a_module_that_is_missing\n"),
        ("packages/sample:check", "packages/sample/package.json", '{"scripts": {\n"check": "exit 1"\n}}'),
    ],
    ids=["diagram service", "bun broke off", "pytest broke off", "package script"],
)
def test_one_failure_that_was_not_rerun_leaves_the_whole_run_to_the_factory(repository, home, step, path, source) -> None:
    """The other failures were settled: a test that failed again, a flaky one and the API types."""
    (repository / "tests/test_sample.py").write_text(FAILING_PYTEST + FLAKY_PYTEST)
    (repository / "genai-host/a.test.ts").write_text(FAILING_BUN)
    source_file = repository / path
    source_file.parent.mkdir(parents=True, exist_ok=True)
    source_file.write_text(source)

    exit_code, output = gates_run(repository, home, *dict.fromkeys(["openapi", "python", "genai-host", step]))

    assert exit_code == 1
    assert output[-1].startswith("rerun: factory/gates.sh ")
    assert not has_trailer(output)


WORKER_COUNT_PYTEST = """
import os
from pathlib import Path

def test_runs() -> None:
    with (Path(os.environ["HOME"]) / "events").open("a") as events:
        events.write(f"python {os.environ['PYTEST_XDIST_WORKER_COUNT']}\\n")
"""
SLOW_VITEST_STUB = """
for argument in "$@"; do [[ $argument != --maxWorkers=* ]] || workers="${argument#*=}"; done
for ((attempt = 0; attempt < 600; attempt++)); do ! grep -qs genai-host "$HOME/events" || break; sleep 0.1; done
sleep 1
echo "frontend $workers" >>"$HOME/events"
"""


BOOKING = '[[ $1 == slot ]] || { echo "factory slot"; exit; }\nshift 4\nFACTORY_SLOT_HELD=1 FACTORY_TEST_JOBS=12 exec "$@"'


@pytest.fixture
def suites(repository, home) -> None:
    """A suite of every kind, whose runner notes in `events` how many workers it got."""
    for name in ("first", "second"):
        (repository / f"tests/test_{name}.py").write_text(WORKER_COUNT_PYTEST)
    for folder in ("genai-host", "packages/agent-factory", "packages/sample"):
        (repository / folder).mkdir(exist_ok=True)
        (repository / folder / "package.json").write_text('{"scripts": {\n"test": "bun test"\n}}')
        (repository / folder / "a.test.ts").touch()
    fake_command(repository / "src/frontend/node_modules/.bin", "vitest", SLOW_VITEST_STUB)
    fake_command(home, "bun", BUN_STUB)


@pytest.mark.usefixtures("suites")
def test_a_large_run_starts_the_long_suites_after_the_frontend_and_shares_the_workers(repository, home) -> None:
    exit_code, output = gates_run(repository, home, "python", "frontend", "genai-host", "packages", FACTORY_TEST_JOBS="12")

    events = (home / "events").read_text().splitlines()
    assert exit_code == 0, "\n".join(output)
    assert events[:2] == ["genai-host 3", "frontend 12"]
    assert sorted(events[2:]) == ["agent-factory 7", "python 7", "python 7", "sample 3"]


@pytest.mark.usefixtures("suites")
@pytest.mark.parametrize("is_booked", [True, False], ids=["on cores of its own", "on the caller's cores"])
@pytest.mark.parametrize(
    ("arguments", "workers"),
    [
        (["packages/agent-factory:test"], ["agent-factory 12"]),
        (["python", "packages/sample:test"], ["python 12", "python 12", "sample 7"]),
        (["python", "packages/sample/a.test.ts"], ["python 12", "python 12", "sample 12"]),
    ],
    ids=["a long suite alone", "a named package beside a long suite", "a named run"],
)
def test_a_suite_without_a_long_one_beside_it_gets_all_workers(repository, home, arguments, workers, is_booked) -> None:
    fake_command(home, "factory", BOOKING)

    exit_code, output = gates_run(repository, home, *arguments, FACTORY_TEST_JOBS="12", FACTORY_SLOT_HELD="" if is_booked else "1")

    assert exit_code == 0, "\n".join(output)
    assert sorted((home / "events").read_text().splitlines()) == workers


def replace_in_script(repository: Path, old: str, new: str) -> None:
    script = repository / "factory/gates.sh"
    content = script.read_text()
    assert old in content
    script.write_text(content.replace(old, new))


@pytest.mark.parametrize("is_booked", [True, False], ids=["on cores of its own", "on the caller's cores"])
def test_a_run_whose_step_hangs_ends_and_leaves_nothing_running(repository, home, is_booked) -> None:
    replace_in_script(repository, "STEPS_LIMIT_SECONDS=1800", "STEPS_LIMIT_SECONDS=5")
    fake_command(repository / "src/frontend/node_modules/.bin", "vitest", 'echo $$ >"$HOME/hanging"; echo "last test"; exec sleep 300')
    fake_command(home, "factory", BOOKING)

    exit_code, output = gates_run(repository, home, "frontend", FACTORY_SLOT_HELD="" if is_booked else "1")

    assert exit_code == 75
    assert output[-1].startswith("broken environment: frontend did not end within 5 s (logs: ")
    kept_logs = repository / output[-1].split("(logs: ")[1].removesuffix(")")
    assert any("last test" in log.read_text() for log in kept_logs.iterdir())
    assert still_running([int((home / "hanging").read_text())], CLEAN_UP_SECONDS) == []


SHORT_SILENCE_SECONDS = 3
PRINTING_LONGER_THAN_THE_SILENCE = "for second in 1 2 3 4 5 6; do echo $second; sleep 1; done"


@pytest.fixture
def short_silence(repository) -> None:
    replace_in_script(repository, "SILENCE_LIMIT_SECONDS=600", f"SILENCE_LIMIT_SECONDS={SHORT_SILENCE_SECONDS}")
    replace_in_script(repository, "SILENCE_CHECK_SECONDS=5", "SILENCE_CHECK_SECONDS=1")


@pytest.mark.usefixtures("short_silence")
@pytest.mark.parametrize("is_booked", [True, False], ids=["on cores of its own", "on the caller's cores"])
def test_a_run_whose_steps_fall_silent_ends_and_leaves_nothing_running(repository, home, is_booked) -> None:
    fake_command(repository / "src/frontend/node_modules/.bin", "vitest", 'echo $$ >"$HOME/hanging"; echo "last test"; exec sleep 300')
    fake_command(home, "factory", BOOKING)

    exit_code, output = gates_run(repository, home, "frontend", FACTORY_SLOT_HELD="" if is_booked else "1")

    assert exit_code == 75, "\n".join(output)
    assert output[-1].startswith(f"broken environment: frontend printed nothing for {SHORT_SILENCE_SECONDS} s (logs: ")
    kept_logs = repository / output[-1].split("(logs: ")[1].removesuffix(")")
    assert any("last test" in log.read_text() for log in kept_logs.iterdir())
    assert still_running([int((home / "hanging").read_text())], CLEAN_UP_SECONDS) == []


@pytest.mark.usefixtures("short_silence")
def test_a_step_that_keeps_printing_is_not_ended(repository, home) -> None:
    fake_command(repository / "src/frontend/node_modules/.bin", "vitest", PRINTING_LONGER_THAN_THE_SILENCE)

    exit_code, output = gates_run(repository, home, "frontend")

    assert exit_code == 0, "\n".join(output)


NO_SPACE = "No space left on device"
TITLE_OF_NO_SPACE = "infra: no space left"


def without_matching_lines(output: list[str]) -> str:
    """An inner run's output as a failure message that the gate running this test does not take for its own full disk."""
    return "\n".join(output).replace(" ", "·")


@pytest.mark.parametrize(
    ("vitest", "expected_exit_code"),
    [
        ("echo test >/dev/full", 75),
        ("echo \"Error: ENOSPC: no space left on device, open '/tmp/a'\"; exit 1", 75),
        # NO_SPACE keeps this source line, which pytest prints on a failure, from matching the gate's own pattern.
        (f"echo \"[Error: ENOSPC: {NO_SPACE}, open '/tmp/a'] {{\"; exit 1", 75),
        (f"printf '\\0\\n'; echo 'Error: {NO_SPACE}'; exit 1", 75),
        (f"printf '\\377 '; echo 'Error: {NO_SPACE}'; exit 1", 75),
        (f"echo ' ✓ {TITLE_OF_NO_SPACE}'; echo ' FAIL  a.test.ts > fails'; exit 1", 1),
        (f"echo ' FAIL  a.test.ts > {TITLE_OF_NO_SPACE} on device'; exit 1", 1),
        ("""echo ' 3|  throw new Error("ENOSPC: no space left on device, write");'; exit 1""", 1),
        (f"echo 'Error: {NO_SPACE}'", 0),
    ],
    ids=[
        "the system's error",
        "node's error",
        "node's error without a stack",
        "a NUL byte in the log",
        "a byte that is no UTF-8 in the line",
        "a title beside a failure",
        "the title that failed",
        "a line of source",
        "a pass",
    ],
)
def test_only_a_failure_with_the_systems_no_space_error_is_a_broken_environment(
    repository, home, vitest, expected_exit_code
) -> None:
    fake_command(repository / "src/frontend/node_modules/.bin", "vitest", vitest)

    # grep takes other bytes for binary only in a UTF-8 locale.
    exit_code, output = gates_run(repository, home, "frontend", LANG="C.UTF-8")

    is_named_in_last_line = NO_SPACE.lower() in output[-1].lower()
    assert (exit_code, is_named_in_last_line) == (expected_exit_code, expected_exit_code == 75), without_matching_lines(output)


@pytest.mark.parametrize("arguments", [["frontend"], ["--unknown"]], ids=["a failed step", "refused arguments"])
def test_a_run_that_does_not_pass_on_a_full_disk_is_a_broken_environment(repository, home, arguments) -> None:
    replace_in_script(repository, '>"$probe"', ">/dev/full")
    fake_command(repository / "src/frontend/node_modules/.bin", "vitest", "exit 1")

    exit_code, output = gates_run(repository, home, *arguments)

    is_named_in_last_line = NO_SPACE.lower() in output[-1].lower()
    assert (exit_code, is_named_in_last_line) == (75, True), without_matching_lines(output)


@pytest.fixture
def desktop_build(repository, home) -> None:
    """A full run of the frontend alone, and a passing desktop build of fake tools.

    The repository has no commit, so no merge base: --with-changed-desktop selects the desktop step.
    """
    replace_in_script(repository, "all_steps=(lint types python frontend genai-host packages openapi c4)", "all_steps=(frontend)")
    for tool in ("npm", "mise", "pkg-config"):
        fake_command(home, tool, "exit 0")
    answer_vitest(home, "")


@pytest.mark.usefixtures("desktop_build")
@pytest.mark.parametrize(
    ("tool", "expected_exit_code", "verdict"),
    [
        ("npm", 1, "== desktop: failed"),
        ("mise", 75, "== desktop: broken environment"),
        ("pkg-config", 75, "== desktop: broken environment"),
    ],
    ids=["red build", "missing toolchain", "missing system library"],
)
def test_a_desktop_build_that_does_not_pass_fails_the_one_call(repository, home, tool, expected_exit_code, verdict) -> None:
    fake_command(home, tool, "exit 1")

    exit_code, output = gates_run(repository, home, "--with-changed-desktop")

    assert exit_code == expected_exit_code, "\n".join(output)
    assert verdict in output


@pytest.mark.usefixtures("desktop_build")
def test_the_one_call_reuses_the_passes_of_a_full_run(repository, home) -> None:
    gates_run(repository, home, "--reuse")

    exit_code, output = gates_run(repository, home, "--with-changed-desktop", "--reuse")

    assert exit_code == 0, "\n".join(output)
    assert "== frontend: passed before on these files" in output
    assert "== desktop: passed" in output


@pytest.mark.usefixtures("desktop_build")
@pytest.mark.parametrize(
    ("arguments", "toolchain", "expected_exit_code", "is_built"),
    [
        (["--with-changed-desktop"], "exit 1", 1, False),
        (["frontend", "desktop"], "exit 0", 1, True),
    ],
    ids=["the one call leaves it out", "named steps build it"],
)
def test_only_the_one_call_leaves_out_the_desktop_build_after_a_failed_step(
    repository, home, arguments, toolchain, expected_exit_code, is_built
) -> None:
    answer_vitest(home, B_FAILED, B_FAILED)
    fake_command(home, "mise", toolchain)
    fake_command(home, "npm", 'touch "$HOME/built"')

    exit_code, output = gates_run(repository, home, "--reuse", *arguments)

    assert exit_code == expected_exit_code, "\n".join(output)
    assert (home / "built").exists() == is_built
    assert ("== desktop: not built, since another step did not pass" in output) != is_built
    assert bool(list((repository / ".git/check-passed").glob("*-desktop"))) == is_built


# Each of the two runs for less than the limit, together for longer.
SHORT_LIMIT_SECONDS = 6
MOST_OF_THE_LIMIT = "sleep 4"


@pytest.mark.usefixtures("desktop_build")
@pytest.mark.parametrize("is_booked", [True, False], ids=["on cores of its own", "on the caller's cores"])
@pytest.mark.parametrize(
    ("arguments", "frontend", "build", "hung_step"),
    [
        (["--with-changed-desktop"], MOST_OF_THE_LIMIT, MOST_OF_THE_LIMIT, None),
        (["--with-changed-desktop"], MOST_OF_THE_LIMIT, "exec sleep 300", "desktop"),
        (["--with-changed-desktop"], "exec sleep 300", "exit 0", "frontend"),
        (["frontend", "desktop"], MOST_OF_THE_LIMIT, MOST_OF_THE_LIMIT, "desktop"),
    ],
    ids=["a limit for the build", "a hanging build", "a hanging step before it", "one limit without the option"],
)
def test_the_desktop_build_has_a_time_limit_of_its_own_in_the_one_call(
    repository, home, arguments, frontend, build, hung_step, is_booked
) -> None:
    replace_in_script(repository, "STEPS_LIMIT_SECONDS=1800", f"STEPS_LIMIT_SECONDS={SHORT_LIMIT_SECONDS}")
    fake_command(repository / "src/frontend/node_modules/.bin", "vitest", frontend)
    fake_command(home, "npm", build)
    fake_command(home, "factory", BOOKING)

    exit_code, output = gates_run(repository, home, *arguments, FACTORY_SLOT_HELD="" if is_booked else "1")

    if hung_step is None:
        assert exit_code == 0, "\n".join(output)
    else:
        assert exit_code == 75, "\n".join(output)
        assert output[-1].startswith(f"broken environment: {hung_step} did not end within {SHORT_LIMIT_SECONDS} s")


@pytest.mark.usefixtures("desktop_build", "short_silence")
@pytest.mark.parametrize("arguments", [["--with-changed-desktop"], ["frontend", "desktop"]], ids=["the one call", "named steps"])
def test_a_desktop_build_may_be_silent_for_longer_than_the_other_steps(repository, home, arguments) -> None:
    fake_command(home, "npm", f"sleep {SHORT_SILENCE_SECONDS + 3}")

    exit_code, output = gates_run(repository, home, *arguments)

    assert exit_code == 0, "\n".join(output)


def test_a_clean_run_prints_no_trailer(repository, home) -> None:
    (repository / "tests/test_sample.py").write_text(PASSING_PYTEST)

    exit_code, output = gates_run(repository, home, "python")

    assert exit_code == 0
    assert not has_trailer(output)


@pytest.mark.parametrize(
    ("outputs", "rerun_files", "flaky", "reran"),
    [
        ([A_AND_B_FAILED, ""], "ab", "ab", ""),
        ([A_AND_B_FAILED, B_FAILED], "ab", "a", "b"),
        ([B_FAILED + UNHANDLED_ERROR_IN_C, ""], "bc", "bc", ""),
    ],
    ids=["all pass again", "one fails again", "an error outside a test names its file"],
)
def test_the_frontend_step_reruns_only_the_failed_files(repository, home, outputs, rerun_files, flaky, reran) -> None:
    answer_vitest(home, *outputs)

    exit_code, output = gates_run(repository, home, "frontend")

    def paths(names: str) -> list[str]:
        return [f"src/frontend/lib/__tests__/{name}.test.ts" for name in names]

    assert vitest_calls(home) == [[], [f"lib/__tests__/{name}.test.ts" for name in rerun_files]]
    assert exit_code == (1 if reran else 0)
    assert trailer(output) == {"flaky": paths(flaky), "reran": paths(reran)}


@pytest.mark.parametrize("first_output", ["the workers could not start\n", UNHANDLED_ERROR], ids=["broke off", "error of no file"])
def test_a_frontend_failure_that_names_no_file_is_left_to_the_factory(repository, home, first_output) -> None:
    answer_vitest(home, first_output)

    exit_code, output = gates_run(repository, home, "frontend")

    assert exit_code == 1
    assert vitest_calls(home) == [[]]
    assert not has_trailer(output)


def test_a_frontend_rerun_that_breaks_off_is_left_to_the_factory(repository, home) -> None:
    answer_vitest(home, A_AND_B_FAILED, "the workers could not start\n")

    exit_code, output = gates_run(repository, home, "frontend")

    assert exit_code == 1
    assert not [line for line in output if line.startswith("flaky: ")]
    assert not has_trailer(output)


def test_the_trailer_of_many_failures_leaves_the_rerun_lines_in_the_output_the_factory_keeps(repository, home) -> None:
    long_name = "long_" * 30
    tests = "".join(f"def test_{long_name}{number}() -> None: assert False\n" for number in range(40))
    (repository / "tests/test_sample.py").write_text(tests)
    kept_characters = 4000

    _, output = gates_run(repository, home, "python")

    assert trailer(output)["reran"]
    assert "rerun: factory/gates.sh tests/test_sample.py" in "\n".join(output)[-kept_characters:].splitlines()


RUNNING_PYTEST = """
import os
from pathlib import Path

def test_sample() -> None:
    with (Path(os.environ["HOME"]) / "runs").open("a") as runs:
        runs.write("run\\n")
    {end}
"""
RUNNING_BUN = """
import {{ test }} from "bun:test";
import {{ appendFileSync, writeFileSync }} from "node:fs";
test("sample", () => {{
  appendFileSync(`${{process.env.HOME}}/runs`, "run\\n");
  {end}
}});
"""
PYTEST_PATH, BUN_PATH, VITEST_PATH = "tests/test_sample.py", "genai-host/a.test.ts", f"src/frontend/{FRONTEND_FILES[1]}"
FAILING_NAMED_TESTS = {
    PYTEST_PATH: RUNNING_PYTEST.format(end="assert False"),
    BUN_PATH: RUNNING_BUN.format(end='throw new Error("always");'),
    VITEST_PATH: "",  # the stub answers
}


def runs_of(home: Path) -> int:
    """How often the planted test ran: its own record, or the stub's calls."""
    records = [home / "runs", home / "vitest-calls"]
    return sum(len(record.read_text().splitlines()) for record in records if record.exists())


@pytest.fixture(params=FAILING_NAMED_TESTS, ids=["pytest", "bun", "vitest"])
def failing_test(request, repository, home) -> str:
    (repository / request.param).write_text(FAILING_NAMED_TESTS[request.param])
    answer_vitest(home, *[B_FAILED] * 5)
    return request.param


def test_a_named_test_runs_once_and_the_same_call_answers_with_its_failure(repository, home, failing_test) -> None:
    exit_code, output = gates_run(repository, home, failing_test)

    assert (exit_code, runs_of(home)) == (1, 1)
    assert output[-1].startswith(f"rerun: factory/gates.sh {failing_test}")
    assert not has_trailer(output)

    second_exit_code, second_output = gates_run(repository, home, failing_test)

    assert (second_exit_code, runs_of(home)) == (1, 1)
    assert second_output[:-1] == output
    assert "--again" in second_output[-1]


def edit_a_tracked_file(repository: Path) -> None:
    (repository / "compose.yaml").write_text("services: {}\n")


def add_an_untracked_file(repository: Path) -> None:
    (repository / "notes.txt").touch()


# What ends a stored failure is the same for every runner: the stubbed one, the cheapest, stands for all.
ANY_RUNNER = pytest.mark.parametrize("failing_test", [VITEST_PATH], ids=["vitest"], indirect=True)


@ANY_RUNNER
@pytest.mark.parametrize("change", [edit_a_tracked_file, add_an_untracked_file], ids=lambda change: change.__name__)
def test_a_failed_named_test_runs_again_after_any_change(repository, home, failing_test, change: Callable[[Path], None]) -> None:
    gates_run(repository, home, failing_test)

    change(repository)
    gates_run(repository, home, failing_test)

    assert runs_of(home) == 2


@ANY_RUNNER
@pytest.mark.parametrize("options", [["--again"], ["--timeout", "50"]], ids=["again", "another limit"])
def test_a_failed_named_test_runs_again_on_request(repository, home, failing_test, options) -> None:
    gates_run(repository, home, failing_test)

    exit_code, _ = gates_run(repository, home, *options, failing_test)

    assert (exit_code, runs_of(home)) == (1, 2)


def test_a_pass_with_again_ends_the_stored_failure(repository, home) -> None:
    answer_vitest(home, B_FAILED, "")
    gates_run(repository, home, VITEST_PATH)
    gates_run(repository, home, "--again", VITEST_PATH)

    gates_run(repository, home, VITEST_PATH)

    assert runs_of(home) == 3


@pytest.mark.parametrize("is_own_tests_run", [False, True], ids=["affected", "own tests"])
def test_an_affected_run_repeats_a_failure_and_ignores_the_stored_one(
    repository, home, tmp_path, failing_test, is_own_tests_run
) -> None:
    (repository / failing_test).unlink()
    git(repository, "add", "-A")
    git(repository, "commit", "-q", "-m", "base")
    (repository / failing_test).write_text(FAILING_NAMED_TESTS[failing_test])
    gates_run(repository, home, failing_test)
    changed_list = tmp_path / "changed"
    changed_list.write_text(f"{failing_test}\n")
    variables = {"FACTORY_OWN_TESTS": "1", "FACTORY_CHANGED": str(changed_list)} if is_own_tests_run else {}

    for _ in range(2):
        runs_before = runs_of(home)
        exit_code, output = gates_run(repository, home, "--affected", **variables)

        assert exit_code == 1, "\n".join(output)
        assert runs_of(home) - runs_before >= 2


@pytest.mark.parametrize(
    ("path", "source"),
    [
        (BUN_PATH, RUNNING_BUN.format(end="process.exit(1);")),
        (PYTEST_PATH, RUNNING_PYTEST.format(end="os.kill(os.getpid(), 9)")),
        (BUN_PATH, RUNNING_BUN.format(end='writeFileSync("written", String(Math.random())); throw new Error("always");')),
    ],
    ids=["bun broke off", "pytest was killed", "a file changed meanwhile"],
)
def test_a_run_without_a_settled_failure_is_not_stored(repository, home, path, source) -> None:
    (repository / path).write_text(source)

    first, second = (gates_run(repository, home, path) for _ in range(2))

    assert (first[0], second[0]) == (1, 1)
    assert runs_of(home) == 2


def test_a_broken_environment_is_not_stored(repository, home) -> None:
    (repository / BUN_PATH).write_text(FAILING_NAMED_TESTS[BUN_PATH])
    (repository / "node_modules").rmdir()
    broken_exit_code, _ = gates_run(repository, home, BUN_PATH)
    (repository / "node_modules").mkdir()  # ignored by git: the state of the files is the same

    exit_code, _ = gates_run(repository, home, BUN_PATH)

    assert (broken_exit_code, exit_code, runs_of(home)) == (75, 1, 1)


def test_a_step_beside_a_named_test_keeps_its_repeat_and_stores_nothing(repository, home) -> None:
    (repository / PYTEST_PATH).write_text(FAILING_NAMED_TESTS[PYTEST_PATH])
    (repository / BUN_PATH).write_text(FAILING_BUN)

    for runs in (2, 4):
        _, output = gates_run(repository, home, "python", BUN_PATH)

        assert runs_of(home) == runs
        assert not has_trailer(output)


def test_the_spread_of_the_python_tests_still_takes_effect() -> None:
    """A renamed test file or an xdist without the overridden methods would silently slow the suite down."""
    missing = [file for file in (*conftest.LONG_FILES, *conftest.SPREAD_FILES) if not (REPOSITORY / file).is_file()]
    assert missing == []
    overridden = [name for name, value in vars(conftest.SpreadingFileScheduling).items() if callable(value)]
    assert sorted(overridden) == ["_assign_work_unit", "_split_scope"]
    assert [name for name in overridden if not hasattr(LoadFileScheduling, name)] == []


def test_the_factory_reads_how_many_test_files_are_done_while_they_run(repository, home, tmp_path) -> None:
    """The second file waits until the progress names the first, so the run ends only when it is reported in time."""
    progress = tmp_path / "progress"
    wait_for_the_first = f"""
import {{ test }} from "bun:test";
import {{ existsSync, readFileSync }} from "node:fs";
test("waits", async () => {{
  while (!existsSync("{progress}") || !readFileSync("{progress}", "utf8").startsWith("1/2 ")) await Bun.sleep(50);
}}, 20_000);
"""
    (repository / "genai-host/a.test.ts").write_text('import { test } from "bun:test";\ntest("passes", () => {});\n')
    (repository / "genai-host/b.test.ts").write_text(wait_for_the_first)

    exit_code, output = gates_run(repository, home, "genai-host", FACTORY_PROGRESS=str(progress), FACTORY_TEST_JOBS="2")

    assert exit_code == 0, "\n".join(output)
    assert progress.read_text().endswith("/2 test files\n")


def test_the_progress_counts_the_finished_files_of_each_runner() -> None:
    vitest = " \x1b[32m✓\x1b[39m lib/a.test.ts (3 tests) 5ms\n \u276f lib/b.test.tsx (1 test | 1 failed) 9ms\n   \u00d7 fails 3ms\n"
    bun = "src/a.test.ts:\n(pass) names b.test.ts: here\n"

    assert finished_files(vitest) == {"lib/a.test.ts", "lib/b.test.tsx"}
    assert finished_files(bun) == {"src/a.test.ts"}
    assert pytest_share("..... [ 42%]\n.. [100%]\n-- rerunning\n. [ 50%]") == 1
    assert pytest_share("") == 0
