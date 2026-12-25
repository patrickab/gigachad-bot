"""What factory/gates.sh reruns itself, and the trailer that tells the agent factory so, which else repeats the whole run
(`innerReruns` in packages/agent-factory/src/task/gates.ts).

Runs in a small repository that holds only what the script reads. pytest and bun run planted tests, vitest is a stub that
answers each call with a prepared output, npm a stub that fails.
"""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tests.shell import REPOSITORY, environment_with, fake_command

SCRIPT_FILES = ["factory/gates.sh", "factory/suite_times.py", "deploy/lib.sh", "deploy/addresses.json", "compose.yaml"]
TRAILER_MARK = "gate-reruns: "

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
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    return repository


@pytest.fixture
def home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    fake_command(home, "docker", "echo 'No such image' >&2; exit 1")
    fake_command(home, "npm", "exit 1")
    return home


def gates_run(repository: Path, home: Path, *arguments: str) -> tuple[int, list[str]]:
    """The exit code and the output lines of a run, stdout and stderr in the order they were written."""
    environment = environment_with(home, HOME=str(home), FACTORY_SLOT_HELD="1", FACTORY_TEST_JOBS="1", POSTGRES_TEST_DATABASE_URL="")
    command = ["bash", "factory/gates.sh", *arguments]
    run = subprocess.run(
        command, cwd=repository, env=environment, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False
    )
    return run.returncode, run.stdout.splitlines()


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

    exit_code, output = gates_run(repository, home, "tests/test_sample.py")

    assert exit_code == 1
    assert output[-2] == "rerun: factory/gates.sh tests/test_sample.py::test_fails"
    assert trailer(output) == {"flaky": ["tests/test_sample.py::test_flaky"], "reran": ["tests/test_sample.py::test_fails"]}


def test_a_test_that_passes_on_its_rerun_is_flaky_and_the_run_passes(repository, home) -> None:
    (repository / "tests/test_sample.py").write_text(FLAKY_PYTEST)

    exit_code, output = gates_run(repository, home, "tests/test_sample.py")

    assert exit_code == 0
    assert "flaky: passed when run again alone: tests/test_sample.py::test_flaky" in output
    assert trailer(output) == {"flaky": ["tests/test_sample.py::test_flaky"], "reran": []}


def test_a_failed_step_whose_rerun_cannot_end_differently_is_named_by_itself(repository, home) -> None:
    (repository / "genai-host/a.test.ts").write_text(FAILING_BUN)

    exit_code, output = gates_run(repository, home, "openapi", "genai-host/a.test.ts")

    assert exit_code == 1
    assert trailer(output) == {"flaky": [], "reran": ["openapi", "genai-host/a.test.ts"]}


@pytest.mark.parametrize(
    ("path", "source"),
    [
        ("src/c4/a.test.ts", 'throw new Error("always");\n'),
        ("genai-host/b.test.ts", EXITING_BUN),
        ("tests/test_broken.py", "import a_module_that_is_missing\n"),
        ("packages/sample:check", '{"scripts": {\n"check": "exit 1"\n}}'),
    ],
    ids=["diagram service", "bun broke off", "pytest broke off", "package script"],
)
def test_one_failure_that_was_not_rerun_leaves_the_whole_run_to_the_factory(repository, home, path, source) -> None:
    """The other failures were settled: a test that failed again, a flaky one and the API types."""
    (repository / "tests/test_sample.py").write_text(FAILING_PYTEST + FLAKY_PYTEST)
    (repository / "genai-host/a.test.ts").write_text(FAILING_BUN)
    source_file = repository / path.replace(":check", "/package.json")
    source_file.parent.mkdir(parents=True, exist_ok=True)
    source_file.write_text(source)
    (repository / "src/c4/node_modules").mkdir(parents=True, exist_ok=True)

    exit_code, output = gates_run(repository, home, "openapi", "tests/test_sample.py", "genai-host/a.test.ts", path)

    assert exit_code == 1
    assert output[-1].startswith("rerun: factory/gates.sh ")
    assert not has_trailer(output)


def test_a_clean_run_prints_no_trailer(repository, home) -> None:
    (repository / "tests/test_sample.py").write_text(PASSING_PYTEST)

    exit_code, output = gates_run(repository, home, "tests/test_sample.py")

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

    _, output = gates_run(repository, home, "tests/test_sample.py")

    assert trailer(output)["reran"]
    assert "rerun: factory/gates.sh tests/test_sample.py" in "\n".join(output)[-kept_characters:].splitlines()
