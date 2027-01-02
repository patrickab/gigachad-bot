"""How factory/gates.sh runs tests named one by one: by literal case name, with the caller's limit, and reported each."""

from collections.abc import Iterator
import os
from pathlib import Path
import re

import pytest

from tests.support.gates import (
    PYTEST_SAMPLE,
    gates_result,
    genai_host_samples_fixture,  # noqa: F401
    repository_copy_fixture,  # noqa: F401
    run_events,
    run_gates,
    run_own_tests,
    sample_package_fixture,  # noqa: F401
    sample_tests,
)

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


SLOW_BUN = 'import { test } from "bun:test";\ntest("slow", () => Bun.sleep(1500));\n'
SLOW_VITEST = 'import { test } from "vitest";\ntest("slow", () => new Promise((end) => setTimeout(end, 1500)));\n'
SLOW_PYTEST = "import time\n\ndef test_slow() -> None: time.sleep(1.5)\n"
LIMITED_TESTS = {"packages/sample/a.test.ts": SLOW_BUN, "src/frontend/slow.test.ts": SLOW_VITEST, "tests/test_slow.py": SLOW_PYTEST}


@pytest.fixture
def slow_tests(repository_copy, sample_package) -> Iterator[None]:
    """A test of 1.5 s per runner; a preload and vitest's configuration set default limits that let it pass."""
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


def test_the_callers_terminal_changes_no_report(repository_copy, case_files, tmp_path, monkeypatch) -> None:
    report = tmp_path / "report"
    # vitest prints no colours for an agent, which it tells by Pi's folder on PATH.
    folders = os.environ["PATH"].split(os.pathsep)
    monkeypatch.setenv("PATH", os.pathsep.join(folder for folder in folders if ".pi/agent" not in folder))

    gates_result(repository_copy, VITEST_CASES, TERM="xterm-256color", FACTORY_TEST_REPORT=str(report))

    assert report.read_text() == f"failed\t{VITEST_CASES}\n"


def test_a_run_nobody_named_tests_for_writes_no_report(repository_copy, genai_host_samples, tmp_path) -> None:
    report = tmp_path / "report"

    run_own_tests(repository_copy, ["genai-host/samples/a.test.ts"], FACTORY_TEST_REPORT=str(report))
    run_gates(repository_copy, "packages/machine-settings:types", FACTORY_TEST_REPORT=str(report))

    assert not report.exists()
