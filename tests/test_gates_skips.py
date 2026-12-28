"""Which tests factory/gates.sh names as flaky or skipped, and what its rerun line repeats."""

from collections.abc import Iterator
from pathlib import Path
import re

import pytest

from tests.support.gates import (
    PASSING_BUN,
    PYTEST_SAMPLE,
    gates_result,
    genai_host_samples_fixture,  # noqa: F401
    passed_run_fixture,  # noqa: F401
    repository_copy_fixture,  # noqa: F401
    run_gates,
    run_own_tests,
    sample_package_fixture,  # noqa: F401
    sample_tests,
)

FAILING_TEST = 'import { test } from "bun:test";\ntest("fails", () => { throw new Error("always"); });\n'
EXITING_TEST = 'import { test } from "bun:test";\ntest("exits", () => process.exit(1));\n'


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


def test_a_reused_pass_still_names_its_skipped_tests(repository_copy, passed_run) -> None:
    reusing_run = run_gates(repository_copy, "--reuse", PYTEST_SAMPLE)

    assert "passed before on these files" in reusing_run
    first, reused = (re.findall(r"^skipped: .*$", output, re.M) for output in (passed_run, reusing_run))
    assert first == reused != []
