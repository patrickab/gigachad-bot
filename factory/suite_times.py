#!/usr/bin/env python3
"""The test times of factory/gates.sh: measures a suite while it runs, and prints the report of `factory/gates.sh --times`.

    suite_times.py measure RECORD SUITE WORKERS COMMAND...   runs COMMAND, writes its duration and CPU time to RECORD
    suite_times.py report CHECK_LOGS [RUN]                   prints the times kept in CHECK_LOGS/RUN

- A suite is `python`, `frontend`, `genai-host` or `packages/NAME`. Its record is `times-<suite>.json` in the run's
  check-logs folder, beside `times-<suite>.xml`, the JUnit report of its test runner
- `measure` ends as COMMAND does: a record it cannot write is a note, never a failure
- CPU time counts the command and the child processes that were waited for (`MISSED_CPU` names what that leaves out)
- The JUnit reports differ: pytest knows no time per file, vitest's file time holds the file's hooks but not its
  environment, setup and imports (only its log sums those up), bun's file time holds hooks and imports
- Standard library only: `report` runs with whichever python3 is on PATH
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time
import xml.etree.ElementTree as ElementTree

SHOWN_ROWS = 40
SLOWEST_SHARE = 0.1
MISSED_CPU = "processes that tests detach"
MISSED_PYTHON_CPU = f"the PostgreSQL container and {MISSED_CPU}"
VITEST_PHASES = re.compile(r"^\s*Duration .*\((transform .*)\)", re.M)
TERMINAL_COLORS = re.compile(r"\x1b\[[0-9;]*m")


@dataclass(frozen=True)
class SuiteRun:
    """What `measure` records of one test command."""

    suite: str
    workers: int
    started_at: float
    duration_seconds: float
    cpu_seconds: float
    load_average: float


@dataclass(frozen=True)
class TestTime:
    file: str
    name: str
    seconds: float


@dataclass(frozen=True)
class SuiteTimes:
    """A suite's run and its tests; `file_seconds` is empty when the runner measures no files."""

    run: SuiteRun
    tests: list[TestTime]
    file_seconds: dict[str, float]


def measure(record: Path, suite: str, workers: int, command: list[str]) -> int:
    """Run *command*, record its times and return its exit code."""
    load_average = os.getloadavg()[0]
    started_at, started = time.time(), time.monotonic()
    exit_code = subprocess.run(command, check=False).returncode
    duration_seconds = time.monotonic() - started
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    run = SuiteRun(suite, workers, started_at, duration_seconds, usage.ru_utime + usage.ru_stime, load_average)
    try:
        record.write_text(json.dumps(asdict(run)))
    except OSError as error:
        print(f"note: the times of {suite} are not recorded: {error}", file=sys.stderr)
    was_killed = exit_code < 0
    return 128 - exit_code if was_killed else exit_code


def suite_folder(suite: str) -> str:
    """The folder the paths in a suite's JUnit report start in, relative to the repository."""
    return {"python": "", "frontend": "src/frontend/"}.get(suite, f"{suite}/")


def read_test(case: ElementTree.Element, suite: str) -> TestTime:
    name, group = case.get("name", ""), case.get("classname", "")
    file = case.get("file")
    if suite == "python":
        # `tests.test_x.TestClass` and tests/test_x.py -> `TestClass::test_name`, as in the node id.
        module = (file or "").removesuffix(".py").replace("/", ".")
        name = "::".join([*filter(None, group.removeprefix(module).split(".")), name])
    elif file is None:
        file = group  # vitest
    elif group:
        name = f"{group} > {name}"
    return TestTime(f"{suite_folder(suite)}{file}", name, float(case.get("time", 0)))


def read_suite(record: Path) -> SuiteTimes:
    """Read a suite's record and the JUnit report beside it."""
    run = SuiteRun(**json.loads(record.read_text()))
    report = ElementTree.parse(record.with_suffix(".xml")).getroot()
    tests = [read_test(case, run.suite) for case in report.iter("testcase")]
    file_seconds = {
        f"{suite_folder(run.suite)}{file.get('name')}": float(file.get("time", 0))
        for file in report.findall("testsuite")
        if run.suite != "python"
    }
    return SuiteTimes(run, tests, file_seconds)


def share(part: float, whole: float) -> str:
    return f"{part / whole:.0%}" if whole else "0%"


def print_summary(name: str, suites: list[SuiteTimes]) -> None:
    """Print the totals of *suites*, which ran side by side or in turn."""
    runs = [suite.run for suite in suites]
    first_run = min(runs, key=lambda run: run.started_at)
    duration_seconds = max(run.started_at + run.duration_seconds for run in runs) - first_run.started_at
    cpu_seconds = sum(run.cpu_seconds for run in runs)

    seconds = sorted((test.seconds for suite in suites for test in suite.tests), reverse=True)
    test_seconds = sum(seconds)
    slowest = seconds[: max(1, round(len(seconds) * SLOWEST_SHARE))]
    worker_seconds = sum(run.workers * run.duration_seconds for run in runs)
    file_overhead = sum(sum(suite.file_seconds.values()) - tests_total(suite) for suite in suites if suite.file_seconds)
    outside_files = worker_seconds - test_seconds - file_overhead
    has_file_times = any(suite.file_seconds for suite in suites)
    in_files = f"{file_overhead:.1f} s in the test files (listed per file), " if has_file_times else ""

    print(
        f"{name}: {len(seconds)} tests, duration {duration_seconds:.1f} s, CPU time {cpu_seconds:.1f} s, "
        f"load average at the start {first_run.load_average:.1f}"
    )
    slowest_share = share(sum(slowest), test_seconds)
    print(f"  sum of the test times {test_seconds:.1f} s, the {len(slowest)} slowest tests take {slowest_share} of it")
    print(
        f"  outside any test: {in_files}{outside_files:.1f} s of the workers' time (start, collection, environment, idle)"
    )


def tests_total(suite: SuiteTimes) -> float:
    return sum(test.seconds for test in suite.tests)


def print_files(suites: list[SuiteTimes]) -> None:
    """Print the slowest test files, with what each spends outside its tests where the runner tells."""
    tests_by_file: dict[str, list[float]] = defaultdict(list)
    file_seconds: dict[str, float] = {}
    for suite in suites:
        file_seconds.update(suite.file_seconds)
        for test in suite.tests:
            tests_by_file[test.file].append(test.seconds)
    totals = {file: file_seconds.get(file, sum(tests_by_file[file])) for file in {*tests_by_file, *file_seconds}}
    rows = []
    for file, seconds in totals.items():
        outside = f", {seconds - sum(tests_by_file[file]):.2f} s outside them" if file in file_seconds else ""
        rows.append((seconds, f"{file} ({len(tests_by_file[file])} tests{outside})"))
    print_slowest("test files", rows)


def print_slowest(title: str, rows: Iterable[tuple[float, str]]) -> None:
    slowest_first = sorted(rows, reverse=True)
    hidden = slowest_first[SHOWN_ROWS:]
    print(f"\n  slowest {title}")
    for seconds, label in slowest_first[:SHOWN_ROWS]:
        print(f"  {seconds:8.2f} s  {label}")
    if hidden:
        print(f"  {sum(seconds for seconds, _ in hidden):8.2f} s  in {len(hidden)} more")


def print_suites(name: str, suites: list[SuiteTimes], run_folder: Path) -> None:
    print()
    print_summary(name, suites)
    if name == "packages":
        for suite in sorted(suites, key=tests_total, reverse=True):
            print_summary(f"- {suite.run.suite}", [suite])
    if name == "frontend":
        print(f"  summed over the test files: {vitest_phases(run_folder / name)}")
    print(f"  the CPU time misses {MISSED_PYTHON_CPU if name == 'python' else MISSED_CPU}")
    print_files(suites)
    print_slowest("tests", ((test.seconds, f"{test.file} > {test.name}") for suite in suites for test in suite.tests))


def vitest_phases(log: Path) -> str:
    """What vitest spent on environment, setup and import: only the last lines of its log say so."""
    phases = VITEST_PHASES.search(TERMINAL_COLORS.sub("", log.read_text(errors="replace"))) if log.is_file() else None
    return phases.group(1) if phases else "unknown, vitest's log does not say"


def chosen_run(check_logs: Path, name: str | None) -> Path:
    """The folder of run *name*, else of the newest run with a time record."""
    if name is not None:
        if not any((check_logs / name).glob("times-*.json")):
            raise SystemExit(f"{check_logs / name} holds no test times: only a run of a whole suite records them")
        return check_logs / name
    recorded = {record.parent for record in check_logs.glob("*/times-*.json")}
    if not recorded:
        raise SystemExit(f"no run in {check_logs} recorded test times: run factory/gates.sh without naming tests")
    return max(recorded, key=lambda run: run.name)


def report(check_logs: Path, name: str | None) -> None:
    """Print the times of one run, slowest first; a broken record is named and left out."""
    run_folder = chosen_run(check_logs, name)
    print(f"test times of {run_folder}")
    suites: dict[str, list[SuiteTimes]] = {"python": [], "frontend": [], "genai-host": [], "packages": []}
    broken = []
    for record in sorted(run_folder.glob("times-*.json")):
        try:
            suite = read_suite(record)
            suites[suite.run.suite.split("/")[0]].append(suite)
        except (OSError, ValueError, TypeError, KeyError, ElementTree.ParseError) as error:
            broken.append(f"{record.stem}: unreadable, left out ({error})")
    missing = [f"{suite}: no times recorded" for suite, times in suites.items() if not times]
    print("\n".join([*broken, *missing]))
    for suite, times in suites.items():
        if times:
            print_suites(suite, times, run_folder)


def main(arguments: list[str]) -> int:
    match arguments:
        case ["measure", record, suite, workers, *command] if command:
            return measure(Path(record), suite, int(workers), command)
        case ["report", check_logs]:
            report(Path(check_logs), None)
        case ["report", check_logs, run]:
            report(Path(check_logs), run)
        case _:
            print("usage: factory/gates.sh --times [RUN]", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
