"""What a run of factory/gates.sh leaves behind: nothing of its own, and in its logs the times of every test of a full run."""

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

from tests.shell import REPOSITORY
from tests.support.gates import (
    PASSING_BUN,
    repository_copy_fixture,  # noqa: F401
    run_gates,
    sample_package_fixture,  # noqa: F401
    undo_changes,
)
from tests.support.processes import still_running

RUN_START_SECONDS = 120
CLEAN_UP_SECONDS = 30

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
