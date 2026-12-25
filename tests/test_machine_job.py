"""scripts/machine-job.sh and the reservation of `lib.machines` on this machine, over a stand-in for `screen`."""

import asyncio
from collections.abc import Iterator
from pathlib import Path
import shutil
import subprocess

import pytest

from lib import machines
from lib.machines import Machine, RunnerRequest
from tests.shell import REPOSITORY, environment_with, fake_command

# A session is a folder: a FIFO its shell reads, as `stuff` types into it, and the shell's process group.
SCREEN = r"""
sessions=$HOME/screens
mkdir -p "$sessions"
case $1 in
    -dmS)
        mkdir "$sessions/$2" && mkfifo "$sessions/$2/input"
        setsid bash -c 'exec 3<>"$1/input"; bash <&3; rm -r "$1"' _ "$sessions/$2" >/dev/null 2>&1 &
        echo $! >"$sessions/$2/pid"
        ;;
    -ls) for session in "$sessions"/*/; do [[ ! -d $session ]] || printf '\t12.%s\t(Detached)\n' "$(basename "$session")"; done ;;
    -S)
        [[ -d $sessions/$2 ]] || exit 1
        case "${*: -2}" in
            "-X quit") kill -- "-$(cat "$sessions/$2/pid")"; rm -r "${sessions:?}/$2" ;;
            *) printf '%s\n' "${7%^M}" >"$sessions/$2/input" ;;
        esac
        ;;
esac
"""


@pytest.fixture
def project(tmp_path, monkeypatch) -> Iterator[Path]:
    """A repository with one ignored file, and a home folder of its own for the machine `local`."""
    binaries, home, project = tmp_path / "bin", tmp_path / "home", tmp_path / "project"
    for folder in (binaries, home, project):
        folder.mkdir()
    fake_command(binaries, "screen", SCREEN)
    for name, value in environment_with(binaries, HOME=str(home)).items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    (project / ".gitignore").write_text(".env\ndata/\n")
    (project / ".env").write_text("secret\n")
    (project / "data").mkdir()
    (project / "data/set.txt").write_text("samples\n")
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    yield project
    for pid in home.glob("screens/*/pid"):
        subprocess.run(["kill", "--", f"-{pid.read_text().strip()}"], check=False)


def job(project: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(REPOSITORY / "scripts/machine-job.sh"), *arguments],
        cwd=project,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )


def reserve() -> str:
    here = Machine(name="here", role="host", tasks=["cpu"])
    session = asyncio.run(machines._reserve(here, RunnerRequest(task="cpu"), None))
    assert session is not None
    return session


def test_runs_what_git_does_not_ignore_and_fetches_the_result(project):
    assert job(project, "push", "local", "data").returncode == 0
    command = "ls -A; cat data/set.txt; echo done >result.txt; echo ${TMOUT:-no limit}"

    done = job(project, "run", "local", reserve(), "--fetch", "result.txt", "--", command)

    assert done.returncode == 0, done.stdout + done.stderr
    assert "samples" in done.stdout and "no limit" in done.stdout
    assert ".env" not in done.stdout.splitlines()
    assert (project / "result.txt").read_text() == "done\n"


def test_a_push_from_a_subfolder_keeps_the_path_in_the_project(project):
    (project / "data/raw").mkdir()
    (project / "data/raw/more.txt").write_text("more\n")

    assert job(project / "data", "push", "local", "./raw").returncode == 0

    done = job(project, "run", "local", reserve(), "--", "cat data/raw/more.txt")
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("path", ["linked", "linked/set.txt"])
def test_a_push_through_a_link_copies_what_it_points_to(project, path):
    outside = project.parent / "datasets"
    outside.mkdir()
    (outside / "set.txt").write_text("linked samples\n")
    (project / ".gitignore").write_text("linked\n")
    (project / "linked").symlink_to(outside)

    assert job(project, "push", "local", path).returncode == 0

    pushed = project.parent / "home/gigachad-jobs/project/shared/linked"
    assert not pushed.is_symlink()
    assert (pushed / "set.txt").read_text() == "linked samples\n"


def test_a_failed_job_ends_with_its_own_status_without_its_result(project):
    done = job(project, "run", "local", reserve(), "--fetch", "result.txt", "--", "exit 3")
    assert done.returncode == 3
    assert "the job exited 3" in done.stdout
    assert "result.txt was not fetched" in done.stderr


def test_a_missing_result_of_a_passed_job_is_a_failure(project):
    assert job(project, "run", "local", reserve(), "--fetch", "result.txt", "--", "true").returncode == 1


def test_a_stopped_job_ends_its_follower_and_frees_the_session(project):
    session = reserve()
    with subprocess.Popen(
        ["bash", str(REPOSITORY / "scripts/machine-job.sh"), "run", "local", session, "--", "echo up; sleep 60"],
        cwd=project, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as follower:
        assert follower.stdout is not None
        while follower.stdout.readline().strip() != "up":
            assert follower.poll() is None
        assert job(project, "stop", "local", session).returncode == 0
        _, stderr = follower.communicate(timeout=15)
    assert follower.returncode == 1
    assert "stopped before it ended" in stderr
    assert "ended, request a new one" in job(project, "run", "local", session, "--", "true").stderr


def test_a_gpu_is_reserved_once(project):
    here = Machine(name="here", role="host", tasks=["gpu"])
    gpu = machines.Gpu(index=0, name="card", memory_total_mb=1, memory_free_mb=1, busy_share=0, reserved=False)
    first, second = (asyncio.run(machines._reserve(here, RunnerRequest(task="gpu"), gpu)) for _ in range(2))
    assert first is not None and second is None


def test_the_probe_reads_this_machine_and_its_sessions(project):
    reserve()
    status = asyncio.run(machines._status(Machine(name="here", role="host", tasks=["cpu"])))
    assert (status.problem, status.reservations, status.reserved_cores) == (None, 1, 1)
    assert status.cores > 0 and status.memory_total_mb > 0


pytestmark = pytest.mark.skipif(shutil.which("rsync") is None or shutil.which("flock") is None, reason="needs rsync and flock")
