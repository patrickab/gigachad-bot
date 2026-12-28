import asyncio
from collections.abc import Iterator
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from lib.machine_sync import machines
from lib.machine_sync.machines import Machine, RunnerRequest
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
        # As the real one, it takes the beginning of a session's name too.
        matches=("$sessions/$2"*)
        session=${matches[0]}
        [[ -d $session ]] || exit 1
        case "${*: -2}" in
            "-X quit") kill -- "-$(cat "$session/pid")"; rm -r "${session:?}" ;;
            *) printf '%s\n' "${7%^M}" >"$session/input" ;;
        esac
        ;;
esac
"""


TMUX = shutil.which("tmux")


def path_without_tmux(folder: Path) -> str:
    """A PATH with every command of this one but the session tools."""
    folder.mkdir()
    for source in os.environ["PATH"].split(":"):
        for command in Path(source).glob("*"):
            link = folder / command.name
            if command.name not in ("tmux", "screen") and not link.is_symlink():
                link.symlink_to(command)
    return str(folder)


@pytest.fixture(params=["tmux", "screen"])
def project(request, tmp_path, monkeypatch) -> Iterator[Path]:
    """A repository with one ignored file, and a home folder of its own for the machine `local`."""
    binaries, home, project = tmp_path / "bin", tmp_path / "home", tmp_path / "project"
    for folder in (binaries, home, project):
        folder.mkdir()
    if request.param == "screen":
        monkeypatch.setenv("PATH", path_without_tmux(tmp_path / "commands"))
        fake_command(binaries, "screen", SCREEN)
    elif TMUX is None:
        pytest.skip("needs tmux")
    else:
        # The real one, with its server in this test's folder.
        fake_command(binaries, "tmux", f'export TMUX_TMPDIR="{tmp_path}"; exec {TMUX} "$@"\n')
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
    if request.param == "tmux":
        subprocess.run(["tmux", "-L", "gigachad", "kill-server"], check=False, capture_output=True)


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


def reservations() -> int:
    return asyncio.run(machines._status(Machine(name="here", role="host", tasks=["cpu"]))).reservations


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

    # The next session must not inherit the GPU of the first.
    for session, card in ((first, "0"), (reserve(), "none")):
        done = job(project, "run", "local", session, "--", "echo card ${CUDA_VISIBLE_DEVICES-none}")
        assert f"card {card}\n" in done.stdout, done.stdout + done.stderr


def test_the_probe_reads_this_machine_and_its_sessions(project):
    reserve()
    status = asyncio.run(machines._status(Machine(name="here", role="host", tasks=["cpu"])))
    assert (status.problem, status.reservations, status.reserved_cores) == (None, 1, 1)
    assert status.cores > 0 and status.memory_total_mb > 0


def test_the_script_and_the_probe_find_the_same_sessions(project):
    first, second = reserve(), reserve()
    assert reservations() == 2
    assert job(project, "stop", "local", first).returncode == 0
    assert reservations() == 1

    refused = job(project, "run", "local", first, "--", "true")
    assert "ended, request a new one" in refused.stderr
    assert job(project, "run", "local", second, "--", "true").returncode == 0


def test_a_session_is_found_by_its_whole_name_only(project):
    session = reserve()

    refused = job(project, "run", "local", session[:-1], "--", "true")

    assert "ended, request a new one" in refused.stderr
    assert not (project.parent / "home/gigachad-jobs").exists()
    assert job(project, "run", "local", session, "--", "true").returncode == 0


def test_a_session_is_stopped_by_its_whole_name_only(project):
    session = reserve()

    refused = job(project, "stop", "local", session[:-1])

    assert refused.returncode != 0 and "there is no reservation" in refused.stderr
    assert reservations() == 1
    assert job(project, "stop", "local", session).returncode == 0
    assert reservations() == 0
    assert "there is no reservation" in job(project, "stop", "local", session).stderr


def test_the_script_and_the_probe_read_the_one_shell_file(project, tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    functions = (REPOSITORY / "scripts/machine-sessions.sh").read_text()
    assert functions in machines._PROBE and functions in machines._RESERVE
    shutil.copy(REPOSITORY / "scripts/machine-job.sh", release)
    (release / "machine-sessions.sh").write_text(functions + "is_reserved() { false; }\n")

    run = ["bash", str(release / "machine-job.sh"), "run", "local", reserve(), "--", "true"]
    refused = subprocess.run(run, cwd=project, text=True, capture_output=True, timeout=30, check=False)

    assert "ended, request a new one" in refused.stderr


pytestmark = pytest.mark.skipif(shutil.which("rsync") is None or shutil.which("flock") is None, reason="needs rsync and flock")


@pytest.mark.parametrize(("version", "is_enough"), [
    ("tmux 3.1c", False), ("tmux 2.9", False),
    ("tmux 3.2a", True), ("tmux 3.10", True), ("tmux next-3.5", True), ("tmux master", True),
])
def test_only_a_tmux_that_sets_variables_per_session_is_used(tmp_path, version, is_enough):
    fake_command(tmp_path, "tmux", f"echo '{version}'\n")

    source_and_check = f'source "{REPOSITORY}/scripts/machine-sessions.sh"; has_tmux'
    checked = subprocess.run(
        ["bash", "-c", source_and_check], env=environment_with(tmp_path), capture_output=True, text=True, check=False
    )

    assert (checked.returncode == 0, checked.stderr) == (is_enough, "")
