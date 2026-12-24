"""run-frontend.sh under run.sh (FRONTEND_FOLLOW_DEPS=1), against a real git repository and a fake npm."""

from pathlib import Path
import shutil
import subprocess
import time

import pytest

from tests.shell import REPOSITORY, environment_with, fake_command

SERVE = "echo serving; exec sleep 60\n"


def _git(root: Path, *arguments: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.hooksPath=/dev/null"]
    subprocess.run(["git", *identity, *arguments], cwd=root, check=True, capture_output=True)


def _start(root: Path, npm: str) -> subprocess.Popen[str]:
    """Start the launcher in a repository at *root* whose dev server runs the bash script *npm*."""
    frontend = root / "src/frontend"
    (frontend / "node_modules").mkdir(parents=True)
    (frontend / "node_modules/.package-lock.json").write_text("{}")
    for name in ("package.json", "package-lock.json", ".npmrc"):
        (frontend / name).write_text("old\n")
    shutil.copy(REPOSITORY / "run-frontend.sh", root)
    shutil.copytree(REPOSITORY / "deploy", root / "deploy")
    _git(root, "init", "-q")
    _git(root, "add", "src/frontend/package.json", "src/frontend/package-lock.json", "src/frontend/.npmrc")
    _git(root, "commit", "-qm", "start")
    binaries = root / ".venv/bin"
    binaries.mkdir(parents=True)
    fake_command(binaries, "npm", npm)
    fake_command(binaries, "uv", "exit 0\n")
    environment = environment_with(binaries, FRONTEND_FOLLOW_DEPS="1", GIGACHAD_DEPS_SYNCED="1", XDG_CONFIG_HOME=str(root / "config"))
    environment.pop("GIGACHAD_ENV_FILE", None)
    return subprocess.Popen(["bash", str(root / "run-frontend.sh")], env=environment, text=True, stdout=subprocess.PIPE)


def _wait_until_serving(launcher: subprocess.Popen[str]) -> None:
    assert launcher.stdout is not None
    assert any(line == "serving\n" for line in launcher.stdout)


def _commit_lock(root: Path) -> None:
    (root / "src/frontend/package-lock.json").write_text("new\n")
    _git(root, "commit", "-qam", "update")


def _replace_packages(root: Path) -> None:
    shutil.rmtree(root / "src/frontend/node_modules")
    time.sleep(2.5)  # an install under way is no change yet
    (root / "src/frontend/node_modules").mkdir()
    (root / "src/frontend/node_modules/.package-lock.json").write_text("{}")


@pytest.mark.parametrize("change", [_commit_lock, _replace_packages])
def test_changed_dependencies_ask_for_a_restart(tmp_path: Path, change) -> None:
    launcher = _start(tmp_path, SERVE)
    _wait_until_serving(launcher)
    change(tmp_path)
    assert launcher.wait(timeout=20) == 75


@pytest.mark.parametrize("status", [0, 1])
def test_an_ended_server_is_a_failure(tmp_path: Path, status: int) -> None:
    assert _start(tmp_path, f"exit {status}\n").wait(timeout=20) == 1


def test_an_unrelated_commit_keeps_the_server_and_term_stops_it(tmp_path: Path) -> None:
    launcher = _start(tmp_path, f"echo $$ >{tmp_path}/server.pid; {SERVE}")
    _wait_until_serving(launcher)
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "unrelated")
    time.sleep(4.5)
    assert launcher.poll() is None
    launcher.terminate()
    assert launcher.wait(timeout=20) == 0
    assert not Path("/proc", (tmp_path / "server.pid").read_text().strip()).exists()
