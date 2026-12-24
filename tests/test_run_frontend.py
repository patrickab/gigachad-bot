"""run-frontend.sh, mostly under run.sh (FRONTEND_FOLLOW_DEPS=1), against a real git repository and a fake npm."""

from collections.abc import Callable
import json
from pathlib import Path
import shutil
import subprocess
import time

import pytest

from tests.shell import REPOSITORY, environment_with, fake_command

SERVE = "echo serving; exec sleep 60\n"
# Records each round of the launcher's watch, which pauses 2 seconds, and shortens it. Any other sleep is a real one.
SLEEP = f"""if [[ $1 == 2 ]]; then echo round >>"$WATCH_ROUNDS"; set -- 0.05; fi
exec {shutil.which("sleep")} "$@"
"""
WATCH_SECONDS = 20


def _git(root: Path, *arguments: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.hooksPath=/dev/null"]
    subprocess.run(["git", *identity, *arguments], cwd=root, check=True, capture_output=True)


def _start(root: Path, npm: str, *, follow_deps: str = "1", frontend_port: int | None = None) -> subprocess.Popen[str]:
    """Start the launcher in a repository at *root* whose dev server runs the bash script *npm*.

    *frontend_port* replaces the development frontend's port in its deploy/addresses.json.
    """
    frontend = root / "src/frontend"
    (frontend / "node_modules").mkdir(parents=True)
    (frontend / "node_modules/.package-lock.json").write_text("{}")
    for name in ("package.json", "package-lock.json", ".npmrc"):
        (frontend / name).write_text("old\n")
    shutil.copy(REPOSITORY / "run-frontend.sh", root)
    shutil.copytree(REPOSITORY / "deploy", root / "deploy")
    if frontend_port is not None:
        addresses_file = root / "deploy/addresses.json"
        addresses = json.loads(addresses_file.read_text())
        addresses["development"]["frontend"]["port"] = frontend_port
        addresses_file.write_text(json.dumps(addresses))
    _git(root, "init", "-q")
    _git(root, "add", "src/frontend/package.json", "src/frontend/package-lock.json", "src/frontend/.npmrc")
    _git(root, "commit", "-qm", "start")
    binaries = root / ".venv/bin"
    binaries.mkdir(parents=True)
    fake_command(binaries, "npm", npm)
    fake_command(binaries, "uv", "exit 0\n")
    fake_command(binaries, "sleep", SLEEP)
    environment = environment_with(
        binaries,
        FRONTEND_FOLLOW_DEPS=follow_deps,
        GIGACHAD_DEPS_SYNCED="1",
        XDG_CONFIG_HOME=str(root / "config"),
        WATCH_ROUNDS=str(root / "watch-rounds"),
    )
    environment.pop("GIGACHAD_ENV_FILE", None)
    return subprocess.Popen(["bash", str(root / "run-frontend.sh")], env=environment, text=True, stdout=subprocess.PIPE)


def _wait_until_serving(launcher: subprocess.Popen[str]) -> None:
    assert launcher.stdout is not None
    assert any(line == "serving\n" for line in launcher.stdout)


def _is_kept_running(launcher: subprocess.Popen[str], root: Path) -> bool:
    """Whether the launcher still runs after it looked at the dependencies as they are now."""
    rounds = root / "watch-rounds"

    def round_count() -> int:
        return len(rounds.read_text().splitlines()) if rounds.exists() else 0

    # The look of the round under way may be over already: the next round's is whole once the one after it starts.
    wanted_count = round_count() + 2
    deadline = time.monotonic() + WATCH_SECONDS
    while launcher.poll() is None and round_count() < wanted_count:
        assert time.monotonic() < deadline, "the launcher stopped watching"
        time.sleep(0.02)
    return launcher.poll() is None


def _commit_lock(launcher: subprocess.Popen[str], root: Path) -> None:
    (root / "src/frontend/package-lock.json").write_text("new\n")
    _git(root, "commit", "-qam", "update")


def _replace_packages(launcher: subprocess.Popen[str], root: Path) -> None:
    shutil.rmtree(root / "src/frontend/node_modules")
    assert _is_kept_running(launcher, root), "an install under way is no change yet"
    (root / "src/frontend/node_modules").mkdir()
    (root / "src/frontend/node_modules/.package-lock.json").write_text("{}")


@pytest.mark.parametrize("follow_deps", ["0", "1"])
def test_the_dev_server_gets_the_port_of_the_addresses_file(tmp_path: Path, follow_deps: str) -> None:
    npm = f'printf "%s\\n" "$@" >{tmp_path}/npm-arguments\n'
    _start(tmp_path, npm, follow_deps=follow_deps, frontend_port=45999).wait(timeout=20)
    arguments = (tmp_path / "npm-arguments").read_text().splitlines()
    # What follows `--` npm passes on to `next dev`.
    assert arguments[arguments.index("--") + 1 :] == ["-p", "45999"]


@pytest.mark.parametrize("change", [_commit_lock, _replace_packages])
def test_changed_dependencies_ask_for_a_restart(
    tmp_path: Path, change: Callable[[subprocess.Popen[str], Path], None]
) -> None:
    launcher = _start(tmp_path, SERVE)
    _wait_until_serving(launcher)
    change(launcher, tmp_path)
    assert launcher.wait(timeout=20) == 75


@pytest.mark.parametrize("status", [0, 1])
def test_an_ended_server_is_a_failure(tmp_path: Path, status: int) -> None:
    assert _start(tmp_path, f"exit {status}\n").wait(timeout=20) == 1


def test_an_unrelated_commit_keeps_the_server_and_term_stops_it(tmp_path: Path) -> None:
    launcher = _start(tmp_path, f"echo $$ >{tmp_path}/server.pid; {SERVE}")
    _wait_until_serving(launcher)
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "unrelated")
    assert _is_kept_running(launcher, tmp_path)
    launcher.terminate()
    assert launcher.wait(timeout=20) == 0
    assert not Path("/proc", (tmp_path / "server.pid").read_text().strip()).exists()
