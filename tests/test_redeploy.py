"""redeploy.sh's full, landed, restart-pi-host and retry-factory-update modes against real git repositories and fake
services."""

from dataclasses import dataclass
import fcntl
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable

import pytest

from tests.shell import REPOSITORY, environment_with, fake_command

ACTIVE_UNITS = "gigachad-bot.service gigachad-bot-pi-host.service gigachad-bot-preview-gate.service " + (
    "gigachad-bot-learnharness.service gigachad-bot-learnharness-gate.service"
)
GIGACHAD_FILES = {
    "src/backend/server.py": "app = 1\n",
    "src/frontend/app/page.tsx": "page\n",
    "pi-host/src/server.ts": "serve\n",
    "deploy/load-env.sh": "",
    "deploy/run-production-learnharness.sh": "#!/usr/bin/env bash\n",
    "run-learnharness.sh": "#!/usr/bin/env bash\necho abc\n",
}


@dataclass
class Deployment:
    """Repositories and fake services of one test."""

    root: Path
    environment: dict[str, str]
    gigachad_origin: Path
    landed: Path
    prod: Path
    factory_origin: Path
    factory_landed: Path
    factory: Path
    main: Path
    factory_main: Path

    def run(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(REPOSITORY / "redeploy.sh"), *arguments],
            env=self.environment,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )

    def run_as_hook(self, *arguments: str) -> list[str]:
        """Lines of the run's stdout and stderr in one stream, as the after_land hook logs them."""
        done = subprocess.run(
            ["bash", str(REPOSITORY / "redeploy.sh"), *arguments],
            env=self.environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
            check=False,
        )
        return done.stdout.splitlines()

    def start_as_hook(self, *arguments: str) -> subprocess.Popen[str]:
        """A run in the background, its stdout and stderr in one stream, as the after_land hook logs them."""
        return subprocess.Popen(
            ["bash", str(REPOSITORY / "redeploy.sh"), *arguments],
            env=self.environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

    @property
    def state(self) -> Path:
        return Path(self.environment["HOME"]) / ".local/state/gigachad-bot"

    @property
    def pending_failures(self) -> Path:
        return self.state / "deploy-failures.pending"

    @property
    def pending_factory_update(self) -> Path:
        return self.state / "factory-update.pending"

    def set_open_waves(self, count: int) -> None:
        (self.root / "open-waves").write_text(f"{count}\n")

    def is_deploy_lock_held(self) -> bool:
        lock = self.state / "deploy.lock"
        if not lock.exists():
            return False
        with lock.open("a") as lock_file:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(lock_file, fcntl.LOCK_UN)
            return False

    def calls(self, command: str) -> list[str]:
        log = self.root / "log" / command
        return log.read_text().splitlines() if log.exists() else []


def git(repository: Path, *arguments: str) -> str:
    return subprocess.run(["git", "-C", str(repository), *arguments], text=True, capture_output=True, check=True).stdout.strip()


def commit(repository: Path, path: str, content: str) -> str:
    file = repository / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content)
    git(repository, "add", path)
    git(repository, "commit", "-qm", f"change {path}")
    return git(repository, "rev-parse", "HEAD")


def seeded_origin(root: Path, name: str, files: dict[str, str]) -> Path:
    origin = root / f"{name}.git"
    git(root, "init", "-q", "--bare", "-b", "master", str(origin))
    seed = root / f"{name}-seed"
    git(root, "clone", "-q", str(origin), str(seed))
    for path, content in files.items():
        file = seed / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content)
    git(seed, "add", ".")
    git(seed, "commit", "-qm", "seed")
    git(seed, "push", "-q", "origin", "HEAD:master")
    return origin


def clone(origin: Path, target: Path) -> Path:
    git(origin.parent, "clone", "-q", str(origin), str(target))
    return target


def install_fake_services(binaries: Path, log: Path) -> None:
    binaries.mkdir()
    log.mkdir()
    fake_command(
        binaries,
        "systemctl",
        f"""echo "$*" >>{log}/systemctl
case " $* " in
    *" is-active "*) [[ " $ACTIVE_UNITS " == *" ${{@: -1}} "* ]] ;;
esac
""",
    )
    fake_command(
        binaries,
        "curl",
        f"""case " $* " in
    */factory/restart*) echo "$*" >>{log}/curl; echo '{{"pendingCalls": 0}}' ;;
    *" -w "*) echo 403 ;;
    */health*) echo '{{"ok": true, "piVersion": "1", "sessions": []}}' ;;
    */api/chats*) echo '{{"chats": []}}' ;;
esac
""",
    )
    fake_command(binaries, "systemd-run", f'echo "$*" >>{log}/systemd-run\n')
    fake_command(binaries, "pgrep", "echo 0\nexit 1\n")
    fake_command(binaries, "bun", fake_bun(log, binaries.parent / "open-waves"))
    fake_command(binaries, "pi", "echo 1\n")
    fake_command(
        binaries,
        "agent-subvol",
        f"""echo "$*" >>{log}/agent-subvol
case $1 in
    clone) cp -a "$2" "$3" ;;
    drop) rm -rf "${{@:2}}" ;;
esac
""",
    )
    fake_command(
        binaries,
        "agent-venv",
        f"""echo "$PWD" >>{log}/agent-venv
mkdir -p .venv/bin .venv/lib/python3/site-packages
ln -s {sys.executable} .venv/bin/python
touch .venv/lib/python3/site-packages/_primary_venv.pth
""",
    )
    for name in ("uv", "npm"):
        fake_command(binaries, name, f'echo "$*" >>{log}/{name}\n')
    fake_command(binaries, "journalctl", "exit 0\n")


def install_python_environment(checkout: Path) -> None:
    """A venv whose console script, like uv's, names the venv's python in its shebang."""
    binaries = checkout / ".venv" / "bin"
    binaries.mkdir(parents=True)
    (binaries / "python").symlink_to(sys.executable)
    uvicorn = binaries / "uvicorn"
    uvicorn.write_text(f"#!{binaries}/python\nimport sys\n")
    uvicorn.chmod(0o755)


def fake_bun(log: Path, open_waves_file: Path) -> str:
    """Answers waves.list with as many waves as <open_waves_file> holds (none without it); runs a one-time script as
    bash, logging its directory and path."""
    return f"""case $1 in
    scripts/*) echo "$PWD $1" >>{log}/bun; bash "$1"; exit ;;
esac
if [[ $* == *waves.list* ]]; then
    count="$(cat {open_waves_file} 2>/dev/null || echo 0)"
    python3 -c 'import json, sys; print(json.dumps({{"waves": [{{}}] * int(sys.argv[1])}}))' "$count"
fi
[[ $1 == install ]] && mkdir -p node_modules/needed && echo '{{}}' >node_modules/needed/package.json
exit 0
"""


@pytest.fixture
def deployment(tmp_path: Path) -> Deployment:
    home = tmp_path / "home"
    home.mkdir()
    binaries, log = tmp_path / "bin", tmp_path / "log"
    install_fake_services(binaries, log)

    gigachad_origin = seeded_origin(tmp_path, "gigachad", GIGACHAD_FILES)
    landed = clone(gigachad_origin, tmp_path / "landed")
    prod = clone(gigachad_origin, tmp_path / "prod")
    for dependencies in ("src/c4/node_modules", "src/frontend/node_modules"):
        (prod / dependencies).mkdir(parents=True)
    factory_files = {"README.md": "factory\n", "package.json": "{}\n", ".gitignore": "node_modules/\n"}
    factory_origin = seeded_origin(tmp_path, "factory", factory_files)
    factory_landed = clone(factory_origin, tmp_path / "factory-landed")
    factory = clone(factory_origin, tmp_path / "factory")
    main, factory_main = tmp_path / "main", tmp_path / "factory-main"
    for dependencies in ("src/c4/node_modules", "src/frontend/node_modules"):
        (main / dependencies).mkdir(parents=True)
        (main / dependencies / "package").write_text("from main\n")
    install_python_environment(main)
    (factory_main / "node_modules").mkdir(parents=True)
    (factory_main / "node_modules" / "package").write_text("from main\n")

    environment = environment_with(
        binaries,
        GIGACHAD_REDEPLOY_FRESH="1",
        HOME=str(home),
        GIGACHAD_PROD_DIR=str(prod),
        GIGACHAD_FACTORY_DIR=str(factory),
        GIGACHAD_MAIN_DIR=str(main),
        GIGACHAD_FACTORY_MAIN_DIR=str(factory_main),
        ACTIVE_UNITS=ACTIVE_UNITS,
        GIGACHAD_FACTORY_RETRY_POLL_SECONDS="0.1",
        GIT_AUTHOR_NAME="t",
        GIT_AUTHOR_EMAIL="t@t",
        GIT_COMMITTER_NAME="t",
        GIT_COMMITTER_EMAIL="t@t",
    )
    for repository in (landed, factory_landed, tmp_path / "gigachad-seed", tmp_path / "factory-seed"):
        git(repository, "config", "user.name", "t")
        git(repository, "config", "user.email", "t@t")
    return Deployment(
        tmp_path, environment, gigachad_origin, landed, prod, factory_origin, factory_landed, factory, main, factory_main
    )


def report_lines(done: subprocess.CompletedProcess[str]) -> list[str]:
    first_line = done.stdout.splitlines()[0]
    assert first_line.startswith("report: ")
    return Path(first_line.removeprefix("report: ")).read_text().splitlines()


def has_line(lines: list[str], prefix: str) -> bool:
    return any(line.startswith(prefix) for line in lines)


def wait_for(condition: Callable[[], bool], timeout_seconds: float = 20) -> None:
    deadline = time.monotonic() + timeout_seconds
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.05)


def test_landed_frontend_change_is_pushed_without_a_deploy(deployment: Deployment):
    prod_head = git(deployment.prod, "rev-parse", "HEAD")
    landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "new page\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    assert git(deployment.gigachad_origin, "rev-parse", "master") == landed_commit
    assert git(deployment.prod, "rev-parse", "HEAD") == prod_head
    assert not [call for call in deployment.calls("systemctl") if "restart" in call]
    assert deployment.calls("systemd-run") == []
    lines = report_lines(done)
    assert has_line(lines, "ran push")
    assert has_line(lines, "skipped backend: unchanged")


def test_landed_backend_change_restarts_the_backend(deployment: Deployment):
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 2\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    assert git(deployment.prod, "rev-parse", "HEAD") == landed_commit
    assert "--user restart gigachad-bot.service" in deployment.calls("systemctl")
    assert deployment.calls("systemd-run") == []
    lines = report_lines(done)
    assert has_line(lines, "ran backend")
    assert has_line(lines, "skipped pi-host: unchanged")


def test_landed_pi_host_change_requests_the_deferred_restart(deployment: Deployment):
    landed_commit = commit(deployment.landed, "pi-host/src/server.ts", "serve again\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    report_file = done.stdout.splitlines()[0].removeprefix("report: ")
    [request] = deployment.calls("systemd-run")
    assert "--unit=gigachad-bot-pi-host-restart" in request
    assert request.endswith(f"restart-pi-host {report_file}")
    assert "--user restart gigachad-bot-pi-host.service" not in deployment.calls("systemctl")
    assert has_line(report_lines(done), "deferred pi-host")


def land_factory_commit(deployment: Deployment, files: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Commits each file in <files> to the factory's landed checkout and runs the landed deploy of the last commit."""
    landed_commits = [commit(deployment.factory_landed, path, content) for path, content in files.items()]
    return deployment.run("landed", "factory", str(deployment.factory_landed), "master", landed_commits[-1])


def test_landed_factory_commit_updates_the_clone_runs_its_added_scripts_and_requests_the_restart(
    deployment: Deployment,
):
    commit(deployment.factory_landed, "scripts/migrate-earlier.ts", "exit 0\n")
    git(deployment.factory_landed, "push", "-q", "origin", "master")
    git(deployment.factory, "pull", "-q", "--ff-only")

    done = land_factory_commit(
        deployment,
        {
            "scripts/migrate-b.ts": "exit 0\n",
            "scripts/backfill-a.ts": "exit 3\n",
            "scripts/drop-c.ts": "exit 0\n",
            "scripts/remove-D.ts": "exit 0\n",
            "scripts/helper.ts": "exit 0\n",
            "scripts/migrate-x.js": "exit 0\n",
            "scripts/nested/migrate-y.ts": "exit 0\n",
        },
    )

    assert done.returncode == 1, done.stderr
    factory_tip = git(deployment.factory_origin, "rev-parse", "master")
    assert git(deployment.factory, "rev-parse", "HEAD") == factory_tip
    assert deployment.calls("bun") == [
        f"{deployment.factory} scripts/{name}.ts" for name in ("backfill-a", "drop-c", "migrate-b", "remove-D")
    ]
    lines = report_lines(done)
    assert has_line(lines, "ran factory clone: updated to")
    assert has_line(lines, "failed one-time script: scripts/backfill-a.ts exited 3")
    assert has_line(lines, "ran one-time script: scripts/remove-D.ts exited 0")
    [restart_request] = deployment.calls("curl")
    assert "-X POST" in restart_request and restart_request.endswith("http://127.0.0.1:8301/factory/restart")
    assert has_line(lines, "ran pi-host: factory restart requested")
    assert deployment.calls("systemd-run") == []
    assert "--user restart gigachad-bot-pi-host.service" not in deployment.calls("systemctl")


def test_recorded_one_time_script_never_runs_again(deployment: Deployment):
    clone_head = git(deployment.factory, "rev-parse", "HEAD")
    land_factory_commit(deployment, {"scripts/migrate-once.ts": "exit 0\n"})
    git(deployment.factory, "reset", "-q", "--hard", clone_head)

    done = deployment.run()

    assert done.returncode == 0, done.stderr
    assert git(deployment.factory, "rev-parse", "HEAD") == git(deployment.factory_origin, "rev-parse", "master")
    assert deployment.calls("bun") == [f"{deployment.factory} scripts/migrate-once.ts"]
    assert has_line(report_lines(done), "skipped one-time script: scripts/migrate-once.ts already ran")


def land_factory_commit_in_background(deployment: Deployment, path: str, content: str) -> subprocess.Popen[str]:
    landed_commit = commit(deployment.factory_landed, path, content)
    return deployment.start_as_hook("landed", "factory", str(deployment.factory_landed), "master", landed_commit)


def retry_unit_requests(deployment: Deployment) -> list[str]:
    return [call for call in deployment.calls("systemd-run") if "--unit=gigachad-bot-factory-update-retry" in call]


def test_landed_factory_update_skipped_for_an_open_wave_goes_live_once_the_wave_closes(deployment: Deployment):
    clone_head = git(deployment.factory, "rev-parse", "HEAD")
    deployment.set_open_waves(1)

    waiting = land_factory_commit_in_background(deployment, "scripts/migrate-later.ts", "exit 0\n")
    wait_for(lambda: deployment.pending_factory_update.exists() and not deployment.is_deploy_lock_held())
    assert git(deployment.factory, "rev-parse", "HEAD") == clone_head
    deployment.set_open_waves(0)
    output, _ = waiting.communicate(timeout=30)

    assert waiting.returncode == 0, output
    assert git(deployment.factory, "rev-parse", "HEAD") == git(deployment.factory_origin, "rev-parse", "master")
    assert deployment.calls("bun") == [f"{deployment.factory} scripts/migrate-later.ts"]
    assert len(deployment.calls("curl")) == 1
    assert not deployment.pending_factory_update.exists()
    log_tail = output.splitlines()[-10:]
    assert has_line(log_tail, "ran factory clone: updated to")
    assert has_line(log_tail, "ran one-time script: scripts/migrate-later.ts exited 0")
    assert has_line(log_tail, "ran pi-host: factory restart requested")
    assert log_tail[-1].startswith("report: ")


def test_interrupted_factory_update_runs_no_scripts_while_a_wave_is_open(deployment: Deployment):
    clone_head = git(deployment.factory, "rev-parse", "HEAD")
    commit(deployment.factory_landed, "scripts/migrate-interrupted.ts", "exit 0\n")
    git(deployment.factory_landed, "push", "-q", "origin", "master")
    unfinished_base = deployment.state / "factory-unfinished.base"
    deployment.state.mkdir(parents=True)
    unfinished_base.write_text(f"{clone_head}\n")
    git(deployment.factory, "pull", "-q", "--ff-only")
    commit(deployment.factory_landed, "src/cli.ts", "cli\n")
    git(deployment.factory_landed, "push", "-q", "origin", "master")
    deployment.set_open_waves(1)

    blocked = deployment.run()

    assert blocked.returncode == 0, blocked.stderr
    assert deployment.calls("bun") == []
    assert deployment.calls("curl") == []
    assert unfinished_base.exists()

    deployment.set_open_waves(0)
    retry = deployment.run("retry-factory-update")

    assert retry.returncode == 0, retry.stderr
    assert git(deployment.factory, "rev-parse", "HEAD") == git(deployment.factory_origin, "rev-parse", "master")
    assert deployment.calls("bun") == [f"{deployment.factory} scripts/migrate-interrupted.ts"]
    assert len(deployment.calls("curl")) == 1
    assert not unfinished_base.exists()


def test_factory_update_still_pending_past_the_deadline_fails_and_starts_the_retry_unit(deployment: Deployment):
    clone_head = git(deployment.factory, "rev-parse", "HEAD")
    deployment.environment["GIGACHAD_FACTORY_UPDATE_DEADLINE_SECONDS"] = "1"
    deployment.set_open_waves(1)

    waiting = land_factory_commit_in_background(deployment, "src/cli.ts", "cli\n")
    output, _ = waiting.communicate(timeout=30)

    assert waiting.returncode == 1, output
    assert git(deployment.factory, "rev-parse", "HEAD") == clone_head
    *_, failure_line, report_line = output.splitlines()
    assert failure_line.startswith("failed factory clone: update still pending after 1 h")
    assert report_line.startswith("report: ")
    [retry_request] = retry_unit_requests(deployment)
    assert retry_request.endswith("retry-factory-update")
    assert deployment.pending_factory_update.exists()


def test_full_deploy_hands_a_skipped_factory_update_to_the_retry_unit(deployment: Deployment):
    commit(deployment.factory_landed, "src/cli.ts", "cli\n")
    git(deployment.factory_landed, "push", "-q", "origin", "master")
    deployment.set_open_waves(1)

    done = deployment.run()

    assert done.returncode == 0, done.stderr
    [retry_request] = retry_unit_requests(deployment)
    assert retry_request.endswith("retry-factory-update")
    assert has_line(report_lines(done), "deferred factory clone")


def test_late_went_live_of_the_retry_unit_is_named_by_the_next_landed_run_without_failing_it(deployment: Deployment):
    commit(deployment.factory_landed, "src/cli.ts", "cli\n")
    git(deployment.factory_landed, "push", "-q", "origin", "master")
    deployment.state.mkdir(parents=True)
    deployment.pending_factory_update.write_text("0\n")

    retry = deployment.run("retry-factory-update")

    assert retry.returncode == 0, retry.stderr
    assert git(deployment.factory, "rev-parse", "HEAD") == git(deployment.factory_origin, "rev-parse", "master")
    assert has_line(report_lines(retry), "ran factory clone: updated to")
    assert not deployment.pending_factory_update.exists()
    [went_live] = deployment.pending_failures.read_text().splitlines()

    landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "page 3\n")
    landed = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert landed.returncode == 0, landed.stdout
    *_, notice_line, report_line = landed.stdout.splitlines()
    assert notice_line == f"ran earlier deploy: {went_live}"
    assert report_line.startswith("report: ")
    assert not deployment.pending_failures.exists()


def test_landed_commit_not_on_the_branch_is_refused(deployment: Deployment):
    origin_master = git(deployment.gigachad_origin, "rev-parse", "master")
    git(deployment.landed, "checkout", "-qb", "side")
    side_commit = commit(deployment.landed, "src/backend/server.py", "app = 3\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", side_commit)

    assert done.returncode == 1
    assert git(deployment.gigachad_origin, "rev-parse", "master") == origin_master


def test_restart_job_restarts_pi_host_without_updating_the_factory_clone(deployment: Deployment):
    clone_head = git(deployment.factory, "rev-parse", "HEAD")
    commit(deployment.factory_landed, "src/cli.ts", "cli\n")
    git(deployment.factory_landed, "push", "-q", "origin", "master")
    report_file = deployment.root / "report.log"

    done = deployment.run("restart-pi-host", str(report_file))

    assert done.returncode == 0, done.stderr
    assert git(deployment.factory, "rev-parse", "HEAD") == clone_head
    assert "--user restart gigachad-bot-pi-host.service" in deployment.calls("systemctl")
    lines = report_file.read_text().splitlines()
    assert not has_line(lines, "ran factory clone")
    assert has_line(lines, "ran pi-host")


def test_full_deploy_restarts_the_backend_and_the_preview_gate(deployment: Deployment):
    backend_commit = commit(deployment.landed, "src/backend/server.py", "app = 4\n")
    git(deployment.landed, "push", "-q", "origin", "master")

    done = deployment.run()

    assert done.returncode == 0, done.stderr
    assert git(deployment.prod, "rev-parse", "HEAD") == backend_commit
    restarts = deployment.calls("systemctl")
    assert "--user restart gigachad-bot.service" in restarts
    assert "--user restart gigachad-bot-preview-gate.service" in restarts
    assert report_lines(done)[0].startswith("deploy full")


def test_lockfile_change_takes_the_main_checkouts_packages_without_installing(deployment: Deployment):
    (deployment.main / "src/frontend/package-lock.json").write_text("lock 2\n")
    commit(deployment.landed, "src/frontend/package-lock.json", "lock 2\n")
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 5\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    assert (deployment.prod / "src/frontend/node_modules/package").read_text() == "from main\n"
    assert not (deployment.prod / "src/frontend/node_modules.previous").exists()
    assert has_line(report_lines(done), "ran frontend deps")
    assert has_line(report_lines(done), "skipped c4 deps")
    assert deployment.calls("npm") == [] and deployment.calls("uv") == []


def test_lockfile_differing_from_the_main_checkout_stops_before_the_switch(deployment: Deployment):
    prod_head = git(deployment.prod, "rev-parse", "HEAD")
    (deployment.main / "uv.lock").write_text("old\n")
    landed_commit = commit(deployment.landed, "uv.lock", "new\n")
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 6\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 1
    assert git(deployment.prod, "rev-parse", "HEAD") == prod_head
    assert has_line(report_lines(done), "failed main checkout: uv.lock differs")
    assert not [call for call in deployment.calls("systemctl") if "restart" in call]


def test_factory_clone_takes_the_main_checkouts_node_modules(deployment: Deployment):
    done = land_factory_commit(deployment, {"src/cli.ts": "cli\n"})

    assert done.returncode == 0, done.stderr
    assert (deployment.factory / "node_modules/package").read_text() == "from main\n"


def test_python_overlay_runs_the_main_checkouts_entry_points(deployment: Deployment):
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 7\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    subprocess.run([deployment.prod / ".venv/bin/uvicorn", "--version"], check=True)
    assert has_line(report_lines(done), "ran python deps: overlay")
    assert deployment.calls("uv") == []


@pytest.mark.parametrize("does_uv_install", [True, False])
def test_missing_entry_point_falls_back_to_uv_sync(deployment: Deployment, does_uv_install: bool):
    (deployment.main / ".venv/bin/uvicorn").unlink()
    if does_uv_install:
        fake_command(
            deployment.root / "bin",
            "uv",
            f"""echo "$*" >>{deployment.root}/log/uv
mkdir -p .venv/bin && printf '#!/bin/sh\\n' >.venv/bin/uvicorn && chmod +x .venv/bin/uvicorn
""",
        )
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 8\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert deployment.calls("uv") == ["sync --frozen"]
    restarts = [call for call in deployment.calls("systemctl") if "restart" in call]
    if does_uv_install:
        assert done.returncode == 0, done.stderr
        assert has_line(report_lines(done), "ran python deps: uv sync --frozen")
        assert "--user restart gigachad-bot.service" in restarts
    else:
        assert done.returncode == 1
        assert has_line(report_lines(done), "failed python deps")
        assert restarts == []


def test_factory_dependency_missing_from_the_snapshot_falls_back_to_bun_install(deployment: Deployment):
    done = land_factory_commit(deployment, {"package.json": '{"dependencies": {"needed": "1"}}\n'})

    assert done.returncode == 0, done.stderr
    assert (deployment.factory / "node_modules/needed/package.json").is_file()
    assert has_line(report_lines(done), "ran factory deps: bun install --frozen-lockfile")


def test_one_time_scripts_of_a_run_interrupted_after_the_merge_run_in_the_next_run(deployment: Deployment):
    bun_log = deployment.root / "log"
    fake_command(
        deployment.root / "bin",
        "bun",
        f'[[ $1 == install ]] && exit 1\n{fake_bun(bun_log, deployment.root / "open-waves")}',
    )
    files = {"scripts/migrate-x.ts": "exit 0\n", "package.json": '{"dependencies": {"needed": "1"}}\n'}

    interrupted = land_factory_commit(deployment, files)

    assert interrupted.returncode == 1, interrupted.stderr
    assert deployment.calls("bun") == []
    assert (deployment.state / "factory-unfinished.base").exists()

    fake_command(deployment.root / "bin", "bun", fake_bun(bun_log, deployment.root / "open-waves"))
    tip = git(deployment.factory_origin, "rev-parse", "master")
    resumed = deployment.run("landed", "factory", str(deployment.factory_landed), "master", tip)

    assert resumed.returncode == 0, resumed.stderr
    assert deployment.calls("bun") == [f"{deployment.factory} scripts/migrate-x.ts"]
    assert not (deployment.state / "factory-unfinished.base").exists()


def make_factory_clone_dirty(deployment: Deployment) -> None:
    """An agent's writes into the production factory clone: one tracked file changed, one new file."""
    (deployment.factory / "README.md").write_text("factory edited by an agent\n")
    (deployment.factory / "notes.txt").write_text("new file of an agent\n")


def test_landed_run_cleans_a_dirty_factory_clone_and_still_deploys(deployment: Deployment):
    make_factory_clone_dirty(deployment)
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 9\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 1, done.stderr
    assert git(deployment.prod, "rev-parse", "HEAD") == landed_commit
    assert "--user restart gigachad-bot.service" in deployment.calls("systemctl")
    assert git(deployment.factory, "status", "--porcelain") == ""
    report = "\n".join(report_lines(done))
    assert "factory edited by an agent" in report
    assert "new file of an agent" in report
    *_, failure_line, report_line = done.stdout.splitlines()
    assert failure_line.startswith("failed factory clone")
    assert report_line.startswith("report: ")


def test_restart_job_failure_reaches_the_next_landed_run(deployment: Deployment):
    fake_command(
        deployment.root / "bin",
        "systemctl",
        f"""echo "$*" >>{deployment.root}/log/systemctl
case " $* " in
    *" cat "*) exit 1 ;;
    *" is-active "*) [[ " $ACTIVE_UNITS " == *" ${{@: -1}} "* ]] ;;
esac
""",
    )

    job = deployment.run("restart-pi-host", str(deployment.root / "report.log"))

    assert job.returncode == 1, job.stderr
    assert "--user restart gigachad-bot-pi-host.service" not in deployment.calls("systemctl")
    [pending] = deployment.pending_failures.read_text().splitlines()
    assert pending.startswith("failed pi-host")

    landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "page 2\n")
    landed = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert landed.returncode == 1, landed.stderr
    assert f"failed earlier deploy: {pending}" in landed.stdout.splitlines()
    assert not deployment.pending_failures.exists()


def test_failure_ending_the_run_is_in_the_hook_logs_last_lines(deployment: Deployment):
    (deployment.main / "uv.lock").write_text("old\n")
    commit(deployment.landed, "uv.lock", "new\n")
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 10\n")

    log_tail = deployment.run_as_hook("landed", "gigachad", str(deployment.landed), "master", landed_commit)[-10:]

    *_, failure_line, report_line = log_tail
    assert failure_line.startswith("failed main checkout")
    assert report_line.startswith("report: ")


def test_unexpected_error_is_recorded_with_its_command_and_exit_code(deployment: Deployment):
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 7\n")
    fake_command(Path(deployment.environment["PATH"].split(":")[0]), "systemctl", "exit 7\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 1
    assert has_line(report_lines(done), "failed deploy")
    assert "exited 7" in "\n".join(report_lines(done))
