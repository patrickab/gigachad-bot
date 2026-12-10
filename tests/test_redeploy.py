"""redeploy.sh's full, landed and restart-pi-host modes against real git repositories and fake services; the factory
step's releases live under the test's HOME."""

from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import shutil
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
# The release files gigachad-bot commits copies of (scripts/sync-factory-answers.sh).
FACTORY_ANSWERS = {"src/answers.ts": "export type Answer = 1\n", "src/answer-samples.ts": "export const SAMPLE = 1\n"}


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
    def releases(self) -> Path:
        return Path(self.environment["HOME"]) / ".pi/agent/factory/releases"

    def current_release(self) -> str | None:
        current = self.releases / "current"
        return os.readlink(current) if current.is_symlink() else None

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
        """case " $* " in
    *" -w "*) echo 403 ;;
    */health*) echo '{"ok": true, "piVersion": "1", "sessions": []}' ;;
    */api/chats*) echo '{"chats": []}' ;;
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
    """Answers waves.list with as many waves as <open_waves_file> holds (none without it), logging the call; runs a
    one-time script as bash, logging its directory and path; logs the directory of an install."""
    return f"""case $1 in
    scripts/*) echo "$PWD $1" >>{log}/bun; bash "$1"; exit ;;
esac
if [[ $* == *waves.list* ]]; then
    echo "$*" >>{log}/waves.list
    count="$(cat {open_waves_file} 2>/dev/null || echo 0)"
    python3 -c 'import json, sys; print(json.dumps({{"waves": [{{}}] * int(sys.argv[1])}}))' "$count"
fi
if [[ $1 == install ]]; then
    echo "$PWD" >>{log}/bun-install
    mkdir -p node_modules/needed && echo '{{}}' >node_modules/needed/package.json
fi
exit 0
"""


def install_factory_answer_copies(checkout: Path) -> None:
    """The sync script and copies of `FACTORY_ANSWERS` as <checkout> commits them, so publishing finds them equal."""
    (checkout / "scripts").mkdir(parents=True)
    shutil.copy2(REPOSITORY / "scripts/sync-factory-answers.sh", checkout / "scripts")
    copies = checkout / "src/frontend/lib/factory-answers"
    copies.mkdir(parents=True)
    for path, content in FACTORY_ANSWERS.items():
        (copies / Path(path).name).write_text(f"// generated header\n{content}")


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
    factory_files = {"README.md": "factory\n", "package.json": "{}\n", ".gitignore": "node_modules/\n", **FACTORY_ANSWERS}
    factory_origin = seeded_origin(tmp_path, "factory", factory_files)
    factory_landed = clone(factory_origin, tmp_path / "factory-landed")
    main = tmp_path / "main"
    factory_main = clone(factory_origin, tmp_path / "factory-main")
    for dependencies in ("src/c4/node_modules", "src/frontend/node_modules"):
        (main / dependencies).mkdir(parents=True)
        (main / dependencies / "package").write_text("from main\n")
    install_python_environment(main)
    install_factory_answer_copies(main)
    environment = environment_with(
        binaries,
        GIGACHAD_REDEPLOY_FRESH="1",
        HOME=str(home),
        GIGACHAD_PROD_DIR=str(prod),
        GIGACHAD_MAIN_DIR=str(main),
        GIGACHAD_FACTORY_MAIN_DIR=str(factory_main),
        ACTIVE_UNITS=ACTIVE_UNITS,
        # The host's production setting would fail the factory step's check of it.
        AGENT_FACTORY_CLI="",
        GIGACHAD_FACTORY_RETRY_POLL_SECONDS="0.1",
        GIT_AUTHOR_NAME="t",
        GIT_AUTHOR_EMAIL="t@t",
        GIT_COMMITTER_NAME="t",
        GIT_COMMITTER_EMAIL="t@t",
    )
    for repository in (landed, factory_landed, tmp_path / "gigachad-seed", tmp_path / "factory-seed"):
        git(repository, "config", "user.name", "t")
        git(repository, "config", "user.email", "t@t")
    return Deployment(tmp_path, environment, gigachad_origin, landed, prod, factory_origin, factory_landed, main, factory_main)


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


def land_factory_commit_in_background(deployment: Deployment, path: str, content: str) -> subprocess.Popen[str]:
    landed_commit = commit(deployment.factory_landed, path, content)
    return deployment.start_as_hook("landed", "factory", str(deployment.factory_landed), "master", landed_commit)


def factory_tip(deployment: Deployment) -> str:
    return git(deployment.factory_origin, "rev-parse", "master")


def script_runs(deployment: Deployment, sha: str, *names: str) -> list[str]:
    """The fake bun's log lines for one-time scripts <names> run from release <sha>."""
    return [f"{deployment.releases / sha} scripts/{name}.ts" for name in names]


def test_landed_factory_commit_becomes_the_current_release_and_the_factory_command(deployment: Deployment):
    done = land_factory_commit(deployment, {"src/cli.ts": "cli\n"})

    assert done.returncode == 0, done.stdout
    tip = factory_tip(deployment)
    release = deployment.releases / tip
    assert (release / "src/cli.ts").read_text() == "cli\n"
    assert (release / "node_modules/needed/package.json").is_file()
    assert deployment.current_release() == tip
    commands = Path(deployment.environment["HOME"]) / ".local/bin"
    assert os.readlink(commands / "factory") == str(deployment.releases / "current/src/cli.ts")
    assert os.readlink(commands / "factory-mcp") == str(deployment.releases / "current/src/mcp.ts")
    assert not list(deployment.releases.glob(".building-*"))
    assert has_line(report_lines(done), f"ran factory release: {tip[:7]} is current")
    assert deployment.calls("systemd-run") == []
    assert "--user restart gigachad-bot-pi-host.service" not in deployment.calls("systemctl")


def test_published_commit_is_reused(deployment: Deployment):
    land_factory_commit(deployment, {"src/cli.ts": "cli\n"})
    tip = factory_tip(deployment)
    (deployment.releases / tip / "built-once").write_text("")

    done = deployment.run()

    assert done.returncode == 0, done.stdout
    assert (deployment.releases / tip / "built-once").exists()
    assert len(deployment.calls("bun-install")) == 1
    assert deployment.current_release() == tip
    assert has_line(report_lines(done), f"skipped factory release: {tip[:7]} already built")


def test_older_commit_never_moves_current_back(deployment: Deployment):
    older = factory_tip(deployment)
    stale_origin = deployment.root / "factory-stale.git"
    git(deployment.root, "clone", "-q", "--bare", str(deployment.factory_origin), str(stale_origin))
    land_factory_commit(deployment, {"src/cli.ts": "cli\n"})
    newer = factory_tip(deployment)
    git(deployment.factory_main, "fetch", "-q", str(deployment.factory_origin), "master")
    git(deployment.factory_main, "remote", "set-url", "origin", str(stale_origin))

    done = deployment.run()

    assert done.returncode == 0, done.stdout
    assert (deployment.releases / older).is_dir()
    assert deployment.current_release() == newer
    assert has_line(report_lines(done), f"skipped factory release: {older[:7]} is no descendant of {newer[:7]}")


def test_added_one_time_scripts_run_once_in_byte_order_and_a_failure_still_switches(deployment: Deployment):
    land_factory_commit(deployment, {"scripts/migrate-earlier.ts": "exit 0\n"})
    assert deployment.calls("bun") == []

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

    assert done.returncode == 1, done.stdout
    tip = factory_tip(deployment)
    names = ("backfill-a", "drop-c", "migrate-b", "remove-D")
    assert deployment.calls("bun") == script_runs(deployment, tip, *names)
    assert (deployment.releases / "one-time-scripts.done").read_text().splitlines() == [
        f"scripts/{name}.ts" for name in names
    ]
    assert deployment.current_release() == tip
    lines = report_lines(done)
    assert has_line(lines, "failed one-time script: scripts/backfill-a.ts exited 3")
    assert has_line(lines, "ran one-time script: scripts/remove-D.ts exited 0")
    assert has_line(lines, f"ran factory release: {tip[:7]} is current")


def test_recorded_one_time_script_never_runs_again(deployment: Deployment):
    land_factory_commit(deployment, {"README.md": "factory 2\n"})
    (deployment.releases / "one-time-scripts.done").write_text("scripts/migrate-once.ts\n")

    done = land_factory_commit(deployment, {"scripts/migrate-once.ts": "exit 0\n"})

    assert done.returncode == 0, done.stdout
    assert deployment.calls("bun") == []
    assert deployment.current_release() == factory_tip(deployment)
    assert has_line(report_lines(done), "skipped one-time script: scripts/migrate-once.ts already ran")


def test_migrate_script_waits_with_the_lock_released_until_no_wave_is_open(deployment: Deployment):
    land_factory_commit(deployment, {"README.md": "factory 2\n"})
    before = deployment.current_release()
    deployment.set_open_waves(1)

    waiting = land_factory_commit_in_background(deployment, "scripts/migrate-later.ts", "exit 0\n")
    # The first waves.list runs under the lock, the polls after it without.
    wait_for(lambda: len(deployment.calls("waves.list")) >= 2 and not deployment.is_deploy_lock_held())
    assert deployment.current_release() == before
    assert deployment.calls("bun") == []
    deployment.set_open_waves(0)
    output, _ = waiting.communicate(timeout=30)

    assert waiting.returncode == 0, output
    tip = factory_tip(deployment)
    assert deployment.current_release() == tip
    assert deployment.calls("bun") == script_runs(deployment, tip, "migrate-later")
    log_tail = output.splitlines()[-10:]
    assert has_line(log_tail, "ran one-time script: scripts/migrate-later.ts exited 0")
    assert has_line(log_tail, f"ran factory release: {tip[:7]} is current")
    assert log_tail[-1].startswith("report: ")


def test_scripts_without_a_migrate_one_run_while_a_wave_is_open(deployment: Deployment):
    land_factory_commit(deployment, {"README.md": "factory 2\n"})
    deployment.set_open_waves(1)

    done = land_factory_commit(deployment, {"scripts/backfill-now.ts": "exit 0\n"})

    assert done.returncode == 0, done.stdout
    tip = factory_tip(deployment)
    assert deployment.calls("waves.list") == []
    assert deployment.calls("bun") == script_runs(deployment, tip, "backfill-now")
    assert deployment.current_release() == tip


def test_prune_keeps_current_the_one_before_and_releases_live_processes_use(deployment: Deployment):
    land_factory_commit(deployment, {"README.md": "factory 2\n"})
    before = factory_tip(deployment)
    unused, used_by_argument, used_as_cwd = ("1" * 40, "2" * 40, "3" * 40)
    for name in (unused, used_by_argument, used_as_cwd):
        (deployment.releases / name).mkdir()
        os.utime(deployment.releases / name, (0, 0))
    sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
    live_processes = [
        subprocess.Popen([*sleep, str(deployment.releases / used_by_argument / "src/runner.ts")]),
        subprocess.Popen(sleep, cwd=deployment.releases / used_as_cwd),
    ]
    try:
        done = land_factory_commit(deployment, {"src/cli.ts": "cli\n"})
    finally:
        for process in live_processes:
            process.kill()
            process.wait()

    assert done.returncode == 0, done.stdout
    tip = factory_tip(deployment)
    remaining = sorted(path.name for path in deployment.releases.iterdir() if len(path.name) == 40)
    assert remaining == sorted([before, tip, used_by_argument, used_as_cwd])
    assert has_line(report_lines(done), f"ran factory release: pruned {unused[:7]}")


def test_build_failure_leaves_current_unchanged(deployment: Deployment):
    land_factory_commit(deployment, {"README.md": "factory 2\n"})
    before = deployment.current_release()
    fake_command(
        deployment.root / "bin",
        "bun",
        f'[[ $1 == install ]] && exit 1\n{fake_bun(deployment.root / "log", deployment.root / "open-waves")}',
    )

    done = land_factory_commit(deployment, {"src/cli.ts": "cli\n"})

    assert done.returncode == 1, done.stdout
    tip = factory_tip(deployment)
    assert deployment.current_release() == before
    assert not (deployment.releases / tip).exists()
    assert not list(deployment.releases.glob(".building-*"))
    assert has_line(report_lines(done), f"failed factory release: {tip[:7]} dependencies")


def test_landed_commit_not_on_the_branch_is_refused(deployment: Deployment):
    origin_master = git(deployment.gigachad_origin, "rev-parse", "master")
    git(deployment.landed, "checkout", "-qb", "side")
    side_commit = commit(deployment.landed, "src/backend/server.py", "app = 3\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", side_commit)

    assert done.returncode == 1
    assert git(deployment.gigachad_origin, "rev-parse", "master") == origin_master


def test_restart_job_restarts_pi_host_without_publishing_a_factory_release(deployment: Deployment):
    commit(deployment.factory_landed, "src/cli.ts", "cli\n")
    git(deployment.factory_landed, "push", "-q", "origin", "master")
    report_file = deployment.root / "report.log"

    done = deployment.run("restart-pi-host", str(report_file))

    assert done.returncode == 0, done.stderr
    assert not deployment.releases.exists()
    assert "--user restart gigachad-bot-pi-host.service" in deployment.calls("systemctl")
    lines = report_file.read_text().splitlines()
    assert not has_line(lines, "ran factory release")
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


def test_answer_copies_that_differ_from_the_release_are_synced_and_fail_the_deploy(deployment: Deployment):
    copy = deployment.main / "src/frontend/lib/factory-answers/answers.ts"
    copy.write_text("// generated header\nexport type Answer = 0\n")

    done = land_factory_commit(deployment, {"src/cli.ts": "cli\n"})

    assert done.returncode == 1
    assert copy.read_text().endswith(FACTORY_ANSWERS["src/answers.ts"])
    assert has_line(report_lines(done), "failed factory answers")
