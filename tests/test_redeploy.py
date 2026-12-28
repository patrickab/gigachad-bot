from dataclasses import dataclass
import gzip
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

import pytest

from tests.shell import REPOSITORY, environment_with, fake_address_reader, fake_command, run_script

ACTIVE_UNITS = "gigachad-bot.service gigachad-bot-genai-host.service gigachad-bot-preview-gate.service"
GIGACHAD_FILES = {
    "src/backend/server.py": "app = 1\n",
    "src/frontend/app/page.tsx": "page\n",
    ".gitignore": "src/frontend/next-env.d.ts\n",
    "genai-host/src/server.ts": "serve\n",
    "scripts/compress_ui.py": (REPOSITORY / "scripts/compress_ui.py").read_text(),
    "deploy/load-env.sh": (REPOSITORY / "deploy/load-env.sh").read_text(),
    "uv.lock": "locked\n",
    "genai-host/package.json": '"harness-bridge": "workspace:*"\n',
    "bun.lock": "old\n",
}


@dataclass
class Deployment:
    root: Path
    environment: dict[str, str]
    gigachad_origin: Path
    landed: Path
    prod: Path
    main: Path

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
        """Lines of the run's merged stdout and stderr, as the after_land hook logs them."""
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

    @property
    def state(self) -> Path:
        return Path(self.environment["HOME"]) / ".local/state/gigachad-bot"

    @property
    def pending_failures(self) -> Path:
        return self.state / "deploy-failures.pending"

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


def clone_beside(origin: Path, name: str) -> None:
    target = origin.parent / name
    git(origin.parent, "clone", "-q", str(origin), str(target))
    # A relative URL, so that origin and clone can be copied together
    git(target, "remote", "set-url", "origin", f"../{origin.name}")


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
        f"LOG={log}\n" """case " $* " in
    *" -w "*) echo 403 ;;
    *catch-up*) echo "${@: -1}" >>"$LOG/told" ;;
    */health*) echo '{"ok": true, "piVersion": "1"}' ;;
    */api/chats*) echo '{"chats": []}' ;;
esac
""",
    )
    fake_address_reader(binaries)
    fake_command(binaries, "systemd-run", f'echo "$*" >>{log}/systemd-run\n')
    fake_command(binaries, "pi", "echo 1\n")
    fake_command(binaries, "rg", "exit 0\n")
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
printf '#!/bin/sh\nexec {sys.executable} "$@"\n' >.venv/bin/python
chmod +x .venv/bin/python
touch .venv/lib/python3/site-packages/_primary_venv.pth
""",
    )
    fake_command(binaries, "uv", f'echo "$*" >>{log}/uv\n')
    fake_command(
        binaries,
        "npm",
        f'''echo "$*" >>{log}/npm
[[ -z ${{FAILING_BUILD:-}} ]] || exit 1
echo 'build types' >next-env.d.ts
mkdir -p out && cat app/page.tsx >out/index.html
''',
    )
    fake_command(binaries, "journalctl", "exit 0\n")
    fake_command(binaries, "bun", f'echo "$PWD $*" >>{log}/bun\n')


def install_python_environment(checkout: Path) -> None:
    """A venv whose console script, like uv's, names the venv's python in its shebang."""
    binaries = checkout / ".venv" / "bin"
    binaries.mkdir(parents=True)
    # Not a link: Python would look for the packages beside the link
    fake_command(binaries, "python", f'exec {sys.executable} "$@"\n')
    uvicorn = binaries / "uvicorn"
    uvicorn.write_text(f"#!{binaries}/python\nimport sys\n")
    uvicorn.chmod(0o755)


@pytest.fixture(scope="module")
def cloned_repositories(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Origin and clones shared by the module: each test changes a copy."""
    folder = tmp_path_factory.mktemp("repositories")
    origin = seeded_origin(folder, "gigachad", GIGACHAD_FILES)
    for name in ("landed", "prod", "main"):
        clone_beside(origin, name)
    for name in ("landed", "main"):
        git(folder / name, "config", "user.name", "t")
        git(folder / name, "config", "user.email", "t@t")
    return folder


@pytest.fixture
def deployment(tmp_path: Path, cloned_repositories: Path) -> Deployment:
    home = tmp_path / "home"
    env_file = home / ".config/gigachad-bot/env"
    env_file.parent.mkdir(parents=True)
    env_file.touch()
    binaries, log = tmp_path / "bin", tmp_path / "log"
    install_fake_services(binaries, log)

    shutil.copytree(cloned_repositories, tmp_path, symlinks=True, dirs_exist_ok=True)
    landed, prod, main = tmp_path / "landed", tmp_path / "prod", tmp_path / "main"
    (main / "src/frontend/node_modules").mkdir(parents=True)
    (main / "src/frontend/node_modules/package").write_text("from main\n")
    (prod / "src/frontend/node_modules").mkdir(parents=True)
    for checkout in (main, prod):
        (checkout / "src/frontend/node_modules/.package-lock.json").write_text("installed\n")
    install_python_environment(main)
    environment = environment_with(
        binaries,
        GIGACHAD_REDEPLOY_FRESH="1",
        HOME=str(home),
        GIGACHAD_PROD_DIR=str(prod),
        GIGACHAD_MAIN_DIR=str(main),
        GIGACHAD_ENV_FILE=str(env_file),
        ACTIVE_UNITS=ACTIVE_UNITS,
        GIT_AUTHOR_NAME="t",
        GIT_AUTHOR_EMAIL="t@t",
        GIT_COMMITTER_NAME="t",
        GIT_COMMITTER_EMAIL="t@t",
    )
    # The test run's own would win over HOME
    environment.pop("XDG_STATE_HOME", None)
    return Deployment(tmp_path, environment, tmp_path / "gigachad.git", landed, prod, main)


def report_lines(done: subprocess.CompletedProcess[str]) -> list[str]:
    first_line = done.stdout.splitlines()[0]
    assert first_line.startswith("report: ")
    return Path(first_line.removeprefix("report: ")).read_text().splitlines()


def has_line(lines: list[str], prefix: str) -> bool:
    return any(line.startswith(prefix) for line in lines)


def test_landed_frontend_change_builds_the_ui_and_restarts_nothing(deployment: Deployment):
    landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "new page\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    assert git(deployment.gigachad_origin, "rev-parse", "master") == landed_commit
    assert git(deployment.prod, "rev-parse", "HEAD") == landed_commit
    assert (deployment.state / "ui/current/index.html").read_text() == "new page\n"
    assert not [call for call in deployment.calls("systemctl") if "restart" in call]
    assert deployment.calls("systemd-run") == []
    lines = report_lines(done)
    assert has_line(lines, "ran push")
    assert has_line(lines, "ran frontend")
    assert has_line(lines, "skipped backend: unchanged")


def test_a_failed_ui_build_keeps_the_former_ui(deployment: Deployment):
    landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "works\n")
    deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)
    broken_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "broken\n")
    deployment.environment["FAILING_BUILD"] = "1"

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", broken_commit)

    assert done.returncode == 1
    assert has_line(report_lines(done), "failed frontend")
    assert (deployment.state / "ui/current/index.html").read_text() == "works\n"


def test_a_deploy_follows_a_ui_build(deployment: Deployment):
    for page in ("first\n", "second\n"):
        landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", page)
        done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)
        assert done.returncode == 0, done.stdout + done.stderr

    assert (deployment.state / "ui/current/index.html").read_text() == "second\n"


def test_deploys_succeed_while_a_built_file_changes_from_tracked_to_ignored(deployment: Deployment):
    next_types = "src/frontend/next-env.d.ts"
    production_types = deployment.prod / next_types
    production_types.write_text("dev types\n")
    git(deployment.prod, "add", "--force", next_types)
    git(deployment.prod, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "track the built file")
    git(deployment.prod, "push", "-q", "origin", "HEAD:master")
    git(deployment.landed, "pull", "-q", "--ff-only", "origin", "master")
    production_types.write_text("types of the last build\n")
    git(deployment.landed, "rm", "-q", next_types)
    git(deployment.landed, "commit", "-qm", "ignore the built file")

    for page in ("first\n", "second\n"):
        landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", page)
        done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

        assert done.returncode == 0, done.stdout + done.stderr
        assert git(deployment.prod, "rev-parse", "HEAD") == landed_commit
        assert production_types.read_text() == "build types\n"


def test_a_deploy_compresses_the_ui(deployment: Deployment):
    landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "page\n" * 1000)
    deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)
    copy = deployment.state / "ui/current/index.html.gz"
    assert gzip.decompress(copy.read_bytes()) == b"page\n" * 1000


def test_a_rebuild_leaves_the_former_builds_and_only_the_last_five_stay(deployment: Deployment):
    landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "rebuilt\n")
    deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)
    ui = deployment.state / "ui"
    first = (ui / "current").resolve()

    done = deployment.run()

    assert done.returncode == 0, done.stdout + done.stderr
    second = (ui / "current").resolve()
    assert first != second and first.name.endswith(landed_commit) and second.name.endswith(landed_commit)
    assert (first / "index.html").read_text() == "rebuilt\n"
    old = [f"100000000000000000{number}-old" for number in range(1, 6)]
    for name in old:
        (ui / name).mkdir()
    deployment.run()
    kept = {folder.name for folder in ui.glob("[0-9]*")}
    assert kept == {*old[3:], first.name, second.name, (ui / "current").resolve().name}


def test_a_landing_creates_the_branch_origin_does_not_have(deployment: Deployment):
    git(deployment.landed, "checkout", "-qb", "release")
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 2\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "release", landed_commit)

    assert done.returncode == 0, done.stdout + done.stderr
    assert git(deployment.gigachad_origin, "rev-parse", "release") == landed_commit


def push_from_another_host(deployment: Deployment, path: str, content: str) -> str:
    landed_commit = commit(deployment.landed, path, content)
    git(deployment.landed, "push", "-q", "origin", "HEAD:master")
    return landed_commit


def fake_main_checkout_update(deployment: Deployment) -> None:
    fake_command(
        deployment.root / "bin",
        "bun",
        f'''echo "$PWD $*" >>{deployment.root}/log/bun
[[ $1 != *upstream-runner.ts ]] || git pull -q --ff-only origin master
''',
    )


def test_catch_up_deploys_what_another_host_landed_once_and_tells_nobody(deployment: Deployment):
    fake_main_checkout_update(deployment)
    install_host_list(deployment, "other.ts.net")
    landed_commit = push_from_another_host(deployment, "src/backend/server.py", "app = 2\n")

    done = deployment.run("catch-up")
    again = deployment.run("catch-up")

    assert done.returncode == 0, done.stdout + done.stderr
    assert git(deployment.prod, "rev-parse", "HEAD") == landed_commit
    assert git(deployment.main, "rev-parse", "HEAD") == landed_commit
    assert "--user restart gigachad-bot.service" in deployment.calls("systemctl")
    assert deployment.calls("told") == []
    assert (again.returncode, again.stdout) == (0, "")


def test_catch_up_repeats_only_what_failed(deployment: Deployment):
    fake_main_checkout_update(deployment)
    push_from_another_host(deployment, "src/backend/server.py", "app = 2\n")
    push_from_another_host(deployment, "src/frontend/app/page.tsx", "new page\n")
    deployment.environment["FAILING_BUILD"] = "1"
    failed = deployment.run("catch-up")
    restarts = deployment.calls("systemctl").count("--user restart gigachad-bot.service")
    del deployment.environment["FAILING_BUILD"]

    repeated = deployment.run("catch-up")
    settled = deployment.run("catch-up")

    assert (failed.returncode, restarts) == (1, 1)
    assert repeated.returncode == 0, repeated.stdout + repeated.stderr
    assert (deployment.state / "ui/current/index.html").read_text() == "new page\n"
    assert deployment.calls("systemctl").count("--user restart gigachad-bot.service") == 1
    assert (settled.returncode, settled.stdout) == (0, "")


def test_catch_up_repeats_a_failed_factory_release(deployment: Deployment):
    pull = "[[ $1 != *upstream-runner.ts ]] || git pull -q --ff-only origin master\n"
    fake_command(deployment.root / "bin", "bun", pull + "[[ $1 != *release.ts ]]\n")
    push_from_another_host(deployment, "packages/agent-factory/src/a.ts", "a\n")
    failed = deployment.run("catch-up")
    fake_main_checkout_update(deployment)

    repeated = deployment.run("catch-up")

    assert has_line(report_lines(failed), "failed factory release")
    assert has_line(report_lines(repeated), "ran factory release")


def test_two_runs_within_one_second_keep_a_report_each(deployment: Deployment):
    fake_command(deployment.root / "bin", "date", f'exec {shutil.which("date")} --date=@0 "$@"\n')
    repository, first_commit = upstream(deployment, "pi-context-prune")
    first = deployment.run("landed", "pi-context-prune", str(repository), "master", first_commit)
    second_commit = commit(repository, "README.md", "landed again\n")

    second = deployment.run("landed", "pi-context-prune", str(repository), "master", second_commit)

    assert first_commit[:7] in report_lines(first)[0]
    assert second_commit[:7] in report_lines(second)[0]


def test_a_failing_catch_up_waits_longer_each_time_and_ends_until_a_new_commit(deployment: Deployment):
    fake_main_checkout_update(deployment)
    push_from_another_host(deployment, "src/frontend/app/page.tsx", "new page\n")
    deployment.environment["FAILING_BUILD"] = "1"
    tries = deployment.state / "catch-up-tries"

    def run_after(minutes: int) -> bool:
        """Whether a run *minutes* after the last one tried again."""
        if tries.exists():
            commit, count, last = tries.read_text().split()
            tries.write_text(f"{commit} {count} {int(last) - minutes * 60}\n")
        builds = len(deployment.calls("npm"))
        deployment.run("catch-up")
        return len(deployment.calls("npm")) > builds

    assert [run_after(minutes) for minutes in (0, 1, 14, 2, 30, 20, 60, 50, 10_000)] == [
        True, True, False, True, False, True, False, True, False,
    ]
    push_from_another_host(deployment, "src/frontend/app/page.tsx", "newer page\n")
    fake_main_checkout_update(deployment)
    del deployment.environment["FAILING_BUILD"]
    assert run_after(0)
    assert not tries.exists()


def test_a_ui_build_replaces_packages_that_differ_from_the_main_checkouts(deployment: Deployment):
    (deployment.main / "src/frontend/node_modules/.package-lock.json").write_text("newer\n")

    landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "new page\n")
    deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert (deployment.prod / "src/frontend/node_modules/.package-lock.json").read_text() == "newer\n"


def start_install(deployment: Deployment, lock: str, seconds: float) -> subprocess.Popen[bytes]:
    """An install in the main checkout that has removed the packages and writes them back after *seconds*."""
    packages = deployment.main / "src/frontend/node_modules"
    (packages / ".package-lock.json").unlink()
    (packages / "package").unlink()
    install = f"sleep {seconds}; echo installed >{packages}/package; echo newer >{packages}/.package-lock.json"
    git_dir = deployment.main / ".git"
    if lock == "packages.lock":
        ready = deployment.root / "install-started"
        process = subprocess.Popen(["flock", str(git_dir / lock), "bash", "-c", f"touch {ready}; {install}"], start_new_session=True)
        while not ready.exists():
            time.sleep(0.01)
        return process
    process = subprocess.Popen(["bash", "-c", install], start_new_session=True)
    started = Path(f"/proc/{process.pid}/stat").read_text().rsplit(") ", 1)[1].split()[19]
    (git_dir / lock).write_text(f"{process.pid} {started}\n")
    # Without a parent that waits for it, an ended process would still count as running.
    threading.Thread(target=process.wait, daemon=True).start()
    return process


@pytest.mark.parametrize("lock", ["packages.lock", "factory-after-merge.pid"])
def test_a_ui_build_waits_for_a_running_install(deployment: Deployment, lock: str):
    landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "new page\n")
    start_install(deployment, lock, 4)

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    assert (deployment.prod / "src/frontend/node_modules/package").read_text() == "installed\n"
    assert has_line(report_lines(done), "ran frontend")


@pytest.mark.parametrize("lock", ["packages.lock", "factory-after-merge.pid"])
def test_an_install_that_does_not_end_keeps_the_former_ui_and_packages(deployment: Deployment, lock: str):
    deployment.environment["GIGACHAD_PACKAGES_LIMIT_SECONDS"] = "1"
    landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "new page\n")
    install = start_install(deployment, lock, 50)
    try:
        done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)
    finally:
        os.killpg(install.pid, signal.SIGKILL)

    assert done.returncode == 1
    assert has_line(report_lines(done), "failed frontend: an install in")
    assert (deployment.prod / "src/frontend/node_modules/.package-lock.json").read_text() == "installed\n"
    assert deployment.calls("npm") == []
    assert "frontend" in (deployment.state / "deploy-owed").read_text().splitlines()


def test_packages_of_a_cut_off_install_are_not_taken(deployment: Deployment):
    (deployment.main / "src/frontend/node_modules/.package-lock.json").unlink()
    # Its process is gone, another one has its pid.
    (deployment.main / ".git/factory-after-merge.pid").write_text(f"{os.getpid()} 1\n")
    landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "new page\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 1
    assert has_line(report_lines(done), "failed frontend: an install in")
    assert (deployment.prod / "src/frontend/node_modules/.package-lock.json").read_text() == "installed\n"


def test_catch_up_stops_before_production_when_the_main_checkout_cannot_follow(deployment: Deployment):
    fake_command(deployment.root / "bin", "bun", "echo 'master conflicts in a.txt' >&2; exit 1\n")
    prod_head = git(deployment.prod, "rev-parse", "HEAD")
    push_from_another_host(deployment, "src/backend/server.py", "app = 2\n")

    for _ in range(2):
        done = deployment.run("catch-up")
        assert done.returncode == 1

    assert has_line(report_lines(done), "failed main checkout")
    assert git(deployment.prod, "rev-parse", "HEAD") == prod_head
    assert len(deployment.pending_failures.read_text().splitlines()) == 1


def install_host_list(deployment: Deployment, address: str) -> None:
    """Fake production's `lib.machine_sync.machines` to list *address* as the other host."""
    package = deployment.prod / "src/lib/machine_sync"
    package.mkdir(parents=True, exist_ok=True)
    (package / "machines.py").write_text(f"print({address!r})\n")


def test_a_landing_tells_the_other_hosts(deployment: Deployment):
    install_host_list(deployment, "other.ts.net")
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 2\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    assert deployment.calls("told") == ["https://other.ts.net/api/deploy/catch-up"]
    assert has_line(report_lines(done), "ran network: other.ts.net catches up")


def test_a_landing_reports_a_host_list_it_cannot_read(deployment: Deployment):
    install_host_list(deployment, "other.ts.net")
    (deployment.prod / "src/lib/machine_sync/machines.py").write_text("raise SystemExit('machines.json is invalid')\n")
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 2\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    assert deployment.calls("told") == []
    assert has_line(report_lines(done), "skipped network: the other hosts are unknown")


def test_a_full_deploy_of_nothing_new_tells_nobody(deployment: Deployment):
    install_host_list(deployment, "other.ts.net")

    done = deployment.run()

    assert done.returncode == 0, done.stderr
    assert deployment.calls("told") == []


def test_a_landing_another_host_already_built_on_is_no_failed_push(deployment: Deployment):
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 2\n")
    push_from_another_host(deployment, "src/backend/server.py", "app = 3\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr


def test_landed_backend_change_restarts_the_backend(deployment: Deployment):
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 2\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    assert git(deployment.prod, "rev-parse", "HEAD") == landed_commit
    assert "--user restart gigachad-bot.service" in deployment.calls("systemctl")
    assert deployment.calls("systemd-run") == []
    lines = report_lines(done)
    assert has_line(lines, "ran backend")
    assert has_line(lines, "skipped genai-host: unchanged")
    assert has_line(lines, "skipped factory release")


def test_a_failed_install_of_the_heavy_jobs_is_reported_and_repeated_and_the_deploy_finishes(deployment: Deployment):
    fake_command(deployment.root / "bin", "uv", "[[ $* != *src/heavy_jobs* ]]\n")
    commit(deployment.landed, "src/heavy_jobs/uv.lock", "locked\n")
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 2\n")

    failed = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)
    lines = report_lines(failed)
    fake_command(deployment.root / "bin", "uv", "")
    later_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "new page\n")
    repeated = deployment.run("landed", "gigachad", str(deployment.landed), "master", later_commit)

    assert failed.returncode == 1
    assert [line for line in lines if line.startswith("failed")] == [line for line in lines if line.startswith("failed heavy jobs")]
    assert has_line(lines, "failed heavy jobs")
    assert has_line(lines, "ran backend")
    assert has_line(lines, "skipped factory release")
    assert repeated.returncode == 0, repeated.stdout + repeated.stderr
    assert has_line(report_lines(repeated), "ran heavy jobs")


def test_landed_genai_host_change_requests_the_deferred_restart(deployment: Deployment):
    landed_commit = commit(deployment.landed, "genai-host/src/server.ts", "serve again\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    report_file = done.stdout.splitlines()[0].removeprefix("report: ")
    [request] = deployment.calls("systemd-run")
    assert "--unit=gigachad-bot-genai-host-restart" in request
    assert request.endswith(f"restart-genai-host {report_file}")
    assert "--user restart gigachad-bot-genai-host.service" not in deployment.calls("systemctl")
    assert has_line(report_lines(done), "deferred genai-host")


def let_redeploy_clean_its_environment(deployment: Deployment) -> None:
    """Have redeploy.sh restart itself in its clean environment, which finds the fakes in ~/.local/bin."""
    local = Path(deployment.environment["HOME"]) / ".local"
    local.mkdir()
    (local / "bin").symlink_to(deployment.root / "bin")
    del deployment.environment["GIGACHAD_REDEPLOY_FRESH"]


def test_deploy_keeps_its_state_under_xdg_state_home(deployment: Deployment):
    state_home = deployment.root / "state"
    let_redeploy_clean_its_environment(deployment)
    deployment.environment["XDG_STATE_HOME"] = str(state_home)
    landed_commit = commit(deployment.landed, "genai-host/src/server.ts", "serve elsewhere\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stdout + done.stderr
    assert (state_home / "gigachad-bot/deploy.lock").exists()
    assert has_line(report_lines(done), "deferred genai-host")
    [report] = (state_home / "gigachad-bot/deploys").iterdir()
    assert done.stdout.startswith(f"report: {report}\n")
    assert not deployment.state.exists()
    [restart_job] = deployment.calls("systemd-run")
    assert f"--setenv=XDG_STATE_HOME={state_home}" in restart_job


def test_deploy_replaces_the_former_pi_host_unit_before_the_backend_restarts(deployment: Deployment):
    unit_dir = Path(deployment.environment["HOME"]) / ".config/systemd/user"
    unit_dir.mkdir(parents=True)
    former_unit = unit_dir / "gigachad-bot-pi-host.service"
    former_unit.touch()
    former_token = deployment.state / "pi-host.token"
    former_token.parent.mkdir(parents=True)
    former_token.write_text("shared\n")
    installer = deployment.landed / "deploy/install-systemd-service.sh"
    installer.write_text(f"#!/usr/bin/env bash\necho install-units >>{deployment.root}/log/systemctl\n")
    installer.chmod(0o755)
    git(deployment.landed, "add", "deploy")
    git(deployment.landed, "commit", "-qm", "installer")
    commit(deployment.landed, "genai-host/src/server.ts", "renamed\n")
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 11\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    assert not former_unit.exists()
    assert not former_token.exists()
    assert (deployment.state / "genai-host.token").read_text() == "shared\n"
    assert has_line(report_lines(done), "skipped development")
    calls = deployment.calls("systemctl")
    steps = ["install-units", "--user disable --now gigachad-bot-pi-host.service", "--user restart gigachad-bot.service"]
    assert [call for call in calls if call in steps] == steps
    assert any("restart-genai-host" in call for call in deployment.calls("systemd-run"))


def test_landed_commit_not_on_the_branch_is_refused(deployment: Deployment):
    origin_master = git(deployment.gigachad_origin, "rev-parse", "master")
    git(deployment.landed, "checkout", "-qb", "side")
    side_commit = commit(deployment.landed, "src/backend/server.py", "app = 3\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", side_commit)

    assert done.returncode == 1
    assert git(deployment.gigachad_origin, "rev-parse", "master") == origin_master


def test_restart_job_restarts_genai_host_and_reports_it(deployment: Deployment):
    report_file = deployment.root / "report.log"

    done = deployment.run("restart-genai-host", str(report_file))

    assert done.returncode == 0, done.stderr
    assert "--user restart gigachad-bot-genai-host.service" in deployment.calls("systemctl")
    lines = report_file.read_text().splitlines()
    assert has_line(lines, "ran genai-host")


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
    assert deployment.calls("systemd-run") == []


@pytest.mark.parametrize("path", ["genai-host/src/server.ts", "packages/harness-bridge/src/index.ts", "bun.lock"])
def test_full_deploy_of_what_genai_host_runs_requests_its_deferred_restart(deployment: Deployment, path: str):
    commit(deployment.landed, path, "changed\n")
    git(deployment.landed, "push", "-q", "origin", "master")

    done = deployment.run()

    assert done.returncode == 0, done.stderr
    [request] = deployment.calls("systemd-run")
    assert "--unit=gigachad-bot-genai-host-restart" in request
    assert has_line(report_lines(done), "deferred genai-host: restart requested")


@pytest.mark.parametrize(
    ("path", "restarts_genai_host"), [("src/c4/server.ts", False), ("bun.lock", True), ("package.json", True)]
)
def test_a_landed_change_of_what_the_c4_service_runs_restarts_it(deployment: Deployment, path: str, *, restarts_genai_host: bool):
    landed_commit = commit(deployment.landed, path, "changed\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    # The backend's unit runs the C4 service
    assert "--user restart gigachad-bot.service" in deployment.calls("systemctl")
    assert bool(deployment.calls("systemd-run")) == restarts_genai_host


def test_lockfile_change_takes_the_main_checkouts_frontend_packages_and_leaves_the_workspaces_to_the_start(deployment: Deployment):
    (deployment.main / "src/frontend/package-lock.json").write_text("lock 2\n")
    commit(deployment.landed, "src/frontend/package-lock.json", "lock 2\n")
    # The main checkout need not be at the workspace's lock file: production installs from its own.
    commit(deployment.landed, "bun.lock", "lock 2\n")
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 5\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    assert (deployment.prod / "src/frontend/node_modules/package").read_text() == "from main\n"
    assert not (deployment.prod / "src/frontend/node_modules.previous").exists()
    assert not (deployment.prod / "node_modules").exists()
    assert not [call for call in deployment.calls("npm") if call.startswith("ci")] and deployment.calls("uv") == []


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

    job = deployment.run("restart-genai-host", str(deployment.root / "report.log"))

    assert job.returncode == 1, job.stderr
    assert "--user restart gigachad-bot-genai-host.service" not in deployment.calls("systemctl")
    [pending] = deployment.pending_failures.read_text().splitlines()
    assert pending.startswith("failed genai-host")

    landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "page 2\n")
    landed = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert landed.returncode == 1, landed.stderr
    assert f"failed earlier deploy: {pending}" in landed.stdout.splitlines()
    assert not deployment.pending_failures.exists()


def uninstall_unit(deployment: Deployment, unit: str) -> None:
    fake_command(
        deployment.root / "bin",
        "systemctl",
        f"""echo "$*" >>{deployment.root}/log/systemctl
case " $* " in
    *" cat {unit} "*) exit 1 ;;
    *" is-active "*) [[ " $ACTIVE_UNITS " == *" ${{@: -1}} "* ]] ;;
esac
""",
    )


@pytest.mark.parametrize("entry", ["landed", "restart-genai-host"])
@pytest.mark.parametrize(
    ("is_unit_installed", "expected_line"),
    [
        (False, "failed pi engine: gigachad-bot-pi-engine.service is not installed"),
        (True, "ran pi engine"),
    ],
)
def test_missing_pi_engine_unit_fails_the_run(
    deployment: Deployment, entry: str, is_unit_installed: bool, expected_line: str
):
    if not is_unit_installed:
        uninstall_unit(deployment, "gigachad-bot-pi-engine.service")
    is_failure_expected = expected_line.startswith("failed")

    if entry == "landed":
        landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "page 3\n")
        done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)
        lines = report_lines(done)
    else:
        report_file = deployment.root / "report.log"
        done = deployment.run("restart-genai-host", str(report_file))
        lines = report_file.read_text().splitlines()
        assert deployment.pending_failures.exists() == is_failure_expected

    assert has_line(lines, expected_line)
    assert done.returncode == (1 if is_failure_expected else 0), done.stderr


def test_a_host_without_rg_fails_that_step_and_deploys_the_rest(deployment: Deployment):
    # The host's own rg lies in the folders of the tools the script needs, so the lookup itself is faked.
    deployment.environment["BASH_FUNC_command%%"] = '() { [[ $* != "-v rg" ]] && builtin command "$@"; }'
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 13\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 1, done.stderr
    lines = report_lines(done)
    assert has_line(lines, "failed pi engine: no rg on PATH")
    assert has_line(lines, "ran backend")
    assert has_line(lines, "ran pi engine")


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


@pytest.mark.parametrize(
    ("unit", "seconds_to_start", "expected_failure"),
    [
        ("gigachad-bot.service", 120, None),
        ("gigachad-bot-preview-gate.service", 120, None),
        ("gigachad-bot.service", None, "failed backend: gigachad-bot.service"),
        ("gigachad-bot-preview-gate.service", None, "failed preview gate: gigachad-bot-preview-gate.service"),
    ],
)
def test_a_service_that_does_not_come_up_fails_the_run_after_the_other_areas(
    deployment: Deployment, unit: str, seconds_to_start: int | None, expected_failure: str | None
):
    # Shell functions, not fake commands: a wait calls them hundreds of times
    is_started = "false" if seconds_to_start is None else f"((${{waited_seconds:-0}} >= {seconds_to_start}))"
    deployment.environment["BASH_FUNC_sleep%%"] = "() { waited_seconds=$((${waited_seconds:-0} + $1)); }"
    deployment.environment["BASH_FUNC_systemctl%%"] = f"""() {{
    case " $* " in
        *" is-active "*" {unit} "*) echo "$*" >>{deployment.root}/log/systemctl; {is_started} ;;
        *) command systemctl "$@" ;;
    esac
}}"""
    commit(deployment.landed, "src/backend/server.py", "app = 12\n")
    commit(deployment.landed, "genai-host/src/server.ts", "serve 12\n")
    landed_commit = commit(deployment.landed, "packages/agent-factory/src/cli.ts", "factory 12\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    lines = report_lines(done)
    assert "--user restart gigachad-bot-preview-gate.service" in deployment.calls("systemctl")
    assert len(deployment.calls("systemd-run")) == 1
    assert has_line(lines, "ran pi engine")
    assert any("release.ts promote" in call for call in deployment.calls("bun"))
    failures = [line for line in lines if line.startswith("failed")]
    if expected_failure is None:
        assert failures == []
        assert done.returncode == 0, done.stderr
    else:
        [failure] = failures
        assert failure.startswith(expected_failure)
        assert failure == done.stdout.splitlines()[-2]
        assert done.returncode == 1


def upstream(deployment: Deployment, name: str, branch: str = "master") -> tuple[Path, str]:
    """An upstream's main checkout on *branch* and its landed commit."""
    repository = deployment.root / name
    git(deployment.root, "init", "-q", "-b", branch, str(repository))
    git(repository, "config", "user.name", "t")
    git(repository, "config", "user.email", "t@t")
    return repository, commit(repository, "README.md", "landed\n")


def test_landed_agent_factory_change_promotes_the_factory_release(deployment: Deployment):
    landed_commit = commit(deployment.landed, "packages/agent-factory/src/cli.ts", "factory 2\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    assert f"{deployment.landed} packages/agent-factory/src/release.ts promote . {landed_commit}" in deployment.calls("bun")
    assert has_line(report_lines(done), "ran factory release")


def test_upstream_landing_on_another_branch_deploys_nothing(deployment: Deployment):
    repository, landed = upstream(deployment, "pi-context-prune")
    git(repository, "checkout", "-qb", "side")

    done = deployment.run("landed", "pi-context-prune", str(repository), "master", landed)

    assert done.returncode == 0, done.stderr
    assert not [call for call in deployment.calls("systemctl") if "restart" in call]
    assert has_line(report_lines(done), "skipped pi-context-prune")


def test_a_failed_upstream_landing_is_reported_once(deployment: Deployment):
    fake_command(deployment.root / "bin", "pi", "exit 1\n")
    deployment.pending_failures.parent.mkdir(parents=True)
    deployment.pending_failures.write_text("failed genai-host: down\n")
    repository, upstream_commit = upstream(deployment, "pi-context-prune")

    failed = deployment.run("landed", "pi-context-prune", str(repository), "master", upstream_commit)

    assert failed.returncode == 1, failed.stderr
    assert has_line(report_lines(failed), "failed pi-context-prune")
    assert has_line(report_lines(failed), "failed earlier deploy: failed genai-host: down")

    # The hook has shown both failures, so no later run repeats them
    landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "page 4\n")
    landed = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert landed.returncode == 0, landed.stdout


def test_a_landing_from_an_agent_session_updates_the_users_package(deployment: Deployment):
    agent_folder = deployment.root / "agent"
    let_redeploy_clean_its_environment(deployment)
    fake_command(deployment.root / "bin", "pi", f'echo "$PI_CODING_AGENT_DIR $*" >>{deployment.root}/log/pi\n')
    # A session's own agent folder is private to it and has no packages installed
    deployment.environment["PI_CODING_AGENT_DIR"] = str(agent_folder / "harness-bridge/launch/a25ef7ff/agent")
    repository, landed = upstream(deployment, "pi-context-prune")

    done = deployment.run("landed", "pi-context-prune", str(repository), "master", landed)

    assert done.returncode == 0, done.stdout + done.stderr
    assert deployment.calls("pi") == [f"{agent_folder} update git:github.com/patrickab/pi-context-prune"]


def test_unit_installer_installs_the_current_units(tmp_path: Path):
    worktree = tmp_path / "prod"
    shutil.copytree(REPOSITORY / "deploy", worktree / "deploy")
    for runner in (".venv/bin/uvicorn", "run-backend.sh", "run-pi-engine.sh", "run-preview-gate.sh"):
        runner_path = worktree / runner
        runner_path.parent.mkdir(parents=True, exist_ok=True)
        fake_command(runner_path.parent, runner_path.name, "")
    unit_dir = tmp_path / "config/systemd/user"
    unit_dir.mkdir(parents=True)
    binaries = tmp_path / "bin"
    binaries.mkdir()
    fake_command(binaries, "systemctl", f'echo "$*" >>{tmp_path}/systemctl.log\n')
    environment = environment_with(binaries, XDG_CONFIG_HOME=str(tmp_path / "config"))

    done = run_script(worktree / "deploy/install-systemd-service.sh", environment)

    assert done.returncode == 0, done.stderr
    assert (unit_dir / "gigachad-bot-pi-engine.service").exists()
    enable_call = next(call for call in (tmp_path / "systemctl.log").read_text().splitlines() if " enable " in call)
    assert set(enable_call.split()[2:]) == {
        "gigachad-bot.service",
        "gigachad-bot-genai-host.service",
        "gigachad-bot-pi-engine.service",
        "gigachad-bot-preview-gate.service",
        "gigachad-bot-catch-up.timer",
        "gigachad-bot-backup.timer",
    }
