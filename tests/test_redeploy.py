"""redeploy.sh's modes and the unit installer against real git repositories and fake services."""

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tests.shell import REPOSITORY, environment_with, fake_address_reader, fake_command, run_script

ACTIVE_UNITS = "gigachad-bot.service gigachad-bot-genai-host.service gigachad-bot-preview-gate.service"
GIGACHAD_FILES = {
    "src/backend/server.py": "app = 1\n",
    "src/frontend/app/page.tsx": "page\n",
    "genai-host/src/server.ts": "serve\n",
    "deploy/load-env.sh": (REPOSITORY / "deploy/load-env.sh").read_text(),
    "uv.lock": "locked\n",
    "genai-host/package.json": '"harness-bridge": "workspace:*"\n',
    "bun.lock": "old\n",
}


@dataclass
class Deployment:
    """Repositories and fake services of one test."""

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


def clone(origin: Path, name: str) -> None:
    """Clone *origin* beside itself, reaching it by a relative URL so that both can be copied together."""
    target = origin.parent / name
    git(origin.parent, "clone", "-q", str(origin), str(target))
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
        """case " $* " in
    *" -w "*) echo 403 ;;
    */health*) echo '{"ok": true, "piVersion": "1"}' ;;
    */api/chats*) echo '{"chats": []}' ;;
esac
""",
    )
    fake_address_reader(binaries)
    fake_command(binaries, "systemd-run", f'echo "$*" >>{log}/systemd-run\n')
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
    fake_command(binaries, "bun", f'echo "$PWD $*" >>{log}/bun\n')


def install_python_environment(checkout: Path) -> None:
    """A venv whose console script, like uv's, names the venv's python in its shebang."""
    binaries = checkout / ".venv" / "bin"
    binaries.mkdir(parents=True)
    (binaries / "python").symlink_to(sys.executable)
    uvicorn = binaries / "uvicorn"
    uvicorn.write_text(f"#!{binaries}/python\nimport sys\n")
    uvicorn.chmod(0o755)


@pytest.fixture(scope="module")
def cloned_repositories(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The folder of the origin and its clones as every test finds them: each test changes a copy."""
    folder = tmp_path_factory.mktemp("repositories")
    origin = seeded_origin(folder, "gigachad", GIGACHAD_FILES)
    for name in ("landed", "prod", "main"):
        clone(origin, name)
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
    (prod / "src/c4/node_modules").mkdir(parents=True)
    (main / "src/c4/node_modules").mkdir(parents=True)
    (main / "src/c4/node_modules/package").write_text("from main\n")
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
    assert has_line(lines, "skipped genai-host: unchanged")
    assert has_line(lines, "skipped factory release")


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


def test_deploy_keeps_its_state_under_xdg_state_home(deployment: Deployment):
    """Through the clean environment redeploy.sh starts itself with, which reads commands from ~/.local/bin."""
    home, state_home = Path(deployment.environment["HOME"]), deployment.root / "state"
    (home / ".local").mkdir()
    (home / ".local/bin").symlink_to(deployment.root / "bin")
    deployment.environment["XDG_STATE_HOME"] = str(state_home)
    del deployment.environment["GIGACHAD_REDEPLOY_FRESH"]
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


def test_lockfile_change_takes_the_main_checkouts_packages_without_installing(deployment: Deployment):
    (deployment.main / "src/c4/package-lock.json").write_text("lock 2\n")
    commit(deployment.landed, "src/c4/package-lock.json", "lock 2\n")
    landed_commit = commit(deployment.landed, "src/backend/server.py", "app = 5\n")

    done = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert done.returncode == 0, done.stderr
    assert (deployment.prod / "src/c4/node_modules/package").read_text() == "from main\n"
    assert not (deployment.prod / "src/c4/node_modules.previous").exists()
    assert has_line(report_lines(done), "ran c4 deps")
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
    """The fake sleep returns at once and counts the seconds waited, *seconds_to_start* None never comes up.

    Both fakes are shell functions: a wait asks them hundreds of times, each a process less.
    """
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
    """An upstream's main checkout on <branch>, as its after_land hook sees it, and its landed commit."""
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
    """Its own failure and an earlier one it passes on: the hook has shown both, so no later run repeats them."""
    fake_command(deployment.root / "bin", "pi", "exit 1\n")
    deployment.pending_failures.parent.mkdir(parents=True)
    deployment.pending_failures.write_text("failed genai-host: down\n")
    repository, upstream_commit = upstream(deployment, "pi-context-prune")

    failed = deployment.run("landed", "pi-context-prune", str(repository), "master", upstream_commit)

    assert failed.returncode == 1, failed.stderr
    assert has_line(report_lines(failed), "failed pi-context-prune")
    assert has_line(report_lines(failed), "failed earlier deploy: failed genai-host: down")

    landed_commit = commit(deployment.landed, "src/frontend/app/page.tsx", "page 4\n")
    landed = deployment.run("landed", "gigachad", str(deployment.landed), "master", landed_commit)

    assert landed.returncode == 0, landed.stdout


def test_a_landing_from_an_agent_session_updates_the_users_package(deployment: Deployment):
    """Such a session's own agent folder is private to it and has no packages installed."""
    home, agent_folder = Path(deployment.environment["HOME"]), deployment.root / "agent"
    (home / ".local").mkdir()
    (home / ".local/bin").symlink_to(deployment.root / "bin")
    fake_command(deployment.root / "bin", "pi", f'echo "$PI_CODING_AGENT_DIR $*" >>{deployment.root}/log/pi\n')
    deployment.environment["PI_CODING_AGENT_DIR"] = str(agent_folder / "harness-bridge/launch/a25ef7ff/agent")
    del deployment.environment["GIGACHAD_REDEPLOY_FRESH"]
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
    }
