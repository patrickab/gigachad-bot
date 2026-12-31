from configparser import ConfigParser
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess

import pytest

from lib.foundation.addresses import address
from tests.shell import REPOSITORY, bash_output, environment_with, fake_address_reader, fake_command, run_script

DEPLOY = REPOSITORY / "deploy"
EXPLORER_DEPLOY = REPOSITORY / "packages/memory-store/ts/repo_map/deploy"
UNIT_FILES = sorted([*DEPLOY.glob("*.service"), *EXPLORER_DEPLOY.glob("*.service")])

GENAI_HOST = address("production", "genaiHost")
TOOLS = address("production", "tools")
BACKEND = address("production", "backend")
EXPLORER = address("shared", "repoMapExplorer")
C4 = address("production", "c4")

# The only directive texts of a unit that may hold a port or an address
ADDRESS_TEXTS = {
    "gigachad-bot.service": [f"GIGACHAD_GENAI_HOST_URL={GENAI_HOST.url}", f"PI_GATEWAY_PORT={GENAI_HOST.port}"],
    "gigachad-bot-genai-host.service": [
        f"GENAI_HOST_PORT={GENAI_HOST.port}",
        f"GIGACHAD_TOOLS_PORT={TOOLS.port}",
        f"GIGACHAD_BACKEND_URL={BACKEND.url}",
    ],
    "repo-map-explorer.service": [f"({EXPLORER.host}:{EXPLORER.port},", f"--host {EXPLORER.host} --port {EXPLORER.port}"],
}
PORT_OR_ADDRESS = re.compile(r"\b(?:\d+\.\d+\.\d+\.\d+|[1-9]\d{3,4})\b")

PRODUCTION_UNITS = {
    "gigachad-bot.service",
    "gigachad-bot-genai-host.service",
    "gigachad-bot-pi-engine.service",
    "gigachad-bot-preview-gate.service",
    "gigachad-bot-catch-up.timer",
    "gigachad-bot-backup.timer",
}


@pytest.mark.parametrize("unit_file", UNIT_FILES, ids=lambda unit_file: unit_file.name)
def test_every_port_and_address_equals_its_entry(unit_file: Path):
    lines = unit_file.read_text(encoding="utf-8").splitlines()
    # A CPU weight is a number of its own, not a port
    directives = "\n".join(line for line in lines if not line.startswith(("#", "CPUWeight=")))

    for text in ADDRESS_TEXTS.get(unit_file.name, []):
        assert text in directives
        directives = directives.replace(text, "")

    assert PORT_OR_ADDRESS.findall(directives) == []


@pytest.mark.parametrize(("option", "units"), [("", PRODUCTION_UNITS), ("--development", {"gigachad-bot-dev.service"})])
def test_installer_installs_and_enables_only_the_units_of_its_profile(tmp_path: Path, option: str, units: set[str]):
    checkout = tmp_path / "checkout"
    shutil.copytree(DEPLOY, checkout / "deploy")
    runners = ["run.sh", "run-backend.sh", "run-pi-engine.sh", "run-preview-gate.sh", ".venv/bin/uvicorn"]
    for runner in runners:
        (checkout / runner).parent.mkdir(parents=True, exist_ok=True)
        fake_command(checkout, runner, "exit 1\n")
    binaries, enabled = tmp_path / "bin", tmp_path / "enabled"
    binaries.mkdir()
    enabled.mkdir()
    fake_command(binaries, "systemctl", f'if [[ $2 == enable ]]; then cd "{enabled}" && touch "${{@:3}}"; fi\n')
    environment = environment_with(binaries, HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path / "config"))

    bash_output(f"{checkout}/deploy/install-systemd-service.sh {option}", environment)

    installed_by_timer = {unit.replace(".timer", ".service") for unit in units if unit.endswith(".timer")}
    assert set(os.listdir(tmp_path / "config/systemd/user")) == units | installed_by_timer
    assert set(os.listdir(enabled)) == units


@pytest.mark.parametrize(
    ("unit", "directive", "value"),
    [
        # Any other mode ends the engine and every running turn with its keeper
        ("gigachad-bot-pi-engine.service", "KillMode", "process"),
        ("gigachad-bot-pi-engine.service", "Restart", "on-failure"),
        ("gigachad-bot.service", "Restart", "on-failure"),
    ],
)
def test_unit_keeps_its_stop_and_restart_policy(unit: str, directive: str, value: str):
    unit_file = ConfigParser(strict=False, interpolation=None)
    unit_file.read(DEPLOY / unit, encoding="utf-8")

    assert unit_file["Service"][directive] == value


# The launcher knows the backend's pid only once it sleeps in its wait for the services
STOP_LAUNCHER = 'until [[ "$(ps -o stat= -p "$PPID")" == S* ]]; do :; done; kill -TERM "$PPID"; exec sleep 60'


@pytest.mark.parametrize(
    ("backend", "status"),
    [("exit 3", 3), ("kill -KILL $$", 137), ("exit 0", 1), (STOP_LAUNCHER, 0)],
    ids=["failed", "killed", "uvicorn's 0 after a failed worker startup", "wanted stop"],
)
def test_backend_launcher_fails_unless_it_was_stopped(tmp_path: Path, backend: str, status: int):
    launcher = run_backend_launcher(checkout_with_backend_launcher(tmp_path, backend))

    assert "Starting production backend" in launcher.stdout
    assert launcher.returncode == status, launcher.stderr


def checkout_with_backend_launcher(tmp_path: Path, backend: str) -> Path:
    """A checkout whose backend is the bash command *backend*. `calls` lists the runs of bun, npm and node."""
    checkout = tmp_path / "checkout"
    shutil.copytree(DEPLOY, checkout / "deploy")
    shutil.copy(REPOSITORY / "run-backend.sh", checkout)
    for workspace_file in ("package.json", "bun.lock", "genai-host/package.json"):
        (checkout / workspace_file).parent.mkdir(exist_ok=True)
        (checkout / workspace_file).touch()
    # The launcher puts its own venv first on PATH
    binaries = checkout / ".venv/bin"
    binaries.mkdir(parents=True)
    fake_address_reader(binaries)
    fake_command(binaries, "docker", "echo postgres\n")
    fake_command(binaries, "curl", "")
    record = f'echo "${{0##*/}} $*" >>"{checkout}/calls"'
    fake_command(binaries, "bun", f'{record}; mkdir -p "{checkout}/node_modules"\n')
    fake_command(binaries, "npm", f"{record}\n")
    fake_command(binaries, "node", f"{record}; exec sleep 60\n")
    fake_command(binaries, "uvicorn", f"[[ $1 == src.backend.server:app ]] || exec sleep 60\n{backend}\n")
    return checkout


def run_backend_launcher(checkout: Path) -> subprocess.CompletedProcess[str]:
    home = checkout.parent
    environment = environment_with(
        checkout / ".venv/bin",
        HOME=str(home),
        XDG_CONFIG_HOME=str(home / "config"),
        POSTGRES_PASSWORD_PROD="unused",
        POSTGRES_PASSWORD_DEV="unused",
    )
    return run_script(checkout / "run-backend.sh", environment, "--prod", timeout=30)


@pytest.mark.parametrize("is_running", [True, False], ids=["already running", "not running"])
def test_backend_launcher_brings_postgres_up_and_stops_only_the_one_it_started(tmp_path: Path, *, is_running: bool):
    checkout = checkout_with_backend_launcher(tmp_path, "exit 0")
    docker_calls = tmp_path / "docker-calls"
    running_services = "postgres" if is_running else ""
    docker = f'echo "$*" >>"{docker_calls}"; [[ $* != *" ps "* ]] || echo {running_services}\n'
    fake_command(checkout / ".venv/bin", "docker", docker)

    run_backend_launcher(checkout)

    commands = [call.split("--project-name gigachad-prod ")[1] for call in docker_calls.read_text().splitlines()]
    assert "up --detach --wait postgres" in commands
    assert ("stop postgres" in commands) != is_running


@pytest.mark.parametrize("is_during_startup", [True, False], ids=["during startup", "after the backend started"])
@pytest.mark.parametrize(
    ("service", "program", "first_argument", "health_url_part"),
    [
        ("C4", "node", "*/server.ts", f":{C4.port}/health"),
        ("Jupyter", "uvicorn", "backend.jupyter_service:app", "jupyter-service"),
        ("plugin", "uvicorn", "backend.plugin_service:app", "plugin-service"),
    ],
    ids=["C4", "Jupyter", "plugin"],
)
def test_backend_launcher_fails_when_a_service_exits(
    tmp_path: Path, service: str, program: str, first_argument: str, health_url_part: str, *, is_during_startup: bool
):
    backend_started = tmp_path / "backend-started"
    checkout = checkout_with_backend_launcher(tmp_path, f'touch "{backend_started}"; exec sleep 60')
    binaries = checkout / ".venv/bin"
    death = "exit 1"
    if is_during_startup:
        fake_command(binaries, "curl", f'[[ "$*" != *{health_url_part}* ]]\n')
    else:
        death = f'until [[ -e "{backend_started}" ]]; do sleep 0.05; done; exit 1'
    body = (binaries / program).read_text().split("\n", 1)[1]
    fake_command(binaries, program, f"[[ $1 != {first_argument} ]] || {{ {death}; }}\n{body}")

    # Returns only once no process holds the output pipes: one left running would run into the timeout
    launcher = run_backend_launcher(checkout)

    assert launcher.returncode == 1, launcher.stderr
    assert f"error: the {service} service exited" in launcher.stderr
    assert backend_started.exists() != is_during_startup


def test_backend_launcher_updates_the_workspace_before_it_starts_the_c4_service(tmp_path: Path):
    # The backend ends once the C4 service recorded its start
    checkout = checkout_with_backend_launcher(tmp_path, f'until grep -q ^node "{tmp_path}/checkout/calls"; do sleep 0.05; done')
    calls = checkout / "calls"
    packages_of_npm = checkout / "src/c4/node_modules"
    packages_of_npm.mkdir(parents=True)
    (packages_of_npm / ".package-lock.json").touch()
    start_of_c4 = f"node {checkout}/src/c4/server.ts"

    run_backend_launcher(checkout)

    assert calls.read_text().splitlines() == ["bun install --frozen-lockfile", start_of_c4]
    assert not packages_of_npm.exists()

    calls.unlink()
    run_backend_launcher(checkout)

    assert calls.read_text().splitlines() == [start_of_c4]


def test_preview_gate_launcher_gives_the_gate_what_its_known_hosts_need(tmp_path: Path):
    checkout, home = tmp_path / "checkout", tmp_path / "home"
    shutil.copytree(DEPLOY, checkout / "deploy")
    shutil.copy(REPOSITORY / "run-preview-gate.sh", checkout)
    # A free port: on the real one the launcher would find the user's running gate
    addresses_file = checkout / "deploy/addresses.json"
    addresses = json.loads(addresses_file.read_text(encoding="utf-8"))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        addresses["shared"]["previewGate"]["port"] = probe.getsockname()[1]
    addresses_file.write_text(json.dumps(addresses), encoding="utf-8")
    shims, venv, config = home / ".local/share/mise/shims", checkout / ".venv/bin", home / ".config/gigachad-bot"
    for directory in (shims, venv, config):
        directory.mkdir(parents=True)
    fake_command(shims, "bun", "")
    fake_command(venv, "uvicorn", 'command -v bun; echo "$GIGACHAD_CORS_ORIGINS $GIGACHAD_ENV"\n')
    (config / "env").write_text("GIGACHAD_CORS_ORIGINS=https://app.example\nGIGACHAD_ENV=development\n")

    # As under systemd: a bare PATH and no variable of the app
    launcher = run_script(checkout / "run-preview-gate.sh", {"HOME": str(home), "PATH": "/usr/local/bin:/usr/bin:/bin"}, "--prod")

    assert launcher.stdout.splitlines() == [f"{shims}/bun", "https://app.example production"], launcher.stderr


@pytest.mark.parametrize(
    ("machine_file", "origin", "warns"),
    [
        ("name: box\ntailnet: example.ts.net\n", "https://box.example.ts.net", False),
        ("name: box\n", "", False),
        ("nmae: box\n", "", True),
    ],
    ids=["with a tailnet", "without a tailnet", "refused file"],
)
def test_backend_starts_with_or_without_its_own_origin(tmp_path: Path, machine_file: str, origin: str, *, warns: bool):
    path = tmp_path / "machine.yaml"
    path.write_text(machine_file)
    launcher = f'set -euo pipefail; source "{DEPLOY}/lib.sh"; origin="$(machine_origin)"; echo "started with <$origin>"'
    result = subprocess.run(
        ["bash", "-c", launcher], env={**os.environ, "GIGACHAD_MACHINE_FILE": str(path)}, capture_output=True, text=True, check=False
    )
    assert (result.returncode, result.stdout) == (0, f"started with <{origin}>\n"), result.stderr
    assert ("cannot be read" in result.stderr) == warns


@pytest.fixture
def explorer_environment(tmp_path: Path) -> dict[str, str]:
    """An environment whose bun prints the explorer's options instead of serving and runs everything else."""
    bun = shutil.which("bun")
    if bun is None:
        pytest.skip("bun is not installed")
    binaries = tmp_path / "bin"
    binaries.mkdir()
    fake_command(binaries, "bun", f'if [[ $1 == */cli.ts ]]; then echo "${{@:2}}"; else exec "{bun}" "$@"; fi\n')
    environment = environment_with(binaries, GIGACHAD_MACHINE_FILE=str(tmp_path / "machine.yaml"))
    environment.pop("REPO_MAP_ALLOW_HOST", None)
    return environment


@pytest.mark.parametrize(
    ("machine_file", "variables", "options"),
    [
        ("name: node\ntailnet: example-1234.ts.net\n", {}, "--no-open --allow-host node.example-1234.ts.net\n"),
        (
            "name: node\ntailnet: example-1234.ts.net\n",
            {"REPO_MAP_ALLOW_HOST": "other.example"},
            "--no-open --allow-host other.example\n",
        ),
        ("name: node\n", {}, "--no-open\n"),
    ],
    ids=["machine file", "variable wins", "no tailnet"],
)
def test_explorer_answers_the_tailnet_host(
    tmp_path: Path, explorer_environment: dict[str, str], machine_file: str, variables: dict[str, str], options: str
):
    (tmp_path / "machine.yaml").write_text(machine_file)

    printed = bash_output(f"{EXPLORER_DEPLOY}/run-repo-map-explorer.sh --no-open", explorer_environment | variables)

    assert printed == options


def test_explorer_does_not_start_with_a_refused_machine_file(tmp_path: Path, explorer_environment: dict[str, str]):
    (tmp_path / "machine.yaml").write_text("tailnet: 5\n")

    started = run_script(EXPLORER_DEPLOY / "run-repo-map-explorer.sh", explorer_environment)

    assert (started.returncode, started.stdout) == (2, "")
