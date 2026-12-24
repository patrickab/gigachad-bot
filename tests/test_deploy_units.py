"""The repository's systemd units: their literal addresses, what the installer installs, and the explorer's allowed host.

systemctl and the explorer's server are fakes: no test touches the user's services.
"""

import os
from pathlib import Path
import re
import shutil

import pytest

from lib.addresses import address
from tests.shell import REPOSITORY, bash_output, environment_with, fake_command, run_script

DEPLOY = REPOSITORY / "deploy"
EXPLORER_DEPLOY = REPOSITORY / "packages/memory-store/ts/repo_map/deploy"
UNIT_FILES = sorted([*DEPLOY.glob("*.service"), *EXPLORER_DEPLOY.glob("*.service")])

GENAI_HOST = address("production", "genaiHost")
TOOLS = address("production", "tools")
BACKEND = address("production", "backend")
EXPLORER = address("shared", "repoMapExplorer")

# Per unit, each text of its directives that holds a port or an address, built from its entry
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
}


@pytest.mark.parametrize("unit_file", UNIT_FILES, ids=lambda unit_file: unit_file.name)
def test_every_port_and_address_equals_its_entry(unit_file: Path):
    lines = unit_file.read_text(encoding="utf-8").splitlines()
    directives = "\n".join(line for line in lines if not line.startswith("#"))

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

    assert set(os.listdir(tmp_path / "config/systemd/user")) == units
    assert set(os.listdir(enabled)) == units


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
