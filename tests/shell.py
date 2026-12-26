"""Run the repository's shell scripts against fake commands on PATH."""

import json
import os
from pathlib import Path
import subprocess
import sys

REPOSITORY = Path(__file__).resolve().parents[1]


def fake_command(binaries: Path, name: str, body: str) -> None:
    """Install an executable bash script *name* running *body* in *binaries*."""
    command = binaries / name
    command.write_text(f"#!/usr/bin/env bash\n{body}")
    command.chmod(0o755)


def fake_address_reader(binaries: Path, before_other_python: str = ":") -> None:
    """Install a `python3` that answers the shell's `address` (deploy/lib.sh) without starting Python.

    A launcher reads up to eight addresses, each with a Python of its own: half of its CPU time. Every other call
    runs the bash command *before_other_python*, then the real Python. src/lib/foundation/tests/test_addresses.py runs the real reader.
    """
    sections = json.loads((REPOSITORY / "deploy/addresses.json").read_text())
    answers = [
        f'"- {section} {entry}{part}") echo {answer} ;;'
        for section in ("development", "production", "shared")
        for entry, fields in sections[section].items()
        for part, answer in (("", f"{fields['host']}:{fields['port']}"), (" host", fields["host"]), (" port", fields["port"]))
    ]
    other_call = f'*) {before_other_python}; exec "{sys.executable}" "$@" ;;'
    fake_command(binaries, "python3", "\n".join(['case "$1 ${*:3}" in', *answers, other_call, "esac\n"]))


def environment_with(binaries: Path, **variables: str) -> dict[str, str]:
    """This process's environment with *binaries* first on PATH and *variables* set."""
    environment = os.environ.copy()
    environment.update(variables, PATH=f"{binaries}:{environment['PATH']}")
    return environment


def run_script(
    script: Path, environment: dict[str, str], *arguments: str, input: str | None = None, timeout: float | None = None
) -> subprocess.CompletedProcess[str]:
    """Run *script* with bash and *arguments*, capturing its output without raising on failure."""
    return subprocess.run(
        ["bash", str(script), *arguments],
        input=input,
        text=True,
        capture_output=True,
        env=environment,
        timeout=timeout,
        check=False,
    )


def bash_output(command: str, environment: dict[str, str]) -> str:
    """Stdout of a bash *command* that must succeed."""
    return subprocess.run(["bash", "-c", command], env=environment, text=True, capture_output=True, check=True).stdout
