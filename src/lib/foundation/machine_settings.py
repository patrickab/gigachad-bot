"""This machine's settings (`packages/machine-settings`) for Python code. Needs `bun` on PATH."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess

READER = Path(__file__).resolve().parents[3] / "scripts" / "machine-settings.sh"
REFUSED_EXIT_CODE = 2


class MachineFileError(ValueError):
    """The machine file is refused, the message names the file and the entry at fault, if there is one."""


class MachineSettingsUnavailable(RuntimeError):
    """The settings could not be read, e.g. without `bun` on PATH. Nothing is known about the machine file."""


@dataclass(frozen=True)
class MachineSettings:
    """The effective value of every entry. `packages/machine-settings/README.md` says what each means."""

    name: str
    tailnet: str | None
    cores: int
    reserved: int
    suite_cores: int
    suites: int
    agent_slots: int
    app_start_mb: int
    app_reserve_mb: int
    app_compress_below_mb: int
    app_stop_below_mb: int
    warm_previews: int
    perf_detail_days: int


def machine_settings() -> MachineSettings:
    """Read the settings anew, waiting for a subprocess. Raises `MachineFileError` or `MachineSettingsUnavailable`."""
    entries = json.loads(_ask_reader("--json"))
    return MachineSettings(**{_snake_case(entry): setting["value"] for entry, setting in entries.items()})


def is_machine_scarce() -> bool:
    """Whether CPU or memory is scarce now; raises as `machine_settings` does."""
    return json.loads(_ask_reader("scarce"))


def _ask_reader(argument: str) -> str:
    answer = subprocess.run([READER, argument], capture_output=True, text=True, check=False)
    reason = answer.stderr.strip()
    if answer.returncode == REFUSED_EXIT_CODE:
        raise MachineFileError(reason)
    if answer.returncode != 0:
        raise MachineSettingsUnavailable(f"{READER} failed with exit code {answer.returncode}: {reason}")
    return answer.stdout


def _snake_case(entry: str) -> str:
    return re.sub("[A-Z]", lambda capital: f"_{capital[0].lower()}", entry)
