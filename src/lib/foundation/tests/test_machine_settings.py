"""The machine file reads the same in Python, in the shell and in TypeScript: same values and sources, or same refusal.

The shell and TypeScript readers run as real processes. Python offers no sources, so there only the values are compared.
"""

from dataclasses import astuple, dataclass
import json
from pathlib import Path
import subprocess
from typing import Any

import pytest

from lib.foundation.machine_settings import (
    MachineFileError,
    MachineSettings,
    MachineSettingsUnavailable,
    is_machine_scarce,
    machine_settings,
)

REPOSITORY = Path(__file__).resolve().parents[4]
SCRIPT = REPOSITORY / "scripts" / "machine-settings.sh"
PACKAGE = REPOSITORY / "packages" / "machine-settings" / "src" / "index.ts"
TYPESCRIPT_CALLER = f"""
import {{ MachineFileError, machineSettings, machineSettingSources }} from {json.dumps(str(PACKAGE))};
try {{
  const values = machineSettings();
  const sources = machineSettingSources();
  const names = Object.keys(values);
  console.log(JSON.stringify(Object.fromEntries(names.map((name) => [name, {{ value: values[name], source: sources[name] }}]))));
}} catch (error) {{
  if (!(error instanceof MachineFileError)) throw error;
  console.error(error.message);
  process.exit(2);
}}
"""

FULL_FILE = {
    "name": "workstation", "tailnet": "example-1234.ts.net", "cores": 12, "reserved": 1, "suiteCores": 3, "suites": 5,
    "agentSlots": 7, "appStartMb": 6000, "appReserveMb": 1500, "appCompressBelowMb": 9000, "appStopBelowMb": 0, "warmPreviews": 4,
    "perfDetailDays": 30,
}


@dataclass
class Reading:
    """What a reader's process answered: every entry's value and source, or the message of its refusal."""

    entries: dict[str, dict[str, Any]] | None
    refusal: str | None


@pytest.fixture
def machine_file(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "machine.yaml"
    monkeypatch.setenv("GIGACHAD_MACHINE_FILE", str(path))
    return path


def _reading(argv: list[str]) -> Reading:
    done = subprocess.run(argv, capture_output=True, text=True, timeout=30, check=False)
    if done.returncode == 2:
        assert done.stdout == ""
        return Reading(None, done.stderr.removesuffix("\n"))
    assert done.returncode == 0, done.stderr
    return Reading(json.loads(done.stdout), None)


def _shell_and_typescript_readings() -> tuple[Reading, Reading]:
    return _reading([str(SCRIPT), "--json"]), _reading(["bun", "-e", TYPESCRIPT_CALLER])


@pytest.mark.parametrize(
    ("text", "entries_of_the_file"),
    [
        pytest.param(None, {}, id="missing"),
        pytest.param("", {}, id="empty"),
        pytest.param("suiteCores: 3\nwarmPreviews: 0\n", {"suiteCores": 3, "warmPreviews": 0}, id="partial"),
        pytest.param(json.dumps(FULL_FILE), FULL_FILE, id="full"),
    ],
)
def test_every_reader_gives_the_same_values_and_sources(machine_file, text, entries_of_the_file):
    if text is not None:
        machine_file.write_text(text)

    shell, typescript = _shell_and_typescript_readings()

    assert shell.entries is not None
    assert shell == typescript
    from_file = {name: entry["value"] for name, entry in shell.entries.items() if entry["source"] == "file"}
    assert from_file == entries_of_the_file
    # `MachineSettings` declares its attributes in the order of the entries.
    assert astuple(machine_settings()) == tuple(entry["value"] for entry in shell.entries.values())


def test_each_attribute_holds_the_entry_it_is_named_after(machine_file):
    machine_file.write_text(json.dumps(FULL_FILE))
    assert machine_settings() == MachineSettings(
        name="workstation", tailnet="example-1234.ts.net", cores=12, reserved=1, suite_cores=3, suites=5, agent_slots=7,
        app_start_mb=6000, app_reserve_mb=1500, app_compress_below_mb=9000, app_stop_below_mb=0, warm_previews=4,
        perf_detail_days=30,
    )


@pytest.mark.parametrize(
    ("text", "entry_at_fault"),
    [
        pytest.param("coers: 4\n", "coers: ", id="unknown entry"),
        pytest.param("cores: 4\nsuites: 0\n", "suites: ", id="invalid value"),
        pytest.param("cores: [4\nsuites: 1\n", "", id="broken YAML"),
        pytest.param("- cores\n", "", id="not a mapping"),
    ],
)
def test_every_reader_refuses_a_faulty_file_with_the_same_message(machine_file, text, entry_at_fault):
    machine_file.write_text(text)

    shell, typescript = _shell_and_typescript_readings()
    with pytest.raises(MachineFileError) as refused:
        machine_settings()

    assert shell.refusal == typescript.refusal == str(refused.value)
    assert shell.refusal.startswith(f"{machine_file}: {entry_at_fault}")
    assert "\n" not in shell.refusal


@pytest.mark.parametrize(
    ("entries", "is_scarce"),
    [
        pytest.param({"appStopBelowMb": 0, "cores": 10**6}, False, id="neither short"),
        pytest.param({"appStopBelowMb": 10**9}, True, id="memory short"),
    ],
)
def test_scarcity_is_the_commands_answer_for_the_machine_file(machine_file, entries, is_scarce):
    machine_file.write_text(json.dumps(entries))

    assert is_machine_scarce() is is_scarce


def test_scarcity_of_a_refused_file_is_no_answer(machine_file):
    machine_file.write_text("cores: 0\n")

    with pytest.raises(MachineFileError, match="cores: "):
        is_machine_scarce()


def test_a_reader_that_cannot_run_is_not_taken_for_a_refused_file(tmp_path, monkeypatch):
    without_bun = tmp_path / "bin"
    without_bun.mkdir()
    for command in ("bash", "dirname"):
        (without_bun / command).symlink_to(f"/usr/bin/{command}")
    monkeypatch.setenv("PATH", str(without_bun))

    with pytest.raises(MachineSettingsUnavailable, match=r"127.*bun"):
        machine_settings()
