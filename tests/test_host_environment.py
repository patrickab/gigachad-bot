# Checks that importing `tests` outside pytest leaves no way to read or write the owner's records and agent folders.

import os
from pathlib import Path
import subprocess
import sys

import pytest

from tests.shell import REPOSITORY

# Creates every folder, then stores a record; prints what did not fail or resolves below the home.
SCRIPT = """
from datetime import UTC, datetime
from pathlib import Path

import tests

import polars as pl

import config
from perf import factory_records

folders = [factory_records.root_dir(), config.state_dir(), config.pi_agent_dir(), config.memory_store_root()]
for folder in folders:
    if folder.is_relative_to(Path.home()):
        print("below home:", folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        print("writable:", folder)
    except OSError:
        pass
table = factory_records.Table(name="probe", schema=pl.Schema({"id": pl.String}), key=("id",), holds_text=False)
row = {"id": "a", "at": datetime.now(UTC), "release": None, "exportedAt": None}
try:
    factory_records.upsert(table, pl.DataFrame([row], schema=table.stored_schema))
    print("record written")
except OSError:
    pass
"""

OWNER_VARIABLES = ("XDG_STATE_HOME", "PI_CODING_AGENT_DIR", "MEMORY_STORE_ROOT", "GIGACHAD_FACTORY_RECORDS_DIR")


@pytest.mark.parametrize("preset_variables", [(), OWNER_VARIABLES], ids=["unset", "preset by the caller"])
def test_a_script_importing_tests_reaches_no_folder_of_the_owner(tmp_path: Path, preset_variables: tuple[str, ...]):
    preset = {name: str(tmp_path / name) for name in preset_variables}
    search_path = os.pathsep.join([str(REPOSITORY), str(REPOSITORY / "src")])
    environment = {"HOME": str(tmp_path), "PATH": os.environ["PATH"], "PYTHONPATH": search_path, **preset}

    script = subprocess.run(
        [sys.executable, "-c", SCRIPT], cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=60
    )

    assert (script.returncode, script.stdout) == (0, ""), script.stderr
    assert list(tmp_path.iterdir()) == []
