import json
import os
from pathlib import Path

import pytest

from lib.factory_client import factory_supervisors


@pytest.fixture
def waves(tmp_path, monkeypatch):
    monkeypatch.setattr(factory_supervisors, "factory_home", lambda: tmp_path)
    return tmp_path / "waves"


def _write_wave(waves, wave_id: str, first_line: str) -> None:
    (waves / wave_id).mkdir(parents=True, exist_ok=True)
    (waves / wave_id / "wave.jsonl").write_text(first_line + '\n{"op": "later", "data": {"origin": "not-this"}}\n')


def test_without_a_factory_nobody_is_a_supervisor(waves):
    assert factory_supervisors.supervisor_session_ids() == set()


def test_the_declaring_sessions_are_supervisors_and_a_broken_log_is_read_again(waves):
    _write_wave(waves, "one", json.dumps({"op": "declared", "data": {"id": "one", "origin": "pi-a"}}))
    _write_wave(waves, "two", json.dumps({"op": "declared", "data": {"id": "two", "origin": None}}))
    _write_wave(waves, "three", "{ torn")
    assert factory_supervisors.supervisor_session_ids() == {"pi-a"}

    _write_wave(waves, "three", json.dumps({"op": "declared", "data": {"id": "three", "origin": "pi-b"}}))
    assert factory_supervisors.supervisor_session_ids() == {"pi-a", "pi-b"}


def test_a_later_call_finds_a_new_wave_and_a_log_written_after_its_folder(waves):
    (waves / "late-log").mkdir(parents=True)
    assert factory_supervisors.supervisor_session_ids() == set()

    _write_wave(waves, "late-log", json.dumps({"op": "declared", "data": {"origin": "pi-a"}}))
    _write_wave(waves, "new", json.dumps({"op": "declared", "data": {"origin": "pi-b"}}))
    assert factory_supervisors.supervisor_session_ids() == {"pi-a", "pi-b"}


def test_a_subagent_counts_for_its_session_while_its_process_runs(tmp_path, waves):
    started = Path(f"/proc/{os.getpid()}/stat").read_text().rpartition(")")[2].split()[19]
    for scout, lock in {
        "session-pi-a/runs": f"{os.getpid()} {started}\n",
        "session-pi-b/reused-pid": f"{os.getpid()} 1\n",
        "session-pi-c/torn": "",
        "wave-w1/not-a-session": f"{os.getpid()} {started}\n",
    }.items():
        (tmp_path / "scouts" / scout).mkdir(parents=True)
        (tmp_path / "scouts" / scout / "lock").write_text(lock)

    assert factory_supervisors.sessions_with_subagents() == {"pi-a"}
