"""`lib.factory_client.factory_supervisors`: the sessions that started a wave, read from the waves' logs."""

import json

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
