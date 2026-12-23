"""`POST /api/dictation`: a WAV recording is transcribed by the host's voxtype, stubbed here by a script."""

from pathlib import Path

from backend.routes import dictation
from backend.routes.dictation import dictation_text, router
from tests.support.routes import route_client

VOXTYPE_OUTPUT = 'Loading audio file: "/tmp/x.wav"\nProcessing 53248 samples (3.33s)...\n\nHello there.\n'


def _client(tmp_path: Path, monkeypatch, script: str):
    voxtype = tmp_path / "voxtype"
    voxtype.write_text(f"#!/bin/sh\n{script}\n")
    voxtype.chmod(0o755)
    monkeypatch.setattr(dictation.shutil, "which", lambda name: str(voxtype))
    return route_client(router)


def test_the_transcript_follows_the_progress_lines():
    assert dictation_text(VOXTYPE_OUTPUT) == "Hello there."


def test_segments_of_a_long_recording_join_into_one_paragraph():
    assert dictation_text("Processing...\n\nFirst part.\n Second part.\n") == "First part. Second part."


def test_silence_markers_give_no_text():
    assert dictation_text("Processing...\n\n[BLANK_AUDIO]\n") == ""
    assert dictation_text("Processing...\n\n.\n") == ""
    assert dictation_text("Processing...\n\n*sad music*\n") == ""


def test_the_recording_reaches_voxtype_and_its_transcript_answers(tmp_path, monkeypatch):
    # The stub echoes its arguments so the test sees that the uploaded WAV was handed over
    script = 'echo "Processing..."; echo; test -s "$3" && echo "$1 $2 ok"'
    answer = _client(tmp_path, monkeypatch, script).post("/api/dictation", files={"file": ("speech.wav", b"RIFF....", "audio/wav")})

    assert answer.status_code == 200
    assert answer.json() == {"text": "--quiet transcribe ok"}


def test_a_failing_voxtype_answers_502_with_its_error(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, 'echo "Error: bad wav" >&2; exit 1')
    answer = client.post("/api/dictation", files={"file": ("speech.wav", b"x", "audio/wav")})

    assert answer.status_code == 502
    assert "bad wav" in answer.json()["detail"]


def test_a_host_without_voxtype_answers_503(monkeypatch):
    monkeypatch.setattr(dictation.shutil, "which", lambda name: None)

    assert route_client(router).post("/api/dictation", files={"file": ("speech.wav", b"x", "audio/wav")}).status_code == 503
