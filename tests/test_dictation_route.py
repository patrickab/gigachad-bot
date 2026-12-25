"""`POST /api/dictation`: a WAV recording is transcribed by the host's voxtype, stubbed here by a script."""

from pathlib import Path

import pytest

from backend.identity import get_request_identity
from backend.routes import dictation
from backend.routes.dictation import dictation_text, router
from tests.support.routes import request_identity, route_client

VOXTYPE_OUTPUT = 'Loading audio file: "/tmp/x.wav"\nProcessing 53248 samples (3.33s)...\n\nHello there.\n'

SIGNED_IN = {get_request_identity: request_identity(has_host_access=False)}


def _client(tmp_path: Path, monkeypatch, script: str):
    voxtype = tmp_path / "voxtype"
    voxtype.write_text(f"#!/bin/sh\n{script}\n")
    voxtype.chmod(0o755)
    monkeypatch.setattr(dictation.shutil, "which", lambda name: str(voxtype))
    return route_client(router, overrides=SIGNED_IN)


@pytest.mark.parametrize(
    ("output", "text"),
    [
        pytest.param(VOXTYPE_OUTPUT, "Hello there.", id="transcript after the progress lines"),
        pytest.param(
            "Processing...\n\nFirst part.\n Second part.\n", "First part. Second part.",
            id="segments of a long recording join into one paragraph",
        ),
        pytest.param("Processing...\n\n[BLANK_AUDIO]\n", "", id="silence as blank audio"),
        pytest.param("Processing...\n\n.\n", "", id="silence as a lone period"),
        pytest.param("Processing...\n\n*sad music*\n", "", id="silence as a sound description"),
    ],
)
def test_the_dictated_text_is_read_from_voxtypes_output(output, text):
    assert dictation_text(output) == text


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

    client = route_client(router, overrides=SIGNED_IN)
    assert client.post("/api/dictation", files={"file": ("speech.wav", b"x", "audio/wav")}).status_code == 503
