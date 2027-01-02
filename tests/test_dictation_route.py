"""The dictation route: how voxtype's output becomes the answered text, and its errors."""

import asyncio
import io
import os
from pathlib import Path

from fastapi import UploadFile
import pytest

from backend.identity import get_request_identity
from backend.routes import dictation
from backend.routes.dictation import dictation_text, router
from tests.shell import fake_command
from tests.support.routes import request_identity, route_client

VOXTYPE_OUTPUT = 'Loading audio file: "/tmp/x.wav"\nProcessing 53248 samples (3.33s)...\n\nHello there.\n'

SIGNED_IN = {get_request_identity: request_identity(has_host_access=False)}


def _client(tmp_path: Path, monkeypatch, script: str):
    fake_command(tmp_path, "voxtype", script)
    monkeypatch.setattr(dictation.shutil, "which", lambda name: str(tmp_path / "voxtype"))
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
    # Answers only when it was handed a file that is not empty
    script = 'echo "Processing..."; echo; test -s "$3" && echo "$1 $2 ok"'
    answer = _client(tmp_path, monkeypatch, script).post("/api/dictation", files={"file": ("speech.wav", b"RIFF....", "audio/wav")})

    assert answer.status_code == 200
    assert answer.json() == {"text": "--quiet transcribe ok"}


def test_a_failing_voxtype_answers_502_with_its_error(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, 'echo "Error: bad wav" >&2; exit 1')
    answer = client.post("/api/dictation", files={"file": ("speech.wav", b"x", "audio/wav")})

    assert answer.status_code == 502
    assert "bad wav" in answer.json()["detail"]


def test_a_cancelled_dictation_ends_voxtype(tmp_path, monkeypatch):
    pid_file = tmp_path / "pid"
    _client(tmp_path, monkeypatch, f'echo $$ > "{pid_file}"; exec sleep 30')

    async def cancel_while_transcribing() -> int:
        request = asyncio.create_task(dictation.dictation(UploadFile(io.BytesIO(b"x"))))
        while not (pid_file.exists() and pid_file.read_text().endswith("\n")):
            await asyncio.sleep(0.01)
        request.cancel()
        await asyncio.wait([request])
        return int(pid_file.read_text())

    voxtype_pid = asyncio.run(asyncio.wait_for(cancel_while_transcribing(), 10))

    with pytest.raises(ProcessLookupError):
        os.kill(voxtype_pid, 0)


def test_a_host_without_voxtype_answers_503(monkeypatch):
    monkeypatch.setattr(dictation.shutil, "which", lambda name: None)

    client = route_client(router, overrides=SIGNED_IN)
    assert client.post("/api/dictation", files={"file": ("speech.wav", b"x", "audio/wav")}).status_code == 503
