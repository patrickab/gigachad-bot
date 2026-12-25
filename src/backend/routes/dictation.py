"""Dictation: a login's browser recording is transcribed by the host's voxtype, which uses the host's own (GPU) transcription setup."""

import asyncio
from pathlib import Path
import re
import shutil
import tempfile
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel

from backend.identity import get_request_identity

router = APIRouter(prefix="/api", tags=["dictation"], dependencies=[Depends(get_request_identity)])

# 16 kHz mono 16-bit WAV is 32 KB/s: about ten minutes of speech
MAX_DICTATION_BYTES = 20 * 1024 * 1024
DICTATION_TIMEOUT_S = 120
# Whisper's markers for silence or noise, e.g. "[BLANK_AUDIO]", "(wind)", "*sad music*"
_WHISPER_MARKER = re.compile(r"\[[A-Z_ ]+\]|\([a-z ]+\)|\*[^*\n]+\*")


class DictationResponse(BaseModel):
    text: str


def dictation_text(stdout: str) -> str:
    """The transcript from `voxtype transcribe` output: progress lines, a blank line, then the text. Empty for silence."""
    _, separator, text = stdout.partition("\n\n")
    # Whisper puts each segment of a long recording on its own line, dictation is one paragraph
    text = " ".join(_WHISPER_MARKER.sub("", text if separator else "").split())
    return text if any(char.isalnum() for char in text) else ""


@router.post("/dictation", response_model=DictationResponse)
async def dictation(file: Annotated[UploadFile, File()]) -> dict[str, str]:
    """Transcribe a WAV recording with the host's voxtype, which runs on its GPU transcription setup."""
    voxtype = shutil.which("voxtype")
    if voxtype is None:
        raise HTTPException(status_code=503, detail="Dictation needs voxtype on the backend host")
    content = await file.read(MAX_DICTATION_BYTES + 1)
    if len(content) > MAX_DICTATION_BYTES:
        raise HTTPException(status_code=413, detail="Recordings are at most 20 MB")
    with tempfile.TemporaryDirectory(prefix="dictation-") as directory:
        audio = Path(directory) / "speech.wav"
        await asyncio.to_thread(audio.write_bytes, content)
        process = await asyncio.create_subprocess_exec(
            voxtype, "--quiet", "transcribe", str(audio),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), DICTATION_TIMEOUT_S)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise HTTPException(status_code=504, detail="Transcription timed out") from None
    if process.returncode != 0:
        detail = stderr.decode(errors="replace").strip() or stdout.decode(errors="replace").strip()
        raise HTTPException(status_code=502, detail=f"voxtype failed: {detail[-500:]}")
    return {"text": dictation_text(stdout.decode(errors="replace"))}