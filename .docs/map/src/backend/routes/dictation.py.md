# `src/backend/routes/dictation.py`

Dictation: a browser recording is transcribed by the host's voxtype, which uses the host's own (GPU) transcription…

## Directory

- [`src/backend/routes/`](../routes.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DICTATION_TIMEOUT_S`](#interface-DICTATION_TIMEOUT_S) | constant | ×0 | ×0 |  | `src/backend/routes/dictation.py:16` |
| [`MAX_DICTATION_BYTES`](#interface-MAX_DICTATION_BYTES) | constant | ×0 | ×0 |  | `src/backend/routes/dictation.py:15` |
| [`dictation`](#interface-dictation) | function | ×0 | ×0 | Transcribe a WAV recording with the host's voxtype, which runs on its GPU transcription setup. | `src/backend/routes/dictation.py:30-54` |
| [`dictation_text`](#interface-dictation_text) | function | ×0 | ×0 | The transcript from `voxtype transcribe` output: progress lines, a blank line, then the text. Empty for silence. | `src/backend/routes/dictation.py:21-26` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/dictation.py:12` |

<a id="interface-DICTATION_TIMEOUT_S"></a>

**`DICTATION_TIMEOUT_S`** · `src/backend/routes/dictation.py:16` · constant · ×0 files · ×0 uses

```python
DICTATION_TIMEOUT_S
```

<a id="interface-MAX_DICTATION_BYTES"></a>

**`MAX_DICTATION_BYTES`** · `src/backend/routes/dictation.py:15` · constant · ×0 files · ×0 uses

```python
MAX_DICTATION_BYTES
```

<a id="interface-dictation"></a>

**`dictation`** · `src/backend/routes/dictation.py:30-54` · function · ×0 files · ×0 uses

```python
async def dictation(file: Annotated[UploadFile, File()]) -> dict[str, str]
```

Transcribe a WAV recording with the host's voxtype, which runs on its GPU transcription setup.

<a id="interface-dictation_text"></a>

**`dictation_text`** · `src/backend/routes/dictation.py:21-26` · function · ×0 files · ×0 uses

```python
def dictation_text(stdout: str) -> str
```

The transcript from `voxtype transcribe` output: progress lines, a blank line, then the text. Empty for silence.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/dictation.py:12` · constant · ×0 files · ×0 uses

```python
router
```
