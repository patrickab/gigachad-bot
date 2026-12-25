# `src/backend/routes/dictation.py`

Turns a voice recording from the browser into text, using the speech tool installed on the backend host.

Consumes:
- `voxtype`, a transcription program on the host's PATH, with the host's own GPU setup.
- A WAV upload of at most 20 MB, about ten minutes of 16 kHz mono speech.

Provides:
- The transcript as one paragraph, empty when the recording holds no speech.
- 401 without a login, 503 without voxtype, 413 for a too large recording, 504 after 120 s, 502 when voxtype fails.

Facts:
- Any login may dictate, host access is not needed; a request another site sent is not refused.
- The transcript is whatever follows the first blank line of voxtype's output; a changed output format yields empty text, not an error.
- Whisper's silence and noise markers such as `[BLANK_AUDIO]` or `(wind)` are stripped, and so are lowercase words in parentheses.
- The recording exists only in a temporary folder during the request.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/identity.py`](../identity.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DICTATION_TIMEOUT_S`](#interface-DICTATION_TIMEOUT_S) | constant | ×0 | ×0 |  | `src/backend/routes/dictation.py:19` |
| [`DictationResponse`](#interface-DictationResponse) | class | ×0 | ×0 |  | `src/backend/routes/dictation.py:24-25` |
| [`MAX_DICTATION_BYTES`](#interface-MAX_DICTATION_BYTES) | constant | ×0 | ×0 |  | `src/backend/routes/dictation.py:18` |
| [`dictation`](#interface-dictation) | function | ×0 | ×0 | Transcribe a WAV recording with the host's voxtype, which runs on its GPU transcription setup. | `src/backend/routes/dictation.py:37-61` |
| [`dictation_text`](#interface-dictation_text) | function | ×0 | ×0 | The transcript from `voxtype transcribe` output: progress lines, a blank line, then the text. Empty for silence. | `src/backend/routes/dictation.py:28-33` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/dictation.py:15` |

<a id="interface-DICTATION_TIMEOUT_S"></a>

**`DICTATION_TIMEOUT_S`** · `src/backend/routes/dictation.py:19` · constant · ×0 files · ×0 uses

```python
DICTATION_TIMEOUT_S
```

<a id="interface-DictationResponse"></a>

**`DictationResponse`** · `src/backend/routes/dictation.py:24-25` · class · ×0 files · ×0 uses

```python
class DictationResponse(BaseModel)
```

<a id="interface-MAX_DICTATION_BYTES"></a>

**`MAX_DICTATION_BYTES`** · `src/backend/routes/dictation.py:18` · constant · ×0 files · ×0 uses

```python
MAX_DICTATION_BYTES
```

<a id="interface-dictation"></a>

**`dictation`** · `src/backend/routes/dictation.py:37-61` · function · ×0 files · ×0 uses

```python
async def dictation(file: Annotated[UploadFile, File()]) -> dict[str, str]
```

Transcribe a WAV recording with the host's voxtype, which runs on its GPU transcription setup.

<a id="interface-dictation_text"></a>

**`dictation_text`** · `src/backend/routes/dictation.py:28-33` · function · ×0 files · ×0 uses

```python
def dictation_text(stdout: str) -> str
```

The transcript from `voxtype transcribe` output: progress lines, a blank line, then the text. Empty for silence.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/dictation.py:15` · constant · ×0 files · ×0 uses

```python
router
```
