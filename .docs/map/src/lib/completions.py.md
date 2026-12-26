# `src/lib/completions.py`

Sends the backend's own model calls through the local model gateway, streaming or not.

The gateway is the OpenAI-compatible interface of genai-host, a separate service. This module turns a stored model choice into the gateway's id, makes the call, and prepares messages and images for it.

Consumes:
- genai-host's gateway URL and bearer token
- The mapping from a stored model selector to the gateway's model id

Provides:
- Raw streamed chunks for callers that use tools
- Streamed text with reasoning wrapped in `<thought>` tags and one usage dict at the end
- A plain text answer without streaming, from a blocking call that belongs in a thread
- Closing or cancelling a stream closes its gateway request at once, also before the first chunk
- Images shrunk to a token budget as JPEG data URIs

Invariants:
- A model the gateway lacks and a gateway that does not answer raise distinct errors, the first naming the stored selector
- Streams are read inside `aclosing`: leaving a bare `async for` early keeps the request open until garbage collection

State:
- One cached SDK client for blocking calls and one for streams, each replaced when the gateway's URL or token changes

Facts:
- Two model users bypass this module although its docstring calls it the one path: deep research (GPT-Researcher calls the gateway itself, and Ollama for embeddings) and the Pi inside a sandbox container
- The OpenAI package is imported on the first call because loading it takes about half a second; a stream does that in a thread to keep the event loop free
- Text stream consumers must tell text from the final usage dict by type
- Errors are translated when the call starts; one raised while a stream is read reaches the caller untranslated
- The image budget assumes 28-pixel patches plus one token per row
- EXIF rotation is applied before shrinking because re-encoding drops the tag

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/genai_host.py`](genai_host.py.md)
- [`src/lib/pi_models.py`](pi_models.py.md)

## Imported by

- [`src/backend/http_plumbing.py`](../backend/http_plumbing.py.md)
- [`src/backend/routes/chat.py`](../backend/routes/chat.py.md)
- [`src/backend/routes/ocr.py`](../backend/routes/ocr.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/lib/image_paths.py`](image_paths.py.md)
- [`src/lib/sandbox_plot.py`](sandbox_plot.py.md)
- [`src/lib/toolcalling.py`](toolcalling.py.md)
- [`src/lib/tools.py`](tools.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`THUMBNAIL_MIME`](#interface-THUMBNAIL_MIME) | constant | ×1 | ×1 |  | `src/lib/completions.py:190` |
| [`downscale_img`](#interface-downscale_img) | function | ×1 | ×1 | Shrink an image (bytes or data URI) to *max_tokens* vision patches, aspect kept, as a JPEG data URI. | `src/lib/completions.py:168-187` |
| [`image_thumbnail`](#interface-image_thumbnail) | function | ×1 | ×1 | *content* as a small WebP, None when it is no image Pillow reads or is smaller as it is. | `src/lib/completions.py:195-204` |
| [`ModelNotServed`](#interface-ModelNotServed) | class | ×0 | ×0 | The gateway serves no model under the selector's gateway id. | `src/lib/completions.py:43-44` |
| [`build_messages`](#interface-build_messages) | function | ×0 | ×0 | The system prompt, *history*, then the user turn carrying *img* as image parts. | `src/lib/completions.py:143-160` |
| [`stream`](#interface-stream) | function | ×0 | ×0 | Stream a completion's raw chunks, usage last. *tools* are offered with `tool_choice` auto. | `src/lib/completions.py:82-93` |
| [`stream_text`](#interface-stream_text) | function | ×0 | ×0 | Stream answer text with reasoning wrapped in `&lt;thought>` tags, then one usage dict. | `src/lib/completions.py:96-123` |
| [`text`](#interface-text) | function | ×0 | ×0 | One non-streaming completion's answer text. Blocks until the model is done. | `src/lib/completions.py:126-132` |

<a id="interface-THUMBNAIL_MIME"></a>

**`THUMBNAIL_MIME`** · `src/lib/completions.py:190` · constant · ×1 files · ×1 uses

```python
THUMBNAIL_MIME
```

<a id="interface-downscale_img"></a>

**`downscale_img`** · `src/lib/completions.py:168-187` · function · ×1 files · ×1 uses

```python
def downscale_img(img: bytes | str, max_tokens: int) -> str
```

Shrink an image (bytes or data URI) to *max_tokens* vision patches, aspect kept, as a JPEG data URI.

<a id="interface-image_thumbnail"></a>

**`image_thumbnail`** · `src/lib/completions.py:195-204` · function · ×1 files · ×1 uses

```python
def image_thumbnail(content: bytes) -> bytes | None
```

*content* as a small WebP, None when it is no image Pillow reads or is smaller as it is.

<a id="interface-ModelNotServed"></a>

**`ModelNotServed`** · `src/lib/completions.py:43-44` · class · ×0 files · ×0 uses

```python
class ModelNotServed(RuntimeError)
```

The gateway serves no model under the selector's gateway id.

<a id="interface-build_messages"></a>

**`build_messages`** · `src/lib/completions.py:143-160` · function · ×0 files · ×0 uses

```python
def build_messages(
    user_msg: str | None = None,
    history: list[dict[str, Any]] | None = None,
    system_prompt: str | None = None,
    img: ImageInput | list[ImageInput] | tuple[ImageInput, ...] | None = None,
) -> list[dict[str, Any]]
```

The system prompt, *history*, then the user turn carrying *img* as image parts.

<a id="interface-stream"></a>

**`stream`** · `src/lib/completions.py:82-93` · function · ×0 files · ×0 uses

```python
async def stream(
    model: str, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None, **kwargs: object
) -> AsyncGenerator[ChatCompletionChunk, None]
```

Stream a completion's raw chunks, usage last. *tools* are offered with `tool_choice` auto.

<a id="interface-stream_text"></a>

**`stream_text`** · `src/lib/completions.py:96-123` · function · ×0 files · ×0 uses

```python
async def stream_text(model: str, messages: list[dict[str, Any]], **kwargs: object) -> AsyncGenerator[str | Usage, None]
```

Stream answer text with reasoning wrapped in `<thought>` tags, then one usage dict.

<a id="interface-text"></a>

**`text`** · `src/lib/completions.py:126-132` · function · ×0 files · ×0 uses

```python
def text(model: str, messages: list[dict[str, Any]], **kwargs: object) -> str
```

One non-streaming completion's answer text. Blocks until the model is done.
