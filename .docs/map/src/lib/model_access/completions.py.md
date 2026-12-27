# `src/lib/model_access/completions.py`

Runs the backend's model calls through genai-host's OpenAI-compatible gateway and builds their messages and images.

Consumes:
- genai-host's gateway URL and token, and the translation of a stored model selector into the gateway's model id
- The `openai` Python SDK

Provides:
- A stream of raw chunks, a text stream with reasoning in `<thought>` tags, and a blocking call returning the answer text
- Message building and image downscaling for callers
- `ModelNotServed` naming the stored selector, and a gateway-unavailable error

Facts:
- Extra keyword arguments go into the SDK request unchanged; tools are offered with `tool_choice` auto
- A request parameter reaches the gateway, but the completion bridge's Pi adapter forwards only the ones it maps
- Closing or cancelling a stream closes its request; read streams inside `aclosing`

## Directory

- [`src/lib/model_access/`](../model_access.md)

## Imports

- [`src/lib/foundation/perf.py`](../foundation/perf.py.md)
- [`src/lib/model_access/genai_host.py`](genai_host.py.md)
- [`src/lib/model_access/pi_models.py`](pi_models.py.md)

## Imported by

- [`src/backend/http_plumbing.py`](../../backend/http_plumbing.py.md)
- [`src/backend/routes/chat.py`](../../backend/routes/chat.py.md)
- [`src/backend/routes/ocr.py`](../../backend/routes/ocr.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/lib/assistant/image_paths.py`](../assistant/image_paths.py.md)
- [`src/lib/assistant/toolcalling.py`](../assistant/toolcalling.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`THUMBNAIL_MIME`](#interface-THUMBNAIL_MIME) | constant | ×1 | ×1 |  | `src/lib/model_access/completions.py:201` |
| [`downscale_img`](#interface-downscale_img) | function | ×1 | ×1 | Shrink an image (bytes or data URI) to *max_tokens* vision patches, aspect kept, as a JPEG data URI. | `src/lib/model_access/completions.py:179-198` |
| [`image_thumbnail`](#interface-image_thumbnail) | function | ×1 | ×1 | *content* as a small WebP, None when it is no image Pillow reads or is smaller as it is. | `src/lib/model_access/completions.py:206-215` |
| [`ModelNotServed`](#interface-ModelNotServed) | class | ×0 | ×0 | The gateway serves no model under the selector's gateway id. | `src/lib/model_access/completions.py:46-47` |
| [`build_messages`](#interface-build_messages) | function | ×0 | ×0 | The system prompt, *history*, then the user turn carrying *img* as image parts. | `src/lib/model_access/completions.py:154-171` |
| [`stream`](#interface-stream) | function | ×0 | ×0 | Stream a completion's raw chunks, usage last. *tools* are offered with `tool_choice` auto. | `src/lib/model_access/completions.py:85-100` |
| [`stream_text`](#interface-stream_text) | function | ×0 | ×0 | Stream answer text with reasoning wrapped in `&lt;thought>` tags, then one usage dict. | `src/lib/model_access/completions.py:103-130` |
| [`text`](#interface-text) | function | ×0 | ×0 | One non-streaming completion's answer text. Blocks until the model is done. | `src/lib/model_access/completions.py:133-143` |

<a id="interface-THUMBNAIL_MIME"></a>

**`THUMBNAIL_MIME`** · `src/lib/model_access/completions.py:201` · constant · ×1 files · ×1 uses

```python
THUMBNAIL_MIME
```

<a id="interface-downscale_img"></a>

**`downscale_img`** · `src/lib/model_access/completions.py:179-198` · function · ×1 files · ×1 uses

```python
def downscale_img(img: bytes | str, max_tokens: int) -> str
```

Shrink an image (bytes or data URI) to *max_tokens* vision patches, aspect kept, as a JPEG data URI.

<a id="interface-image_thumbnail"></a>

**`image_thumbnail`** · `src/lib/model_access/completions.py:206-215` · function · ×1 files · ×1 uses

```python
def image_thumbnail(content: bytes) -> bytes | None
```

*content* as a small WebP, None when it is no image Pillow reads or is smaller as it is.

<a id="interface-ModelNotServed"></a>

**`ModelNotServed`** · `src/lib/model_access/completions.py:46-47` · class · ×0 files · ×0 uses

```python
class ModelNotServed(RuntimeError)
```

The gateway serves no model under the selector's gateway id.

<a id="interface-build_messages"></a>

**`build_messages`** · `src/lib/model_access/completions.py:154-171` · function · ×0 files · ×0 uses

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

**`stream`** · `src/lib/model_access/completions.py:85-100` · function · ×0 files · ×0 uses

```python
async def stream(
    model: str, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None, **kwargs: object
) -> AsyncGenerator[ChatCompletionChunk, None]
```

Stream a completion's raw chunks, usage last. *tools* are offered with `tool_choice` auto.

<a id="interface-stream_text"></a>

**`stream_text`** · `src/lib/model_access/completions.py:103-130` · function · ×0 files · ×0 uses

```python
async def stream_text(model: str, messages: list[dict[str, Any]], **kwargs: object) -> AsyncGenerator[str | Usage, None]
```

Stream answer text with reasoning wrapped in `<thought>` tags, then one usage dict.

<a id="interface-text"></a>

**`text`** · `src/lib/model_access/completions.py:133-143` · function · ×0 files · ×0 uses

```python
def text(model: str, messages: list[dict[str, Any]], **kwargs: object) -> str
```

One non-streaming completion's answer text. Blocks until the model is done.
