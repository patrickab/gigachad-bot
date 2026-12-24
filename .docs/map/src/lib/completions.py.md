# `src/lib/completions.py`

Chat completions through genai-host's OpenAI-compatible gateway, the one path every backend model call takes.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/genai_host.py`](genai_host.py.md)
- [`src/lib/pi_models.py`](pi_models.py.md)

## Imported by

- [`src/backend/http_plumbing.py`](../backend/http_plumbing.py.md)
- [`src/backend/routes/chat.py`](../backend/routes/chat.py.md)
- [`src/backend/routes/ocr.py`](../backend/routes/ocr.py.md)
- [`src/lib/image_paths.py`](image_paths.py.md)
- [`src/lib/sandbox_plot.py`](sandbox_plot.py.md)
- [`src/lib/toolcalling.py`](toolcalling.py.md)
- [`src/lib/tools.py`](tools.py.md)
- [`src/lib/web_search.py`](web_search.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`downscale_img`](#interface-downscale_img) | function | ×1 | ×1 | Shrink an image (bytes or data URI) to *max_tokens* vision patches, aspect kept, as a JPEG data URI. | `src/lib/completions.py:140-159` |
| [`ModelNotServed`](#interface-ModelNotServed) | class | ×0 | ×0 | The gateway serves no model under the selector's gateway id. | `src/lib/completions.py:39-40` |
| [`build_messages`](#interface-build_messages) | function | ×0 | ×0 | The system prompt, *history*, then the user turn carrying *img* as image parts. | `src/lib/completions.py:115-132` |
| [`stream`](#interface-stream) | function | ×0 | ×0 | Stream a completion's raw chunks, usage last. *tools* are offered with `tool_choice` auto. | `src/lib/completions.py:66-71` |
| [`stream_text`](#interface-stream_text) | function | ×0 | ×0 | Stream answer text with reasoning wrapped in `&lt;thought>` tags, then one usage dict. | `src/lib/completions.py:74-99` |
| [`text`](#interface-text) | function | ×0 | ×0 | One non-streaming completion's answer text. | `src/lib/completions.py:102-104` |

<a id="interface-downscale_img"></a>

**`downscale_img`** · `src/lib/completions.py:140-159` · function · ×1 files · ×1 uses

```python
def downscale_img(img: bytes | str, max_tokens: int) -> str
```

Shrink an image (bytes or data URI) to *max_tokens* vision patches, aspect kept, as a JPEG data URI.

<a id="interface-ModelNotServed"></a>

**`ModelNotServed`** · `src/lib/completions.py:39-40` · class · ×0 files · ×0 uses

```python
class ModelNotServed(RuntimeError)
```

The gateway serves no model under the selector's gateway id.

<a id="interface-build_messages"></a>

**`build_messages`** · `src/lib/completions.py:115-132` · function · ×0 files · ×0 uses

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

**`stream`** · `src/lib/completions.py:66-71` · function · ×0 files · ×0 uses

```python
def stream(
    model: str, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None, **kwargs: object
) -> Iterator[ChatCompletionChunk]
```

Stream a completion's raw chunks, usage last. *tools* are offered with `tool_choice` auto.

<a id="interface-stream_text"></a>

**`stream_text`** · `src/lib/completions.py:74-99` · function · ×0 files · ×0 uses

```python
def stream_text(model: str, messages: list[dict[str, Any]], **kwargs: object) -> Iterator[str | Usage]
```

Stream answer text with reasoning wrapped in `<thought>` tags, then one usage dict.

<a id="interface-text"></a>

**`text`** · `src/lib/completions.py:102-104` · function · ×0 files · ×0 uses

```python
def text(model: str, messages: list[dict[str, Any]], **kwargs: object) -> str
```

One non-streaming completion's answer text.
