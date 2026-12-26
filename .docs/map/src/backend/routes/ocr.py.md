# `src/backend/routes/ocr.py`

Streams the text and LaTeX formulas a vision model reads out of an image.

Consumes:
- A base64 image from the request.
- The user's default vision model, when the request names none.

Provides:
- The extracted text as a server-sent event stream, like any other completion.

Facts:
- This handles single images through a chat model; PDF text extraction does not go through here.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/lib/assistant/non_user_prompts.py`](../../lib/assistant/non_user_prompts.py.md)
- [`src/lib/model_access/completions.py`](../../lib/model_access/completions.py.md)
- [`src/lib/model_access/model_provider_store.py`](../../lib/model_access/model_provider_store.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OCRRequest`](#interface-OCRRequest) | class | ×0 | ×0 |  | `src/backend/routes/ocr.py:23-25` |
| [`ocr`](#interface-ocr) | function | ×0 | ×0 | Stream OCR text and LaTeX from an image as SSE, defaulting to the configured vision model. | `src/backend/routes/ocr.py:29-38` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/ocr.py:20` |

<a id="interface-OCRRequest"></a>

**`OCRRequest`** · `src/backend/routes/ocr.py:23-25` · class · ×0 files · ×0 uses

```python
class OCRRequest(BaseModel)
```

<a id="interface-ocr"></a>

**`ocr`** · `src/backend/routes/ocr.py:29-38` · function · ×0 files · ×0 uses

```python
async def ocr(req: OCRRequest, store: ModelProviderStore = Depends(get_model_provider_store)) -> EventSourceResponse
```

Stream OCR text and LaTeX from an image as SSE, defaulting to the configured vision model.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/ocr.py:20` · constant · ×0 files · ×0 uses

```python
router
```
