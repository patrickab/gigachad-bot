# `src/backend/routes/files.py`

HTTP API for files uploaded into a chat: store one, parse them for the model, delete one.

Consumes:
- The user's asset store, where uploads are kept under the chat, or the project chat when a slug is given.
- Reference tracking, which knows what else still uses a file.

Provides:
- Stored and parsed uploads in the same attachment shape.

Invariants:
- A filename that would leave the chat's upload prefix answers 400.

Facts:
- Deleting an upload deletes its library PDF copy and annotations too unless something else still uses them; the library's MinerU extraction stays, although the handler's docstring names it.
- A failed PDF extraction answers 200 with `extractionFailed` set on that file's result.
- The parse route runs MinerU within the request, not through the background extraction queue, so it can run beside a queued extraction.
- The `/api/files` prefix is shared with the file-change WebSocket, which concerns mounted host files instead.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/content/attachments.py`](../../lib/content/attachments.py.md)
- [`src/lib/content/references.py`](../../lib/content/references.py.md)
- [`src/lib/storage/asset_store.py`](../../lib/storage/asset_store.py.md)
- [`src/lib/storage/data_store.py`](../../lib/storage/data_store.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`delete_single_file`](#interface-delete_single_file) | function | ×0 | ×0 | Delete an upload, and its library PDF, extraction and annotations unless something else uses them. | `src/backend/routes/files.py:49-63` |
| [`parse_attachments`](#interface-parse_attachments) | function | ×0 | ×0 |  | `src/backend/routes/files.py:38-45` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/files.py:15` |
| [`upload_file`](#interface-upload_file) | function | ×0 | ×0 |  | `src/backend/routes/files.py:22-34` |

<a id="interface-delete_single_file"></a>

**`delete_single_file`** · `src/backend/routes/files.py:49-63` · function · ×0 files · ×0 uses

```python
def delete_single_file(
    chat_id: str,
    filename: str,
    slug: str | None = Query(default=None),
    assets: AssetStore = Depends(get_asset_store),
    references: References = Depends(get_references),
) -> dict[str, str]
```

Delete an upload, and its library PDF, extraction and annotations unless something else uses them.

<a id="interface-parse_attachments"></a>

**`parse_attachments`** · `src/backend/routes/files.py:38-45` · function · ×0 files · ×0 uses

```python
async def parse_attachments(
    filenames: Annotated[list[str], Query()],
    chat_id: str = Query(...),
    slug: str | None = Query(default=None),
    assets: AssetStore = Depends(get_asset_store),
) -> list[AttachResult]
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/files.py:15` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-upload_file"></a>

**`upload_file`** · `src/backend/routes/files.py:22-34` · function · ×0 files · ×0 uses

```python
def upload_file(
    file: Annotated[UploadFile, File()],
    chat_id: str = Query(...),
    slug: str | None = Query(default=None),
    overwrite: bool = Query(default=False),
    assets: AssetStore = Depends(get_asset_store),
) -> AttachResult
```
