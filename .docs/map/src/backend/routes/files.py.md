# `src/backend/routes/files.py`

`/api/files`: a chat's uploads: store one, parse several for attachment, delete one with what was derived from it.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/documents.py`](documents.py.md)
- [`src/lib/asset_store.py`](../../lib/asset_store.py.md)
- [`src/lib/attachments.py`](../../lib/attachments.py.md)
- [`src/lib/data_store.py`](../../lib/data_store.py.md)
- [`src/lib/references.py`](../../lib/references.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`delete_single_file`](#interface-delete_single_file) | function | ×0 | ×0 | Delete an upload with its sidecar, then its library PDF copy, extraction and annotations unless still used. | `src/backend/routes/files.py:52-66` |
| [`parse_attachments`](#interface-parse_attachments) | function | ×0 | ×0 |  | `src/backend/routes/files.py:41-48` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/files.py:18` |
| [`upload_file`](#interface-upload_file) | function | ×0 | ×0 |  | `src/backend/routes/files.py:25-37` |

<a id="interface-delete_single_file"></a>

**`delete_single_file`** · `src/backend/routes/files.py:52-66` · function · ×0 files · ×0 uses

```python
def delete_single_file(
    chat_id: str,
    filename: str,
    slug: str | None = Query(default=None),
    assets: AssetStore = Depends(get_asset_store),
    references: References = Depends(get_references),
) -> dict[str, str]
```

Delete an upload with its sidecar, then its library PDF copy, extraction and annotations unless still used.

<a id="interface-parse_attachments"></a>

**`parse_attachments`** · `src/backend/routes/files.py:41-48` · function · ×0 files · ×0 uses

```python
async def parse_attachments(
    filenames: Annotated[list[str], Query()],
    chat_id: str = Query(...),
    slug: str | None = Query(default=None),
    assets: AssetStore = Depends(get_asset_store),
) -> list[AttachResult]
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/files.py:18` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-upload_file"></a>

**`upload_file`** · `src/backend/routes/files.py:25-37` · function · ×0 files · ×0 uses

```python
def upload_file(
    file: Annotated[UploadFile, File()],
    chat_id: str = Query(...),
    slug: str | None = Query(default=None),
    overwrite: bool = Query(default=False),
    assets: AssetStore = Depends(get_asset_store),
) -> AttachResult
```
