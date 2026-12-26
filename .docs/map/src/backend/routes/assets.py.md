# `src/backend/routes/assets.py`

Serves the bytes of a user's stored binary files, such as images, by their storage path.

Consumes:
- The requesting user's asset store, which holds only that user's assets.
- The host's Nextcloud copy of images MinerU (the PDF parser) extracted, as a fallback source.
- The file viewer's stored-asset response, which handles revalidation, byte ranges and the sandbox policy.

Provides:
- Asset content with the media type stored for the asset, not one guessed from its name.
- A matching ETag is answered with 304, and a single byte range with 206, without reading the whole content.

Invariants:
- Another user's asset, an invalid key and a missing asset all answer the same 404, also with a matching ETag, so assets stay undiscoverable.
- Only logins with host access trigger a restore from the host's Nextcloud copy.
- Assets other than PDFs carry the sandbox policy, decided by the stored media type, since an uploaded HTML file must not run script on the API origin.

Facts:
- The ETag is the content hash, because an asset's version restarts at 1 after a delete and re-create.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/fileviewer.py`](fileviewer.py.md)
- [`src/lib/assistant/sandbox_service.py`](../../lib/assistant/sandbox_service.py.md)
- [`src/lib/content/attachment_materialize.py`](../../lib/content/attachment_materialize.py.md)
- [`src/lib/storage/asset_store.py`](../../lib/storage/asset_store.py.md)
- [`src/lib/storage/data_store.py`](../../lib/storage/data_store.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_asset`](#interface-get_asset) | function | ×0 | ×0 |  | `src/backend/routes/assets.py:32-48` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/assets.py:18` |

<a id="interface-get_asset"></a>

**`get_asset`** · `src/backend/routes/assets.py:32-48` · function · ×0 files · ×0 uses

```python
def get_asset(
    request: Request,
    logical_path: str,
    assets: AssetStore = Depends(get_asset_store),
    identity: RequestIdentity = Depends(get_request_identity),
) -> Response
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/assets.py:18` · constant · ×0 files · ×0 uses

```python
router
```
