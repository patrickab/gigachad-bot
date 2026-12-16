# `src/backend/routes/assets.py`

Authenticated byte serving for stored assets, always scoped to the requesting user's store.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/lib/asset_store.py`](../../lib/asset_store.py.md)
- [`src/lib/attachment_materialize.py`](../../lib/attachment_materialize.py.md)
- [`src/lib/data_store.py`](../../lib/data_store.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_asset`](#interface-get_asset) | function | ×0 | ×0 |  | `src/backend/routes/assets.py:27-38` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/assets.py:12` |

<a id="interface-get_asset"></a>

**`get_asset`** · `src/backend/routes/assets.py:27-38` · function · ×0 files · ×0 uses

```python
def get_asset(
    logical_path: str,
    assets: AssetStore = Depends(get_asset_store),
    identity: RequestIdentity = Depends(get_request_identity),
) -> Response
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/assets.py:12` · constant · ×0 files · ×0 uses

```python
router
```
