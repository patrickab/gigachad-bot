# `src/backend/routes/library.py`

`/api/library`: the store of agents, skills and connectors (contract library-http). Host access only.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/lib/model_access/genai_host.py`](../../lib/model_access/genai_host.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectorAddress`](#interface-ConnectorAddress) | class | ×0 | ×0 |  | `src/backend/routes/library.py:31-33` |
| [`StoreEntry`](#interface-StoreEntry) | class | ×0 | ×0 |  | `src/backend/routes/library.py:25-28` |
| [`delete_item`](#interface-delete_item) | function | ×0 | ×0 |  | `src/backend/routes/library.py:90-92` |
| [`get_item`](#interface-get_item) | function | ×0 | ×0 |  | `src/backend/routes/library.py:72-74` |
| [`get_items`](#interface-get_items) | function | ×0 | ×0 |  | `src/backend/routes/library.py:64-68` |
| [`post_connector`](#interface-post_connector) | function | ×0 | ×0 |  | `src/backend/routes/library.py:84-86` |
| [`post_install`](#interface-post_install) | function | ×0 | ×0 |  | `src/backend/routes/library.py:78-80` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/library.py:22` |

<a id="interface-ConnectorAddress"></a>

**`ConnectorAddress`** · `src/backend/routes/library.py:31-33` · class · ×0 files · ×0 uses

```python
class ConnectorAddress(BaseModel)
```

<a id="interface-StoreEntry"></a>

**`StoreEntry`** · `src/backend/routes/library.py:25-28` · class · ×0 files · ×0 uses

```python
class StoreEntry(BaseModel)
```

<a id="interface-delete_item"></a>

**`delete_item`** · `src/backend/routes/library.py:90-92` · function · ×0 files · ×0 uses

```python
async def delete_item(installed_id: str) -> None
```

<a id="interface-get_item"></a>

**`get_item`** · `src/backend/routes/library.py:72-74` · function · ×0 files · ×0 uses

```python
async def get_item(request: Request, kind: str, catalogue: str, entry: str) -> StoreItemDetail
```

<a id="interface-get_items"></a>

**`get_items`** · `src/backend/routes/library.py:64-68` · function · ×0 files · ×0 uses

```python
async def get_items(
    request: Request, kind: str, source: str | None = None, query: str | None = None, cursor: str | None = None
) -> StoreItemPage
```

<a id="interface-post_connector"></a>

**`post_connector`** · `src/backend/routes/library.py:84-86` · function · ×0 files · ×0 uses

```python
async def post_connector(body: ConnectorAddress) -> StoreItemDetail
```

<a id="interface-post_install"></a>

**`post_install`** · `src/backend/routes/library.py:78-80` · function · ×0 files · ×0 uses

```python
async def post_install(body: StoreEntry) -> StoreItemDetail
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/library.py:22` · constant · ×0 files · ×0 uses

```python
router
```
