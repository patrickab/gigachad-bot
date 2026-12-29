# `src/backend/routes/library.py`

HTTP API of the store of agents, skills and connectors, relayed from genai-host.

The app's store browses, installs and removes entries through `/api/library`.

Consumes:
- genai-host's library calls, which own the catalogues and installed items

Provides:
- Listing and detail reads, install, adding a connector by URL, and removal
- 503 with a readable sentence while genai-host does not answer; its refusals keep their status and sentence

Invariants:
- Every route needs host access

Facts:
- A read is cancelled when its client goes away (499), while an install or removal runs on

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/lib/model_access/genai_host.py`](../../lib/model_access/genai_host.py.md)
- [`src/lib/model_access/generated_models.py`](../../lib/model_access/generated_models.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectorAddress`](#interface-ConnectorAddress) | class | ×0 | ×0 |  | `src/backend/routes/library.py:30-32` |
| [`StoreEntry`](#interface-StoreEntry) | class | ×0 | ×0 |  | `src/backend/routes/library.py:24-27` |
| [`delete_item`](#interface-delete_item) | function | ×0 | ×0 |  | `src/backend/routes/library.py:89-91` |
| [`get_item`](#interface-get_item) | function | ×0 | ×0 |  | `src/backend/routes/library.py:71-73` |
| [`get_items`](#interface-get_items) | function | ×0 | ×0 |  | `src/backend/routes/library.py:63-67` |
| [`post_connector`](#interface-post_connector) | function | ×0 | ×0 |  | `src/backend/routes/library.py:83-85` |
| [`post_install`](#interface-post_install) | function | ×0 | ×0 |  | `src/backend/routes/library.py:77-79` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/library.py:21` |

<a id="interface-ConnectorAddress"></a>

**`ConnectorAddress`** · `src/backend/routes/library.py:30-32` · class · ×0 files · ×0 uses

```python
class ConnectorAddress(BaseModel)
```

<a id="interface-StoreEntry"></a>

**`StoreEntry`** · `src/backend/routes/library.py:24-27` · class · ×0 files · ×0 uses

```python
class StoreEntry(BaseModel)
```

<a id="interface-delete_item"></a>

**`delete_item`** · `src/backend/routes/library.py:89-91` · function · ×0 files · ×0 uses

```python
async def delete_item(installed_id: str) -> None
```

<a id="interface-get_item"></a>

**`get_item`** · `src/backend/routes/library.py:71-73` · function · ×0 files · ×0 uses

```python
async def get_item(request: Request, kind: str, catalogue: str, entry: str) -> StoreItemDetail
```

<a id="interface-get_items"></a>

**`get_items`** · `src/backend/routes/library.py:63-67` · function · ×0 files · ×0 uses

```python
async def get_items(
    request: Request, kind: str, source: str | None = None, query: str | None = None, cursor: str | None = None
) -> StoreItemPage
```

<a id="interface-post_connector"></a>

**`post_connector`** · `src/backend/routes/library.py:83-85` · function · ×0 files · ×0 uses

```python
async def post_connector(body: ConnectorAddress) -> StoreItemDetail
```

<a id="interface-post_install"></a>

**`post_install`** · `src/backend/routes/library.py:77-79` · function · ×0 files · ×0 uses

```python
async def post_install(body: StoreEntry) -> StoreItemDetail
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/library.py:21` · constant · ×0 files · ×0 uses

```python
router
```
