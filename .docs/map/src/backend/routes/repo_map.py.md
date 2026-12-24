# `src/backend/routes/repo_map.py`

The repo-map explorer inside the app: a read-only proxy to the machine's explorer service (`repo-map-explorer.service`).

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/identity.py`](../identity.py.md)
- [`src/lib/upstream.py`](../../lib/upstream.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`explorer`](#interface-explorer) | constant | ×0 | ×0 |  | `src/backend/routes/repo_map.py:15` |
| [`read_explorer`](#interface-read_explorer) | function | ×0 | ×0 | The explorer's page, one of its assets or one of its documents. | `src/backend/routes/repo_map.py:21-29` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/repo_map.py:17` |

<a id="interface-explorer"></a>

**`explorer`** · `src/backend/routes/repo_map.py:15` · constant · ×0 files · ×0 uses

```python
explorer
```

<a id="interface-read_explorer"></a>

**`read_explorer`** · `src/backend/routes/repo_map.py:21-29` · function · ×0 files · ×0 uses

```python
async def read_explorer(path: str, request: Request) -> Response
```

The explorer's page, one of its assets or one of its documents.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/repo_map.py:17` · constant · ×0 files · ×0 uses

```python
router
```
