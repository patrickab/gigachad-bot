# `src`

The app's source: Python backend and its libraries, web frontend, Linux desktop app and the diagram service.

The user works in the web frontend, a set of static files shown by a browser or by the desktop app's native window. The user's data and live updates come from the backend.

A request from the frontend reaches a route in `backend/`, which, apart from a few routes such as dictation, checks who is asking and leaves most of the work to `lib/`. There the rules are applied and most user data is stored in PostgreSQL, while the workbench's LaTeX and Markdown documents and mounted folders are files on disk; chat completions and agent threads go on to genai-host, a companion service outside this directory, and architecture diagrams to the small service in `c4/`. A stored change is announced by the database, and the backend passes it on to the user's open tabs. The settings that both the backend and its libraries read sit at this level.

## Boundaries

- Most of the frontend's data types are generated from the backend's API schema: a schema change has to be regenerated there; the types of agent events are kept by hand
- The diagram service writes nothing to disk and keeps a few recent answers in memory: the backend owns the diagrams

## Where to change

- Add or change something the user does from screen to storage: `src/backend/routes`, `src/frontend/features`, `src/frontend/lib/client`, `src/lib`
- Add a backend setting read from the environment: `src/config.py`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                               | Description |
| ---------------------------------- | --- |
| [`backend/`](src/backend.md)       | The Python web server behind the app: its web API, access checks, live sync and helper processes. |
| [`c4/`](src/c4.md)                 | The diagram service: parses, lays out and edits architecture diagrams for the Python backend. |
| [`desktop/`](src/desktop.md)       | The Linux desktop app: a native window around the web frontend, with notifications and self-updates. |
| [`frontend/`](src/frontend.md)     | The app's web frontend: the desktop workspace, the phone UI and shared-link pages, built with Next.js as static files. |
| [`heavy_jobs/`](src/heavy_jobs.md) | Programs for PDF parsing and deep research, with a Python environment apart from the app's. |
| [`lib/`](src/lib.md)               | The backend's logic behind its routes: storage, model calls, agent threads, factory access, previews and documents. |
| [`config.py`](src/config.py.md)    | Backend settings from the environment: storage folders, allowed browser origins, deployment mode and model keys. |

## Imports from

- [`deploy/`](deploy.md)
- [`packages/harness-bridge/src/`](packages/harness-bridge/src.md)

## Imported by

- [`scripts/`](scripts.md)
- [`templates/latex/`](templates/latex.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssetStore`](src/lib/storage/asset_store.py.md#interface-AssetStore) | class | ×1 | ×1 | A binary asset store permanently scoped to one authenticated user. | `src/lib/storage/asset_store.py:51-186` |
| [`InvalidCanvasSnapshot`](src/lib/content/canvas_store.py.md#interface-InvalidCanvasSnapshot) | class | ×1 | ×1 | A stored canvas cannot be safely materialized as a mutation target. | `src/lib/content/canvas_store.py:57-58` |
| [`Meta`](src/lib/storage/data_store.py.md#interface-Meta) | constant | ×1 | ×1 |  | `src/lib/storage/data_store.py:18` |
| [`PLOTLY_MEDIA_TYPE`](src/lib/assistant/sandbox_service.py.md#interface-PLOTLY_MEDIA_TYPE) | constant | ×1 | ×1 |  | `src/lib/assistant/sandbox_service.py:54` |
| [`UserScope`](src/lib/storage/changes.py.md#interface-UserScope) | class | ×1 | ×2 | One authenticated user (and the device acting for them) over the shared connection pool. | `src/lib/storage/changes.py:29-63` |
| [`_is_chat_key`](src/lib/content/chat_store.py.md#interface-_is_chat_key) | function | ×1 | ×1 | Whether the file at storage *key* is a chat. | `src/lib/content/chat_store.py:619-621` |
| [`_tree_meta`](src/lib/content/chat_store.py.md#interface-_tree_meta) | function | ×1 | ×1 | Tree fields, title and what the messages of a parsed chat use, stored beside it. None when *raw* is no chat. | `src/lib/content/chat_store.py:708-728` |
| [`canonical_snapshot`](src/lib/content/canvas_store.py.md#interface-canonical_snapshot) | function | ×1 | ×1 | Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else. | `src/lib/content/canvas_store.py:135-173` |
| [`canvas_meta`](src/lib/content/references.py.md#interface-canvas_meta) | function | ×1 | ×1 | The meta stored beside a canvas: its references. | `src/lib/content/references.py:105-107` |
| [`database_url`](src/lib/storage/db_schema.py.md#interface-database_url) | function | ×1 | ×1 | Return an explicit URL or the required runtime configuration value. | `src/lib/storage/db_schema.py:40-47` |
| [`dump_json`](src/lib/foundation/json_io.py.md#interface-dump_json) | function | ×1 | ×1 | Serialize *data* in the stored format: compact, unescaped unicode, UTF-8. ValueError when a text cannot be encoded. | `src/lib/foundation/json_io.py:21-27` |
| [`is_canvas_key`](src/lib/content/canvas_store.py.md#interface-is_canvas_key) | function | ×1 | ×3 |  | `src/lib/content/canvas_store.py:110-111` |
| [`load_json`](src/lib/foundation/json_io.py.md#interface-load_json) | function | ×1 | ×1 | Parse a stored document. ValueError when it is malformed. | `src/lib/foundation/json_io.py:12-18` |
| [`sandbox_asset`](src/lib/storage/storage_namespace.py.md#interface-sandbox_asset) | function | ×1 | ×1 | Content-addressed asset key shared across all chats. | `src/lib/storage/storage_namespace.py:172-174` |

**`AssetStore`** · `src/lib/storage/asset_store.py:51-186` · class · ×1 files · ×1 uses

```python
class AssetStore
```

A binary asset store permanently scoped to one authenticated user.

**`InvalidCanvasSnapshot`** · `src/lib/content/canvas_store.py:57-58` · class · ×1 files · ×1 uses

```python
class InvalidCanvasSnapshot(CanvasError)
```

A stored canvas cannot be safely materialized as a mutation target.

**`Meta`** · `src/lib/storage/data_store.py:18` · constant · ×1 files · ×1 uses

```python
Meta
```

**`PLOTLY_MEDIA_TYPE`** · `src/lib/assistant/sandbox_service.py:54` · constant · ×1 files · ×1 uses

```python
PLOTLY_MEDIA_TYPE
```

**`UserScope`** · `src/lib/storage/changes.py:29-63` · class · ×1 files · ×2 uses

```python
class UserScope
```

One authenticated user (and the device acting for them) over the shared connection pool.

**`_is_chat_key`** · `src/lib/content/chat_store.py:619-621` · function · ×1 files · ×1 uses

```python
def _is_chat_key(key: str) -> bool
```

Whether the file at storage *key* is a chat.

**`_tree_meta`** · `src/lib/content/chat_store.py:708-728` · function · ×1 files · ×1 uses

```python
def _tree_meta(raw: object) -> Meta | None
```

Tree fields, title and what the messages of a parsed chat use, stored beside it. None when *raw* is no chat.

**`canonical_snapshot`** · `src/lib/content/canvas_store.py:135-173` · function · ×1 files · ×1 uses

```python
def canonical_snapshot(content: bytes) -> dict[str, Any]
```

Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else.

Top-level fields this version does not know stay, so a write never loses what a newer version stored.

**`canvas_meta`** · `src/lib/content/references.py:105-107` · function · ×1 files · ×1 uses

```python
def canvas_meta(document: object) -> Meta
```

The meta stored beside a canvas: its references.

**`database_url`** · `src/lib/storage/db_schema.py:40-47` · function · ×1 files · ×1 uses

```python
def database_url(explicit_url: str | None = None) -> str
```

Return an explicit URL or the required runtime configuration value.

**`dump_json`** · `src/lib/foundation/json_io.py:21-27` · function · ×1 files · ×1 uses

```python
def dump_json(data: dict[str, Any] | list[Any]) -> bytes
```

Serialize *data* in the stored format: compact, unescaped unicode, UTF-8. ValueError when a text cannot be encoded.

**`is_canvas_key`** · `src/lib/content/canvas_store.py:110-111` · function · ×1 files · ×3 uses

```python
def is_canvas_key(key: str) -> bool
```

**`load_json`** · `src/lib/foundation/json_io.py:12-18` · function · ×1 files · ×1 uses

```python
def load_json(content: bytes) -> Any
```

Parse a stored document. ValueError when it is malformed.

**`sandbox_asset`** · `src/lib/storage/storage_namespace.py:172-174` · function · ×1 files · ×1 uses

```python
def sandbox_asset(sha256: str) -> str
```

Content-addressed asset key shared across all chats.
