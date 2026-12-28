# `src/lib/assistant/sandbox_files.py`

Stores the figures and draft images of a chat's plots and deletes those nothing uses any more.

Consumes:
- The asset store, stored chats' metadata and the old sandbox records
- The cross-process file lock

Provides:
- Content-addressed storage of figures and images, and their garbage collection

Facts:
- Stores and collection take turns by one cross-process file lock (`FILES_LOCK`), across all backend workers
- No file is collected while a stored chat is unreadable

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/content/chat_store.py`](../content/chat_store.py.md)
- [`src/lib/content/sandbox_store.py`](../content/sandbox_store.py.md)
- [`src/lib/foundation/file_lock.py`](../foundation/file_lock.py.md)
- [`src/lib/storage/asset_store.py`](../storage/asset_store.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`scripts/compact_stored_data.py`](../../../scripts/compact_stored_data.py.md)
- [`src/backend/routes/assets.py`](../../backend/routes/assets.py.md)
- [`src/backend/routes/chat.py`](../../backend/routes/chat.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/lib/assistant/chat_cleanup.py`](chat_cleanup.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SandboxFiles`](#interface-SandboxFiles) | class | ×3 | ×5 |  | `src/lib/assistant/sandbox_files.py:25-78` |
| [`PLOTLY_MEDIA_TYPE`](#interface-PLOTLY_MEDIA_TYPE) | constant | ×2 | ×2 |  | `src/lib/assistant/sandbox_files.py:18` |
| [`FILES_LOCK`](#interface-FILES_LOCK) | constant | ×0 | ×0 |  | `src/lib/assistant/sandbox_files.py:22` |

<a id="interface-SandboxFiles"></a>

**`SandboxFiles`** · `src/lib/assistant/sandbox_files.py:25-78` · class · ×3 files · ×5 uses

```python
class SandboxFiles
```

<a id="interface-PLOTLY_MEDIA_TYPE"></a>

**`PLOTLY_MEDIA_TYPE`** · `src/lib/assistant/sandbox_files.py:18` · constant · ×2 files · ×2 uses

```python
PLOTLY_MEDIA_TYPE
```

<a id="interface-FILES_LOCK"></a>

**`FILES_LOCK`** · `src/lib/assistant/sandbox_files.py:22` · constant · ×0 files · ×0 uses

```python
FILES_LOCK
```
