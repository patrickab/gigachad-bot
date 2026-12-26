# `src/lib/content/document_library.py`

Helpers for document metadata and storage keys.

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/mime.py`](../foundation/mime.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)

## Imported by

- [`src/backend/routes/fileviewer.py`](../../backend/routes/fileviewer.py.md)
- [`src/backend/routes/schemas.py`](../../backend/routes/schemas.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`document_meta`](#interface-document_meta) | function | ×1 | ×2 | Describe a document for the API: path (logical key, or absolute for a FileRoots reference), name, MIME. | `src/lib/content/document_library.py:19-22` |
| [`storage_key`](#interface-storage_key) | function | ×0 | ×0 | The logical store key for an app-owned path, or None when it is not one. | `src/lib/content/document_library.py:25-43` |

<a id="interface-document_meta"></a>

**`document_meta`** · `src/lib/content/document_library.py:19-22` · function · ×1 files · ×2 uses

```python
def document_meta(path: str | Path) -> dict[str, str]
```

Describe a document for the API: path (logical key, or absolute for a FileRoots reference), name, MIME.

<a id="interface-storage_key"></a>

**`storage_key`** · `src/lib/content/document_library.py:25-43` · function · ×0 files · ×0 uses

```python
def storage_key(path: str | Path) -> str | None
```

The logical store key for an app-owned path, or None when it is not one.

Accepts an absolute path under ``DOCUMENTS`` or an already-logical key.
Paths outside ``DOCUMENTS``, including FileRoots files, return
None because they are live references with no stored copy.
