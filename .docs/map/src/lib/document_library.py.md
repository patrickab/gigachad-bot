# `src/lib/document_library.py`

Tells app-owned documents from external files by their path and describes a document for the API.

Stored documents are addressed by a logical key, while files in mounted folders are addressed by their absolute path. The file viewer's routes need to tell the two apart, and the routes' shared answer models describe documents through this module, so the logic sits here, free of route imports, to avoid import cycles.

Consumes:
- The configured Documents folder, under which an absolute path still counts as app-owned
- The data store's key validation

Provides:
- The storage key of an app-owned path, or None for external files, empty paths and invalid keys
- Path, name and MIME type of a document in the shape the API answers

Invariants:
- Must not import routes: the file viewer's routes and the routes' shared answer models import it

Facts:
- The stored copy in Postgres is the source and the Documents folder on disk a mirror; the file's docstring says the app never reads the mirror back, but missing MinerU images are restored from it and PDF chats read the extracted text there
- None is not an error: for an absolute path outside the Documents folder it means a live reference to an external file without a database copy, but an empty path or an invalid key answers None too

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/mime.py`](mime.py.md)

## Imported by

- [`src/backend/routes/fileviewer.py`](../backend/routes/fileviewer.py.md)
- [`src/backend/routes/schemas.py`](../backend/routes/schemas.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`document_meta`](#interface-document_meta) | function | ×1 | ×2 | Describe a document for the API: path (logical key, or absolute for a FileRoots reference), name, MIME. | `src/lib/document_library.py:19-22` |
| [`storage_key`](#interface-storage_key) | function | ×0 | ×0 | The logical store key for an app-owned path, or None when it is not one. | `src/lib/document_library.py:25-43` |

<a id="interface-document_meta"></a>

**`document_meta`** · `src/lib/document_library.py:19-22` · function · ×1 files · ×2 uses

```python
def document_meta(path: str | Path) -> dict[str, str]
```

Describe a document for the API: path (logical key, or absolute for a FileRoots reference), name, MIME.

<a id="interface-storage_key"></a>

**`storage_key`** · `src/lib/document_library.py:25-43` · function · ×0 files · ×0 uses

```python
def storage_key(path: str | Path) -> str | None
```

The logical store key for an app-owned path, or None when it is not one.

Accepts an absolute path under ``DOCUMENTS`` or an already-logical key.
Paths outside ``DOCUMENTS``, including FileRoots files, return
None because they are live references with no stored copy.
