# `src/lib/content/document_library.py`

Derives a document's name and file type from its path and tells which stored document a path names.

Consumes:
- The `DOCUMENTS` folder of the app's config, under which absolute paths name stored documents
- The storage key validation of the data store

Provides:
- `document_meta`: path, name and MIME type from the path alone, without reading the document
- `storage_key`: the key for a key or an absolute path below `DOCUMENTS`, None for an empty, outside or invalid path

Facts:
- Absolute paths are resolved first, so a symlink that leads outside `DOCUMENTS` names no stored document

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
| [`document_meta`](#interface-document_meta) | function | ×1 | ×2 | Path, name and MIME type of the document at the storage key or absolute *path*. | `src/lib/content/document_library.py:10-13` |
| [`storage_key`](#interface-storage_key) | function | ×0 | ×0 | The storage key *path* names, itself a key or an absolute path below `DOCUMENTS`. None for any other path. | `src/lib/content/document_library.py:16-29` |

<a id="interface-document_meta"></a>

**`document_meta`** · `src/lib/content/document_library.py:10-13` · function · ×1 files · ×2 uses

```python
def document_meta(path: str | Path) -> dict[str, str]
```

Path, name and MIME type of the document at the storage key or absolute *path*.

<a id="interface-storage_key"></a>

**`storage_key`** · `src/lib/content/document_library.py:16-29` · function · ×0 files · ×0 uses

```python
def storage_key(path: str | Path) -> str | None
```

The storage key *path* names, itself a key or an absolute path below `DOCUMENTS`. None for any other path.
