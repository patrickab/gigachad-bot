# `src/lib/foundation/mime.py`

Guesses the content type of a file from its name and lists which file endings count as images.

Consumes:
- Python's `mimetypes` registry, which decides for every ending it knows except PDF

Provides:
- A MIME type for any path, never an empty answer
- The shared set of image file endings

Facts:
- The file content is never read; an unknown ending is reported as plain text even for binary files

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`src/backend/routes/fileviewer.py`](../../backend/routes/fileviewer.py.md)
- [`src/lib/content/attachments.py`](../content/attachments.py.md)
- [`src/lib/content/document_library.py`](../content/document_library.py.md)
- [`src/lib/content/mineru.py`](../content/mineru.py.md)
- [`src/lib/content/share_links.py`](../content/share_links.py.md)
- [`src/lib/host_files/wiki_links.py`](../host_files/wiki_links.py.md)
- [`src/lib/storage/asset_store.py`](../storage/asset_store.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`mime_for`](#interface-mime_for) | function | ×5 | ×13 | Best-effort MIME for a document path: PDF and registered types by suffix, everything else is text. | `src/lib/foundation/mime.py:9-18` |
| [`IMAGE_SUFFIXES`](#interface-IMAGE_SUFFIXES) | constant | ×2 | ×2 |  | `src/lib/foundation/mime.py:6` |

<a id="interface-mime_for"></a>

**`mime_for`** · `src/lib/foundation/mime.py:9-18` · function · ×5 files · ×13 uses

```python
def mime_for(path: str | Path) -> str
```

Best-effort MIME for a document path: PDF and registered types by suffix, everything else is text.

<a id="interface-IMAGE_SUFFIXES"></a>

**`IMAGE_SUFFIXES`** · `src/lib/foundation/mime.py:6` · constant · ×2 files · ×2 uses

```python
IMAGE_SUFFIXES
```
