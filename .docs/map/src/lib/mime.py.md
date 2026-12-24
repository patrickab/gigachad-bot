# `src/lib/mime.py`

Guesses the content type of a file from its name and lists which file endings count as images.

Consumes:
- Python's `mimetypes` registry, which decides for every ending it knows except PDF

Provides:
- A MIME type for any path, never an empty answer
- The shared set of image file endings

Facts:
- The file content is never read; an unknown ending is reported as plain text even for binary files

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/fileviewer.py`](../backend/routes/fileviewer.py.md)
- [`src/lib/asset_store.py`](asset_store.py.md)
- [`src/lib/attachments.py`](attachments.py.md)
- [`src/lib/document_library.py`](document_library.py.md)
- [`src/lib/mineru.py`](mineru.py.md)
- [`src/lib/share_links.py`](share_links.py.md)
- [`src/lib/wiki_links.py`](wiki_links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`mime_for`](#interface-mime_for) | function | ×5 | ×11 | Best-effort MIME for a document path: PDF and registered types by suffix, everything else is text. | `src/lib/mime.py:9-18` |
| [`IMAGE_SUFFIXES`](#interface-IMAGE_SUFFIXES) | constant | ×2 | ×2 |  | `src/lib/mime.py:6` |

<a id="interface-mime_for"></a>

**`mime_for`** · `src/lib/mime.py:9-18` · function · ×5 files · ×11 uses

```python
def mime_for(path: str | Path) -> str
```

Best-effort MIME for a document path: PDF and registered types by suffix, everything else is text.

<a id="interface-IMAGE_SUFFIXES"></a>

**`IMAGE_SUFFIXES`** · `src/lib/mime.py:6` · constant · ×2 files · ×2 uses

```python
IMAGE_SUFFIXES
```
