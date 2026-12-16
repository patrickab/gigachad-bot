# `src/backend/routes/fileviewer.py`

Generic file-viewer routes backing the reusable ``FileViewer`` primitive.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/architecture_workspace.py`](../../lib/architecture_workspace.py.md)
- [`src/lib/asset_store.py`](../../lib/asset_store.py.md)
- [`src/lib/data_store.py`](../../lib/data_store.py.md)
- [`src/lib/document_library.py`](../../lib/document_library.py.md)
- [`src/lib/file_roots.py`](../../lib/file_roots.py.md)
- [`src/lib/mime.py`](../../lib/mime.py.md)
- [`src/lib/references.py`](../../lib/references.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`open_pdf_annotations`](#interface-open_pdf_annotations) | function | ×0 | ×0 | Return the annotation canvas key of the PDF at *path*, creating the empty canvas on first use. | `src/backend/routes/fileviewer.py:232-247` |
| [`read_raw`](#interface-read_raw) | function | ×0 | ×0 |  | `src/backend/routes/fileviewer.py:221-228` |
| [`read_text_content`](#interface-read_text_content) | function | ×0 | ×0 |  | `src/backend/routes/fileviewer.py:51-74` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/fileviewer.py:39` |

<a id="interface-open_pdf_annotations"></a>

**`open_pdf_annotations`** · `src/backend/routes/fileviewer.py:232-247` · function · ×0 files · ×0 uses

```python
def open_pdf_annotations(
    path: str = Query(...),
    roots: FileRoots = Depends(get_file_roots),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> dict[str, str]
```

Return the annotation canvas key of the PDF at *path*, creating the empty canvas on first use.

- Keyed by the SHA-256 of the PDF bytes: every copy shares annotations, renames keep them
- Changed PDF content gets a new, empty canvas
- A host file is recorded in the canvas's meta, so delete cleanup keeps the canvas while that file still has the hash

<a id="interface-read_raw"></a>

**`read_raw`** · `src/backend/routes/fileviewer.py:221-228` · function · ×0 files · ×0 uses

```python
def read_raw(
    request: Request,
    path: str = Query(...),
    roots: FileRoots = Depends(get_file_roots),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> Response
```

<a id="interface-read_text_content"></a>

**`read_text_content`** · `src/backend/routes/fileviewer.py:51-74` · function · ×0 files · ×0 uses

```python
def read_text_content(
    path: str = Query(...),
    roots: FileRoots = Depends(get_file_roots),
    docs: DataStore = Depends(get_document_store),
) -> FileContent
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/fileviewer.py:39` · constant · ×0 files · ×0 uses

```python
router
```
