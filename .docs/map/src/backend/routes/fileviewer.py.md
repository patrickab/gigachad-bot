# `src/backend/routes/fileviewer.py`

Serves any file the app can preview, as text or raw bytes, and finds the canvas with a PDF's annotations.

The browser's file viewer hands over a path without knowing whether the file is stored in the app's database or lies on a mounted host folder. This file decides which, and delivers large PDFs in pieces so the first pages show quickly.

Consumes:
- The user's document and asset stores.
- The architecture workspace, for diagram source paths.
- File roots, for host files that storage does not own.

Provides:
- Raw bytes with revalidation: an unchanged file answers 304 from its metadata alone.
- For stored files, single byte ranges read only that slice; several, malformed or stale ranges get the whole file. Ranges of host files are left to the framework's file response.
- An annotation canvas key per PDF content, created on first use.
- The stored-asset response that the asset route also serves through.

Invariants:
- Storage is asked before the disk, except for the text of an architecture source, which comes from its project's workspace: Postgres is authoritative, and disk would serve the last file write instead.
- Host files outside the allowed roots are refused.
- Raw files other than PDFs carry the sandbox policy, whole, as a range and as a 304, since stored HTML must not run script on the API origin.
- Annotations are keyed by the PDF's SHA-256: copies share them, renames keep them, changed content starts an empty canvas.

Facts:
- A stored file deleted between the metadata and content reads raises a storage error out of its response; each route turns it into its own 404 text.
- Text is decoded strictly and a binary host file answers 415: a lossy decode would let the editor save replacement characters over it.
- A stored document's ETag joins version and write time, because a deleted and re-created key restarts at version 1.
- A document that changes between the metadata and content reads is sent without an ETag.
- Host files need a separate 304 check, because the framework's file response never answers one.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/content/architecture_workspace.py`](../../lib/content/architecture_workspace.py.md)
- [`src/lib/content/document_library.py`](../../lib/content/document_library.py.md)
- [`src/lib/content/references.py`](../../lib/content/references.py.md)
- [`src/lib/foundation/mime.py`](../../lib/foundation/mime.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/storage/asset_store.py`](../../lib/storage/asset_store.py.md)
- [`src/lib/storage/data_store.py`](../../lib/storage/data_store.py.md)

## Imported by

- [`src/backend/routes/assets.py`](assets.py.md)
- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StoredAsset`](#interface-StoredAsset) | class | ×1 | ×1 |  | `src/backend/routes/fileviewer.py:150-166` |
| [`AnnotationCanvas`](#interface-AnnotationCanvas) | class | ×0 | ×0 |  | `src/backend/routes/fileviewer.py:31-32` |
| [`open_pdf_annotations`](#interface-open_pdf_annotations) | function | ×0 | ×0 | The key of the canvas with the annotations of the PDF at *path*, created empty on first use. | `src/backend/routes/fileviewer.py:222-234` |
| [`read_raw`](#interface-read_raw) | function | ×0 | ×0 |  | `src/backend/routes/fileviewer.py:210-218` |
| [`read_text_content`](#interface-read_text_content) | function | ×0 | ×0 |  | `src/backend/routes/fileviewer.py:42-65` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/fileviewer.py:26` |

<a id="interface-StoredAsset"></a>

**`StoredAsset`** · `src/backend/routes/fileviewer.py:150-166` · class · ×1 files · ×1 uses

```python
class StoredAsset(_StoredFile)
```

<a id="interface-AnnotationCanvas"></a>

**`AnnotationCanvas`** · `src/backend/routes/fileviewer.py:31-32` · class · ×0 files · ×0 uses

```python
class AnnotationCanvas(BaseModel)
```

<a id="interface-open_pdf_annotations"></a>

**`open_pdf_annotations`** · `src/backend/routes/fileviewer.py:222-234` · function · ×0 files · ×0 uses

```python
def open_pdf_annotations(
    path: str = Query(...),
    roots: FileRoots = Depends(get_file_roots),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> dict[str, str]
```

The key of the canvas with the annotations of the PDF at *path*, created empty on first use.

PDFs with the same content share one canvas, and a PDF whose content changes gets a new one.

<a id="interface-read_raw"></a>

**`read_raw`** · `src/backend/routes/fileviewer.py:210-218` · function · ×0 files · ×0 uses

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

**`read_text_content`** · `src/backend/routes/fileviewer.py:42-65` · function · ×0 files · ×0 uses

```python
def read_text_content(
    path: str = Query(...),
    roots: FileRoots = Depends(get_file_roots),
    docs: DataStore = Depends(get_document_store),
) -> FileContent
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/fileviewer.py:26` · constant · ×0 files · ×0 uses

```python
router
```
