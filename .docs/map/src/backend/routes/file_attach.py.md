# `src/backend/routes/file_attach.py`

Attaches files from mounted host folders to chats and projects, and stored project PDFs to chats, as live references.

A project then shows the file as it is on disk, and a chat reads it again when a message is sent. The text of a PDF is the exception: it is extracted in the shared PDF library, so the attached PDF is first synced there. Removing an attached file there leaves it alone on disk, except in a workbench document folder, which is deleted once nothing references it.

Consumes:
- File roots: which host files may be reached, and where a moved file is now.
- The user's document store, for the bytes of a stored project PDF.
- The asset store holding the PDF library.
- The project store, for a project's file list.

Provides:
- Attaching answers the file's current content and can be called again at send time to refresh it.
- The text of an attached mounted or project PDF is that PDF's own, not that of another PDF of the same name.
- Adding to a project accepts files and folders and answers the entries it added.

Invariants:
- Project entries added here are stored as absolute paths.
- Attaching a stored project PDF answers its project key as the path, never the library key.
- Adding to a project lists a PDF before syncing it: a cached Markdown is published at once and is marked as its extraction only for a listed PDF.

Facts:
- The library holds one PDF per name: attaching two namesakes in turn drops the extraction each time and extracts again.
- A folder holding a root `.tex` document stays one entry; any other folder expands to the files the file tree lists below it, without git-ignored ones and LaTeX build output.
- Files that are neither PDF nor UTF-8 text are skipped without an error.
- A relative PDF path that is no project document is taken for a library key from older chats and reads the library copy of that name.
- The answered path can differ from the one sent, because a file that moved inside its mount is followed.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/content/attachments.py`](../../lib/content/attachments.py.md)
- [`src/lib/content/project_store.py`](../../lib/content/project_store.py.md)
- [`src/lib/content/references.py`](../../lib/content/references.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/host_files/latex.py`](../../lib/host_files/latex.py.md)
- [`src/lib/storage/asset_store.py`](../../lib/storage/asset_store.py.md)
- [`src/lib/storage/data_store.py`](../../lib/storage/data_store.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AddToProjectBody`](#interface-AddToProjectBody) | class | ×0 | ×0 |  | `src/backend/routes/file_attach.py:44-46` |
| [`add_to_project`](#interface-add_to_project) | function | ×0 | ×0 | Reference file-root files and LaTeX project folders from a project. | `src/backend/routes/file_attach.py:80-110` |
| [`attach_file`](#interface-attach_file) | function | ×0 | ×0 | Attach a file as a live reference: validate the path, return current content. | `src/backend/routes/file_attach.py:50-76` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/file_attach.py:41` |

<a id="interface-AddToProjectBody"></a>

**`AddToProjectBody`** · `src/backend/routes/file_attach.py:44-46` · class · ×0 files · ×0 uses

```python
class AddToProjectBody(BaseModel)
```

<a id="interface-add_to_project"></a>

**`add_to_project`** · `src/backend/routes/file_attach.py:80-110` · function · ×0 files · ×0 uses

```python
def add_to_project(
    body: AddToProjectBody,
    roots: FileRoots = Depends(get_file_roots),
    store: ProjectStore = Depends(get_project_store),
    assets: AssetStore = Depends(get_asset_store),
    publish: ExtractionPublisher = Depends(get_extraction_publisher),
) -> FileListResponse
```

Reference file-root files and LaTeX project folders from a project.

- A folder holding a root `.tex` stays one folder entry, any other folder expands to its files recursively
- Every entry is stored as its absolute path, so the project always sees the mounted file or folder
  and removing it from the project never touches the filesystem
- PDFs are also synced into the shared library and queued for extraction, as on attach,
  and their Markdown joins the project's files once done
- Files that are neither PDF nor valid UTF-8 text are skipped

<a id="interface-attach_file"></a>

**`attach_file`** · `src/backend/routes/file_attach.py:50-76` · function · ×0 files · ×0 uses

```python
def attach_file(
    path: str = Query(...),
    roots: FileRoots = Depends(get_file_roots),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> AttachResult
```

Attach a file as a live reference: validate the path, return current content.

- Idempotent and copy-free, the frontend re-calls it at send time to refresh content
- A file that moved inside its mount is followed, the returned `path` is where it is now
- PDFs are synced into the shared library (`PDFs/<name>`), which drops the cached extraction when the file changed
- `extractionFailed` tells a PDF whose extraction failed recently from one that is still extracted
- A stored project PDF (`project/<slug>/document/<name>`) is synced the same way and keeps its key as `path`
- A library key (`PDFs/<name>`, what older chats stored) is still accepted and reads the library copy

<a id="interface-router"></a>

**`router`** · `src/backend/routes/file_attach.py:41` · constant · ×0 files · ×0 uses

```python
router
```
