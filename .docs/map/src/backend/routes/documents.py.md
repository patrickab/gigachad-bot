# `src/backend/routes/documents.py`

HTTP API for the documents of projects and for loose notes: list, write, upload, move, rename and remove.

A document is either a file stored in the app's database or a file on a mounted host folder that a project refers to. The file tree in the sidebar works through these routes; it passes back the opaque keys they handed out. Rules on where a document lives and how references follow it belong to the document service.

Consumes:
- Project store: which documents a project lists.
- Document and asset stores of the user: content of stored files and of library PDFs.
- File roots: the mounted host folders a document may live in.
- Jupyter service: a notebook's kernel follows a rename on disk and is shut down when a removal deletes the notebook from disk, not when it only unlinks it.

Provides:
- A project's listing, which also holds every architecture source of the project.
- Rename and move keep chats, canvases and other projects pointing at the document.
- Removal reports the keys and paths really deleted; a mounted file that was only unlinked is not among them.
- Uploaded PDFs are queued for text extraction, whose Markdown joins the project's files.

Invariants:
- A document stored for a project is deleted only once nothing else references it; until then removal only unlinks it from the project. A loose note is deleted at once, whatever references it.
- A mounted file is only unlinked, except in a workbench document folder, which is deleted from disk once nothing references it.
- In writes, moves, renames and removals an empty project slug means the loose notes outside any project.

Facts:
- Listing a project can write: a mounted file that moved is followed and the project's reference rewritten.
- Images pasted into a canvas stay stored but are hidden from listings by their `pasted-` name prefix.
- References under the architecture prefix are skipped in a project's listing, because the architecture workspace is the source of truth for them.
- Handlers are plain functions on purpose: FastAPI runs them in its threadpool, so blocking IO does not stall the event loop.
- Text and binary writes carry no revision, so a save overwrites a newer version from another device; a text write marked `create` answers 409 for a taken name instead
- These routes never read the Nextcloud copies; the docstring's claim that the app never does is too wide, since PDF chats and missing MinerU images use them.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/architecture_workspace.py`](../../lib/architecture_workspace.py.md)
- [`src/lib/asset_store.py`](../../lib/asset_store.py.md)
- [`src/lib/attachments.py`](../../lib/attachments.py.md)
- [`src/lib/data_store.py`](../../lib/data_store.py.md)
- [`src/lib/disk_files.py`](../../lib/disk_files.py.md)
- [`src/lib/document_service.py`](../../lib/document_service.py.md)
- [`src/lib/file_roots.py`](../../lib/file_roots.py.md)
- [`src/lib/jupyter_service.py`](../../lib/jupyter_service.py.md)
- [`src/lib/project_store.py`](../../lib/project_store.py.md)
- [`src/lib/references.py`](../../lib/references.py.md)
- [`src/lib/storage_namespace.py`](../../lib/storage_namespace.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AddDocumentRequest`](#interface-AddDocumentRequest) | class | ×0 | ×0 |  | `src/backend/routes/documents.py:72-73` |
| [`MoveDocumentRequest`](#interface-MoveDocumentRequest) | class | ×0 | ×0 |  | `src/backend/routes/documents.py:94-97` |
| [`MoveToFolderRequest`](#interface-MoveToFolderRequest) | class | ×0 | ×0 |  | `src/backend/routes/documents.py:100-102` |
| [`RemovedDocuments`](#interface-RemovedDocuments) | class | ×0 | ×0 | The keys and absolute paths a removal deleted. | `src/backend/routes/documents.py:88-91` |
| [`RenameDocumentRequest`](#interface-RenameDocumentRequest) | class | ×0 | ×0 |  | `src/backend/routes/documents.py:76-79` |
| [`RenamedDocument`](#interface-RenamedDocument) | class | ×0 | ×0 | The renamed document and the absolute paths of the other files whose content the rename rewrote. | `src/backend/routes/documents.py:82-85` |
| [`WriteDocumentRequest`](#interface-WriteDocumentRequest) | class | ×0 | ×0 | A text document to store. With `create` it is new, so a taken name is refused instead of overwritten. | `src/backend/routes/documents.py:63-69` |
| [`add_document`](#interface-add_document) | function | ×0 | ×0 | Assign an existing document (from the global pool/library) to a project. | `src/backend/routes/documents.py:237-250` |
| [`list_all_documents`](#interface-list_all_documents) | function | ×0 | ×0 | Every document referenced by any project. | `src/backend/routes/documents.py:178-180` |
| [`list_documents`](#interface-list_documents) | function | ×0 | ×0 | The project's referenced documents plus every architecture source, found from the workspace root downward and named by… | `src/backend/routes/documents.py:155-174` |
| [`list_notes`](#interface-list_notes) | function | ×0 | ×0 | List non-project canvases/notes. | `src/backend/routes/documents.py:184-187` |
| [`move_document`](#interface-move_document) | function | ×0 | ×0 | Move a canvas or file between projects, or to/from the unassigned root notes collection (empty slug = notes). | `src/backend/routes/documents.py:280-295` |
| [`move_document_to_folder`](#interface-move_document_to_folder) | function | ×0 | ×0 | Move a stored project file into a file-root folder, where it then behaves as if it had always been mounted. | `src/backend/routes/documents.py:299-316` |
| [`remove_document`](#interface-remove_document) | function | ×0 | ×0 | Unassign a document from a project, then delete it with what was derived from it (library PDF copy, extraction,… | `src/backend/routes/documents.py:254-276` |
| [`rename_document`](#interface-rename_document) | function | ×0 | ×0 | Rename a stored document or a file-root file in place, repointing every reference to it. | `src/backend/routes/documents.py:320-356` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/documents.py:52` |
| [`write_binary_document`](#interface-write_binary_document) | function | ×0 | ×0 | Write a binary file (e.g. PDF) to the project's documents/ directory. | `src/backend/routes/documents.py:211-233` |
| [`write_document`](#interface-write_document) | function | ×0 | ×0 | Create or overwrite a document. Empty slug = non-project note, otherwise the project's documents/ directory. | `src/backend/routes/documents.py:191-207` |

<a id="interface-AddDocumentRequest"></a>

**`AddDocumentRequest`** · `src/backend/routes/documents.py:72-73` · class · ×0 files · ×0 uses

```python
class AddDocumentRequest(BaseModel)
```

<a id="interface-MoveDocumentRequest"></a>

**`MoveDocumentRequest`** · `src/backend/routes/documents.py:94-97` · class · ×0 files · ×0 uses

```python
class MoveDocumentRequest(BaseModel)
```

<a id="interface-MoveToFolderRequest"></a>

**`MoveToFolderRequest`** · `src/backend/routes/documents.py:100-102` · class · ×0 files · ×0 uses

```python
class MoveToFolderRequest(BaseModel)
```

<a id="interface-RemovedDocuments"></a>

**`RemovedDocuments`** · `src/backend/routes/documents.py:88-91` · class · ×0 files · ×0 uses

```python
class RemovedDocuments(StatusResponse)
```

The keys and absolute paths a removal deleted.

<a id="interface-RenameDocumentRequest"></a>

**`RenameDocumentRequest`** · `src/backend/routes/documents.py:76-79` · class · ×0 files · ×0 uses

```python
class RenameDocumentRequest(BaseModel)
```

<a id="interface-RenamedDocument"></a>

**`RenamedDocument`** · `src/backend/routes/documents.py:82-85` · class · ×0 files · ×0 uses

```python
class RenamedDocument(FileMeta)
```

The renamed document and the absolute paths of the other files whose content the rename rewrote.

<a id="interface-WriteDocumentRequest"></a>

**`WriteDocumentRequest`** · `src/backend/routes/documents.py:63-69` · class · ×0 files · ×0 uses

```python
class WriteDocumentRequest(BaseModel)
```

A text document to store. With `create` it is new, so a taken name is refused instead of overwritten.

<a id="interface-add_document"></a>

**`add_document`** · `src/backend/routes/documents.py:237-250` · function · ×0 files · ×0 uses

```python
def add_document(
    req: AddDocumentRequest,
    slug: str = Query(...),
    store: ProjectStore = Depends(get_project_store),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> FileMeta
```

Assign an existing document (from the global pool/library) to a project.

<a id="interface-list_all_documents"></a>

**`list_all_documents`** · `src/backend/routes/documents.py:178-180` · function · ×0 files · ×0 uses

```python
def list_all_documents(store: ProjectStore = Depends(get_project_store)) -> FileListResponse
```

Every document referenced by any project.

<a id="interface-list_documents"></a>

**`list_documents`** · `src/backend/routes/documents.py:155-174` · function · ×0 files · ×0 uses

```python
def list_documents(
    slug: str = Query(...),
    store: ProjectStore = Depends(get_project_store),
    architecture: ArchitectureStore = Depends(get_architecture_store),
    roots: FileRoots = Depends(get_file_roots),
) -> FileListResponse
```

The project's referenced documents plus every architecture source, found
from the workspace root downward and named by their path inside it.

- A referenced mount file that moved is followed and the project's reference rewritten

<a id="interface-list_notes"></a>

**`list_notes`** · `src/backend/routes/documents.py:184-187` · function · ×0 files · ×0 uses

```python
def list_notes(docs: DataStore = Depends(get_document_store)) -> FileListResponse
```

List non-project canvases/notes.

<a id="interface-move_document"></a>

**`move_document`** · `src/backend/routes/documents.py:280-295` · function · ×0 files · ×0 uses

```python
def move_document(
    req: MoveDocumentRequest,
    store: ProjectStore = Depends(get_project_store),
    docs: DataStore = Depends(get_document_store),
    relocate: Relocate = Depends(get_relocate),
) -> FileMeta
```

Move a canvas or file between projects, or to/from the unassigned root notes collection (empty slug = notes).

- Chats, canvases and other projects referencing it follow it to its new key

<a id="interface-move_document_to_folder"></a>

**`move_document_to_folder`** · `src/backend/routes/documents.py:299-316` · function · ×0 files · ×0 uses

```python
def move_document_to_folder(
    req: MoveToFolderRequest,
    store: ProjectStore = Depends(get_project_store),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
    roots: FileRoots = Depends(get_file_roots),
    relocate: Relocate = Depends(get_relocate),
) -> FileMeta
```

Move a stored project file into a file-root folder, where it then behaves as if it had always been mounted.

- PDFs are synced into the shared library and queued for extraction, as on add-to-project

<a id="interface-remove_document"></a>

**`remove_document`** · `src/backend/routes/documents.py:254-276` · function · ×0 files · ×0 uses

```python
def remove_document(
    slug: str = Query(...),
    path: str = Query(...),
    store: ProjectStore = Depends(get_project_store),
    references: References = Depends(get_references),
    files: DiskFiles = Depends(get_disk_files),
) -> dict[str, str | list[str]]
```

Unassign a document from a project, then delete it with what was derived from it (library PDF copy,
extraction, annotations, a canvas's references) once nothing else references it. Empty slug = non-project
note, deleted directly since there's no project to unlink from.

- `removed` lists the keys and absolute paths that are gone, a mounted file only unlinked stays out of it
- Each removed absolute path records a `delete` change (stored keys record their own), so other devices close what shows it

<a id="interface-rename_document"></a>

**`rename_document`** · `src/backend/routes/documents.py:320-356` · function · ×0 files · ×0 uses

```python
def rename_document(
    req: RenameDocumentRequest,
    store: ProjectStore = Depends(get_project_store),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
    roots: FileRoots = Depends(get_file_roots),
    relocate: Relocate = Depends(get_relocate),
    references: References = Depends(get_references),
    files: DiskFiles = Depends(get_disk_files),
) -> RenamedDocument
```

Rename a stored document or a file-root file in place, repointing every reference to it.

- A stored file or note takes the new key, a mounted or workbench file is renamed on disk where saving is allowed
- Chats, canvases, project file lists, workbench sessions and other projects follow the new key or path
- An existing file of that name answers 409, a path the roots refuse 403, a PDF's library copy follows its name
- `changed` lists the project files the rename rewrote on disk (LaTeX references), empty for stored documents

<a id="interface-router"></a>

**`router`** · `src/backend/routes/documents.py:52` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-write_binary_document"></a>

**`write_binary_document`** · `src/backend/routes/documents.py:211-233` · function · ×0 files · ×0 uses

```python
def write_binary_document(
    file: Annotated[UploadFile, File()],
    slug: str = Query(...),
    store: ProjectStore = Depends(get_project_store),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
    publish: ExtractionPublisher = Depends(get_extraction_publisher),
) -> FileMeta
```

Write a binary file (e.g. PDF) to the project's documents/ directory.

- PDFs are also synced into the shared library and queued for extraction, as on add-to-project,
  and their Markdown joins the project's files once done

<a id="interface-write_document"></a>

**`write_document`** · `src/backend/routes/documents.py:191-207` · function · ×0 files · ×0 uses

```python
def write_document(
    req: WriteDocumentRequest,
    store: ProjectStore = Depends(get_project_store),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> FileMeta
```

Create or overwrite a document. Empty slug = non-project note,
otherwise the project's documents/ directory.

- With `create` a taken name answers 409 and the existing document stays as it is
