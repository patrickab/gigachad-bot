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
- The listing names, for each Markdown that is a PDF's extraction, that PDF's path (`extraction_of`); listings of notes and of all documents do not.
- Rename and move keep chats, canvases and other projects pointing at the document.
- Removal reports the keys and paths really deleted; a mounted file that was only unlinked is not among them.
- Uploaded PDFs are queued for text extraction, whose Markdown joins the project's files.
- An upload creates a new project document by the same rule as a text write marked `create`: a taken name answers 409 and nothing of the file is stored, synced into the PDF library or extracted.
- A text write that names its `base` merges in what the document got since and answers the stored text; when it cannot, it answers 409 and writes nothing.

Invariants:
- A document stored for a project is deleted only once nothing else references it; until then removal only unlinks it from the project. A loose note is deleted at once, whatever references it.
- A mounted file is only unlinked, except in a workbench document folder, which is deleted from disk once nothing references it.
- In writes, moves, renames and removals an empty project slug means the loose notes outside any project; an upload needs a project and answers 404 without one.

Facts:
- Listing a project can write: a mounted file that moved is followed and the project's reference rewritten.
- Images pasted into a canvas stay stored but are hidden from listings by their `pasted-` name prefix.
- References under the architecture prefix are skipped in a project's listing, because the architecture workspace is the source of truth for them.
- Handlers are plain functions on purpose: FastAPI runs them in its threadpool, so blocking IO does not stall the event loop.
- A text write without `base` and not marked `create` overwrites a newer version from another device.
- These routes never read the Nextcloud copies; the docstring's claim that the app never does is too wide, since PDF chats and missing MinerU images use them.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/content/architecture_workspace.py`](../../lib/content/architecture_workspace.py.md)
- [`src/lib/content/attachments.py`](../../lib/content/attachments.py.md)
- [`src/lib/content/document_service.py`](../../lib/content/document_service.py.md)
- [`src/lib/content/project_store.py`](../../lib/content/project_store.py.md)
- [`src/lib/content/references.py`](../../lib/content/references.py.md)
- [`src/lib/foundation/text_merge.py`](../../lib/foundation/text_merge.py.md)
- [`src/lib/host_files/disk_files.py`](../../lib/host_files/disk_files.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/host_programs/jupyter_service.py`](../../lib/host_programs/jupyter_service.py.md)
- [`src/lib/storage/asset_store.py`](../../lib/storage/asset_store.py.md)
- [`src/lib/storage/data_store.py`](../../lib/storage/data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../../lib/storage/storage_namespace.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AddDocumentRequest`](#interface-AddDocumentRequest) | class | ×0 | ×0 |  | `src/backend/routes/documents.py:95-96` |
| [`ListedDocument`](#interface-ListedDocument) | class | ×0 | ×0 | A project's document. An extraction names the path of the PDF it was made from. | `src/backend/routes/documents.py:79-82` |
| [`MoveDocumentRequest`](#interface-MoveDocumentRequest) | class | ×0 | ×0 |  | `src/backend/routes/documents.py:117-120` |
| [`MoveToFolderRequest`](#interface-MoveToFolderRequest) | class | ×0 | ×0 |  | `src/backend/routes/documents.py:123-125` |
| [`ProjectDocumentList`](#interface-ProjectDocumentList) | class | ×0 | ×0 |  | `src/backend/routes/documents.py:85-86` |
| [`RemovedDocuments`](#interface-RemovedDocuments) | class | ×0 | ×0 | The keys and absolute paths a removal deleted. | `src/backend/routes/documents.py:111-114` |
| [`RenameDocumentRequest`](#interface-RenameDocumentRequest) | class | ×0 | ×0 |  | `src/backend/routes/documents.py:99-102` |
| [`RenamedDocument`](#interface-RenamedDocument) | class | ×0 | ×0 | The renamed document and the absolute paths of the other files whose content the rename rewrote. | `src/backend/routes/documents.py:105-108` |
| [`WriteDocumentRequest`](#interface-WriteDocumentRequest) | class | ×0 | ×0 | A text document to store. With `create` it is new, so a taken name is refused instead of overwritten. | `src/backend/routes/documents.py:66-76` |
| [`WrittenDocument`](#interface-WrittenDocument) | class | ×0 | ×0 | The written document, with the stored text when a merge made it differ from the text the save sent. | `src/backend/routes/documents.py:89-92` |
| [`add_document`](#interface-add_document) | function | ×0 | ×0 | Assign an existing document (from the global pool/library) to a project. | `src/backend/routes/documents.py:269-282` |
| [`list_all_documents`](#interface-list_all_documents) | function | ×0 | ×0 | Every document referenced by any project. | `src/backend/routes/documents.py:207-209` |
| [`list_documents`](#interface-list_documents) | function | ×0 | ×0 | The project's referenced documents plus every architecture source, found from the workspace root downward and named by… | `src/backend/routes/documents.py:178-203` |
| [`list_notes`](#interface-list_notes) | function | ×0 | ×0 | List non-project canvases/notes. | `src/backend/routes/documents.py:213-216` |
| [`move_document`](#interface-move_document) | function | ×0 | ×0 | Move a canvas or file between projects, or to/from the unassigned root notes collection (empty slug = notes). | `src/backend/routes/documents.py:312-327` |
| [`move_document_to_folder`](#interface-move_document_to_folder) | function | ×0 | ×0 | Move a stored project file into a file-root folder, where it then behaves as if it had always been mounted. | `src/backend/routes/documents.py:331-348` |
| [`remove_document`](#interface-remove_document) | function | ×0 | ×0 | Unassign a document from a project, then delete it with what was derived from it (library PDF copy, extraction,… | `src/backend/routes/documents.py:286-308` |
| [`rename_document`](#interface-rename_document) | function | ×0 | ×0 | Rename a stored document or a file-root file in place, repointing every reference to it. | `src/backend/routes/documents.py:352-388` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/documents.py:54` |
| [`write_binary_document`](#interface-write_binary_document) | function | ×0 | ×0 | Store a new binary file (e.g. PDF) in the project's documents/ directory. | `src/backend/routes/documents.py:243-265` |
| [`write_document`](#interface-write_document) | function | ×0 | ×0 | Create or overwrite a document. Empty slug = non-project note, otherwise the project's documents/ directory. | `src/backend/routes/documents.py:220-239` |

<a id="interface-AddDocumentRequest"></a>

**`AddDocumentRequest`** · `src/backend/routes/documents.py:95-96` · class · ×0 files · ×0 uses

```python
class AddDocumentRequest(BaseModel)
```

<a id="interface-ListedDocument"></a>

**`ListedDocument`** · `src/backend/routes/documents.py:79-82` · class · ×0 files · ×0 uses

```python
class ListedDocument(FileMeta)
```

A project's document. An extraction names the path of the PDF it was made from.

<a id="interface-MoveDocumentRequest"></a>

**`MoveDocumentRequest`** · `src/backend/routes/documents.py:117-120` · class · ×0 files · ×0 uses

```python
class MoveDocumentRequest(BaseModel)
```

<a id="interface-MoveToFolderRequest"></a>

**`MoveToFolderRequest`** · `src/backend/routes/documents.py:123-125` · class · ×0 files · ×0 uses

```python
class MoveToFolderRequest(BaseModel)
```

<a id="interface-ProjectDocumentList"></a>

**`ProjectDocumentList`** · `src/backend/routes/documents.py:85-86` · class · ×0 files · ×0 uses

```python
class ProjectDocumentList(BaseModel)
```

<a id="interface-RemovedDocuments"></a>

**`RemovedDocuments`** · `src/backend/routes/documents.py:111-114` · class · ×0 files · ×0 uses

```python
class RemovedDocuments(StatusResponse)
```

The keys and absolute paths a removal deleted.

<a id="interface-RenameDocumentRequest"></a>

**`RenameDocumentRequest`** · `src/backend/routes/documents.py:99-102` · class · ×0 files · ×0 uses

```python
class RenameDocumentRequest(BaseModel)
```

<a id="interface-RenamedDocument"></a>

**`RenamedDocument`** · `src/backend/routes/documents.py:105-108` · class · ×0 files · ×0 uses

```python
class RenamedDocument(FileMeta)
```

The renamed document and the absolute paths of the other files whose content the rename rewrote.

<a id="interface-WriteDocumentRequest"></a>

**`WriteDocumentRequest`** · `src/backend/routes/documents.py:66-76` · class · ×0 files · ×0 uses

```python
class WriteDocumentRequest(BaseModel)
```

A text document to store. With `create` it is new, so a taken name is refused instead of overwritten.

`base` is the text a save was made from; without it the document is overwritten unchecked.

<a id="interface-WrittenDocument"></a>

**`WrittenDocument`** · `src/backend/routes/documents.py:89-92` · class · ×0 files · ×0 uses

```python
class WrittenDocument(FileMeta)
```

The written document, with the stored text when a merge made it differ from the text the save sent.

<a id="interface-add_document"></a>

**`add_document`** · `src/backend/routes/documents.py:269-282` · function · ×0 files · ×0 uses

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

**`list_all_documents`** · `src/backend/routes/documents.py:207-209` · function · ×0 files · ×0 uses

```python
def list_all_documents(store: ProjectStore = Depends(get_project_store)) -> FileListResponse
```

Every document referenced by any project.

<a id="interface-list_documents"></a>

**`list_documents`** · `src/backend/routes/documents.py:178-203` · function · ×0 files · ×0 uses

```python
def list_documents(
    slug: str = Query(...),
    store: ProjectStore = Depends(get_project_store),
    architecture: ArchitectureStore = Depends(get_architecture_store),
    roots: FileRoots = Depends(get_file_roots),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> ProjectDocumentList
```

The project's referenced documents plus every architecture source, found
from the workspace root downward and named by their path inside it.

- A referenced mount file that moved is followed and the project's reference rewritten

<a id="interface-list_notes"></a>

**`list_notes`** · `src/backend/routes/documents.py:213-216` · function · ×0 files · ×0 uses

```python
def list_notes(docs: DataStore = Depends(get_document_store)) -> FileListResponse
```

List non-project canvases/notes.

<a id="interface-move_document"></a>

**`move_document`** · `src/backend/routes/documents.py:312-327` · function · ×0 files · ×0 uses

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

**`move_document_to_folder`** · `src/backend/routes/documents.py:331-348` · function · ×0 files · ×0 uses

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

**`remove_document`** · `src/backend/routes/documents.py:286-308` · function · ×0 files · ×0 uses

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

**`rename_document`** · `src/backend/routes/documents.py:352-388` · function · ×0 files · ×0 uses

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

**`router`** · `src/backend/routes/documents.py:54` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-write_binary_document"></a>

**`write_binary_document`** · `src/backend/routes/documents.py:243-265` · function · ×0 files · ×0 uses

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

Store a new binary file (e.g. PDF) in the project's documents/ directory.

- A taken name answers 409 and nothing of the file is stored
- PDFs are also synced into the shared library and queued for extraction, as on add-to-project,
  and their Markdown joins the project's files once done

<a id="interface-write_document"></a>

**`write_document`** · `src/backend/routes/documents.py:220-239` · function · ×0 files · ×0 uses

```python
def write_document(
    req: WriteDocumentRequest,
    store: ProjectStore = Depends(get_project_store),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> WrittenDocument
```

Create or overwrite a document. Empty slug = non-project note,
otherwise the project's documents/ directory.

- With `create` a taken name answers 409 and the existing document stays as it is
- With a `base` the changes the document got since are merged in, 409 and nothing written when they cannot be
