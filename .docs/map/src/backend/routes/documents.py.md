# `src/backend/routes/documents.py`

Document routes for the file-tree document feature.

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

- [`src/backend/routes/files.py`](files.py.md)
- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StatusResponse`](#interface-StatusResponse) | class | ×1 | ×1 | An acknowledgement, always `{"status": "ok"}`. | `src/backend/routes/documents.py:85-88` |
| [`AddDocumentRequest`](#interface-AddDocumentRequest) | class | ×0 | ×0 |  | `src/backend/routes/documents.py:69-70` |
| [`MoveDocumentRequest`](#interface-MoveDocumentRequest) | class | ×0 | ×0 |  | `src/backend/routes/documents.py:97-100` |
| [`MoveToFolderRequest`](#interface-MoveToFolderRequest) | class | ×0 | ×0 |  | `src/backend/routes/documents.py:103-105` |
| [`RemovedDocuments`](#interface-RemovedDocuments) | class | ×0 | ×0 | The keys and absolute paths a removal deleted. | `src/backend/routes/documents.py:91-94` |
| [`RenameDocumentRequest`](#interface-RenameDocumentRequest) | class | ×0 | ×0 |  | `src/backend/routes/documents.py:73-76` |
| [`RenamedDocument`](#interface-RenamedDocument) | class | ×0 | ×0 | The renamed document and the absolute paths of the other files whose content the rename rewrote. | `src/backend/routes/documents.py:79-82` |
| [`WriteDocumentRequest`](#interface-WriteDocumentRequest) | class | ×0 | ×0 |  | `src/backend/routes/documents.py:63-66` |
| [`add_document`](#interface-add_document) | function | ×0 | ×0 | Assign an existing document (from the global pool/library) to a project. | `src/backend/routes/documents.py:244-257` |
| [`list_all_documents`](#interface-list_all_documents) | function | ×0 | ×0 | Every document referenced by any project. | `src/backend/routes/documents.py:181-183` |
| [`list_documents`](#interface-list_documents) | function | ×0 | ×0 | The project's referenced documents plus every architecture source, found from the workspace root downward and named by… | `src/backend/routes/documents.py:158-177` |
| [`list_notes`](#interface-list_notes) | function | ×0 | ×0 | List non-project canvases/notes. | `src/backend/routes/documents.py:187-190` |
| [`move_document`](#interface-move_document) | function | ×0 | ×0 | Move a canvas or file between projects, or to/from the unassigned root notes collection (empty slug = notes). | `src/backend/routes/documents.py:287-302` |
| [`move_document_to_folder`](#interface-move_document_to_folder) | function | ×0 | ×0 | Move a stored project file into a file-root folder, where it then behaves as if it had always been mounted. | `src/backend/routes/documents.py:306-323` |
| [`remove_document`](#interface-remove_document) | function | ×0 | ×0 | Unassign a document from a project, then delete it with what was derived from it (library PDF copy, extraction,… | `src/backend/routes/documents.py:261-283` |
| [`rename_document`](#interface-rename_document) | function | ×0 | ×0 | Rename a stored document or a file-root file in place, repointing every reference to it. | `src/backend/routes/documents.py:327-363` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/documents.py:52` |
| [`store_drawing`](#interface-store_drawing) | function | ×0 | ×0 | Store a rendered canvas image without creating a Nextcloud copy. | `src/backend/routes/documents.py:234-240` |
| [`write_binary_document`](#interface-write_binary_document) | function | ×0 | ×0 | Write a binary file (e.g. PDF) to the project's documents/ directory. | `src/backend/routes/documents.py:208-230` |
| [`write_document`](#interface-write_document) | function | ×0 | ×0 | Create or overwrite a document. Empty slug = non-project note, otherwise the project's documents/ directory. | `src/backend/routes/documents.py:194-204` |

<a id="interface-StatusResponse"></a>

**`StatusResponse`** · `src/backend/routes/documents.py:85-88` · class · ×1 files · ×1 uses

```python
class StatusResponse(BaseModel)
```

An acknowledgement, always `{"status": "ok"}`.

<a id="interface-AddDocumentRequest"></a>

**`AddDocumentRequest`** · `src/backend/routes/documents.py:69-70` · class · ×0 files · ×0 uses

```python
class AddDocumentRequest(BaseModel)
```

<a id="interface-MoveDocumentRequest"></a>

**`MoveDocumentRequest`** · `src/backend/routes/documents.py:97-100` · class · ×0 files · ×0 uses

```python
class MoveDocumentRequest(BaseModel)
```

<a id="interface-MoveToFolderRequest"></a>

**`MoveToFolderRequest`** · `src/backend/routes/documents.py:103-105` · class · ×0 files · ×0 uses

```python
class MoveToFolderRequest(BaseModel)
```

<a id="interface-RemovedDocuments"></a>

**`RemovedDocuments`** · `src/backend/routes/documents.py:91-94` · class · ×0 files · ×0 uses

```python
class RemovedDocuments(StatusResponse)
```

The keys and absolute paths a removal deleted.

<a id="interface-RenameDocumentRequest"></a>

**`RenameDocumentRequest`** · `src/backend/routes/documents.py:73-76` · class · ×0 files · ×0 uses

```python
class RenameDocumentRequest(BaseModel)
```

<a id="interface-RenamedDocument"></a>

**`RenamedDocument`** · `src/backend/routes/documents.py:79-82` · class · ×0 files · ×0 uses

```python
class RenamedDocument(FileMeta)
```

The renamed document and the absolute paths of the other files whose content the rename rewrote.

<a id="interface-WriteDocumentRequest"></a>

**`WriteDocumentRequest`** · `src/backend/routes/documents.py:63-66` · class · ×0 files · ×0 uses

```python
class WriteDocumentRequest(BaseModel)
```

<a id="interface-add_document"></a>

**`add_document`** · `src/backend/routes/documents.py:244-257` · function · ×0 files · ×0 uses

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

**`list_all_documents`** · `src/backend/routes/documents.py:181-183` · function · ×0 files · ×0 uses

```python
def list_all_documents(store: ProjectStore = Depends(get_project_store)) -> FileListResponse
```

Every document referenced by any project.

<a id="interface-list_documents"></a>

**`list_documents`** · `src/backend/routes/documents.py:158-177` · function · ×0 files · ×0 uses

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

**`list_notes`** · `src/backend/routes/documents.py:187-190` · function · ×0 files · ×0 uses

```python
def list_notes(docs: DataStore = Depends(get_document_store)) -> FileListResponse
```

List non-project canvases/notes.

<a id="interface-move_document"></a>

**`move_document`** · `src/backend/routes/documents.py:287-302` · function · ×0 files · ×0 uses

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

**`move_document_to_folder`** · `src/backend/routes/documents.py:306-323` · function · ×0 files · ×0 uses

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

**`remove_document`** · `src/backend/routes/documents.py:261-283` · function · ×0 files · ×0 uses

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

**`rename_document`** · `src/backend/routes/documents.py:327-363` · function · ×0 files · ×0 uses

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

<a id="interface-store_drawing"></a>

**`store_drawing`** · `src/backend/routes/documents.py:234-240` · function · ×0 files · ×0 uses

```python
def store_drawing(
    file: Annotated[UploadFile, File()],
    assets: AssetStore = Depends(get_asset_store),
) -> dict[str, str]
```

Store a rendered canvas image without creating a Nextcloud copy.

<a id="interface-write_binary_document"></a>

**`write_binary_document`** · `src/backend/routes/documents.py:208-230` · function · ×0 files · ×0 uses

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

**`write_document`** · `src/backend/routes/documents.py:194-204` · function · ×0 files · ×0 uses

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
