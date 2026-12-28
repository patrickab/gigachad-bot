# `src/lib/content`

Manages what users create in the app: projects, chats, documents, canvases, diagrams, attachments and share links.

The routes call it to read, write and delete this content, which lies mostly in the database and partly in files on disk. It also extracts the text of PDFs and keeps track of what references what, so that deleting or renaming one item does not leave others broken.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                                | Description |
| ------------------------------------------------------------------- | --- |
| [`__init__.py`](content/__init__.py.md)                             | ? |
| [`architecture_service.py`](content/architecture_service.py.md)     | Changes to a project's architecture: validates them, saves the outcome and tries again when another edit came first. |
| [`architecture_workspace.py`](content/architecture_workspace.py.md) | Reads and saves a project's architecture diagram files, from the database or from a linked repository on disk. |
| [`attachment_materialize.py`](content/attachment_materialize.py.md) | Keeps each user's library of attached PDFs and their extracted markdown and images. |
| [`attachments.py`](content/attachments.py.md)                       | Takes chat uploads and references to files and project PDFs, and gives their text for the model. |
| [`c4_service.py`](content/c4_service.py.md)                         | Client for the local diagram service (`src/c4`), which parses, lays out and edits LikeC4 architecture sources. |
| [`canvas_store.py`](content/canvas_store.py.md)                     | Stores canvases that several pages edit at once: applies their mutations and keeps the log others catch up from. |
| [`chat_store.py`](content/chat_store.py.md)                         | Stores a user's saved chats and does every read, save, listing, search, branch, merge and delete of them. |
| [`document_library.py`](content/document_library.py.md)             | What the API says about a document by its path alone, and which stored document a path names. |
| [`document_service.py`](content/document_service.py.md)             | Creates, writes, moves and renames notes and project documents while keeping every reference to them in step. |
| [`extract_queue.py`](content/extract_queue.py.md)                   | Background queue that extracts attached PDFs to markdown with MinerU, one at a time. |
| [`mineru.py`](content/mineru.py.md)                                 | Extracts one PDF to markdown and images with MinerU, on this machine or on the server `MINERU_SERVER_URL` names. |
| [`project_rename.py`](content/project_rename.py.md)                 | Rewrites every stored reference in one transaction when a project is renamed or a document moves. |
| [`project_store.py`](content/project_store.py.md)                   | Reads and changes the project catalog and each project's state: cards, chat tabs, referenced files, rename, delete. |
| [`pyproject.toml`](content/pyproject.toml.md)                       | ? |
| [`references.py`](content/references.py.md)                         | Deletes derived data such as library PDFs, annotation canvases and uploads once no stored item uses them. |
| [`sandbox_store.py`](content/sandbox_store.py.md)                   | Reads and deletes the records older chats have of sandbox runs, to know which stored files they use. |
| [`share_links.py`](content/share_links.py.md)                       | Share links: a revocable secret granting one stored resource of its owner to whoever holds it. |
| [`workbench.py`](content/workbench.py.md)                           | Defines where workbench documents lie on disk and which file endings the workbench edits. |
| [`workbench_links.py`](content/workbench_links.py.md)               | Remembers which agent threads belong to each workbench file or LaTeX project folder of a user. |

## Imports from

- [`src/`](../../src.md)
- [`src/lib/foundation/`](foundation.md)
- [`src/lib/host_files/`](host_files.md)
- [`src/lib/storage/`](storage.md)

## Imported by

- [`factory/`](../../factory.md)
- [`scripts/`](../../scripts.md)
- [`src/backend/`](../backend.md)
- [`src/backend/routes/`](../backend/routes.md)
- [`src/lib/assistant/`](assistant.md)
- [`src/lib/threads/`](threads.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProjectStore`](content/project_store.py.md#interface-ProjectStore) | class | ×9 | ×33 | Reads and changes one user's projects. A change made while another device writes is applied to what that device stored. | `src/lib/content/project_store.py:91-455` |
| [`ArchitectureStore`](content/architecture_workspace.py.md#interface-ArchitectureStore) | class | ×4 | ×11 | The architecture workspace at one location of *files*. | `src/lib/content/architecture_workspace.py:154-241` |
| [`ChatStore`](content/chat_store.py.md#interface-ChatStore) | class | ×4 | ×17 | The chats of one user, addressed by their file name below the chat root. | `src/lib/content/chat_store.py:83-571` |
| [`References`](content/references.py.md#interface-References) | class | ×4 | ×7 | One user's references, and the release of derived data nothing uses any more. | `src/lib/content/references.py:274-480` |
| [`ArchitectureError`](content/architecture_workspace.py.md#interface-ArchitectureError) | class | ×3 | ×3 | A request the workspace cannot honour. | `src/lib/content/architecture_workspace.py:45-46` |
| [`CanvasMutationStore`](content/canvas_store.py.md#interface-CanvasMutationStore) | class | ×3 | ×9 | One user's canvases. | `src/lib/content/canvas_store.py:263-347` |
| [`Relocate`](content/document_service.py.md#interface-Relocate) | constant | ×3 | ×5 |  | `src/lib/content/document_service.py:44` |
| [`sync_pdf`](content/attachments.py.md#interface-sync_pdf) | function | ×3 | ×4 | Store a PDF in the library and return its markdown, or None and its extraction is queued. | `src/lib/content/attachments.py:81-87` |
| [`ArchitectureNotFound`](content/architecture_workspace.py.md#interface-ArchitectureNotFound) | class | ×2 | ×2 | The project has no architecture workspace yet. | `src/lib/content/architecture_workspace.py:49-50` |
| [`AttachResult`](content/attachments.py.md#interface-AttachResult) | class | ×2 | ×6 |  | `src/lib/content/attachments.py:40-50` |
| [`CanvasBatch`](content/canvas_store.py.md#interface-CanvasBatch) | class | ×2 | ×5 |  | `src/lib/content/canvas_store.py:80-90` |
| [`DocumentNameConflict`](content/document_service.py.md#interface-DocumentNameConflict) | class | ×2 | ×2 | Another document already has the destination name. | `src/lib/content/document_service.py:51-52` |
| [`DocumentNotFound`](content/document_service.py.md#interface-DocumentNotFound) | class | ×2 | ×3 | The document is unknown, outside the scope it was named in, or not stored. | `src/lib/content/document_service.py:47-48` |
| [`InvalidCanvasSnapshot`](content/canvas_store.py.md#interface-InvalidCanvasSnapshot) | class | ×2 | ×2 | The stored content is not a canvas this version can read. | `src/lib/content/canvas_store.py:51-52` |
| [`PostgresProjectRenamer`](content/project_rename.py.md#interface-PostgresProjectRenamer) | class | ×2 | ×3 | Renames projects of one user. | `src/lib/content/project_rename.py:235-314` |
| [`Released`](content/references.py.md#interface-Released) | class | ×2 | ×3 | What a delete let go of, for `References.release` once the delete committed. | `src/lib/content/references.py:166-185` |
| [`ShareLinks`](content/share_links.py.md#interface-ShareLinks) | class | ×2 | ×5 | The owner's side: create, inspect and revoke the links of their own resources. | `src/lib/content/share_links.py:94-131` |
| [`UnsupportedPath`](content/workbench.py.md#interface-UnsupportedPath) | class | ×2 | ×5 | The workbench does not work on what the path names. The message is fit for the user. | `src/lib/content/workbench.py:27-28` |
| [`document_folder`](content/workbench.py.md#interface-document_folder) | function | ×2 | ×4 | The folder of document *stem* of project *slug*, ValueError when either cannot name a folder. | `src/lib/content/workbench.py:48-50` |
| [`is_project_document`](content/references.py.md#interface-is_project_document) | function | ×2 | ×2 |  | `src/lib/content/references.py:138-140` |
| [`kind_of`](content/attachments.py.md#interface-kind_of) | function | ×2 | ×5 | The kind of an attachment by its *mime* and suffix. An image is only known by its *mime*. | `src/lib/content/attachments.py:69-78` |
| [`require_kind`](content/workbench.py.md#interface-require_kind) | function | ×2 | ×2 |  | `src/lib/content/workbench.py:36-40` |
| [`under`](content/document_service.py.md#interface-under) | function | ×2 | ×3 | Whether *key* is *prefix* itself or lies below it. | `src/lib/content/document_service.py:63-65` |
| [`Access`](content/share_links.py.md#interface-Access) | constant | ×1 | ×3 |  | `src/lib/content/share_links.py:29` |
| [`C4Model`](content/c4_service.py.md#interface-C4Model) | class | ×1 | ×2 | The model as the UI draws it; all but its parse errors passes through to the browser as is. | `src/lib/content/c4_service.py:35-40` |
| [`C4ServiceUnavailable`](content/c4_service.py.md#interface-C4ServiceUnavailable) | class | ×1 | ×1 | The C4 service is not running or failed internally. | `src/lib/content/c4_service.py:23-24` |
| [`CanvasMutation`](content/canvas_store.py.md#interface-CanvasMutation) | class | ×1 | ×1 |  | `src/lib/content/canvas_store.py:60-76` |
| [`CanvasNotFound`](content/canvas_store.py.md#interface-CanvasNotFound) | class | ×1 | ×1 | The user has no canvas under this key. | `src/lib/content/canvas_store.py:47-48` |
| [`Change`](content/architecture_service.py.md#interface-Change) | class | ×1 | ×5 | What to change in the sources: first *edit* rewrites their texts, then *ops* apply. | `src/lib/content/architecture_service.py:20-30` |
| [`ChatUploads`](content/attachments.py.md#interface-ChatUploads) | class | ×1 | ×3 | The files uploaded into one chat. A filename that leaves the chat's folder raises `InvalidStorageKey`. | `src/lib/content/attachments.py:132-243` |
| [`DocumentScope`](content/document_service.py.md#interface-DocumentScope) | class | ×1 | ×6 | The notes (empty slug) or the documents of one project. | `src/lib/content/document_service.py:69-122` |
| [`Entity`](content/canvas_store.py.md#interface-Entity) | constant | ×1 | ×1 |  | `src/lib/content/canvas_store.py:27` |
| [`InvalidCanvasMutation`](content/canvas_store.py.md#interface-InvalidCanvasMutation) | class | ×1 | ×1 | A mutation whose id and value do not fit its kind. | `src/lib/content/canvas_store.py:55-56` |
| [`InvalidDocumentName`](content/document_service.py.md#interface-InvalidDocumentName) | class | ×1 | ×1 | A rename target without a usable file name. | `src/lib/content/document_service.py:59-60` |
| [`Kind`](content/share_links.py.md#interface-Kind) | constant | ×1 | ×4 |  | `src/lib/content/share_links.py:28` |
| [`Kind`](content/workbench.py.md#interface-Kind) | constant | ×1 | ×5 |  | `src/lib/content/workbench.py:17` |
| [`Link`](content/workbench_links.py.md#interface-Link) | class | ×1 | ×2 | The threads of one file: the active one (None: a new one starts), all in the order they were linked, and in `moved`… | `src/lib/content/workbench_links.py:27-49` |
| [`MutationKind`](content/canvas_store.py.md#interface-MutationKind) | constant | ×1 | ×1 |  | `src/lib/content/canvas_store.py:28` |
| [`NEW_DOCUMENT_SUFFIXES`](content/workbench.py.md#interface-NEW_DOCUMENT_SUFFIXES) | constant | ×1 | ×1 |  | `src/lib/content/workbench.py:22` |
| [`ParentDiverged`](content/chat_store.py.md#interface-ParentDiverged) | class | ×1 | ×1 | The parent chat gained pairs after the branch point, so a merge would interleave histories. | `src/lib/content/chat_store.py:32-33` |
| [`PostgresKeyRelocator`](content/project_rename.py.md#interface-PostgresKeyRelocator) | class | ×1 | ×1 | Moves single documents of one user together with every stored reference to them. | `src/lib/content/project_rename.py:317-372` |
| [`ProjectNotFound`](content/document_service.py.md#interface-ProjectNotFound) | class | ×1 | ×1 | A project scope names a project the catalog does not have. | `src/lib/content/document_service.py:55-56` |
| [`SHARE_LINK`](content/share_links.py.md#interface-SHARE_LINK) | constant | ×1 | ×1 |  | `src/lib/content/share_links.py:33` |
| [`SandboxStore`](content/sandbox_store.py.md#interface-SandboxStore) | class | ×1 | ×2 |  | `src/lib/content/sandbox_store.py:59-105` |
| [`ShareGrant`](content/share_links.py.md#interface-ShareGrant) | class | ×1 | ×10 | What a live secret grants: its owner's resource, acted on with the owner's authority. | `src/lib/content/share_links.py:82-86` |
| [`ShareTarget`](content/share_links.py.md#interface-ShareTarget) | class | ×1 | ×2 | One shareable resource of a user: a document key or an asset path. | `src/lib/content/share_links.py:62-78` |
| [`ShareTargetNotFound`](content/share_links.py.md#interface-ShareTargetNotFound) | class | ×1 | ×1 | The owner has no such resource to share. | `src/lib/content/share_links.py:36-37` |
| [`Snapshot`](content/architecture_workspace.py.md#interface-Snapshot) | class | ×1 | ×1 | Workspace contents plus the revisions a commit must still match. | `src/lib/content/architecture_workspace.py:61-69` |
| [`ThreadLinks`](content/workbench_links.py.md#interface-ThreadLinks) | class | ×1 | ×2 | One user's thread links. Changes of other writers are kept. | `src/lib/content/workbench_links.py:52-150` |
| [`View`](content/share_links.py.md#interface-View) | constant | ×1 | ×1 |  | `src/lib/content/share_links.py:30` |
| [`_is_chat_key`](content/chat_store.py.md#interface-_is_chat_key) | function | ×1 | ×1 |  | `src/lib/content/chat_store.py:586-587` |
| [`_tree_meta`](content/chat_store.py.md#interface-_tree_meta) | function | ×1 | ×1 | A chat's place in the branch tree, title and used files, stored beside it. None when *raw* is no chat. | `src/lib/content/chat_store.py:688-708` |
| [`annotation_canvas`](content/references.py.md#interface-annotation_canvas) | function | ×1 | ×1 | Key of the annotation canvas of the PDF with *sha256*, created on first use. It stays while the file *host* has that… | `src/lib/content/references.py:148-162` |
| [`attach_host_file`](content/attachments.py.md#interface-attach_host_file) | function | ×1 | ×1 | A mounted *file* as a live reference: a PDF with its markdown if extracted, anything else with its text if UTF-8. | `src/lib/content/attachments.py:99-106` |
| [`attach_library_pdf`](content/attachments.py.md#interface-attach_library_pdf) | function | ×1 | ×1 | The library PDF at *path* (`PDFs/&lt;name>`, as older chats name it). Raises `StorageNotFoundError` when it is gone. | `src/lib/content/attachments.py:116-125` |
| [`attach_project_pdf`](content/attachments.py.md#interface-attach_project_pdf) | function | ×1 | ×1 | The project PDF *key*, whose bytes are *content*, as a live reference with its markdown if extracted. | `src/lib/content/attachments.py:109-113` |
| [`cached_markdown`](content/attachment_materialize.py.md#interface-cached_markdown) | function | ×1 | ×1 | The markdown of the PDF *name*, None when it is not extracted yet. | `src/lib/content/attachment_materialize.py:172-177` |
| [`canonical_snapshot`](content/canvas_store.py.md#interface-canonical_snapshot) | function | ×1 | ×1 | The canvas in *content*, older shapes upgraded and every entity with an id; blank content is an empty canvas. | `src/lib/content/canvas_store.py:128-164` |
| [`canvas_meta`](content/references.py.md#interface-canvas_meta) | function | ×1 | ×1 | The meta stored beside a canvas. | `src/lib/content/references.py:86-88` |
| [`document_meta`](content/document_library.py.md#interface-document_meta) | function | ×1 | ×2 | Path, name and MIME type of the document at the storage key or absolute *path*. | `src/lib/content/document_library.py:10-13` |
| [`extraction_lock`](content/attachment_materialize.py.md#interface-extraction_lock) | function | ×1 | ×1 | The lock to hold from checking the library PDF *name* until its extraction is stored or dropped. Not reentrant. | `src/lib/content/attachment_materialize.py:66-68` |
| [`find_grant`](content/share_links.py.md#interface-find_grant) | function | ×1 | ×2 | What a live secret grants, None for an unknown, rotated or revoked one. | `src/lib/content/share_links.py:134-147` |
| [`is_canvas_key`](content/canvas_store.py.md#interface-is_canvas_key) | function | ×1 | ×3 |  | `src/lib/content/canvas_store.py:104-105` |
| [`kind_directory`](content/workbench.py.md#interface-kind_directory) | function | ×1 | ×3 | The folder of all *kind* documents, also where chats without a folder of their own run. | `src/lib/content/workbench.py:43-45` |
| [`kind_of`](content/workbench.py.md#interface-kind_of) | function | ×1 | ×1 | The kind of *path* by its suffix, None for a file the workbench does not edit. | `src/lib/content/workbench.py:31-33` |
| [`may_move_project_folders`](content/project_store.py.md#interface-may_move_project_folders) | function | ×1 | ×1 | Whether a rename by *user_id* of project *slug* may take the host's folders of that name along. | `src/lib/content/project_store.py:85-88` |
| [`new_folder`](content/workbench.py.md#interface-new_folder) | function | ×1 | ×2 | Create *folder* with its missing parents. When the block raises, what was created goes again with everything inside. | `src/lib/content/workbench.py:54-63` |
| [`normalize_canvas_key`](content/canvas_store.py.md#interface-normalize_canvas_key) | function | ×1 | ×1 | The canonical form of *canvas_key*; raises `CanvasNotFound` for a key that cannot name a canvas. | `src/lib/content/canvas_store.py:93-101` |
| [`project_states`](content/project_store.py.md#interface-project_states) | function | ×1 | ×1 | `(slug, state)` of the projects in *slugs*, across all users but *except_user*. | `src/lib/content/project_store.py:74-82` |
| [`read_text_or_none`](content/attachments.py.md#interface-read_text_or_none) | function | ×1 | ×1 | None when *path* is not UTF-8. | `src/lib/content/attachments.py:61-66` |
| [`require_project`](content/architecture_service.py.md#interface-require_project) | function | ×1 | ×3 |  | `src/lib/content/architecture_service.py:33-37` |
| [`restore_library_image`](content/attachment_materialize.py.md#interface-restore_library_image) | function | ×1 | ×1 | Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy. | `src/lib/content/attachment_materialize.py:117-131` |
| [`split_source_path`](content/architecture_workspace.py.md#interface-split_source_path) | function | ×1 | ×1 | The project and workspace-relative path in `graph/&lt;slug>/&lt;relative>.c4`, None for any other path. | `src/lib/content/architecture_workspace.py:53-57` |
| [`sync_library_pdf`](content/attachment_materialize.py.md#interface-sync_library_pdf) | function | ×1 | ×1 | `replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*. | `src/lib/content/attachment_materialize.py:51-57` |
| [`with_packed_points`](content/canvas_store.py.md#interface-with_packed_points) | function | ×1 | ×1 | A smaller copy of *document* whose strokes hold `packedPoints` in place of `points`. | `src/lib/content/canvas_store.py:368-379` |

**`ProjectStore`** · `src/lib/content/project_store.py:91-455` · class · ×9 files · ×33 uses

```python
class ProjectStore
```

Reads and changes one user's projects. A change made while another device writes is applied to what that device stored.

**`ArchitectureStore`** · `src/lib/content/architecture_workspace.py:154-241` · class · ×4 files · ×11 uses

```python
class ArchitectureStore
```

The architecture workspace at one location of *files*.

**`ChatStore`** · `src/lib/content/chat_store.py:83-571` · class · ×4 files · ×17 uses

```python
class ChatStore
```

The chats of one user, addressed by their file name below the chat root.

**`References`** · `src/lib/content/references.py:274-480` · class · ×4 files · ×7 uses

```python
class References
```

One user's references, and the release of derived data nothing uses any more.

**`ArchitectureError`** · `src/lib/content/architecture_workspace.py:45-46` · class · ×3 files · ×3 uses

```python
class ArchitectureError(ValueError)
```

A request the workspace cannot honour.

**`CanvasMutationStore`** · `src/lib/content/canvas_store.py:263-347` · class · ×3 files · ×9 uses

```python
class CanvasMutationStore
```

One user's canvases.

**`Relocate`** · `src/lib/content/document_service.py:44` · constant · ×3 files · ×5 uses

```python
Relocate
```

**`sync_pdf`** · `src/lib/content/attachments.py:81-87` · function · ×3 files · ×4 uses

```python
def sync_pdf(assets: AssetStore, name: str, content: bytes, on_markdown: OnMarkdown | None = None) -> str | None
```

Store a PDF in the library and return its markdown, or None and its extraction is queued.

*on_markdown* receives the markdown now or after the extraction.

**`ArchitectureNotFound`** · `src/lib/content/architecture_workspace.py:49-50` · class · ×2 files · ×2 uses

```python
class ArchitectureNotFound(ArchitectureError, FileNotFoundError)
```

The project has no architecture workspace yet.

**`AttachResult`** · `src/lib/content/attachments.py:40-50` · class · ×2 files · ×6 uses

```python
class AttachResult(BaseModel)
```

**`CanvasBatch`** · `src/lib/content/canvas_store.py:80-90` · class · ×2 files · ×5 uses

```python
class CanvasBatch
```

**`DocumentNameConflict`** · `src/lib/content/document_service.py:51-52` · class · ×2 files · ×2 uses

```python
class DocumentNameConflict(Exception)
```

Another document already has the destination name.

**`DocumentNotFound`** · `src/lib/content/document_service.py:47-48` · class · ×2 files · ×3 uses

```python
class DocumentNotFound(Exception)
```

The document is unknown, outside the scope it was named in, or not stored.

**`InvalidCanvasSnapshot`** · `src/lib/content/canvas_store.py:51-52` · class · ×2 files · ×2 uses

```python
class InvalidCanvasSnapshot(CanvasError)
```

The stored content is not a canvas this version can read.

**`PostgresProjectRenamer`** · `src/lib/content/project_rename.py:235-314` · class · ×2 files · ×3 uses

```python
class PostgresProjectRenamer
```

Renames projects of one user.

**`Released`** · `src/lib/content/references.py:166-185` · class · ×2 files · ×3 uses

```python
class Released
```

What a delete let go of, for `References.release` once the delete committed.

- `owned`: keys of the deleted item's own data, deleted unless another chat shows them
- `refs`: keys and paths the item referenced, deleted once nothing uses them
- `chats`: the deleted chats as `(chat_id, project slug)`, whose uploads go with them unless another chat shows them
- `uploads`: `upload_id` of what the deleted chats showed
- `sandbox_assets`: SHA-256 of the sandbox files the deleted chats showed, left to `ChatCleanup`

**`ShareLinks`** · `src/lib/content/share_links.py:94-131` · class · ×2 files · ×5 uses

```python
class ShareLinks
```

The owner's side: create, inspect and revoke the links of their own resources.

**`UnsupportedPath`** · `src/lib/content/workbench.py:27-28` · class · ×2 files · ×5 uses

```python
class UnsupportedPath(ValueError)
```

The workbench does not work on what the path names. The message is fit for the user.

**`document_folder`** · `src/lib/content/workbench.py:48-50` · function · ×2 files · ×4 uses

```python
def document_folder(root: Path, kind: Kind, slug: str, stem: str) -> Path
```

The folder of document *stem* of project *slug*, ValueError when either cannot name a folder.

**`is_project_document`** · `src/lib/content/references.py:138-140` · function · ×2 files · ×2 uses

```python
def is_project_document(key: str) -> bool
```

**`kind_of`** · `src/lib/content/attachments.py:69-78` · function · ×2 files · ×5 uses

```python
def kind_of(name: str, mime: str = "") -> AttachmentKind
```

The kind of an attachment by its *mime* and suffix. An image is only known by its *mime*.

**`require_kind`** · `src/lib/content/workbench.py:36-40` · function · ×2 files · ×2 uses

```python
def require_kind(path: str | Path) -> Kind
```

**`under`** · `src/lib/content/document_service.py:63-65` · function · ×2 files · ×3 uses

```python
def under(key: str, prefix: str) -> bool
```

Whether *key* is *prefix* itself or lies below it.

**`Access`** · `src/lib/content/share_links.py:29` · constant · ×1 files · ×3 uses

```python
Access
```

**`C4Model`** · `src/lib/content/c4_service.py:35-40` · class · ×1 files · ×2 uses

```python
class C4Model(BaseModel)
```

The model as the UI draws it; all but its parse errors passes through to the browser as is.

**`C4ServiceUnavailable`** · `src/lib/content/c4_service.py:23-24` · class · ×1 files · ×1 uses

```python
class C4ServiceUnavailable(RuntimeError)
```

The C4 service is not running or failed internally.

**`CanvasMutation`** · `src/lib/content/canvas_store.py:60-76` · class · ×1 files · ×1 uses

```python
class CanvasMutation
```

**`CanvasNotFound`** · `src/lib/content/canvas_store.py:47-48` · class · ×1 files · ×1 uses

```python
class CanvasNotFound(CanvasError)
```

The user has no canvas under this key.

**`Change`** · `src/lib/content/architecture_service.py:20-30` · class · ×1 files · ×5 uses

```python
class Change
```

What to change in the sources: first *edit* rewrites their texts, then *ops* apply.

**`ChatUploads`** · `src/lib/content/attachments.py:132-243` · class · ×1 files · ×3 uses

```python
class ChatUploads
```

The files uploaded into one chat. A filename that leaves the chat's folder raises `InvalidStorageKey`.

**`DocumentScope`** · `src/lib/content/document_service.py:69-122` · class · ×1 files · ×6 uses

```python
class DocumentScope
```

The notes (empty slug) or the documents of one project.

**`Entity`** · `src/lib/content/canvas_store.py:27` · constant · ×1 files · ×1 uses

```python
Entity
```

**`InvalidCanvasMutation`** · `src/lib/content/canvas_store.py:55-56` · class · ×1 files · ×1 uses

```python
class InvalidCanvasMutation(CanvasError)
```

A mutation whose id and value do not fit its kind.

**`InvalidDocumentName`** · `src/lib/content/document_service.py:59-60` · class · ×1 files · ×1 uses

```python
class InvalidDocumentName(ValueError)
```

A rename target without a usable file name.

**`Kind`** · `src/lib/content/share_links.py:28` · constant · ×1 files · ×4 uses

```python
Kind
```

**`Kind`** · `src/lib/content/workbench.py:17` · constant · ×1 files · ×5 uses

```python
Kind
```

**`Link`** · `src/lib/content/workbench_links.py:27-49` · class · ×1 files · ×2 uses

```python
class Link
```

The threads of one file: the active one (None: a new one starts), all in the order they were linked, and in `moved`
those still to be told the file's new path.

**`MutationKind`** · `src/lib/content/canvas_store.py:28` · constant · ×1 files · ×1 uses

```python
MutationKind
```

**`NEW_DOCUMENT_SUFFIXES`** · `src/lib/content/workbench.py:22` · constant · ×1 files · ×1 uses

```python
NEW_DOCUMENT_SUFFIXES: dict[Kind, str]
```

**`ParentDiverged`** · `src/lib/content/chat_store.py:32-33` · class · ×1 files · ×1 uses

```python
class ParentDiverged(ValueError)
```

The parent chat gained pairs after the branch point, so a merge would interleave histories.

**`PostgresKeyRelocator`** · `src/lib/content/project_rename.py:317-372` · class · ×1 files · ×1 uses

```python
class PostgresKeyRelocator
```

Moves single documents of one user together with every stored reference to them.

**`ProjectNotFound`** · `src/lib/content/document_service.py:55-56` · class · ×1 files · ×1 uses

```python
class ProjectNotFound(Exception)
```

A project scope names a project the catalog does not have.

**`SHARE_LINK`** · `src/lib/content/share_links.py:33` · constant · ×1 files · ×1 uses

```python
SHARE_LINK
```

**`SandboxStore`** · `src/lib/content/sandbox_store.py:59-105` · class · ×1 files · ×2 uses

```python
class SandboxStore
```

**`ShareGrant`** · `src/lib/content/share_links.py:82-86` · class · ×1 files · ×10 uses

```python
class ShareGrant
```

What a live secret grants: its owner's resource, acted on with the owner's authority.

**`ShareTarget`** · `src/lib/content/share_links.py:62-78` · class · ×1 files · ×2 uses

```python
class ShareTarget
```

One shareable resource of a user: a document key or an asset path.

**`ShareTargetNotFound`** · `src/lib/content/share_links.py:36-37` · class · ×1 files · ×1 uses

```python
class ShareTargetNotFound(LookupError)
```

The owner has no such resource to share.

**`Snapshot`** · `src/lib/content/architecture_workspace.py:61-69` · class · ×1 files · ×1 uses

```python
class Snapshot
```

Workspace contents plus the revisions a commit must still match.

**`ThreadLinks`** · `src/lib/content/workbench_links.py:52-150` · class · ×1 files · ×2 uses

```python
class ThreadLinks
```

One user's thread links. Changes of other writers are kept.

- Raises `StorageConflictError` when others keep changing the links during a change
- Raises `ValueError` for unreadable stored links and leaves them as they are

**`View`** · `src/lib/content/share_links.py:30` · constant · ×1 files · ×1 uses

```python
View
```

**`_is_chat_key`** · `src/lib/content/chat_store.py:586-587` · function · ×1 files · ×1 uses

```python
def _is_chat_key(key: str) -> bool
```

**`_tree_meta`** · `src/lib/content/chat_store.py:688-708` · function · ×1 files · ×1 uses

```python
def _tree_meta(raw: object) -> Meta | None
```

A chat's place in the branch tree, title and used files, stored beside it. None when *raw* is no chat.

**`annotation_canvas`** · `src/lib/content/references.py:148-162` · function · ×1 files · ×1 uses

```python
def annotation_canvas(docs: DataStore, sha256: str, host: str | None = None) -> str
```

Key of the annotation canvas of the PDF with *sha256*, created on first use. It stays while the file *host* has that hash.

**`attach_host_file`** · `src/lib/content/attachments.py:99-106` · function · ×1 files · ×1 uses

```python
def attach_host_file(assets: AssetStore, file: Path) -> AttachResult
```

A mounted *file* as a live reference: a PDF with its markdown if extracted, anything else with its text if UTF-8.

**`attach_library_pdf`** · `src/lib/content/attachments.py:116-125` · function · ×1 files · ×1 uses

```python
def attach_library_pdf(assets: AssetStore, path: str) -> AttachResult
```

The library PDF at *path* (`PDFs/<name>`, as older chats name it). Raises `StorageNotFoundError` when it is gone.

**`attach_project_pdf`** · `src/lib/content/attachments.py:109-113` · function · ×1 files · ×1 uses

```python
def attach_project_pdf(assets: AssetStore, key: str, content: bytes) -> AttachResult
```

The project PDF *key*, whose bytes are *content*, as a live reference with its markdown if extracted.

**`cached_markdown`** · `src/lib/content/attachment_materialize.py:172-177` · function · ×1 files · ×1 uses

```python
def cached_markdown(assets: AssetStore, name: str) -> str | None
```

The markdown of the PDF *name*, None when it is not extracted yet.

**`canonical_snapshot`** · `src/lib/content/canvas_store.py:128-164` · function · ×1 files · ×1 uses

```python
def canonical_snapshot(content: bytes) -> dict[str, Any]
```

The canvas in *content*, older shapes upgraded and every entity with an id; blank content is an empty canvas.

Unknown top-level fields stay, so a write does not lose what a newer version stored.

**`canvas_meta`** · `src/lib/content/references.py:86-88` · function · ×1 files · ×1 uses

```python
def canvas_meta(document: object) -> Meta
```

The meta stored beside a canvas.

**`document_meta`** · `src/lib/content/document_library.py:10-13` · function · ×1 files · ×2 uses

```python
def document_meta(path: str | Path) -> dict[str, str]
```

Path, name and MIME type of the document at the storage key or absolute *path*.

**`extraction_lock`** · `src/lib/content/attachment_materialize.py:66-68` · function · ×1 files · ×1 uses

```python
def extraction_lock(name: str) -> AbstractContextManager[None]
```

The lock to hold from checking the library PDF *name* until its extraction is stored or dropped. Not reentrant.

**`find_grant`** · `src/lib/content/share_links.py:134-147` · function · ×1 files · ×2 uses

```python
def find_grant(pool: ConnectionPool, secret: str) -> ShareGrant | None
```

What a live secret grants, None for an unknown, rotated or revoked one.

**`is_canvas_key`** · `src/lib/content/canvas_store.py:104-105` · function · ×1 files · ×3 uses

```python
def is_canvas_key(key: str) -> bool
```

**`kind_directory`** · `src/lib/content/workbench.py:43-45` · function · ×1 files · ×3 uses

```python
def kind_directory(root: Path, kind: Kind) -> Path
```

The folder of all *kind* documents, also where chats without a folder of their own run.

**`kind_of`** · `src/lib/content/workbench.py:31-33` · function · ×1 files · ×1 uses

```python
def kind_of(path: str | Path) -> Kind | None
```

The kind of *path* by its suffix, None for a file the workbench does not edit.

**`may_move_project_folders`** · `src/lib/content/project_store.py:85-88` · function · ×1 files · ×1 uses

```python
def may_move_project_folders(pool: ConnectionPool, slug: str, *, user_id: UUID, has_host_access: bool) -> bool
```

Whether a rename by *user_id* of project *slug* may take the host's folders of that name along.

**`new_folder`** · `src/lib/content/workbench.py:54-63` · function · ×1 files · ×2 uses

```python
def new_folder(folder: Path) -> Iterator[Path]
```

Create *folder* with its missing parents. When the block raises, what was created goes again with everything inside.

**`normalize_canvas_key`** · `src/lib/content/canvas_store.py:93-101` · function · ×1 files · ×1 uses

```python
def normalize_canvas_key(canvas_key: str) -> str
```

The canonical form of *canvas_key*; raises `CanvasNotFound` for a key that cannot name a canvas.

**`project_states`** · `src/lib/content/project_store.py:74-82` · function · ×1 files · ×1 uses

```python
def project_states(pool: ConnectionPool, slugs: list[str], *, except_user: UUID | None = None) -> list[tuple[str, dict[str, Any]]]
```

`(slug, state)` of the projects in *slugs*, across all users but *except_user*.

**`read_text_or_none`** · `src/lib/content/attachments.py:61-66` · function · ×1 files · ×1 uses

```python
def read_text_or_none(path: Path) -> str | None
```

None when *path* is not UTF-8.

**`require_project`** · `src/lib/content/architecture_service.py:33-37` · function · ×1 files · ×3 uses

```python
def require_project(projects: ProjectStore, slug: str) -> None
```

**`restore_library_image`** · `src/lib/content/attachment_materialize.py:117-131` · function · ×1 files · ×1 uses

```python
def restore_library_image(assets: AssetStore, logical_path: str) -> Asset | None
```

Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy.

**`split_source_path`** · `src/lib/content/architecture_workspace.py:53-57` · function · ×1 files · ×1 uses

```python
def split_source_path(path: str) -> tuple[str, str] | None
```

The project and workspace-relative path in `graph/<slug>/<relative>.c4`, None for any other path.

**`sync_library_pdf`** · `src/lib/content/attachment_materialize.py:51-57` · function · ×1 files · ×1 uses

```python
def sync_library_pdf(assets: AssetStore, name: str, content: bytes) -> str
```

`replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*.

**`with_packed_points`** · `src/lib/content/canvas_store.py:368-379` · function · ×1 files · ×1 uses

```python
def with_packed_points(document: dict[str, Any]) -> dict[str, Any]
```

A smaller copy of *document* whose strokes hold `packedPoints` in place of `points`.

- `packedPoints` is flat: x and y in hundredths, pressure in thousandths, each as the step from the point before
- A stroke with finer points than that keeps `points`
