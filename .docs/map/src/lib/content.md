# `src/lib/content`

Manages what users create in the app: projects, chats, documents, canvases, diagrams, attachments and share links.

The routes call it to read, write and delete this content, which lies mostly in the database and partly in files on disk. It also extracts the text of PDFs and keeps track of what references what, so that deleting or renaming one item does not leave others broken.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                                | Description |
| ------------------------------------------------------------------- | --- |
| [`__init__.py`](content/__init__.py.md)                             | ? |
| [`architecture_service.py`](content/architecture_service.py.md)     | Validated architecture writes: read the workspace, apply through the C4 service, commit, retry on a lost race. |
| [`architecture_workspace.py`](content/architecture_workspace.py.md) | Reads and saves a project's architecture diagram files, from the database or from a linked repository on disk. |
| [`attachment_materialize.py`](content/attachment_materialize.py.md) | Shared attach/parse core for the documents/files/file_roots routes. |
| [`attachments.py`](content/attachments.py.md)                       | Chat attachments: uploads, parsed to markdown on demand, and mounted files and project PDFs as live references. |
| [`c4_service.py`](content/c4_service.py.md)                         | Client for the loopback LikeC4 service in ``src/c4`` (parsing, layout, surgical edits). |
| [`canvas_store.py`](content/canvas_store.py.md)                     | Transactional authority for collaborative ``.canvas`` mutation batches. |
| [`chat_store.py`](content/chat_store.py.md)                         | Stores a user's saved chats and does every read, save, listing, search, branch, merge and delete of them. |
| [`document_library.py`](content/document_library.py.md)             | Helpers for document metadata and storage keys. |
| [`document_service.py`](content/document_service.py.md)             | Where a stored document lives (the notes collection or one project's documents). |
| [`extract_queue.py`](content/extract_queue.py.md)                   | Background MinerU extraction queue. |
| [`mineru.py`](content/mineru.py.md)                                 | The MinerU PDF extraction engine. |
| [`project_rename.py`](content/project_rename.py.md)                 | Rewrite stored references in one transaction: rename a project, or relocate one stored document to a new key or disk… |
| [`project_store.py`](content/project_store.py.md)                   | Single seam for all project catalog I/O, slug logic, kanban CRUD, and tab management. |
| [`pyproject.toml`](content/pyproject.toml.md)                       | ? |
| [`references.py`](content/references.py.md)                         | What stored items reference, and the cleanup every delete runs to drop derived data nothing references any more. |
| [`sandbox_store.py`](content/sandbox_store.py.md)                   | Stores the JSON records of a chat's sandbox: its runs, workspace manifests and which manifest is current. |
| [`share_links.py`](content/share_links.py.md)                       | Share links: a revocable secret granting one stored resource of its owner to whoever holds it. |
| [`workbench.py`](content/workbench.py.md)                           | Disk layout of workbench documents: one chat directory per kind, one folder per document inside it. |
| [`workbench_links.py`](content/workbench_links.py.md)               | The agent threads linked to each workbench file or LaTeX project folder, one user's in `workbench/chats.json` (G4). |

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
| [`ProjectStore`](content/project_store.py.md#interface-ProjectStore) | class | ×9 | ×33 | Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management. | `src/lib/content/project_store.py:103-482` |
| [`ArchitectureStore`](content/architecture_workspace.py.md#interface-ArchitectureStore) | class | ×4 | ×11 | Reads and commits the workspace rooted at one location of *files*. | `src/lib/content/architecture_workspace.py:164-258` |
| [`ChatStore`](content/chat_store.py.md#interface-ChatStore) | class | ×4 | ×17 | Owns all chat-file reads, writes, deletes, branching, merging, and indexing. | `src/lib/content/chat_store.py:93-611` |
| [`References`](content/references.py.md#interface-References) | class | ×4 | ×7 | One user's references, and the release of derived data nothing uses any more. | `src/lib/content/references.py:299-510` |
| [`ArchitectureError`](content/architecture_workspace.py.md#interface-ArchitectureError) | class | ×3 | ×3 | A request the workspace cannot honour. | `src/lib/content/architecture_workspace.py:50-51` |
| [`CanvasMutationStore`](content/canvas_store.py.md#interface-CanvasMutationStore) | class | ×3 | ×9 | Serialize one user's canvas mutations and materialize them atomically. | `src/lib/content/canvas_store.py:274-361` |
| [`Relocate`](content/document_service.py.md#interface-Relocate) | constant | ×3 | ×5 |  | `src/lib/content/document_service.py:46` |
| [`sync_pdf`](content/attachments.py.md#interface-sync_pdf) | function | ×3 | ×4 | Sync a PDF into the shared library and queue its extraction, returning the parsed markdown when already cached. | `src/lib/content/attachments.py:79-85` |
| [`ArchitectureNotFound`](content/architecture_workspace.py.md#interface-ArchitectureNotFound) | class | ×2 | ×2 | The project has no architecture workspace yet. | `src/lib/content/architecture_workspace.py:54-55` |
| [`AttachResult`](content/attachments.py.md#interface-AttachResult) | class | ×2 | ×6 |  | `src/lib/content/attachments.py:38-48` |
| [`CanvasBatch`](content/canvas_store.py.md#interface-CanvasBatch) | class | ×2 | ×5 |  | `src/lib/content/canvas_store.py:86-96` |
| [`DocumentNameConflict`](content/document_service.py.md#interface-DocumentNameConflict) | class | ×2 | ×2 | Another document already has the destination name. | `src/lib/content/document_service.py:57-58` |
| [`DocumentNotFound`](content/document_service.py.md#interface-DocumentNotFound) | class | ×2 | ×3 | The document is unknown, outside the scope it was named in, or not stored. | `src/lib/content/document_service.py:53-54` |
| [`InvalidCanvasSnapshot`](content/canvas_store.py.md#interface-InvalidCanvasSnapshot) | class | ×2 | ×2 | A stored canvas cannot be safely materialized as a mutation target. | `src/lib/content/canvas_store.py:57-58` |
| [`PostgresProjectRenamer`](content/project_rename.py.md#interface-PostgresProjectRenamer) | class | ×2 | ×3 | Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations. | `src/lib/content/project_rename.py:255-340` |
| [`Released`](content/references.py.md#interface-Released) | class | ×2 | ×3 | What a delete let go of, cleaned up by `References.release` once the delete committed. | `src/lib/content/references.py:185-205` |
| [`ShareLinks`](content/share_links.py.md#interface-ShareLinks) | class | ×2 | ×5 | The owner's side: create, inspect and revoke the links of their own resources. | `src/lib/content/share_links.py:96-131` |
| [`UnsupportedPath`](content/workbench.py.md#interface-UnsupportedPath) | class | ×2 | ×5 | The workbench does not work on what the path names, the message says why. | `src/lib/content/workbench.py:31-32` |
| [`document_folder`](content/workbench.py.md#interface-document_folder) | function | ×2 | ×4 | The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control… | `src/lib/content/workbench.py:58-60` |
| [`is_project_document`](content/references.py.md#interface-is_project_document) | function | ×2 | ×2 |  | `src/lib/content/references.py:157-159` |
| [`kind_of`](content/attachments.py.md#interface-kind_of) | function | ×2 | ×5 | What an attachment is, by *mime* when given, else by the suffix of *name* alone. | `src/lib/content/attachments.py:67-76` |
| [`require_kind`](content/workbench.py.md#interface-require_kind) | function | ×2 | ×2 | `kind_of` *path*, `UnsupportedPath` for a file the workbench does not edit. | `src/lib/content/workbench.py:40-45` |
| [`under`](content/document_service.py.md#interface-under) | function | ×2 | ×3 | Whether *key* is *prefix* itself or lies below it. | `src/lib/content/document_service.py:69-71` |
| [`Access`](content/share_links.py.md#interface-Access) | constant | ×1 | ×3 |  | `src/lib/content/share_links.py:34` |
| [`C4Model`](content/c4_service.py.md#interface-C4Model) | class | ×1 | ×2 | The model as the UI draws it; only its parse errors are read here, the rest passes through to the browser as is. | `src/lib/content/c4_service.py:35-40` |
| [`C4ServiceUnavailable`](content/c4_service.py.md#interface-C4ServiceUnavailable) | class | ×1 | ×1 | The C4 service is not running or failed internally. | `src/lib/content/c4_service.py:23-24` |
| [`CanvasMutation`](content/canvas_store.py.md#interface-CanvasMutation) | class | ×1 | ×1 |  | `src/lib/content/canvas_store.py:66-82` |
| [`CanvasNotFound`](content/canvas_store.py.md#interface-CanvasNotFound) | class | ×1 | ×1 | The authenticated user does not own the requested canvas snapshot. | `src/lib/content/canvas_store.py:53-54` |
| [`Change`](content/architecture_service.py.md#interface-Change) | class | ×1 | ×5 | Operations over the workspace sources, or over ``edit(sources)`` (hand edits, deletions). | `src/lib/content/architecture_service.py:27-40` |
| [`ChatUploads`](content/attachments.py.md#interface-ChatUploads) | class | ×1 | ×3 | The files uploaded into one chat. A filename that would escape the chat's prefix raises InvalidStorageKey. | `src/lib/content/attachments.py:131-253` |
| [`DocumentScope`](content/document_service.py.md#interface-DocumentScope) | class | ×1 | ×6 | The notes collection (empty slug) or one project's documents: where its files are stored and how they are referenced. | `src/lib/content/document_service.py:75-135` |
| [`Entity`](content/canvas_store.py.md#interface-Entity) | constant | ×1 | ×1 |  | `src/lib/content/canvas_store.py:37` |
| [`InvalidCanvasMutation`](content/canvas_store.py.md#interface-InvalidCanvasMutation) | class | ×1 | ×1 | A mutation would violate the canvas's ID-keyed entity invariant. | `src/lib/content/canvas_store.py:61-62` |
| [`InvalidDocumentName`](content/document_service.py.md#interface-InvalidDocumentName) | class | ×1 | ×1 | A rename target without a usable file name. | `src/lib/content/document_service.py:65-66` |
| [`Kind`](content/share_links.py.md#interface-Kind) | constant | ×1 | ×4 |  | `src/lib/content/share_links.py:33` |
| [`Kind`](content/workbench.py.md#interface-Kind) | constant | ×1 | ×5 |  | `src/lib/content/workbench.py:23` |
| [`Link`](content/workbench_links.py.md#interface-Link) | class | ×1 | ×2 | The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path. | `src/lib/content/workbench_links.py:40-62` |
| [`MutationKind`](content/canvas_store.py.md#interface-MutationKind) | constant | ×1 | ×1 |  | `src/lib/content/canvas_store.py:38` |
| [`ParentDiverged`](content/chat_store.py.md#interface-ParentDiverged) | class | ×1 | ×1 | The parent chat gained pairs after the branch point, so a merge would interleave histories. | `src/lib/content/chat_store.py:39-40` |
| [`PostgresKeyRelocator`](content/project_rename.py.md#interface-PostgresKeyRelocator) | class | ×1 | ×1 | Relocates stored documents of one user, rewriting every reference to them in a single Postgres transaction. | `src/lib/content/project_rename.py:343-402` |
| [`ProjectExists`](content/project_store.py.md#interface-ProjectExists) | class | ×1 | ×1 | A new project's directory is already taken. | `src/lib/content/project_store.py:30-31` |
| [`ProjectNotFound`](content/document_service.py.md#interface-ProjectNotFound) | class | ×1 | ×1 | A project scope names a project the catalog does not have. | `src/lib/content/document_service.py:61-62` |
| [`RunRecord`](content/sandbox_store.py.md#interface-RunRecord) | class | ×1 | ×3 |  | `src/lib/content/sandbox_store.py:41-47` |
| [`SandboxStore`](content/sandbox_store.py.md#interface-SandboxStore) | class | ×1 | ×5 |  | `src/lib/content/sandbox_store.py:86-173` |
| [`SessionLinks`](content/workbench_links.py.md#interface-SessionLinks) | class | ×1 | ×2 | One user's thread links (`WORKBENCH_CHATS`). | `src/lib/content/workbench_links.py:65-167` |
| [`ShareGrant`](content/share_links.py.md#interface-ShareGrant) | class | ×1 | ×10 | What a live secret grants: its owner's resource, acted on with the owner's authority. | `src/lib/content/share_links.py:84-88` |
| [`ShareTarget`](content/share_links.py.md#interface-ShareTarget) | class | ×1 | ×2 | One shareable resource of a user: a document key or an asset path. | `src/lib/content/share_links.py:64-80` |
| [`ShareTargetNotFound`](content/share_links.py.md#interface-ShareTargetNotFound) | class | ×1 | ×1 | The owner has no such resource to share. | `src/lib/content/share_links.py:38-39` |
| [`Snapshot`](content/architecture_workspace.py.md#interface-Snapshot) | class | ×1 | ×1 | Workspace contents plus the revisions a commit must still match. | `src/lib/content/architecture_workspace.py:66-74` |
| [`View`](content/share_links.py.md#interface-View) | constant | ×1 | ×1 |  | `src/lib/content/share_links.py:35` |
| [`_is_chat_key`](content/chat_store.py.md#interface-_is_chat_key) | function | ×1 | ×1 | Whether the file at storage *key* is a chat. | `src/lib/content/chat_store.py:619-621` |
| [`_tree_meta`](content/chat_store.py.md#interface-_tree_meta) | function | ×1 | ×1 | Tree fields, title and what the messages of a parsed chat use, stored beside it. None when *raw* is no chat. | `src/lib/content/chat_store.py:708-728` |
| [`annotation_canvas`](content/references.py.md#interface-annotation_canvas) | function | ×1 | ×1 | The annotation canvas key of the PDF with *sha256*, created empty on first use, recording the *host* file opened with… | `src/lib/content/references.py:167-181` |
| [`attach_host_file`](content/attachments.py.md#interface-attach_host_file) | function | ×1 | ×1 | A mounted *file* as a live reference: a PDF with its cached markdown, anything else with its UTF-8 text. | `src/lib/content/attachments.py:97-104` |
| [`attach_library_pdf`](content/attachments.py.md#interface-attach_library_pdf) | function | ×1 | ×1 | A library PDF key (`PDFs/&lt;name>`, what older chats stored) with its cached markdown. Raises StorageNotFoundError. | `src/lib/content/attachments.py:114-123` |
| [`attach_project_pdf`](content/attachments.py.md#interface-attach_project_pdf) | function | ×1 | ×1 | The stored project PDF *key* with its cached markdown, its bytes *content* first synced into the shared library. | `src/lib/content/attachments.py:107-111` |
| [`canonical_snapshot`](content/canvas_store.py.md#interface-canonical_snapshot) | function | ×1 | ×1 | Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else. | `src/lib/content/canvas_store.py:135-173` |
| [`canvas_meta`](content/references.py.md#interface-canvas_meta) | function | ×1 | ×1 | The meta stored beside a canvas: its references. | `src/lib/content/references.py:105-107` |
| [`document_meta`](content/document_library.py.md#interface-document_meta) | function | ×1 | ×2 | Describe a document for the API: path (logical key, or absolute for a FileRoots reference), name, MIME. | `src/lib/content/document_library.py:19-22` |
| [`find_grant`](content/share_links.py.md#interface-find_grant) | function | ×1 | ×2 | What a live secret grants, None for an unknown, rotated or revoked one. | `src/lib/content/share_links.py:134-147` |
| [`is_canvas_key`](content/canvas_store.py.md#interface-is_canvas_key) | function | ×1 | ×3 |  | `src/lib/content/canvas_store.py:110-111` |
| [`kind_directory`](content/workbench.py.md#interface-kind_directory) | function | ×1 | ×3 | The folder of every *kind* document, where their chats run unless they have a project folder of their own. | `src/lib/content/workbench.py:53-55` |
| [`kind_of`](content/workbench.py.md#interface-kind_of) | function | ×1 | ×1 | The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit. | `src/lib/content/workbench.py:35-37` |
| [`may_move_project_folders`](content/project_store.py.md#interface-may_move_project_folders) | function | ×1 | ×1 | Whether a rename by *user_id* of project *slug* may take the host's folders of that name along. | `src/lib/content/project_store.py:94-100` |
| [`new_folder`](content/workbench.py.md#interface-new_folder) | function | ×1 | ×2 | Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with… | `src/lib/content/workbench.py:64-74` |
| [`normalize_canvas_key`](content/canvas_store.py.md#interface-normalize_canvas_key) | function | ×1 | ×1 | Return a logical canvas key, rejecting paths outside document storage. | `src/lib/content/canvas_store.py:99-107` |
| [`project_states`](content/project_store.py.md#interface-project_states) | function | ×1 | ×1 | `(slug, state)` of the projects in *slugs*, of every user but *except_user*: for callers that know a folder, not its… | `src/lib/content/project_store.py:83-91` |
| [`read_text_or_none`](content/attachments.py.md#interface-read_text_or_none) | function | ×1 | ×1 | The UTF-8 text of *path* (universal newlines), `None` when it is not valid UTF-8. | `src/lib/content/attachments.py:59-64` |
| [`require_project`](content/architecture_service.py.md#interface-require_project) | function | ×1 | ×3 | Raise ``ArchitectureNotFound`` unless *slug* is one of the user's projects. | `src/lib/content/architecture_service.py:43-48` |
| [`restore_library_image`](content/attachment_materialize.py.md#interface-restore_library_image) | function | ×1 | ×1 | Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy. | `src/lib/content/attachment_materialize.py:100-117` |
| [`split_source_path`](content/architecture_workspace.py.md#interface-split_source_path) | function | ×1 | ×1 | ``("shop", "backend/api.c4")`` for the logical path ``graph/shop/backend/api.c4``, else None. | `src/lib/content/architecture_workspace.py:58-62` |
| [`suffix_of`](content/workbench.py.md#interface-suffix_of) | function | ×1 | ×2 | The file suffix of a new document of *kind*. | `src/lib/content/workbench.py:48-50` |
| [`sync_library_pdf`](content/attachment_materialize.py.md#interface-sync_library_pdf) | function | ×1 | ×1 | `replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*. | `src/lib/content/attachment_materialize.py:58-63` |
| [`with_packed_points`](content/canvas_store.py.md#interface-with_packed_points) | function | ×1 | ×1 | A copy of the canonical *document* for the wire whose strokes hold `packedPoints` in place of `points`. | `src/lib/content/canvas_store.py:382-393` |

**`ProjectStore`** · `src/lib/content/project_store.py:103-482` · class · ×9 files · ×33 uses

```python
class ProjectStore
```

Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management.

**`ArchitectureStore`** · `src/lib/content/architecture_workspace.py:164-258` · class · ×4 files · ×11 uses

```python
class ArchitectureStore
```

Reads and commits the workspace rooted at one location of *files*.

**`ChatStore`** · `src/lib/content/chat_store.py:93-611` · class · ×4 files · ×17 uses

```python
class ChatStore
```

Owns all chat-file reads, writes, deletes, branching, merging, and indexing.

**`References`** · `src/lib/content/references.py:299-510` · class · ×4 files · ×7 uses

```python
class References
```

One user's references, and the release of derived data nothing uses any more.

**`ArchitectureError`** · `src/lib/content/architecture_workspace.py:50-51` · class · ×3 files · ×3 uses

```python
class ArchitectureError(ValueError)
```

A request the workspace cannot honour.

**`CanvasMutationStore`** · `src/lib/content/canvas_store.py:274-361` · class · ×3 files · ×9 uses

```python
class CanvasMutationStore
```

Serialize one user's canvas mutations and materialize them atomically.

**`Relocate`** · `src/lib/content/document_service.py:46` · constant · ×3 files · ×5 uses

```python
Relocate
```

**`sync_pdf`** · `src/lib/content/attachments.py:79-85` · function · ×3 files · ×4 uses

```python
def sync_pdf(assets: AssetStore, name: str, content: bytes, on_markdown: OnMarkdown | None = None) -> str | None
```

Sync a PDF into the shared library and queue its extraction, returning the parsed markdown when already cached.

*on_markdown* receives the markdown once it is cached, see `materialize`.

**`ArchitectureNotFound`** · `src/lib/content/architecture_workspace.py:54-55` · class · ×2 files · ×2 uses

```python
class ArchitectureNotFound(ArchitectureError, FileNotFoundError)
```

The project has no architecture workspace yet.

**`AttachResult`** · `src/lib/content/attachments.py:38-48` · class · ×2 files · ×6 uses

```python
class AttachResult(BaseModel)
```

**`CanvasBatch`** · `src/lib/content/canvas_store.py:86-96` · class · ×2 files · ×5 uses

```python
class CanvasBatch
```

**`DocumentNameConflict`** · `src/lib/content/document_service.py:57-58` · class · ×2 files · ×2 uses

```python
class DocumentNameConflict(Exception)
```

Another document already has the destination name.

**`DocumentNotFound`** · `src/lib/content/document_service.py:53-54` · class · ×2 files · ×3 uses

```python
class DocumentNotFound(Exception)
```

The document is unknown, outside the scope it was named in, or not stored.

**`InvalidCanvasSnapshot`** · `src/lib/content/canvas_store.py:57-58` · class · ×2 files · ×2 uses

```python
class InvalidCanvasSnapshot(CanvasError)
```

A stored canvas cannot be safely materialized as a mutation target.

**`PostgresProjectRenamer`** · `src/lib/content/project_rename.py:255-340` · class · ×2 files · ×3 uses

```python
class PostgresProjectRenamer
```

Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations.

Workbench folders under `config.WORKBENCH` that may move with the project do so first and move back when the transaction fails.

**`Released`** · `src/lib/content/references.py:185-205` · class · ×2 files · ×3 uses

```python
class Released
```

What a delete let go of, cleaned up by `References.release` once the delete committed.

- `owned` keys are the deleted item's own data and go, except an upload another chat shows
- `refs` go only once nothing uses them
- `chats` are deleted chats `(chat_id, project slug)`, whose uploads go unless a stored chat shows them
- `uploads` are what the deleted chats showed (`upload_id`), gone once no chat shows them and their own chat is gone too
- `sandbox_assets` are the SHA-256 of the sandbox files the deleted chats showed, released by `ChatCleanup`

**`ShareLinks`** · `src/lib/content/share_links.py:96-131` · class · ×2 files · ×5 uses

```python
class ShareLinks
```

The owner's side: create, inspect and revoke the links of their own resources.

**`UnsupportedPath`** · `src/lib/content/workbench.py:31-32` · class · ×2 files · ×5 uses

```python
class UnsupportedPath(ValueError)
```

The workbench does not work on what the path names, the message says why.

**`document_folder`** · `src/lib/content/workbench.py:58-60` · function · ×2 files · ×4 uses

```python
def document_folder(root: Path, kind: Kind, slug: str, stem: str) -> Path
```

The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control character.

**`is_project_document`** · `src/lib/content/references.py:157-159` · function · ×2 files · ×2 uses

```python
def is_project_document(key: str) -> bool
```

**`kind_of`** · `src/lib/content/attachments.py:67-76` · function · ×2 files · ×5 uses

```python
def kind_of(name: str, mime: str = "") -> AttachmentKind
```

What an attachment is, by *mime* when given, else by the suffix of *name* alone.

**`require_kind`** · `src/lib/content/workbench.py:40-45` · function · ×2 files · ×2 uses

```python
def require_kind(path: str | Path) -> Kind
```

`kind_of` *path*, `UnsupportedPath` for a file the workbench does not edit.

**`under`** · `src/lib/content/document_service.py:69-71` · function · ×2 files · ×3 uses

```python
def under(key: str, prefix: str) -> bool
```

Whether *key* is *prefix* itself or lies below it.

**`Access`** · `src/lib/content/share_links.py:34` · constant · ×1 files · ×3 uses

```python
Access
```

**`C4Model`** · `src/lib/content/c4_service.py:35-40` · class · ×1 files · ×2 uses

```python
class C4Model(BaseModel)
```

The model as the UI draws it; only its parse errors are read here, the rest passes through to the browser as is.

**`C4ServiceUnavailable`** · `src/lib/content/c4_service.py:23-24` · class · ×1 files · ×1 uses

```python
class C4ServiceUnavailable(RuntimeError)
```

The C4 service is not running or failed internally.

**`CanvasMutation`** · `src/lib/content/canvas_store.py:66-82` · class · ×1 files · ×1 uses

```python
class CanvasMutation
```

**`CanvasNotFound`** · `src/lib/content/canvas_store.py:53-54` · class · ×1 files · ×1 uses

```python
class CanvasNotFound(CanvasError)
```

The authenticated user does not own the requested canvas snapshot.

**`Change`** · `src/lib/content/architecture_service.py:27-40` · class · ×1 files · ×5 uses

```python
class Change
```

Operations over the workspace sources, or over ``edit(sources)`` (hand edits, deletions).

New top-level elements go into *file*. With *strict*, any parse error refuses the
change: hand edits must leave a model the diagram can show. Otherwise operations
only refuse errors they introduce. With *prune*, connections, view entries, views and
``extend`` blocks naming an element that ``edit`` removed go with it.

**`ChatUploads`** · `src/lib/content/attachments.py:131-253` · class · ×1 files · ×3 uses

```python
class ChatUploads
```

The files uploaded into one chat. A filename that would escape the chat's prefix raises InvalidStorageKey.

**`DocumentScope`** · `src/lib/content/document_service.py:75-135` · class · ×1 files · ×6 uses

```python
class DocumentScope
```

The notes collection (empty slug) or one project's documents: where its files are stored and how they are referenced.

Notes are referenced by their location alone, a project additionally lists its files in its catalog entry.

**`Entity`** · `src/lib/content/canvas_store.py:37` · constant · ×1 files · ×1 uses

```python
Entity
```

**`InvalidCanvasMutation`** · `src/lib/content/canvas_store.py:61-62` · class · ×1 files · ×1 uses

```python
class InvalidCanvasMutation(CanvasError)
```

A mutation would violate the canvas's ID-keyed entity invariant.

**`InvalidDocumentName`** · `src/lib/content/document_service.py:65-66` · class · ×1 files · ×1 uses

```python
class InvalidDocumentName(ValueError)
```

A rename target without a usable file name.

**`Kind`** · `src/lib/content/share_links.py:33` · constant · ×1 files · ×4 uses

```python
Kind
```

**`Kind`** · `src/lib/content/workbench.py:23` · constant · ×1 files · ×5 uses

```python
Kind
```

**`Link`** · `src/lib/content/workbench_links.py:40-62` · class · ×1 files · ×2 uses

```python
class Link
```

The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path.

**`MutationKind`** · `src/lib/content/canvas_store.py:38` · constant · ×1 files · ×1 uses

```python
MutationKind
```

**`ParentDiverged`** · `src/lib/content/chat_store.py:39-40` · class · ×1 files · ×1 uses

```python
class ParentDiverged(ValueError)
```

The parent chat gained pairs after the branch point, so a merge would interleave histories.

**`PostgresKeyRelocator`** · `src/lib/content/project_rename.py:343-402` · class · ×1 files · ×1 uses

```python
class PostgresKeyRelocator
```

Relocates stored documents of one user, rewriting every reference to them in a single Postgres transaction.

**`ProjectExists`** · `src/lib/content/project_store.py:30-31` · class · ×1 files · ×1 uses

```python
class ProjectExists(ValueError)
```

A new project's directory is already taken.

**`ProjectNotFound`** · `src/lib/content/document_service.py:61-62` · class · ×1 files · ×1 uses

```python
class ProjectNotFound(Exception)
```

A project scope names a project the catalog does not have.

**`RunRecord`** · `src/lib/content/sandbox_store.py:41-47` · class · ×1 files · ×3 uses

```python
class RunRecord
```

**`SandboxStore`** · `src/lib/content/sandbox_store.py:86-173` · class · ×1 files · ×5 uses

```python
class SandboxStore
```

**`SessionLinks`** · `src/lib/content/workbench_links.py:65-167` · class · ×1 files · ×2 uses

```python
class SessionLinks
```

One user's thread links (`WORKBENCH_CHATS`).

Every change rereads the links and retries when another process wrote them meanwhile, raising
`StorageConflictError` only when they keep changing.

**`ShareGrant`** · `src/lib/content/share_links.py:84-88` · class · ×1 files · ×10 uses

```python
class ShareGrant
```

What a live secret grants: its owner's resource, acted on with the owner's authority.

**`ShareTarget`** · `src/lib/content/share_links.py:64-80` · class · ×1 files · ×2 uses

```python
class ShareTarget
```

One shareable resource of a user: a document key or an asset path.

**`ShareTargetNotFound`** · `src/lib/content/share_links.py:38-39` · class · ×1 files · ×1 uses

```python
class ShareTargetNotFound(LookupError)
```

The owner has no such resource to share.

**`Snapshot`** · `src/lib/content/architecture_workspace.py:66-74` · class · ×1 files · ×1 uses

```python
class Snapshot
```

Workspace contents plus the revisions a commit must still match.

**`View`** · `src/lib/content/share_links.py:35` · constant · ×1 files · ×1 uses

```python
View
```

**`_is_chat_key`** · `src/lib/content/chat_store.py:619-621` · function · ×1 files · ×1 uses

```python
def _is_chat_key(key: str) -> bool
```

Whether the file at storage *key* is a chat.

**`_tree_meta`** · `src/lib/content/chat_store.py:708-728` · function · ×1 files · ×1 uses

```python
def _tree_meta(raw: object) -> Meta | None
```

Tree fields, title and what the messages of a parsed chat use, stored beside it. None when *raw* is no chat.

**`annotation_canvas`** · `src/lib/content/references.py:167-181` · function · ×1 files · ×1 uses

```python
def annotation_canvas(docs: DataStore, sha256: str, host: str | None = None) -> str
```

The annotation canvas key of the PDF with *sha256*, created empty on first use, recording the *host* file opened with it.

**`attach_host_file`** · `src/lib/content/attachments.py:97-104` · function · ×1 files · ×1 uses

```python
def attach_host_file(assets: AssetStore, file: Path) -> AttachResult
```

A mounted *file* as a live reference: a PDF with its cached markdown, anything else with its UTF-8 text.

**`attach_library_pdf`** · `src/lib/content/attachments.py:114-123` · function · ×1 files · ×1 uses

```python
def attach_library_pdf(assets: AssetStore, path: str) -> AttachResult
```

A library PDF key (`PDFs/<name>`, what older chats stored) with its cached markdown. Raises StorageNotFoundError.

**`attach_project_pdf`** · `src/lib/content/attachments.py:107-111` · function · ×1 files · ×1 uses

```python
def attach_project_pdf(assets: AssetStore, key: str, content: bytes) -> AttachResult
```

The stored project PDF *key* with its cached markdown, its bytes *content* first synced into the shared library.

**`canonical_snapshot`** · `src/lib/content/canvas_store.py:135-173` · function · ×1 files · ×1 uses

```python
def canonical_snapshot(content: bytes) -> dict[str, Any]
```

Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else.

Top-level fields this version does not know stay, so a write never loses what a newer version stored.

**`canvas_meta`** · `src/lib/content/references.py:105-107` · function · ×1 files · ×1 uses

```python
def canvas_meta(document: object) -> Meta
```

The meta stored beside a canvas: its references.

**`document_meta`** · `src/lib/content/document_library.py:19-22` · function · ×1 files · ×2 uses

```python
def document_meta(path: str | Path) -> dict[str, str]
```

Describe a document for the API: path (logical key, or absolute for a FileRoots reference), name, MIME.

**`find_grant`** · `src/lib/content/share_links.py:134-147` · function · ×1 files · ×2 uses

```python
def find_grant(pool: ConnectionPool, secret: str) -> ShareGrant | None
```

What a live secret grants, None for an unknown, rotated or revoked one.

**`is_canvas_key`** · `src/lib/content/canvas_store.py:110-111` · function · ×1 files · ×3 uses

```python
def is_canvas_key(key: str) -> bool
```

**`kind_directory`** · `src/lib/content/workbench.py:53-55` · function · ×1 files · ×3 uses

```python
def kind_directory(root: Path, kind: Kind) -> Path
```

The folder of every *kind* document, where their chats run unless they have a project folder of their own.

**`kind_of`** · `src/lib/content/workbench.py:35-37` · function · ×1 files · ×1 uses

```python
def kind_of(path: str | Path) -> Kind | None
```

The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit.

**`may_move_project_folders`** · `src/lib/content/project_store.py:94-100` · function · ×1 files · ×1 uses

```python
def may_move_project_folders(pool: ConnectionPool, slug: str, *, user_id: UUID, has_host_access: bool) -> bool
```

Whether a rename by *user_id* of project *slug* may take the host's folders of that name along.

- Such folders (workbench, plugins) are one per host and named by slug, which is unique per user only
- Only a login with host access moves them, and never from under another user's project of that name

**`new_folder`** · `src/lib/content/workbench.py:64-74` · function · ×1 files · ×2 uses

```python
def new_folder(folder: Path) -> Iterator[Path]
```

Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with
everything inside, a folder that existed before never is.

**`normalize_canvas_key`** · `src/lib/content/canvas_store.py:99-107` · function · ×1 files · ×1 uses

```python
def normalize_canvas_key(canvas_key: str) -> str
```

Return a logical canvas key, rejecting paths outside document storage.

**`project_states`** · `src/lib/content/project_store.py:83-91` · function · ×1 files · ×1 uses

```python
def project_states(pool: ConnectionPool, slugs: list[str], *, except_user: UUID | None = None) -> list[tuple[str, dict[str, Any]]]
```

`(slug, state)` of the projects in *slugs*, of every user but *except_user*: for callers that know a folder, not its owner.

**`read_text_or_none`** · `src/lib/content/attachments.py:59-64` · function · ×1 files · ×1 uses

```python
def read_text_or_none(path: Path) -> str | None
```

The UTF-8 text of *path* (universal newlines), `None` when it is not valid UTF-8.

**`require_project`** · `src/lib/content/architecture_service.py:43-48` · function · ×1 files · ×3 uses

```python
def require_project(projects: ProjectStore, slug: str) -> None
```

Raise ``ArchitectureNotFound`` unless *slug* is one of the user's projects.

**`restore_library_image`** · `src/lib/content/attachment_materialize.py:100-117` · function · ×1 files · ×1 uses

```python
def restore_library_image(assets: AssetStore, logical_path: str) -> Asset | None
```

Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy.

- Looks at the mirror layout `Mineru/images/<stem>/<name>`, then the flat `Mineru/images/<name>` older extractions wrote
- Lets a migrated database fill images it lacks on first open, without moving folders

**`split_source_path`** · `src/lib/content/architecture_workspace.py:58-62` · function · ×1 files · ×1 uses

```python
def split_source_path(path: str) -> tuple[str, str] | None
```

``("shop", "backend/api.c4")`` for the logical path ``graph/shop/backend/api.c4``, else None.

**`suffix_of`** · `src/lib/content/workbench.py:48-50` · function · ×1 files · ×2 uses

```python
def suffix_of(kind: Kind) -> str
```

The file suffix of a new document of *kind*.

**`sync_library_pdf`** · `src/lib/content/attachment_materialize.py:58-63` · function · ×1 files · ×1 uses

```python
def sync_library_pdf(assets: AssetStore, name: str, content: bytes) -> str
```

`replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*.

**`with_packed_points`** · `src/lib/content/canvas_store.py:382-393` · function · ×1 files · ×1 uses

```python
def with_packed_points(document: dict[str, Any]) -> dict[str, Any]
```

A copy of the canonical *document* for the wire whose strokes hold `packedPoints` in place of `points`.

- x and y count in hundredths and pressure in thousandths, the precision ink is stored in, as steps from the point before
- A stroke with finer points, drawn before ink was rounded, keeps `points`: nothing is lost on the way
