# `src/frontend/lib/backend/api`

?

## Parent

- [`src/frontend/lib/backend/`](../backend.md)

## Contents

| Name                                        | Description |
| ------------------------------------------- | --- |
| [`architecture.ts`](api/architecture.ts.md) | Architecture model routes under /architecture. |
| [`canvases.ts`](api/canvases.ts.md)         | Canvas snapshot and mutation routes. |
| [`chat.ts`](api/chat.ts.md)                 | Chat stream and chat history routes. |
| [`decisions.ts`](api/decisions.ts.md)       | Decision asks and "Decided for you" routes (`/api/decisions`, contract decision-asks-api): one function per route. |
| [`documents.ts`](api/documents.ts.md)       | Project document routes under /documents. |
| [`factory.ts`](api/factory.ts.md)           | Factory routes: every factory action through the core (`POST /api/factory/call`), and the task previews and task diffs… |
| [`fileroots.ts`](api/fileroots.ts.md)       | File root routes under /fileroots. |
| [`git.ts`](api/git.ts.md)                   | Git worktree and diff routes of mounted file roots. |
| [`http.ts`](api/http.ts.md)                 | Fetch core shared by every route family: base URL, device headers, status checks, JSON and SSE bodies. |
| [`index.ts`](api/index.ts.md)               | Public entry of the backend HTTP API: an `export` in a domain file is public, internal helpers live in `http.ts`. |
| [`jupyter.ts`](api/jupyter.ts.md)           | Jupyter notebook kernel routes. |
| [`latex.ts`](api/latex.ts.md)               | LaTeX build, SyncTeX and template routes. |
| [`learn.ts`](api/learn.ts.md)               | Learn session routes. |
| [`memory.ts`](api/memory.ts.md)             | Memory-store routes: list a level, read a memory or document, apply a batch of ops. |
| [`models.ts`](api/models.ts.md)             | Model catalog, model settings and prompt routes. |
| [`pi.ts`](api/pi.ts.md)                     | Pi agent routes: repositories and pi-host sessions (`backend/routes/pi.py`). |
| [`projects.ts`](api/projects.ts.md)         | Project, kanban card and project tab routes under /projects. |
| [`shareLinks.ts`](api/shareLinks.ts.md)     | Share links (`backend/routes/share_links.py`): the owner's `/shares` routes and a secret's `/shared/&lt;secret>` routes. |
| [`system.ts`](api/system.ts.md)             | Backend config, provider usage, OCR stream, dictation and redeploy routes. |
| [`uploads.ts`](api/uploads.ts.md)           | Chat upload routes under /files. |
| [`workbench.ts`](api/workbench.ts.md)       | Workbench preparation, Pi chat and image routes. |

## Imports from

- [`src/frontend/lib/backend/`](../backend.md)
- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/app/share/`](../../app/share.md)
- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/chat/`](../../features/chat.md)
- [`src/frontend/features/chat/composer/`](../../features/chat/composer.md)
- [`src/frontend/features/editor/`](../../features/editor.md)
- [`src/frontend/features/editor/architecture/`](../../features/editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](../../features/editor/canvas.md)
- [`src/frontend/features/editor/canvas/attachments/`](../../features/editor/canvas/attachments.md)
- [`src/frontend/features/editor/diff/`](../../features/editor/diff.md)
- [`src/frontend/features/editor/pdf/`](../../features/editor/pdf.md)
- [`src/frontend/features/factory/`](../../features/factory.md)
- [`src/frontend/features/latex/`](../../features/latex.md)
- [`src/frontend/features/learn/`](../../features/learn.md)
- [`src/frontend/features/memory/`](../../features/memory.md)
- [`src/frontend/features/navigation/`](../../features/navigation.md)
- [`src/frontend/features/notebook/`](../../features/notebook.md)
- [`src/frontend/features/pi/`](../../features/pi.md)
- [`src/frontend/features/projects/`](../../features/projects.md)
- [`src/frontend/features/settings/`](../../features/settings.md)
- [`src/frontend/features/sharing/`](../../features/sharing.md)
- [`src/frontend/features/workbench/`](../../features/workbench.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/backend/`](../backend.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callFactory`](api/factory.ts.md#interface-callFactory) | function | ×18 | ×33 | Run the core's action `action` with `params` and answer its result as is. A refusal throws `ApiError` with the core's… | `src/frontend/lib/backend/api/factory.ts:12-19` |
| [`callFactory`](api/factory.ts.md#interface-callFactory) | re-export | ×18 | ×33 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`ApiError`](api/http.ts.md#interface-ApiError) | class | ×14 | ×17 | Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and `detail`… | `src/frontend/lib/backend/api/http.ts:11-16` |
| [`ApiError`](api/http.ts.md#interface-ApiError) | re-export | ×14 | ×17 | from src/frontend/lib/backend/api/http.ts | `src/frontend/lib/backend/api/index.ts:2` |
| [`loadFileViewerText`](api/fileroots.ts.md#interface-loadFileViewerText) | function | ×8 | ×13 | Read a file's text content (markdown / unknown-treated-as-text). | `src/frontend/lib/backend/api/fileroots.ts:51-54` |
| [`loadFileViewerText`](api/fileroots.ts.md#interface-loadFileViewerText) | re-export | ×8 | ×13 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`PiSessionInfo`](api/pi.ts.md#interface-PiSessionInfo) | re-export | ×7 | ×39 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiSessionInfo`](api/pi.ts.md#interface-PiSessionInfo) | interface | ×7 | ×39 | One Pi session file as pi-host reports it, ISO timestamps. | `src/frontend/lib/backend/api/pi.ts:18-39` |
| [`writeRootFile`](api/fileroots.ts.md#interface-writeRootFile) | function | ×6 | ×6 |  | `src/frontend/lib/backend/api/fileroots.ts:46-48` |
| [`writeRootFile`](api/fileroots.ts.md#interface-writeRootFile) | re-export | ×6 | ×6 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`PiRepository`](api/pi.ts.md#interface-PiRepository) | re-export | ×5 | ×13 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiRepository`](api/pi.ts.md#interface-PiRepository) | interface | ×5 | ×13 |  | `src/frontend/lib/backend/api/pi.ts:5-8` |
| [`writeDocument`](api/documents.ts.md#interface-writeDocument) | function | ×5 | ×6 |  | `src/frontend/lib/backend/api/documents.ts:51-53` |
| [`writeDocument`](api/documents.ts.md#interface-writeDocument) | re-export | ×5 | ×6 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`CanvasEndpoint`](api/canvases.ts.md#interface-CanvasEndpoint) | type | ×4 | ×7 | API path of one canvas's snapshot, `/mutations` and `/stream` routes: the owner's by key, or a share link's. | `src/frontend/lib/backend/api/canvases.ts:13` |
| [`ChatListing`](api/chat.ts.md#interface-ChatListing) | interface | ×3 | ×10 | A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take. | `src/frontend/lib/backend/api/chat.ts:71-76` |
| [`ChatListing`](api/chat.ts.md#interface-ChatListing) | re-export | ×3 | ×10 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`PiSessionOptions`](api/pi.ts.md#interface-PiSessionOptions) | re-export | ×3 | ×5 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiSessionOptions`](api/pi.ts.md#interface-PiSessionOptions) | interface | ×3 | ×5 | Model and thinking level a new session starts with, Pi's defaults when omitted. | `src/frontend/lib/backend/api/pi.ts:51-56` |
| [`canvasEndpoint`](api/canvases.ts.md#interface-canvasEndpoint) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/canvases.ts:15-17` |
| [`canvasEndpoint`](api/canvases.ts.md#interface-canvasEndpoint) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`fetchPiCatalog`](api/models.ts.md#interface-fetchPiCatalog) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPiCatalog`](api/models.ts.md#interface-fetchPiCatalog) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/models.ts:26-28` |
| [`fetchPiSessionEntries`](api/pi.ts.md#interface-fetchPiSessionEntries) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiSessionEntries`](api/pi.ts.md#interface-fetchPiSessionEntries) | function | ×3 | ×3 | The persisted entries of a session, read from its file: no child attaches. `turns` keeps only the active branch's last… | `src/frontend/lib/backend/api/pi.ts:201-204` |
| [`uploadFile`](api/uploads.ts.md#interface-uploadFile) | re-export | ×3 | ×4 | from src/frontend/lib/backend/api/uploads.ts | `src/frontend/lib/backend/api/index.ts:6` |
| [`uploadFile`](api/uploads.ts.md#interface-uploadFile) | function | ×3 | ×4 |  | `src/frontend/lib/backend/api/uploads.ts:12-15` |
| [`writeArchitectureSource`](api/architecture.ts.md#interface-writeArchitectureSource) | function | ×3 | ×3 | Replaces `path` with `content`; rejected unless the model then parses without errors. | `src/frontend/lib/backend/api/architecture.ts:23-25` |
| [`writeArchitectureSource`](api/architecture.ts.md#interface-writeArchitectureSource) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`writeBinaryDocument`](api/documents.ts.md#interface-writeBinaryDocument) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/documents.ts:55-60` |
| [`writeBinaryDocument`](api/documents.ts.md#interface-writeBinaryDocument) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`CanvasEndpoint`](api/canvases.ts.md#interface-CanvasEndpoint) | re-export | ×2 | ×5 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`PiFileScope`](api/pi.ts.md#interface-PiFileScope) | re-export | ×2 | ×4 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiFileScope`](api/pi.ts.md#interface-PiFileScope) | type | ×2 | ×4 | Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd). | `src/frontend/lib/backend/api/pi.ts:45` |
| [`PiSessionMatch`](api/pi.ts.md#interface-PiSessionMatch) | re-export | ×2 | ×8 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiSessionMatch`](api/pi.ts.md#interface-PiSessionMatch) | interface | ×2 | ×8 | One hit in a session: the `ordinal`th match (text order) in the user or assistant text of entry `entryId`, with the… | `src/frontend/lib/backend/api/pi.ts:59-66` |
| [`addFileRoot`](api/fileroots.ts.md#interface-addFileRoot) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/fileroots.ts:23-25` |
| [`addFileRoot`](api/fileroots.ts.md#interface-addFileRoot) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`applyArchitectureOperations`](api/architecture.ts.md#interface-applyArchitectureOperations) | function | ×2 | ×3 | `file` is the editing window's source, where top-level elements drawn there are written; null for ops that name their… | `src/frontend/lib/backend/api/architecture.ts:18-20` |
| [`applyArchitectureOperations`](api/architecture.ts.md#interface-applyArchitectureOperations) | re-export | ×2 | ×3 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`archivePiSession`](api/pi.ts.md#interface-archivePiSession) | re-export | ×2 | ×3 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`archivePiSession`](api/pi.ts.md#interface-archivePiSession) | function | ×2 | ×3 | Move a session file into the archive (M9). | `src/frontend/lib/backend/api/pi.ts:168-171` |
| [`closePiSession`](api/pi.ts.md#interface-closePiSession) | re-export | ×2 | ×3 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`closePiSession`](api/pi.ts.md#interface-closePiSession) | function | ×2 | ×3 | Stop the session's Pi child, its file stays. | `src/frontend/lib/backend/api/pi.ts:145-147` |
| [`createChatStream`](api/chat.ts.md#interface-createChatStream) | function | ×2 | ×2 | Tools and tool options are sent only when at least one tool is offered. | `src/frontend/lib/backend/api/chat.ts:9-28` |
| [`createChatStream`](api/chat.ts.md#interface-createChatStream) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`currentConnectionPool`](api/http.ts.md#interface-currentConnectionPool) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/http.ts:52-54` |
| [`currentConnectionPool`](api/http.ts.md#interface-currentConnectionPool) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/http.ts | `src/frontend/lib/backend/api/index.ts:2` |
| [`fetchModels`](api/models.ts.md#interface-fetchModels) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchModels`](api/models.ts.md#interface-fetchModels) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/models.ts:6-8` |
| [`fetchPiSessions`](api/pi.ts.md#interface-fetchPiSessions) | re-export | ×2 | ×3 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiSessions`](api/pi.ts.md#interface-fetchPiSessions) | function | ×2 | ×3 | Sessions newest first: of `repo`, of every repo when omitted, the archived ones with `archived`. | `src/frontend/lib/backend/api/pi.ts:88-95` |
| [`fetchPrompts`](api/models.ts.md#interface-fetchPrompts) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPrompts`](api/models.ts.md#interface-fetchPrompts) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/models.ts:34-37` |
| [`fetchRootDiffFiles`](api/git.ts.md#interface-fetchRootDiffFiles) | function | ×2 | ×2 | Files of the git working tree at a mounted root that differ from HEAD. | `src/frontend/lib/backend/api/git.ts:31-33` |
| [`fetchRootDiffFiles`](api/git.ts.md#interface-fetchRootDiffFiles) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fileRootTree`](api/fileroots.ts.md#interface-fileRootTree) | function | ×2 | ×2 | Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead. | `src/frontend/lib/backend/api/fileroots.ts:19-21` |
| [`fileRootTree`](api/fileroots.ts.md#interface-fileRootTree) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`leaveConnectionPool`](api/http.ts.md#interface-leaveConnectionPool) | function | ×2 | ×2 | Send later requests over a fresh connection, once per stuck pool however many callers report it. | `src/frontend/lib/backend/api/http.ts:57-59` |
| [`leaveConnectionPool`](api/http.ts.md#interface-leaveConnectionPool) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/http.ts | `src/frontend/lib/backend/api/index.ts:2` |
| [`loadChatHistory`](api/chat.ts.md#interface-loadChatHistory) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/chat.ts:38-40` |
| [`loadChatHistory`](api/chat.ts.md#interface-loadChatHistory) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`prepareWorkbench`](api/workbench.ts.md#interface-prepareWorkbench) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`prepareWorkbench`](api/workbench.ts.md#interface-prepareWorkbench) | function | ×2 | ×2 | Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back. | `src/frontend/lib/backend/api/workbench.ts:13-15` |
| [`readMemory`](api/memory.ts.md#interface-readMemory) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/memory.ts | `src/frontend/lib/backend/api/index.ts:14` |
| [`readMemory`](api/memory.ts.md#interface-readMemory) | function | ×2 | ×2 | A memory's description and active facts, or a document's text when `path` ends in `.md`. | `src/frontend/lib/backend/api/memory.ts:12-14` |
| [`removeDocument`](api/documents.ts.md#interface-removeDocument) | function | ×2 | ×2 | Delete `path` from project `slug`; resolves with the keys and absolute paths that are gone (a mounted file only… | `src/frontend/lib/backend/api/documents.ts:31-33` |
| [`removeDocument`](api/documents.ts.md#interface-removeDocument) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`ChatSearchHit`](api/chat.ts.md#interface-ChatSearchHit) | interface | ×1 | ×1 | A chat holding the query, with its matches (capped per chat by the backend). | `src/frontend/lib/backend/api/chat.ts:87-89` |
| [`ChatSearchHit`](api/chat.ts.md#interface-ChatSearchHit) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`ChatSearchMatch`](api/chat.ts.md#interface-ChatSearchMatch) | interface | ×1 | ×1 | One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text. | `src/frontend/lib/backend/api/chat.ts:79-84` |
| [`ChatSearchMatch`](api/chat.ts.md#interface-ChatSearchMatch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`LearnDeleteMode`](api/learn.ts.md#interface-LearnDeleteMode) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`LearnDeleteMode`](api/learn.ts.md#interface-LearnDeleteMode) | type | ×1 | ×2 | How a learn session is deleted: its Knowledge stays in the graph, or (LearnHarness's "Also remove its graph traces")… | `src/frontend/lib/backend/api/learn.ts:22` |
| [`OpenedWorkbenchChat`](api/workbench.ts.md#interface-OpenedWorkbenchChat) | re-export | ×1 | ×3 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`OpenedWorkbenchChat`](api/workbench.ts.md#interface-OpenedWorkbenchChat) | interface | ×1 | ×3 | An opened workbench chat: its live Pi `document` session, the file's link, its kind, folder and, for a PDF, its text. | `src/frontend/lib/backend/api/workbench.ts:49-55` |
| [`PiLiveStatus`](api/pi.ts.md#interface-PiLiveStatus) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiLiveStatus`](api/pi.ts.md#interface-PiLiveStatus) | interface | ×1 | ×1 | Live child of a session: whether a run streams, waits on a dialog, and how many clients watch. | `src/frontend/lib/backend/api/pi.ts:11-15` |
| [`PiProfile`](api/pi.ts.md#interface-PiProfile) | re-export | ×1 | ×3 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiProfile`](api/pi.ts.md#interface-PiProfile) | type | ×1 | ×3 | What a session runs as: a coding agent in a repo, or a workbench chat about one document. | `src/frontend/lib/backend/api/pi.ts:42` |
| [`PiSearchHit`](api/pi.ts.md#interface-PiSearchHit) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiSearchHit`](api/pi.ts.md#interface-PiSearchHit) | interface | ×1 | ×1 | A session matching a search, with the matched text and the entry it sits in, and its best few hits (pi-host `GET… | `src/frontend/lib/backend/api/pi.ts:69-74` |
| [`PiSessionEntries`](api/pi.ts.md#interface-PiSessionEntries) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiSessionEntries`](api/pi.ts.md#interface-PiSessionEntries) | interface | ×1 | ×1 | Every entry of a session in append order, all branches, and the current leaf: pi's `get_entries` shape. | `src/frontend/lib/backend/api/pi.ts:195-198` |
| [`PiSessionEntry`](api/pi.ts.md#interface-PiSessionEntry) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiSessionEntry`](api/pi.ts.md#interface-PiSessionEntry) | interface | ×1 | ×1 | A persisted session entry (pi docs `session-format.md`), its type-specific fields untyped. | `src/frontend/lib/backend/api/pi.ts:186-192` |
| [`PreparedWorkbench`](api/workbench.ts.md#interface-PreparedWorkbench) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`PreparedWorkbench`](api/workbench.ts.md#interface-PreparedWorkbench) | interface | ×1 | ×2 | What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives… | `src/frontend/lib/backend/api/workbench.ts:8-10` |
| [`RenamedDocument`](api/documents.ts.md#interface-RenamedDocument) | type | ×1 | ×1 | The renamed document, and the absolute paths of other files the rename rewrote to follow it (references to it). | `src/frontend/lib/backend/api/documents.ts:45` |
| [`RenamedDocument`](api/documents.ts.md#interface-RenamedDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`ShareAccess`](api/shareLinks.ts.md#interface-ShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`ShareAccess`](api/shareLinks.ts.md#interface-ShareAccess) | type | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:7` |
| [`ShareTarget`](api/shareLinks.ts.md#interface-ShareTarget) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`ShareTarget`](api/shareLinks.ts.md#interface-ShareTarget) | interface | ×1 | ×2 | One shareable resource of the owner: a document key or an asset path. | `src/frontend/lib/backend/api/shareLinks.ts:10-13` |
| [`SharedResource`](api/shareLinks.ts.md#interface-SharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`SharedResource`](api/shareLinks.ts.md#interface-SharedResource) | interface | ×1 | ×1 | What a link opens and how. Only the resource's name is shown, never the owner's key. | `src/frontend/lib/backend/api/shareLinks.ts:16-19` |
| [`addDocument`](api/documents.ts.md#interface-addDocument) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:26-28` |
| [`addDocument`](api/documents.ts.md#interface-addDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`addProjectCard`](api/projects.ts.md#interface-addProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`addProjectCard`](api/projects.ts.md#interface-addProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:35-37` |
| [`addRootFilesToProject`](api/documents.ts.md#interface-addRootFilesToProject) | function | ×1 | ×1 | Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders… | `src/frontend/lib/backend/api/documents.ts:10-12` |
| [`addRootFilesToProject`](api/documents.ts.md#interface-addRootFilesToProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`answerAsk`](api/decisions.ts.md#interface-answerAsk) | function | ×1 | ×1 | Stores the answer, then delivers it; the returned ask's `delivery` says whether it reached the asker. 409 once answered. | `src/frontend/lib/backend/api/decisions.ts:23-25` |
| [`answerAsk`](api/decisions.ts.md#interface-answerAsk) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`applyMemoryOps`](api/memory.ts.md#interface-applyMemoryOps) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/memory.ts | `src/frontend/lib/backend/api/index.ts:14` |
| [`applyMemoryOps`](api/memory.ts.md#interface-applyMemoryOps) | function | ×1 | ×1 | Apply `ops` in order; a failing op is reported in its result and the others still apply. | `src/frontend/lib/backend/api/memory.ts:17-20` |
| [`assignLearnSession`](api/learn.ts.md#interface-assignLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`assignLearnSession`](api/learn.ts.md#interface-assignLearnSession) | function | ×1 | ×1 | Group a learn session under `projectSlug` (out of any other project), or under none. | `src/frontend/lib/backend/api/learn.ts:12-14` |
| [`attachRootFile`](api/fileroots.ts.md#interface-attachRootFile) | function | ×1 | ×1 | Attach a FileRoots file as a live reference: no copy, content is read from the source. | `src/frontend/lib/backend/api/fileroots.ts:57-63` |
| [`attachRootFile`](api/fileroots.ts.md#interface-attachRootFile) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`browseDirectories`](api/fileroots.ts.md#interface-browseDirectories) | function | ×1 | ×1 | List a backend directory for picking a workspace; `~` is the backend user's home. | `src/frontend/lib/backend/api/fileroots.ts:37-39` |
| [`browseDirectories`](api/fileroots.ts.md#interface-browseDirectories) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`buildLatex`](api/latex.ts.md#interface-buildLatex) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`buildLatex`](api/latex.ts.md#interface-buildLatex) | function | ×1 | ×1 | Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError… | `src/frontend/lib/backend/api/latex.ts:7-9` |
| [`cascadeDelete`](api/chat.ts.md#interface-cascadeDelete) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:66-68` |
| [`cascadeDelete`](api/chat.ts.md#interface-cascadeDelete) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`chooseTexRoot`](api/latex.ts.md#interface-chooseTexRoot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`chooseTexRoot`](api/latex.ts.md#interface-chooseTexRoot) | function | ×1 | ×1 | Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project. | `src/frontend/lib/backend/api/latex.ts:32-34` |
| [`cloneFileRoot`](api/fileroots.ts.md#interface-cloneFileRoot) | function | ×1 | ×1 | Clone an https or ssh git link into `~/git/&lt;repository>` on the backend host and mount it. | `src/frontend/lib/backend/api/fileroots.ts:28-30` |
| [`cloneFileRoot`](api/fileroots.ts.md#interface-cloneFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`createArchitectureSource`](api/architecture.ts.md#interface-createArchitectureSource) | function | ×1 | ×1 | Adds a source file exactly as named, empty: for writing `.c4` by hand. | `src/frontend/lib/backend/api/architecture.ts:28-30` |
| [`createArchitectureSource`](api/architecture.ts.md#interface-createArchitectureSource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`createBranch`](api/chat.ts.md#interface-createBranch) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:58-60` |
| [`createBranch`](api/chat.ts.md#interface-createBranch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`createOCRStream`](api/system.ts.md#interface-createOCRStream) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`createOCRStream`](api/system.ts.md#interface-createOCRStream) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/system.ts:21-26` |
| [`createProject`](api/projects.ts.md#interface-createProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`createProject`](api/projects.ts.md#interface-createProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:19-21` |
| [`createShare`](api/shareLinks.ts.md#interface-createShare) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`createShare`](api/shareLinks.ts.md#interface-createShare) | function | ×1 | ×1 | Issue the target's link secret, replacing any previous link. The backend never shows it again. | `src/frontend/lib/backend/api/shareLinks.ts:30-32` |
| [`createTexProjectFile`](api/latex.ts.md#interface-createTexProjectFile) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`createTexProjectFile`](api/latex.ts.md#interface-createTexProjectFile) | function | ×1 | ×1 | Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path. | `src/frontend/lib/backend/api/latex.ts:37-39` |
| [`createWorkbenchDocument`](api/workbench.ts.md#interface-createWorkbenchDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`createWorkbenchDocument`](api/workbench.ts.md#interface-createWorkbenchDocument) | function | ×1 | ×1 | Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path. | `src/frontend/lib/backend/api/workbench.ts:22-24` |
| [`createWorktree`](api/git.ts.md#interface-createWorktree) | function | ×1 | ×1 | Pull `base`, then branch worktree `name` off it, returns the new worktree's path. | `src/frontend/lib/backend/api/git.ts:11-13` |
| [`createWorktree`](api/git.ts.md#interface-createWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`deleteArchitectureSources`](api/architecture.ts.md#interface-deleteArchitectureSources) | function | ×1 | ×1 | Deletes the files together, rejected while the remaining files still use what they declare. | `src/frontend/lib/backend/api/architecture.ts:33-35` |
| [`deleteArchitectureSources`](api/architecture.ts.md#interface-deleteArchitectureSources) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`deleteAttachment`](api/uploads.ts.md#interface-deleteAttachment) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/uploads.ts | `src/frontend/lib/backend/api/index.ts:6` |
| [`deleteAttachment`](api/uploads.ts.md#interface-deleteAttachment) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/uploads.ts:27-29` |
| [`deleteLearnSession`](api/learn.ts.md#interface-deleteLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`deleteLearnSession`](api/learn.ts.md#interface-deleteLearnSession) | function | ×1 | ×1 | Delete a learn session in LearnHarness and drop it from its project. | `src/frontend/lib/backend/api/learn.ts:25-27` |
| [`deletePiSession`](api/pi.ts.md#interface-deletePiSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`deletePiSession`](api/pi.ts.md#interface-deletePiSession) | function | ×1 | ×1 | Delete a session file for good. | `src/frontend/lib/backend/api/pi.ts:140-142` |
| [`deletePiTurn`](api/pi.ts.md#interface-deletePiTurn) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`deletePiTurn`](api/pi.ts.md#interface-deletePiTurn) | function | ×1 | ×1 | Delete the turn that `entryId` (a user prompt) starts for good: `through: "turn"` that turn, `"end"` it and every later… | `src/frontend/lib/backend/api/pi.ts:154-165` |
| [`deleteProject`](api/projects.ts.md#interface-deleteProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`deleteProject`](api/projects.ts.md#interface-deleteProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:23-25` |
| [`deleteProjectCard`](api/projects.ts.md#interface-deleteProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`deleteProjectCard`](api/projects.ts.md#interface-deleteProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:43-45` |
| [`deletePrompt`](api/models.ts.md#interface-deletePrompt) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`deletePrompt`](api/models.ts.md#interface-deletePrompt) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:55-57` |
| [`deleteWorktreeBranch`](api/git.ts.md#interface-deleteWorktreeBranch) | function | ×1 | ×1 | Throws ApiError 409 when the branch is not fully merged and `force` is off. | `src/frontend/lib/backend/api/git.ts:26-28` |
| [`deleteWorktreeBranch`](api/git.ts.md#interface-deleteWorktreeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`exportLearnSession`](api/learn.ts.md#interface-exportLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`exportLearnSession`](api/learn.ts.md#interface-exportLearnSession) | function | ×1 | ×1 | A learn session as LearnHarness exports it: one Markdown document and the file name it suggests. | `src/frontend/lib/backend/api/learn.ts:30-32` |
| [`fetchBackendConfig`](api/system.ts.md#interface-fetchBackendConfig) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`fetchBackendConfig`](api/system.ts.md#interface-fetchBackendConfig) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/system.ts:12-14` |
| [`fetchBranchMeta`](api/chat.ts.md#interface-fetchBranchMeta) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:34-36` |
| [`fetchBranchMeta`](api/chat.ts.md#interface-fetchBranchMeta) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`fetchKernelSpecs`](api/jupyter.ts.md#interface-fetchKernelSpecs) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/jupyter.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`fetchKernelSpecs`](api/jupyter.ts.md#interface-fetchKernelSpecs) | function | ×1 | ×1 | The kernel environments for the notebook at absolute `path`, and the one it opens with. | `src/frontend/lib/backend/api/jupyter.ts:7-9` |
| [`fetchLearnSessions`](api/learn.ts.md#interface-fetchLearnSessions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`fetchLearnSessions`](api/learn.ts.md#interface-fetchLearnSessions) | function | ×1 | ×1 | Every learn session with the project it is grouped under. Host-access logins only. | `src/frontend/lib/backend/api/learn.ts:7-9` |
| [`fetchPiFiles`](api/pi.ts.md#interface-fetchPiFiles) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiFiles`](api/pi.ts.md#interface-fetchPiFiles) | function | ×1 | ×1 | Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion. | `src/frontend/lib/backend/api/pi.ts:109-113` |
| [`fetchPiPackages`](api/pi.ts.md#interface-fetchPiPackages) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiPackages`](api/pi.ts.md#interface-fetchPiPackages) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/pi.ts:225-227` |
| [`fetchPiRepositories`](api/pi.ts.md#interface-fetchPiRepositories) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiRepositories`](api/pi.ts.md#interface-fetchPiRepositories) | function | ×1 | ×1 | Git checkouts directly under `~/git` a Pi session may start in. | `src/frontend/lib/backend/api/pi.ts:83-85` |
| [`fetchPiSessionMatches`](api/pi.ts.md#interface-fetchPiSessionMatches) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiSessionMatches`](api/pi.ts.md#interface-fetchPiSessionMatches) | function | ×1 | ×1 | The best `limit` hits of one session's transcript for `query`, best first. | `src/frontend/lib/backend/api/pi.ts:104-106` |
| [`fetchPiSettings`](api/pi.ts.md#interface-fetchPiSettings) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiSettings`](api/pi.ts.md#interface-fetchPiSettings) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/pi.ts:211-213` |
| [`fetchPromptBlocks`](api/models.ts.md#interface-fetchPromptBlocks) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPromptBlocks`](api/models.ts.md#interface-fetchPromptBlocks) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:43-45` |
| [`fetchPromptList`](api/models.ts.md#interface-fetchPromptList) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPromptList`](api/models.ts.md#interface-fetchPromptList) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:39-41` |
| [`fetchPromptRaw`](api/models.ts.md#interface-fetchPromptRaw) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPromptRaw`](api/models.ts.md#interface-fetchPromptRaw) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:47-49` |
| [`fetchProviderUsage`](api/system.ts.md#interface-fetchProviderUsage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`fetchProviderUsage`](api/system.ts.md#interface-fetchProviderUsage) | function | ×1 | ×1 | Subscription usage per Pi login; `refresh` skips the server's 5 minute cache. | `src/frontend/lib/backend/api/system.ts:8-10` |
| [`fetchReasoningLevels`](api/models.ts.md#interface-fetchReasoningLevels) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchReasoningLevels`](api/models.ts.md#interface-fetchReasoningLevels) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:10-12` |
| [`fetchRootDiffContent`](api/git.ts.md#interface-fetchRootDiffContent) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/git.ts:40-42` |
| [`fetchRootDiffContent`](api/git.ts.md#interface-fetchRootDiffContent) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fetchRootFileDiff`](api/git.ts.md#interface-fetchRootFileDiff) | function | ×1 | ×1 | Unified patch of one changed file, `supported` is false for binary or oversized files. | `src/frontend/lib/backend/api/git.ts:36-38` |
| [`fetchRootFileDiff`](api/git.ts.md#interface-fetchRootFileDiff) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fetchWorkbenchChats`](api/workbench.ts.md#interface-fetchWorkbenchChats) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchWorkbenchChats`](api/workbench.ts.md#interface-fetchWorkbenchChats) | function | ×1 | ×1 | The file's chat link and the linked Pi sessions pi-host still has, in link order. | `src/frontend/lib/backend/api/workbench.ts:84-87` |
| [`fetchWorktrees`](api/git.ts.md#interface-fetchWorktrees) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/git.ts:6-8` |
| [`fetchWorktrees`](api/git.ts.md#interface-fetchWorktrees) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fileRootsEnabled`](api/fileroots.ts.md#interface-fileRootsEnabled) | function | ×1 | ×1 | Whether any file root is mounted, without listing its files. | `src/frontend/lib/backend/api/fileroots.ts:12-14` |
| [`fileRootsEnabled`](api/fileroots.ts.md#interface-fileRootsEnabled) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`findSlideEnd`](api/latex.ts.md#interface-findSlideEnd) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`findSlideEnd`](api/latex.ts.md#interface-findSlideEnd) | function | ×1 | ×1 | The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor… | `src/frontend/lib/backend/api/latex.ts:27-29` |
| [`findSynctexSource`](api/latex.ts.md#interface-findSynctexSource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`findSynctexSource`](api/latex.ts.md#interface-findSynctexSource) | function | ×1 | ×1 | The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page*… | `src/frontend/lib/backend/api/latex.ts:17-19` |
| [`findSynctexView`](api/latex.ts.md#interface-findSynctexView) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`findSynctexView`](api/latex.ts.md#interface-findSynctexView) | function | ×1 | ×1 | The PDF spot SyncTeX finds for 1-based *line* of the source *file* (absolute) in the PDF the root at absolute *root*… | `src/frontend/lib/backend/api/latex.ts:22-24` |
| [`getFactoryActions`](api/factory.ts.md#interface-getFactoryActions) | function | ×1 | ×1 | The core's actions with their parameter schemas. | `src/frontend/lib/backend/api/factory.ts:22-24` |
| [`getFactoryActions`](api/factory.ts.md#interface-getFactoryActions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`getFactoryPreview`](api/factory.ts.md#interface-getFactoryPreview) | function | ×1 | ×2 | The task's preview, null when none was started. | `src/frontend/lib/backend/api/factory.ts:36-38` |
| [`getFactoryPreview`](api/factory.ts.md#interface-getFactoryPreview) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`getFactoryTaskDiff`](api/factory.ts.md#interface-getFactoryTaskDiff) | function | ×1 | ×1 | The backend's diff of the task's code against where it branched off its target. | `src/frontend/lib/backend/api/factory.ts:27-29` |
| [`getFactoryTaskDiff`](api/factory.ts.md#interface-getFactoryTaskDiff) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`listAllChats`](api/chat.ts.md#interface-listAllChats) | function | ×1 | ×1 | Every chat of the login, newest first. | `src/frontend/lib/backend/api/chat.ts:92-95` |
| [`listAllChats`](api/chat.ts.md#interface-listAllChats) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`listAllDocuments`](api/documents.ts.md#interface-listAllDocuments) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:18-20` |
| [`listAllDocuments`](api/documents.ts.md#interface-listAllDocuments) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`listChatHistories`](api/chat.ts.md#interface-listChatHistories) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:30-32` |
| [`listChatHistories`](api/chat.ts.md#interface-listChatHistories) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`listDecided`](api/decisions.ts.md#interface-listDecided) | function | ×1 | ×1 | Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first. | `src/frontend/lib/backend/api/decisions.ts:28-31` |
| [`listDecided`](api/decisions.ts.md#interface-listDecided) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`listMemories`](api/memory.ts.md#interface-listMemories) | re-export | ×1 | ×3 | from src/frontend/lib/backend/api/memory.ts | `src/frontend/lib/backend/api/index.ts:14` |
| [`listMemories`](api/memory.ts.md#interface-listMemories) | function | ×1 | ×3 | Top-level memory_stores of the root when `memoryStore` is empty, else one level of that memory_store. | `src/frontend/lib/backend/api/memory.ts:7-9` |
| [`listNotes`](api/documents.ts.md#interface-listNotes) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:22-24` |
| [`listNotes`](api/documents.ts.md#interface-listNotes) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`listOpenAsks`](api/decisions.ts.md#interface-listOpenAsks) | function | ×1 | ×1 | The open asks, oldest first. | `src/frontend/lib/backend/api/decisions.ts:13-16` |
| [`listOpenAsks`](api/decisions.ts.md#interface-listOpenAsks) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`listProjectDocuments`](api/documents.ts.md#interface-listProjectDocuments) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:14-16` |
| [`listProjectDocuments`](api/documents.ts.md#interface-listProjectDocuments) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`listProjects`](api/projects.ts.md#interface-listProjects) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`listProjects`](api/projects.ts.md#interface-listProjects) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:8-11` |
| [`listRootFiles`](api/fileroots.ts.md#interface-listRootFiles) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/fileroots.ts:7-9` |
| [`listRootFiles`](api/fileroots.ts.md#interface-listRootFiles) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`loadCanvasSnapshot`](api/canvases.ts.md#interface-loadCanvasSnapshot) | function | ×1 | ×1 | Canvas snapshots carry their durable mutation revision for gapless stream resume. | `src/frontend/lib/backend/api/canvases.ts:20-22` |
| [`loadCanvasSnapshot`](api/canvases.ts.md#interface-loadCanvasSnapshot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`loadLatexTemplates`](api/latex.ts.md#interface-loadLatexTemplates) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`loadLatexTemplates`](api/latex.ts.md#interface-loadLatexTemplates) | function | ×1 | ×1 | The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation. | `src/frontend/lib/backend/api/latex.ts:47-49` |
| [`loadProject`](api/projects.ts.md#interface-loadProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`loadProject`](api/projects.ts.md#interface-loadProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:15-17` |
| [`loadTemplateSets`](api/latex.ts.md#interface-loadTemplateSets) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`loadTemplateSets`](api/latex.ts.md#interface-loadTemplateSets) | function | ×1 | ×1 | The template sets a new presentation can start from. | `src/frontend/lib/backend/api/latex.ts:52-54` |
| [`loadTexProject`](api/latex.ts.md#interface-loadTexProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`loadTexProject`](api/latex.ts.md#interface-loadTexProject) | function | ×1 | ×1 | The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates. | `src/frontend/lib/backend/api/latex.ts:12-14` |
| [`markWorkbenchChatInformed`](api/workbench.ts.md#interface-markWorkbenchChatInformed) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`markWorkbenchChatInformed`](api/workbench.ts.md#interface-markWorkbenchChatInformed) | function | ×1 | ×1 | Session *sessionId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link. | `src/frontend/lib/backend/api/workbench.ts:90-92` |
| [`mergeBranch`](api/chat.ts.md#interface-mergeBranch) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:62-64` |
| [`mergeBranch`](api/chat.ts.md#interface-mergeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`moveDocument`](api/documents.ts.md#interface-moveDocument) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:35-37` |
| [`moveDocument`](api/documents.ts.md#interface-moveDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`moveDocumentToFolder`](api/documents.ts.md#interface-moveDocumentToFolder) | function | ×1 | ×1 | Move the stored project file `path` into the file-root `folder`, every project then references the file on disk. | `src/frontend/lib/backend/api/documents.ts:40-42` |
| [`moveDocumentToFolder`](api/documents.ts.md#interface-moveDocumentToFolder) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`moveHistoryItem`](api/chat.ts.md#interface-moveHistoryItem) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:54-56` |
| [`moveHistoryItem`](api/chat.ts.md#interface-moveHistoryItem) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`moveProjectCard`](api/projects.ts.md#interface-moveProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`moveProjectCard`](api/projects.ts.md#interface-moveProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:39-41` |
| [`openDefaultWorktree`](api/git.ts.md#interface-openDefaultWorktree) | function | ×1 | ×1 | Open the inferred default branch without pulling or switching the main checkout. | `src/frontend/lib/backend/api/git.ts:16-18` |
| [`openDefaultWorktree`](api/git.ts.md#interface-openDefaultWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`openPdfAnnotations`](api/canvases.ts.md#interface-openPdfAnnotations) | function | ×1 | ×1 | Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use. | `src/frontend/lib/backend/api/canvases.ts:7-10` |
| [`openPdfAnnotations`](api/canvases.ts.md#interface-openPdfAnnotations) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`openPiSession`](api/pi.ts.md#interface-openPiSession) | re-export | ×1 | ×5 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`openPiSession`](api/pi.ts.md#interface-openPiSession) | function | ×1 | ×5 | Spawn a session in `repo`, or get the already-live one. A 409 rejects with an ApiError whose `code` and `message` are… | `src/frontend/lib/backend/api/pi.ts:128-137` |
| [`openWorkbenchChat`](api/workbench.ts.md#interface-openWorkbenchChat) | re-export | ×1 | ×4 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`openWorkbenchChat`](api/workbench.ts.md#interface-openWorkbenchChat) | function | ×1 | ×4 | Open the Pi chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the… | `src/frontend/lib/backend/api/workbench.ts:73-81` |
| [`overruleDecided`](api/decisions.ts.md#interface-overruleDecided) | function | ×1 | ×1 | Stores the overrule, then delivers it to the decider. 409 once overruled. | `src/frontend/lib/backend/api/decisions.ts:38-40` |
| [`overruleDecided`](api/decisions.ts.md#interface-overruleDecided) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`parseFiles`](api/uploads.ts.md#interface-parseFiles) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/uploads.ts | `src/frontend/lib/backend/api/index.ts:6` |
| [`parseFiles`](api/uploads.ts.md#interface-parseFiles) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/uploads.ts:22-25` |
| [`pastePiVideo`](api/pi.ts.md#interface-pastePiVideo) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`pastePiVideo`](api/pi.ts.md#interface-pastePiVideo) | function | ×1 | ×1 | Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`). | `src/frontend/lib/backend/api/pi.ts:116-119` |
| [`pinPiSession`](api/pi.ts.md#interface-pinPiSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`pinPiSession`](api/pi.ts.md#interface-pinPiSession) | function | ×1 | ×1 | Pin or unpin a session: pinned ones are never evicted or archived automatically (M20). | `src/frontend/lib/backend/api/pi.ts:180-183` |
| [`promoteToTexProject`](api/latex.ts.md#interface-promoteToTexProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`promoteToTexProject`](api/latex.ts.md#interface-promoteToTexProject) | function | ×1 | ×1 | Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder. | `src/frontend/lib/backend/api/latex.ts:42-44` |
| [`readArchitecture`](api/architecture.ts.md#interface-readArchitecture) | function | ×1 | ×1 | The whole model: every view, with saved positions applied; empty for a project without an architecture. | `src/frontend/lib/backend/api/architecture.ts:13-15` |
| [`readArchitecture`](api/architecture.ts.md#interface-readArchitecture) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`readFileRootRendered`](api/fileroots.ts.md#interface-readFileRootRendered) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/fileroots.ts:41-44` |
| [`readFileRootRendered`](api/fileroots.ts.md#interface-readFileRootRendered) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`readShareAccess`](api/shareLinks.ts.md#interface-readShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`readShareAccess`](api/shareLinks.ts.md#interface-readShareAccess) | function | ×1 | ×1 | What the target's live link allows, null without one. | `src/frontend/lib/backend/api/shareLinks.ts:25-27` |
| [`readSharedResource`](api/shareLinks.ts.md#interface-readSharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`readSharedResource`](api/shareLinks.ts.md#interface-readSharedResource) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:38-40` |
| [`removeFileRoot`](api/fileroots.ts.md#interface-removeFileRoot) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/fileroots.ts:32-34` |
| [`removeFileRoot`](api/fileroots.ts.md#interface-removeFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`removeWorktree`](api/git.ts.md#interface-removeWorktree) | function | ×1 | ×2 | Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off. | `src/frontend/lib/backend/api/git.ts:21-23` |
| [`removeWorktree`](api/git.ts.md#interface-removeWorktree) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`renameDocument`](api/documents.ts.md#interface-renameDocument) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:47-49` |
| [`renameDocument`](api/documents.ts.md#interface-renameDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`renameLearnSession`](api/learn.ts.md#interface-renameLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`renameLearnSession`](api/learn.ts.md#interface-renameLearnSession) | function | ×1 | ×1 | Rename a learn session in LearnHarness, resolving to the title it stored. | `src/frontend/lib/backend/api/learn.ts:17-19` |
| [`renameProject`](api/projects.ts.md#interface-renameProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`renameProject`](api/projects.ts.md#interface-renameProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:31-33` |
| [`restorePiSession`](api/pi.ts.md#interface-restorePiSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`restorePiSession`](api/pi.ts.md#interface-restorePiSession) | function | ×1 | ×1 | Move an archived session file back (M9). | `src/frontend/lib/backend/api/pi.ts:174-177` |
| [`revokeShare`](api/shareLinks.ts.md#interface-revokeShare) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`revokeShare`](api/shareLinks.ts.md#interface-revokeShare) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:34-36` |
| [`saveAnimatedBackground`](api/system.ts.md#interface-saveAnimatedBackground) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`saveAnimatedBackground`](api/system.ts.md#interface-saveAnimatedBackground) | function | ×1 | ×1 | Store whether the animated app background shows, for this user. | `src/frontend/lib/backend/api/system.ts:17-19` |
| [`saveChat`](api/projects.ts.md#interface-saveChat) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`saveChat`](api/projects.ts.md#interface-saveChat) | function | ×1 | ×2 | Save a chat to `historyFile`: through its project's tab when it belongs to `projectSlug`, as a plain history otherwise. | `src/frontend/lib/backend/api/projects.ts:60-64` |
| [`saveModelDefaults`](api/models.ts.md#interface-saveModelDefaults) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`saveModelDefaults`](api/models.ts.md#interface-saveModelDefaults) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:30-32` |
| [`saveModelProviders`](api/models.ts.md#interface-saveModelProviders) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`saveModelProviders`](api/models.ts.md#interface-saveModelProviders) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:14-20` |
| [`saveModelTabOrder`](api/models.ts.md#interface-saveModelTabOrder) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`saveModelTabOrder`](api/models.ts.md#interface-saveModelTabOrder) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:22-24` |
| [`savePiSettings`](api/pi.ts.md#interface-savePiSettings) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`savePiSettings`](api/pi.ts.md#interface-savePiSettings) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/pi.ts:215-217` |
| [`savePrompt`](api/models.ts.md#interface-savePrompt) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`savePrompt`](api/models.ts.md#interface-savePrompt) | function | ×1 | ×2 |  | `src/frontend/lib/backend/api/models.ts:51-53` |
| [`savePromptOrder`](api/models.ts.md#interface-savePromptOrder) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`savePromptOrder`](api/models.ts.md#interface-savePromptOrder) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:59-61` |
| [`searchChats`](api/chat.ts.md#interface-searchChats) | function | ×1 | ×1 | Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats. | `src/frontend/lib/backend/api/chat.ts:98-101` |
| [`searchChats`](api/chat.ts.md#interface-searchChats) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`searchPiSessions`](api/pi.ts.md#interface-searchPiSessions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`searchPiSessions`](api/pi.ts.md#interface-searchPiSessions) | function | ×1 | ×1 | Sessions of every repo whose entries match `query`, best first. | `src/frontend/lib/backend/api/pi.ts:98-101` |
| [`setProjectArchived`](api/projects.ts.md#interface-setProjectArchived) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`setProjectArchived`](api/projects.ts.md#interface-setProjectArchived) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:27-29` |
| [`shareLinkUrl`](api/shareLinks.ts.md#interface-shareLinkUrl) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`shareLinkUrl`](api/shareLinks.ts.md#interface-shareLinkUrl) | function | ×1 | ×1 | The page opening a link. The secret rides in the fragment, which browsers never send to the page's host. | `src/frontend/lib/backend/api/shareLinks.ts:51-53` |
| [`sharedCanvasEndpoint`](api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`sharedCanvasEndpoint`](api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:46-48` |
| [`sharedContentUrl`](api/shareLinks.ts.md#interface-sharedContentUrl) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`sharedContentUrl`](api/shareLinks.ts.md#interface-sharedContentUrl) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:42-44` |
| [`shutdownKernel`](api/jupyter.ts.md#interface-shutdownKernel) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/jupyter.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`shutdownKernel`](api/jupyter.ts.md#interface-shutdownKernel) | function | ×1 | ×1 | Shut the kernel of the notebook at `path` down, whether or not one runs. | `src/frontend/lib/backend/api/jupyter.ts:17-19` |
| [`startFactoryPreview`](api/factory.ts.md#interface-startFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/factory.ts:40-42` |
| [`startFactoryPreview`](api/factory.ts.md#interface-startFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`startKernel`](api/jupyter.ts.md#interface-startKernel) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/jupyter.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`startKernel`](api/jupyter.ts.md#interface-startKernel) | function | ×1 | ×2 | Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one. | `src/frontend/lib/backend/api/jupyter.ts:12-14` |
| [`startRedeploy`](api/system.ts.md#interface-startRedeploy) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`startRedeploy`](api/system.ts.md#interface-startRedeploy) | function | ×1 | ×1 | Start the production redeploy, the backend restarts shortly after. Host-access logins only. | `src/frontend/lib/backend/api/system.ts:34-36` |
| [`stopFactoryPreview`](api/factory.ts.md#interface-stopFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/factory.ts:44-46` |
| [`stopFactoryPreview`](api/factory.ts.md#interface-stopFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`storeDrawing`](api/documents.ts.md#interface-storeDrawing) | function | ×1 | ×1 | Store a rendered canvas (.jpg) as a database asset. | `src/frontend/lib/backend/api/documents.ts:63-65` |
| [`storeDrawing`](api/documents.ts.md#interface-storeDrawing) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`storeWorkbenchImage`](api/workbench.ts.md#interface-storeWorkbenchImage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`storeWorkbenchImage`](api/workbench.ts.md#interface-storeWorkbenchImage) | function | ×1 | ×1 | Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder… | `src/frontend/lib/backend/api/workbench.ts:27-29` |
| [`submitCanvasMutations`](api/canvases.ts.md#interface-submitCanvasMutations) | function | ×1 | ×1 | Resolves with the revision holding these mutations; the stream delivers their content. | `src/frontend/lib/backend/api/canvases.ts:25-27` |
| [`submitCanvasMutations`](api/canvases.ts.md#interface-submitCanvasMutations) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`transcribeDictation`](api/system.ts.md#interface-transcribeDictation) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`transcribeDictation`](api/system.ts.md#interface-transcribeDictation) | function | ×1 | ×2 | Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence. | `src/frontend/lib/backend/api/system.ts:29-31` |
| [`uploadFactoryImage`](api/factory.ts.md#interface-uploadFactoryImage) | function | ×1 | ×1 | Store an image for a task's request or message on the host, resolves to its absolute path. | `src/frontend/lib/backend/api/factory.ts:49-52` |
| [`uploadFactoryImage`](api/factory.ts.md#interface-uploadFactoryImage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:19` |

**`callFactory`** · `src/frontend/lib/backend/api/factory.ts:12-19` · function · ×18 files · ×33 uses

```ts
export function callFactory<T>(
  action: FactoryActionName,
  params: Record<string, unknown> = {},
  options: { origin?: string } = {},
): Promise<T>
```

Run the core's action `action` with `params` and answer its result as is. A refusal throws `ApiError` with the
core's one-sentence message, its `code` (`invalid`, `not_found`, `busy`, `refused`, `failed`) and its `detail`
(`{force: true}` on a removal `force` would allow). `options.origin` names the calling Pi session, sent beside the
params: the factory reads it from the CLI's environment, never from params.

**`callFactory`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×18 files · ×33 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](api/factory.ts.md#interface-callFactory)

**`ApiError`** · `src/frontend/lib/backend/api/http.ts:11-16` · class · ×14 files · ×17 uses

```ts
export class ApiError extends Error
```

Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and
`detail` of a `{detail: {code, message, detail?}}` body (the factory core's refusals).

**`ApiError`** · `src/frontend/lib/backend/api/index.ts:2` · re-export · ×14 files · ×17 uses

Defined in [`src/frontend/lib/backend/api/http.ts`](api/http.ts.md#interface-ApiError)

**`loadFileViewerText`** · `src/frontend/lib/backend/api/fileroots.ts:51-54` · function · ×8 files · ×13 uses

```ts
export async function loadFileViewerText(path: string): Promise<string>
```

Read a file's text content (markdown / unknown-treated-as-text).

**`loadFileViewerText`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×8 files · ×13 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](api/fileroots.ts.md#interface-loadFileViewerText)

**`PiSessionInfo`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×7 files · ×39 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-PiSessionInfo)

**`PiSessionInfo`** · `src/frontend/lib/backend/api/pi.ts:18-39` · interface · ×7 files · ×39 uses

```ts
export interface PiSessionInfo
```

One Pi session file as pi-host reports it, ISO timestamps.

**`writeRootFile`** · `src/frontend/lib/backend/api/fileroots.ts:46-48` · function · ×6 files · ×6 uses

```ts
export async function writeRootFile(path: string, content: string): Promise<void>
```

**`writeRootFile`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×6 files · ×6 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](api/fileroots.ts.md#interface-writeRootFile)

**`PiRepository`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×5 files · ×13 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-PiRepository)

**`PiRepository`** · `src/frontend/lib/backend/api/pi.ts:5-8` · interface · ×5 files · ×13 uses

```ts
export interface PiRepository
```

**`writeDocument`** · `src/frontend/lib/backend/api/documents.ts:51-53` · function · ×5 files · ×6 uses

```ts
export async function writeDocument(slug: string, name: string, content: string = ""): Promise<ProjectDocument>
```

**`writeDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×5 files · ×6 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](api/documents.ts.md#interface-writeDocument)

**`CanvasEndpoint`** · `src/frontend/lib/backend/api/canvases.ts:13` · type · ×4 files · ×7 uses

```ts
export type CanvasEndpoint
```

API path of one canvas's snapshot, `/mutations` and `/stream` routes: the owner's by key, or a share link's.

**`ChatListing`** · `src/frontend/lib/backend/api/chat.ts:71-76` · interface · ×3 files · ×10 uses

```ts
export interface ChatListing
```

A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take.

**`ChatListing`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×3 files · ×10 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md#interface-ChatListing)

**`PiSessionOptions`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×3 files · ×5 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-PiSessionOptions)

**`PiSessionOptions`** · `src/frontend/lib/backend/api/pi.ts:51-56` · interface · ×3 files · ×5 uses

```ts
export interface PiSessionOptions
```

Model and thinking level a new session starts with, Pi's defaults when omitted.

**`canvasEndpoint`** · `src/frontend/lib/backend/api/canvases.ts:15-17` · function · ×3 files · ×3 uses

```ts
export function canvasEndpoint(canvasKey: string): CanvasEndpoint
```

**`canvasEndpoint`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](api/canvases.ts.md#interface-canvasEndpoint)

**`fetchPiCatalog`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md#interface-fetchPiCatalog)

**`fetchPiCatalog`** · `src/frontend/lib/backend/api/models.ts:26-28` · function · ×3 files · ×3 uses

```ts
export async function fetchPiCatalog(refresh = false): Promise<PiCatalog>
```

**`fetchPiSessionEntries`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-fetchPiSessionEntries)

**`fetchPiSessionEntries`** · `src/frontend/lib/backend/api/pi.ts:201-204` · function · ×3 files · ×3 uses

```ts
export async function fetchPiSessionEntries(sessionId: string, options: { turns?: number } = {}): Promise<PiSessionEntries>
```

The persisted entries of a session, read from its file: no child attaches. `turns` keeps only the active branch's last ones.

**`uploadFile`** · `src/frontend/lib/backend/api/index.ts:6` · re-export · ×3 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/uploads.ts`](api/uploads.ts.md#interface-uploadFile)

**`uploadFile`** · `src/frontend/lib/backend/api/uploads.ts:12-15` · function · ×3 files · ×4 uses

```ts
export async function uploadFile(chatId: string, file: File, slug: string | null = null, overwrite = false): Promise<Attachment>
```

**`writeArchitectureSource`** · `src/frontend/lib/backend/api/architecture.ts:23-25` · function · ×3 files · ×3 uses

```ts
export function writeArchitectureSource(slug: string, path: string, content: string): Promise<ArchitectureWorkspace>
```

Replaces `path` with `content`; rejected unless the model then parses without errors.

**`writeArchitectureSource`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](api/architecture.ts.md#interface-writeArchitectureSource)

**`writeBinaryDocument`** · `src/frontend/lib/backend/api/documents.ts:55-60` · function · ×3 files · ×3 uses

```ts
export async function writeBinaryDocument(slug: string, filename: string, blob: Blob): Promise<ProjectDocument>
```

**`writeBinaryDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](api/documents.ts.md#interface-writeBinaryDocument)

**`CanvasEndpoint`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](api/canvases.ts.md#interface-CanvasEndpoint)

**`PiFileScope`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-PiFileScope)

**`PiFileScope`** · `src/frontend/lib/backend/api/pi.ts:45` · type · ×2 files · ×4 uses

```ts
export type PiFileScope
```

Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd).

**`PiSessionMatch`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×2 files · ×8 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-PiSessionMatch)

**`PiSessionMatch`** · `src/frontend/lib/backend/api/pi.ts:59-66` · interface · ×2 files · ×8 uses

```ts
export interface PiSessionMatch
```

One hit in a session: the `ordinal`th match (text order) in the user or assistant text of entry `entryId`, with the text around it.

**`addFileRoot`** · `src/frontend/lib/backend/api/fileroots.ts:23-25` · function · ×2 files · ×2 uses

```ts
export async function addFileRoot(path: string): Promise<RootTree>
```

**`addFileRoot`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](api/fileroots.ts.md#interface-addFileRoot)

**`applyArchitectureOperations`** · `src/frontend/lib/backend/api/architecture.ts:18-20` · function · ×2 files · ×3 uses

```ts
export function applyArchitectureOperations(slug: string, ops: ArchitectureOperation[], file: string | null): Promise<ArchitectureWorkspace>
```

`file` is the editing window's source, where top-level elements drawn there are written; null for ops that name their own file, e.g. creating a system.

**`applyArchitectureOperations`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](api/architecture.ts.md#interface-applyArchitectureOperations)

**`archivePiSession`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-archivePiSession)

**`archivePiSession`** · `src/frontend/lib/backend/api/pi.ts:168-171` · function · ×2 files · ×3 uses

```ts
export async function archivePiSession(sessionId: string): Promise<PiSessionInfo>
```

Move a session file into the archive (M9).

**`closePiSession`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-closePiSession)

**`closePiSession`** · `src/frontend/lib/backend/api/pi.ts:145-147` · function · ×2 files · ×3 uses

```ts
export function closePiSession(sessionId: string): Promise<void>
```

Stop the session's Pi child, its file stays.

**`createChatStream`** · `src/frontend/lib/backend/api/chat.ts:9-28` · function · ×2 files · ×2 uses

```ts
export function createChatStream(req: ChatRequest): SSEStreamResult
```

Tools and tool options are sent only when at least one tool is offered.

**`createChatStream`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md#interface-createChatStream)

**`currentConnectionPool`** · `src/frontend/lib/backend/api/http.ts:52-54` · function · ×2 files · ×2 uses

```ts
export function currentConnectionPool(): number
```

**`currentConnectionPool`** · `src/frontend/lib/backend/api/index.ts:2` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/http.ts`](api/http.ts.md#interface-currentConnectionPool)

**`fetchModels`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md#interface-fetchModels)

**`fetchModels`** · `src/frontend/lib/backend/api/models.ts:6-8` · function · ×2 files · ×2 uses

```ts
export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse>
```

**`fetchPiSessions`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-fetchPiSessions)

**`fetchPiSessions`** · `src/frontend/lib/backend/api/pi.ts:88-95` · function · ×2 files · ×3 uses

```ts
export async function fetchPiSessions(repo?: string, options: { archived?: boolean } = {}): Promise<PiSessionInfo[]>
```

Sessions newest first: of `repo`, of every repo when omitted, the archived ones with `archived`.

**`fetchPrompts`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md#interface-fetchPrompts)

**`fetchPrompts`** · `src/frontend/lib/backend/api/models.ts:34-37` · function · ×2 files · ×2 uses

```ts
export async function fetchPrompts(signal?: AbortSignal): Promise<Record<string, string>>
```

**`fetchRootDiffFiles`** · `src/frontend/lib/backend/api/git.ts:31-33` · function · ×2 files · ×2 uses

```ts
export async function fetchRootDiffFiles(root: string, counts = true): Promise<RootDiffFiles>
```

Files of the git working tree at a mounted root that differ from HEAD.

**`fetchRootDiffFiles`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](api/git.ts.md#interface-fetchRootDiffFiles)

**`fileRootTree`** · `src/frontend/lib/backend/api/fileroots.ts:19-21` · function · ×2 files · ×2 uses

```ts
export async function fileRootTree(worktrees: string[] = [], signal?: AbortSignal): Promise<RootTree>
```

Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead.

**`fileRootTree`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](api/fileroots.ts.md#interface-fileRootTree)

**`leaveConnectionPool`** · `src/frontend/lib/backend/api/http.ts:57-59` · function · ×2 files · ×2 uses

```ts
export function leaveConnectionPool(pool: number): void
```

Send later requests over a fresh connection, once per stuck pool however many callers report it.

**`leaveConnectionPool`** · `src/frontend/lib/backend/api/index.ts:2` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/http.ts`](api/http.ts.md#interface-leaveConnectionPool)

**`loadChatHistory`** · `src/frontend/lib/backend/api/chat.ts:38-40` · function · ×2 files · ×2 uses

```ts
export async function loadChatHistory(filename: string): Promise<ChatHistory>
```

**`loadChatHistory`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md#interface-loadChatHistory)

**`prepareWorkbench`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-prepareWorkbench)

**`prepareWorkbench`** · `src/frontend/lib/backend/api/workbench.ts:13-15` · function · ×2 files · ×2 uses

```ts
export function prepareWorkbench(path: string): Promise<PreparedWorkbench>
```

Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back.

**`readMemory`** · `src/frontend/lib/backend/api/index.ts:14` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/memory.ts`](api/memory.ts.md#interface-readMemory)

**`readMemory`** · `src/frontend/lib/backend/api/memory.ts:12-14` · function · ×2 files · ×2 uses

```ts
export async function readMemory(memoryStore: string, path: string): Promise<MemoryRead>
```

A memory's description and active facts, or a document's text when `path` ends in `.md`.

**`removeDocument`** · `src/frontend/lib/backend/api/documents.ts:31-33` · function · ×2 files · ×2 uses

```ts
export async function removeDocument(slug: string, path: string): Promise<string[]>
```

Delete `path` from project `slug`; resolves with the keys and absolute paths that are gone (a mounted file only unlinked stays out).

**`removeDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](api/documents.ts.md#interface-removeDocument)

**`ChatSearchHit`** · `src/frontend/lib/backend/api/chat.ts:87-89` · interface · ×1 files · ×1 uses

```ts
export interface ChatSearchHit extends ChatListing
```

A chat holding the query, with its matches (capped per chat by the backend).

**`ChatSearchHit`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md#interface-ChatSearchHit)

**`ChatSearchMatch`** · `src/frontend/lib/backend/api/chat.ts:79-84` · interface · ×1 files · ×1 uses

```ts
export interface ChatSearchMatch
```

One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text.

**`ChatSearchMatch`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md#interface-ChatSearchMatch)

**`LearnDeleteMode`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](api/learn.ts.md#interface-LearnDeleteMode)

**`LearnDeleteMode`** · `src/frontend/lib/backend/api/learn.ts:22` · type · ×1 files · ×2 uses

```ts
export type LearnDeleteMode
```

How a learn session is deleted: its Knowledge stays in the graph, or (LearnHarness's "Also remove its graph traces") goes too.

**`OpenedWorkbenchChat`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-OpenedWorkbenchChat)

**`OpenedWorkbenchChat`** · `src/frontend/lib/backend/api/workbench.ts:49-55` · interface · ×1 files · ×3 uses

```ts
export interface OpenedWorkbenchChat
```

An opened workbench chat: its live Pi `document` session, the file's link, its kind, folder and, for a PDF, its text.

**`PiLiveStatus`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-PiLiveStatus)

**`PiLiveStatus`** · `src/frontend/lib/backend/api/pi.ts:11-15` · interface · ×1 files · ×1 uses

```ts
export interface PiLiveStatus
```

Live child of a session: whether a run streams, waits on a dialog, and how many clients watch.

**`PiProfile`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-PiProfile)

**`PiProfile`** · `src/frontend/lib/backend/api/pi.ts:42` · type · ×1 files · ×3 uses

```ts
export type PiProfile
```

What a session runs as: a coding agent in a repo, or a workbench chat about one document.

**`PiSearchHit`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-PiSearchHit)

**`PiSearchHit`** · `src/frontend/lib/backend/api/pi.ts:69-74` · interface · ×1 files · ×1 uses

```ts
export interface PiSearchHit
```

A session matching a search, with the matched text and the entry it sits in, and its best few hits (pi-host `GET /search`, M24).

**`PiSessionEntries`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-PiSessionEntries)

**`PiSessionEntries`** · `src/frontend/lib/backend/api/pi.ts:195-198` · interface · ×1 files · ×1 uses

```ts
export interface PiSessionEntries
```

Every entry of a session in append order, all branches, and the current leaf: pi's `get_entries` shape.

**`PiSessionEntry`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-PiSessionEntry)

**`PiSessionEntry`** · `src/frontend/lib/backend/api/pi.ts:186-192` · interface · ×1 files · ×1 uses

```ts
export interface PiSessionEntry
```

A persisted session entry (pi docs `session-format.md`), its type-specific fields untyped.

**`PreparedWorkbench`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-PreparedWorkbench)

**`PreparedWorkbench`** · `src/frontend/lib/backend/api/workbench.ts:8-10` · interface · ×1 files · ×2 uses

```ts
export interface PreparedWorkbench
```

What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives it from the path.

**`RenamedDocument`** · `src/frontend/lib/backend/api/documents.ts:45` · type · ×1 files · ×1 uses

```ts
export type RenamedDocument
```

The renamed document, and the absolute paths of other files the rename rewrote to follow it (references to it).

**`RenamedDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](api/documents.ts.md#interface-RenamedDocument)

**`ShareAccess`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](api/shareLinks.ts.md#interface-ShareAccess)

**`ShareAccess`** · `src/frontend/lib/backend/api/shareLinks.ts:7` · type · ×1 files · ×1 uses

```ts
export type ShareAccess
```

**`ShareTarget`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](api/shareLinks.ts.md#interface-ShareTarget)

**`ShareTarget`** · `src/frontend/lib/backend/api/shareLinks.ts:10-13` · interface · ×1 files · ×2 uses

```ts
export interface ShareTarget
```

One shareable resource of the owner: a document key or an asset path.

**`SharedResource`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](api/shareLinks.ts.md#interface-SharedResource)

**`SharedResource`** · `src/frontend/lib/backend/api/shareLinks.ts:16-19` · interface · ×1 files · ×1 uses

```ts
export interface SharedResource
```

What a link opens and how. Only the resource's name is shown, never the owner's key.

**`addDocument`** · `src/frontend/lib/backend/api/documents.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function addDocument(slug: string, path: string): Promise<ProjectDocument>
```

**`addDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](api/documents.ts.md#interface-addDocument)

**`addProjectCard`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](api/projects.ts.md#interface-addProjectCard)

**`addProjectCard`** · `src/frontend/lib/backend/api/projects.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function addProjectCard(name: string, title: string, description: string = "", state: string = "backlog"): Promise<KanbanCard>
```

**`addRootFilesToProject`** · `src/frontend/lib/backend/api/documents.ts:10-12` · function · ×1 files · ×1 uses

```ts
export async function addRootFilesToProject(slug: string, paths: string[]): Promise<ProjectDocument[]>
```

Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders expand to their valid files.

**`addRootFilesToProject`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](api/documents.ts.md#interface-addRootFilesToProject)

**`answerAsk`** · `src/frontend/lib/backend/api/decisions.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function answerAsk(askId: string, choice: AskAnswerChoice): Promise<Ask>
```

Stores the answer, then delivers it; the returned ask's `delivery` says whether it reached the asker. 409 once answered.

**`answerAsk`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/decisions.ts`](api/decisions.ts.md#interface-answerAsk)

**`applyMemoryOps`** · `src/frontend/lib/backend/api/index.ts:14` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/memory.ts`](api/memory.ts.md#interface-applyMemoryOps)

**`applyMemoryOps`** · `src/frontend/lib/backend/api/memory.ts:17-20` · function · ×1 files · ×1 uses

```ts
export async function applyMemoryOps(memoryStore: string, ops: MemoryOp[]): Promise<MemoryOpResult[]>
```

Apply `ops` in order; a failing op is reported in its result and the others still apply.

**`assignLearnSession`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](api/learn.ts.md#interface-assignLearnSession)

**`assignLearnSession`** · `src/frontend/lib/backend/api/learn.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function assignLearnSession(sessionId: string, projectSlug: string | null): Promise<void>
```

Group a learn session under `projectSlug` (out of any other project), or under none.

**`attachRootFile`** · `src/frontend/lib/backend/api/fileroots.ts:57-63` · function · ×1 files · ×1 uses

```ts
export async function attachRootFile(path: string): Promise<Attachment>
```

Attach a FileRoots file as a live reference: no copy, content is read from the source.

**`attachRootFile`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](api/fileroots.ts.md#interface-attachRootFile)

**`browseDirectories`** · `src/frontend/lib/backend/api/fileroots.ts:37-39` · function · ×1 files · ×1 uses

```ts
export async function browseDirectories(path: string): Promise<DirectoryListing>
```

List a backend directory for picking a workspace; `~` is the backend user's home.

**`browseDirectories`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](api/fileroots.ts.md#interface-browseDirectories)

**`buildLatex`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-buildLatex)

**`buildLatex`** · `src/frontend/lib/backend/api/latex.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function buildLatex(path: string): Promise<LatexBuild>
```

Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError 503.

**`cascadeDelete`** · `src/frontend/lib/backend/api/chat.ts:66-68` · function · ×1 files · ×1 uses

```ts
export async function cascadeDelete(filename: string): Promise<{ status: string; deleted: string[] }>
```

**`cascadeDelete`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md#interface-cascadeDelete)

**`chooseTexRoot`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-chooseTexRoot)

**`chooseTexRoot`** · `src/frontend/lib/backend/api/latex.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function chooseTexRoot(path: string, root: string): Promise<TexProject>
```

Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project.

**`cloneFileRoot`** · `src/frontend/lib/backend/api/fileroots.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function cloneFileRoot(url: string): Promise<RootTree>
```

Clone an https or ssh git link into `~/git/<repository>` on the backend host and mount it.

**`cloneFileRoot`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](api/fileroots.ts.md#interface-cloneFileRoot)

**`createArchitectureSource`** · `src/frontend/lib/backend/api/architecture.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function createArchitectureSource(slug: string, path: string): Promise<ArchitectureWorkspace>
```

Adds a source file exactly as named, empty: for writing `.c4` by hand.

**`createArchitectureSource`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](api/architecture.ts.md#interface-createArchitectureSource)

**`createBranch`** · `src/frontend/lib/backend/api/chat.ts:58-60` · function · ×1 files · ×1 uses

```ts
export async function createBranch(parentFile: string, branchMessageIdx: number): Promise<{ status: string; child_file: string; chat_id: string }>
```

**`createBranch`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md#interface-createBranch)

**`createOCRStream`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](api/system.ts.md#interface-createOCRStream)

**`createOCRStream`** · `src/frontend/lib/backend/api/system.ts:21-26` · function · ×1 files · ×1 uses

```ts
export function createOCRStream(
  imgBase64: string,
  model?: string
): SSEStreamResult
```

**`createProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](api/projects.ts.md#interface-createProject)

**`createProject`** · `src/frontend/lib/backend/api/projects.ts:19-21` · function · ×1 files · ×1 uses

```ts
export async function createProject(name: string): Promise<ProjectData>
```

**`createShare`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](api/shareLinks.ts.md#interface-createShare)

**`createShare`** · `src/frontend/lib/backend/api/shareLinks.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function createShare(target: ShareTarget): Promise<{ secret: string; access: ShareAccess }>
```

Issue the target's link secret, replacing any previous link. The backend never shows it again.

**`createTexProjectFile`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-createTexProjectFile)

**`createTexProjectFile`** · `src/frontend/lib/backend/api/latex.ts:37-39` · function · ×1 files · ×1 uses

```ts
export async function createTexProjectFile(folder: string, name: string): Promise<string>
```

Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path.

**`createWorkbenchDocument`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-createWorkbenchDocument)

**`createWorkbenchDocument`** · `src/frontend/lib/backend/api/workbench.ts:22-24` · function · ×1 files · ×1 uses

```ts
export async function createWorkbenchDocument(slug: string, name: string, template?: string): Promise<string>
```

Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path.

- *template* names a LaTeX template set: the document becomes a presentation folder `<stem>/main.tex` with the theme beside it

**`createWorktree`** · `src/frontend/lib/backend/api/git.ts:11-13` · function · ×1 files · ×1 uses

```ts
export async function createWorktree(root: string, name: string, base: string): Promise<RootFile>
```

Pull `base`, then branch worktree `name` off it, returns the new worktree's path.

**`createWorktree`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](api/git.ts.md#interface-createWorktree)

**`deleteArchitectureSources`** · `src/frontend/lib/backend/api/architecture.ts:33-35` · function · ×1 files · ×1 uses

```ts
export function deleteArchitectureSources(slug: string, paths: string[]): Promise<ArchitectureWorkspace>
```

Deletes the files together, rejected while the remaining files still use what they declare.

**`deleteArchitectureSources`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](api/architecture.ts.md#interface-deleteArchitectureSources)

**`deleteAttachment`** · `src/frontend/lib/backend/api/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/uploads.ts`](api/uploads.ts.md#interface-deleteAttachment)

**`deleteAttachment`** · `src/frontend/lib/backend/api/uploads.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function deleteAttachment(chatId: string, filename: string, slug: string | null = null): Promise<void>
```

**`deleteLearnSession`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](api/learn.ts.md#interface-deleteLearnSession)

**`deleteLearnSession`** · `src/frontend/lib/backend/api/learn.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function deleteLearnSession(sessionId: string, mode: LearnDeleteMode = "preserve-graph"): Promise<void>
```

Delete a learn session in LearnHarness and drop it from its project.

**`deletePiSession`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-deletePiSession)

**`deletePiSession`** · `src/frontend/lib/backend/api/pi.ts:140-142` · function · ×1 files · ×1 uses

```ts
export function deletePiSession(sessionId: string): Promise<void>
```

Delete a session file for good.

**`deletePiTurn`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-deletePiTurn)

**`deletePiTurn`** · `src/frontend/lib/backend/api/pi.ts:154-165` · function · ×1 files · ×1 uses

```ts
export async function deletePiTurn(sessionId: string, entryId: string, through: "turn" | "end"): Promise<{ removedEntries: number; notRemoved: string[] }>
```

Delete the turn that `entryId` (a user prompt) starts for good: `through: "turn"` that turn, `"end"` it and every later one.
`notRemoved`: the pastes and media files a cleanup after the rewrite could not remove, still on disk.
A 409 rejects with an ApiError whose `code` and `message` are the reason: `"running" | "compacted" | "locked" | "changed"`.

**`deleteProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](api/projects.ts.md#interface-deleteProject)

**`deleteProject`** · `src/frontend/lib/backend/api/projects.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function deleteProject(name: string): Promise<void>
```

**`deleteProjectCard`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](api/projects.ts.md#interface-deleteProjectCard)

**`deleteProjectCard`** · `src/frontend/lib/backend/api/projects.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function deleteProjectCard(name: string, cardId: string): Promise<void>
```

**`deletePrompt`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md#interface-deletePrompt)

**`deletePrompt`** · `src/frontend/lib/backend/api/models.ts:55-57` · function · ×1 files · ×1 uses

```ts
export async function deletePrompt(slug: string): Promise<void>
```

**`deleteWorktreeBranch`** · `src/frontend/lib/backend/api/git.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function deleteWorktreeBranch(root: string, branch: string, force = false): Promise<void>
```

Throws ApiError 409 when the branch is not fully merged and `force` is off.

**`deleteWorktreeBranch`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](api/git.ts.md#interface-deleteWorktreeBranch)

**`exportLearnSession`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](api/learn.ts.md#interface-exportLearnSession)

**`exportLearnSession`** · `src/frontend/lib/backend/api/learn.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function exportLearnSession(sessionId: string): Promise<{ filename: string; markdown: string }>
```

A learn session as LearnHarness exports it: one Markdown document and the file name it suggests.

**`fetchBackendConfig`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](api/system.ts.md#interface-fetchBackendConfig)

**`fetchBackendConfig`** · `src/frontend/lib/backend/api/system.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function fetchBackendConfig(signal?: AbortSignal): Promise<BackendConfig>
```

**`fetchBranchMeta`** · `src/frontend/lib/backend/api/chat.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function fetchBranchMeta(signal?: AbortSignal): Promise<Record<string, BranchMeta>>
```

**`fetchBranchMeta`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md#interface-fetchBranchMeta)

**`fetchKernelSpecs`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/jupyter.ts`](api/jupyter.ts.md#interface-fetchKernelSpecs)

**`fetchKernelSpecs`** · `src/frontend/lib/backend/api/jupyter.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function fetchKernelSpecs(path: string, signal?: AbortSignal): Promise<KernelSpecs>
```

The kernel environments for the notebook at absolute `path`, and the one it opens with.

**`fetchLearnSessions`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](api/learn.ts.md#interface-fetchLearnSessions)

**`fetchLearnSessions`** · `src/frontend/lib/backend/api/learn.ts:7-9` · function · ×1 files · ×1 uses

```ts
export async function fetchLearnSessions(signal?: AbortSignal): Promise<LearnSession[]>
```

Every learn session with the project it is grouped under. Host-access logins only.

**`fetchPiFiles`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-fetchPiFiles)

**`fetchPiFiles`** · `src/frontend/lib/backend/api/pi.ts:109-113` · function · ×1 files · ×1 uses

```ts
export async function fetchPiFiles(scope: PiFileScope): Promise<string[]>
```

Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion.

**`fetchPiPackages`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-fetchPiPackages)

**`fetchPiPackages`** · `src/frontend/lib/backend/api/pi.ts:225-227` · function · ×1 files · ×1 uses

```ts
export async function fetchPiPackages(signal?: AbortSignal): Promise<PiInstalledPackage[]>
```

**`fetchPiRepositories`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-fetchPiRepositories)

**`fetchPiRepositories`** · `src/frontend/lib/backend/api/pi.ts:83-85` · function · ×1 files · ×1 uses

```ts
export async function fetchPiRepositories(): Promise<PiRepository[]>
```

Git checkouts directly under `~/git` a Pi session may start in.

**`fetchPiSessionMatches`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-fetchPiSessionMatches)

**`fetchPiSessionMatches`** · `src/frontend/lib/backend/api/pi.ts:104-106` · function · ×1 files · ×1 uses

```ts
export async function fetchPiSessionMatches(sessionId: string, query: string, limit = 100, signal?: AbortSignal): Promise<PiSessionMatches>
```

The best `limit` hits of one session's transcript for `query`, best first.

**`fetchPiSettings`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-fetchPiSettings)

**`fetchPiSettings`** · `src/frontend/lib/backend/api/pi.ts:211-213` · function · ×1 files · ×1 uses

```ts
export async function fetchPiSettings(signal?: AbortSignal): Promise<PiSettings>
```

**`fetchPromptBlocks`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md#interface-fetchPromptBlocks)

**`fetchPromptBlocks`** · `src/frontend/lib/backend/api/models.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptBlocks(): Promise<Record<string, string>>
```

**`fetchPromptList`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md#interface-fetchPromptList)

**`fetchPromptList`** · `src/frontend/lib/backend/api/models.ts:39-41` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptList(): Promise<PromptMeta[]>
```

**`fetchPromptRaw`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md#interface-fetchPromptRaw)

**`fetchPromptRaw`** · `src/frontend/lib/backend/api/models.ts:47-49` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptRaw(slug: string): Promise<{ slug: string; content: string }>
```

**`fetchProviderUsage`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](api/system.ts.md#interface-fetchProviderUsage)

**`fetchProviderUsage`** · `src/frontend/lib/backend/api/system.ts:8-10` · function · ×1 files · ×1 uses

```ts
export async function fetchProviderUsage(refresh = false): Promise<{ reports: ProviderUsageReport[] }>
```

Subscription usage per Pi login; `refresh` skips the server's 5 minute cache.

**`fetchReasoningLevels`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md#interface-fetchReasoningLevels)

**`fetchReasoningLevels`** · `src/frontend/lib/backend/api/models.ts:10-12` · function · ×1 files · ×1 uses

```ts
export async function fetchReasoningLevels(model: string, signal?: AbortSignal): Promise<ReasoningLevels>
```

**`fetchRootDiffContent`** · `src/frontend/lib/backend/api/git.ts:40-42` · function · ×1 files · ×1 uses

```ts
export async function fetchRootDiffContent(root: string, path: string): Promise<{ base_content: string; content: string }>
```

**`fetchRootDiffContent`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](api/git.ts.md#interface-fetchRootDiffContent)

**`fetchRootFileDiff`** · `src/frontend/lib/backend/api/git.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function fetchRootFileDiff(root: string, path: string): Promise<{ supported: boolean; status?: DiffStatus; patch?: string }>
```

Unified patch of one changed file, `supported` is false for binary or oversized files.

**`fetchRootFileDiff`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](api/git.ts.md#interface-fetchRootFileDiff)

**`fetchWorkbenchChats`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-fetchWorkbenchChats)

**`fetchWorkbenchChats`** · `src/frontend/lib/backend/api/workbench.ts:84-87` · function · ×1 files · ×1 uses

```ts
export async function fetchWorkbenchChats(path: string): Promise<{ link: WorkbenchChatLink; sessions: PiSessionInfo[] }>
```

The file's chat link and the linked Pi sessions pi-host still has, in link order.

**`fetchWorktrees`** · `src/frontend/lib/backend/api/git.ts:6-8` · function · ×1 files · ×1 uses

```ts
export async function fetchWorktrees(root: string): Promise<WorktreeList>
```

**`fetchWorktrees`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](api/git.ts.md#interface-fetchWorktrees)

**`fileRootsEnabled`** · `src/frontend/lib/backend/api/fileroots.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function fileRootsEnabled(signal?: AbortSignal): Promise<{ enabled: boolean }>
```

Whether any file root is mounted, without listing its files.

**`fileRootsEnabled`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](api/fileroots.ts.md#interface-fileRootsEnabled)

**`findSlideEnd`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-findSlideEnd)

**`findSlideEnd`** · `src/frontend/lib/backend/api/latex.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function findSlideEnd(root: string, page: number): Promise<SynctexSource>
```

The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor makes "Add slide" put the next frame: the slide's `\end{frame}`, or the heading of a theme's chapter slide. Rejects with ApiError 404 when there is none, 403 for a file outside the roots.

**`findSynctexSource`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-findSynctexSource)

**`findSynctexSource`** · `src/frontend/lib/backend/api/latex.ts:17-19` · function · ×1 files · ×1 uses

```ts
export function findSynctexSource(root: string, page: number, x: number, y: number, word = "", offset = 0, occurrence = 0): Promise<SynctexClickedSource>
```

The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page* of the PDF the root at absolute *root* built. The double-clicked *word* picks its own line of a beamer frame, whose whole body SyncTeX puts on `\end{frame}`, then the clicked character's 0-based *offset* in it and the word's 0-based *occurrence* among equal words of its rendered line give the column. Rejects with ApiError 404 when there is none, 503 without `synctex`.

**`findSynctexView`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-findSynctexView)

**`findSynctexView`** · `src/frontend/lib/backend/api/latex.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function findSynctexView(root: string, file: string, line: number): Promise<SynctexView>
```

The PDF spot SyncTeX finds for 1-based *line* of the source *file* (absolute) in the PDF the root at absolute *root* built. Rejects with ApiError 404 when there is none, 403 for a file outside the roots, 503 without `synctex`.

**`getFactoryActions`** · `src/frontend/lib/backend/api/factory.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function getFactoryActions(): Promise<FactoryActions>
```

The core's actions with their parameter schemas.

**`getFactoryActions`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](api/factory.ts.md#interface-getFactoryActions)

**`getFactoryPreview`** · `src/frontend/lib/backend/api/factory.ts:36-38` · function · ×1 files · ×2 uses

```ts
export function getFactoryPreview(id: string): Promise<FactoryPreview | null>
```

The task's preview, null when none was started.

**`getFactoryPreview`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](api/factory.ts.md#interface-getFactoryPreview)

**`getFactoryTaskDiff`** · `src/frontend/lib/backend/api/factory.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function getFactoryTaskDiff(id: string): Promise<FactoryTaskDiff>
```

The backend's diff of the task's code against where it branched off its target.

**`getFactoryTaskDiff`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](api/factory.ts.md#interface-getFactoryTaskDiff)

**`listAllChats`** · `src/frontend/lib/backend/api/chat.ts:92-95` · function · ×1 files · ×1 uses

```ts
export async function listAllChats(signal?: AbortSignal): Promise<ChatListing[]>
```

Every chat of the login, newest first.

**`listAllChats`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md#interface-listAllChats)

**`listAllDocuments`** · `src/frontend/lib/backend/api/documents.ts:18-20` · function · ×1 files · ×1 uses

```ts
export async function listAllDocuments(): Promise<ProjectDocument[]>
```

**`listAllDocuments`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](api/documents.ts.md#interface-listAllDocuments)

**`listChatHistories`** · `src/frontend/lib/backend/api/chat.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function listChatHistories(signal?: AbortSignal): Promise<ChatHistoriesResponse>
```

**`listChatHistories`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md#interface-listChatHistories)

**`listDecided`** · `src/frontend/lib/backend/api/decisions.ts:28-31` · function · ×1 files · ×1 uses

```ts
export async function listDecided(origin: string | null = null): Promise<DecidedEntry[]>
```

Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first.

**`listDecided`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/decisions.ts`](api/decisions.ts.md#interface-listDecided)

**`listMemories`** · `src/frontend/lib/backend/api/index.ts:14` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/memory.ts`](api/memory.ts.md#interface-listMemories)

**`listMemories`** · `src/frontend/lib/backend/api/memory.ts:7-9` · function · ×1 files · ×3 uses

```ts
export async function listMemories(memoryStore = "", path = ""): Promise<MemoryListing>
```

Top-level memory_stores of the root when `memoryStore` is empty, else one level of that memory_store.

**`listNotes`** · `src/frontend/lib/backend/api/documents.ts:22-24` · function · ×1 files · ×1 uses

```ts
export async function listNotes(signal?: AbortSignal): Promise<ProjectDocument[]>
```

**`listNotes`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](api/documents.ts.md#interface-listNotes)

**`listOpenAsks`** · `src/frontend/lib/backend/api/decisions.ts:13-16` · function · ×1 files · ×1 uses

```ts
export async function listOpenAsks(): Promise<Ask[]>
```

The open asks, oldest first.

**`listOpenAsks`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/decisions.ts`](api/decisions.ts.md#interface-listOpenAsks)

**`listProjectDocuments`** · `src/frontend/lib/backend/api/documents.ts:14-16` · function · ×1 files · ×1 uses

```ts
export async function listProjectDocuments(slug: string, signal?: AbortSignal): Promise<ProjectDocument[]>
```

**`listProjectDocuments`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](api/documents.ts.md#interface-listProjectDocuments)

**`listProjects`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](api/projects.ts.md#interface-listProjects)

**`listProjects`** · `src/frontend/lib/backend/api/projects.ts:8-11` · function · ×1 files · ×1 uses

```ts
export async function listProjects(signal?: AbortSignal): Promise<ProjectListItem[]>
```

**`listRootFiles`** · `src/frontend/lib/backend/api/fileroots.ts:7-9` · function · ×1 files · ×1 uses

```ts
export async function listRootFiles(signal?: AbortSignal): Promise<{ enabled: boolean; files: RootFile[] }>
```

**`listRootFiles`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](api/fileroots.ts.md#interface-listRootFiles)

**`loadCanvasSnapshot`** · `src/frontend/lib/backend/api/canvases.ts:20-22` · function · ×1 files · ×1 uses

```ts
export async function loadCanvasSnapshot(endpoint: CanvasEndpoint): Promise<CanvasSnapshot>
```

Canvas snapshots carry their durable mutation revision for gapless stream resume.

**`loadCanvasSnapshot`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](api/canvases.ts.md#interface-loadCanvasSnapshot)

**`loadLatexTemplates`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-loadLatexTemplates)

**`loadLatexTemplates`** · `src/frontend/lib/backend/api/latex.ts:47-49` · function · ×1 files · ×1 uses

```ts
export function loadLatexTemplates(root: string): Promise<LatexTemplates>
```

The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation.

**`loadProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](api/projects.ts.md#interface-loadProject)

**`loadProject`** · `src/frontend/lib/backend/api/projects.ts:15-17` · function · ×1 files · ×1 uses

```ts
export async function loadProject(name: string): Promise<ProjectData>
```

**`loadTemplateSets`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-loadTemplateSets)

**`loadTemplateSets`** · `src/frontend/lib/backend/api/latex.ts:52-54` · function · ×1 files · ×1 uses

```ts
export function loadTemplateSets(): Promise<TemplateSetInfo[]>
```

The template sets a new presentation can start from.

**`loadTexProject`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-loadTexProject)

**`loadTexProject`** · `src/frontend/lib/backend/api/latex.ts:12-14` · function · ×1 files · ×1 uses

```ts
export function loadTexProject(path: string): Promise<TexProject>
```

The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates.

**`markWorkbenchChatInformed`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-markWorkbenchChatInformed)

**`markWorkbenchChatInformed`** · `src/frontend/lib/backend/api/workbench.ts:90-92` · function · ×1 files · ×1 uses

```ts
export async function markWorkbenchChatInformed(path: string, sessionId: string): Promise<WorkbenchChatLink>
```

Session *sessionId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link.

**`mergeBranch`** · `src/frontend/lib/backend/api/chat.ts:62-64` · function · ×1 files · ×1 uses

```ts
export async function mergeBranch(childFile: string): Promise<{ status: string }>
```

**`mergeBranch`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md#interface-mergeBranch)

**`moveDocument`** · `src/frontend/lib/backend/api/documents.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function moveDocument(path: string, fromSlug: string, toSlug: string): Promise<ProjectDocument>
```

**`moveDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](api/documents.ts.md#interface-moveDocument)

**`moveDocumentToFolder`** · `src/frontend/lib/backend/api/documents.ts:40-42` · function · ×1 files · ×1 uses

```ts
export async function moveDocumentToFolder(path: string, folder: string): Promise<ProjectDocument>
```

Move the stored project file `path` into the file-root `folder`, every project then references the file on disk.

**`moveDocumentToFolder`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](api/documents.ts.md#interface-moveDocumentToFolder)

**`moveHistoryItem`** · `src/frontend/lib/backend/api/chat.ts:54-56` · function · ×1 files · ×1 uses

```ts
export async function moveHistoryItem(filename: string, targetDir: string): Promise<{ status: string; new_path: string }>
```

**`moveHistoryItem`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md#interface-moveHistoryItem)

**`moveProjectCard`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](api/projects.ts.md#interface-moveProjectCard)

**`moveProjectCard`** · `src/frontend/lib/backend/api/projects.ts:39-41` · function · ×1 files · ×1 uses

```ts
export async function moveProjectCard(name: string, cardId: string, state: string): Promise<KanbanCard>
```

**`openDefaultWorktree`** · `src/frontend/lib/backend/api/git.ts:16-18` · function · ×1 files · ×1 uses

```ts
export async function openDefaultWorktree(root: string): Promise<RootFile>
```

Open the inferred default branch without pulling or switching the main checkout.

**`openDefaultWorktree`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](api/git.ts.md#interface-openDefaultWorktree)

**`openPdfAnnotations`** · `src/frontend/lib/backend/api/canvases.ts:7-10` · function · ×1 files · ×1 uses

```ts
export async function openPdfAnnotations(path: string): Promise<string>
```

Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use.

**`openPdfAnnotations`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](api/canvases.ts.md#interface-openPdfAnnotations)

**`openPiSession`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×5 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-openPiSession)

**`openPiSession`** · `src/frontend/lib/backend/api/pi.ts:128-137` · function · ×1 files · ×5 uses

```ts
export async function openPiSession(repo: string, resume: PiResume, options: PiSessionOptions = {}): Promise<PiSessionInfo>
```

Spawn a session in `repo`, or get the already-live one.
A 409 rejects with an ApiError whose `code` and `message` are pi-host's reason: `"held"` (another Pi process, e.g. a terminal, holds the
session; with `takeover` instead `"holder_running"` when it is in a turn, `"holder_unknown"` when it does not say,
`"holder_alive"` when it did not exit), `"locked"`, `"profile_mismatch"`, `"archived"`, `"factory"`.
Resuming a session file is safe to repeat, so it waits out a restarting backend. A new session or a fork is sent once.

**`openWorkbenchChat`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-openWorkbenchChat)

**`openWorkbenchChat`** · `src/frontend/lib/backend/api/workbench.ts:73-81` · function · ×1 files · ×4 uses

```ts
export async function openWorkbenchChat({ path, sessionId, new: fresh = false, model, thinking }: { path: string; sessionId?: string; new?: boolean } & PiSessionOptions): Promise<OpenedWorkbenchChat>
```

Open the Pi chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the file's active one.

- *sessionId* resumes that session, *new* starts one, otherwise the active session resumes (a new one without)
- *model* and *thinking* apply to a new session only, a resumed one keeps its own

**`overruleDecided`** · `src/frontend/lib/backend/api/decisions.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function overruleDecided(overrule: OverruleRequest): Promise<DecidedEntry>
```

Stores the overrule, then delivers it to the decider. 409 once overruled.

**`overruleDecided`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/decisions.ts`](api/decisions.ts.md#interface-overruleDecided)

**`parseFiles`** · `src/frontend/lib/backend/api/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/uploads.ts`](api/uploads.ts.md#interface-parseFiles)

**`parseFiles`** · `src/frontend/lib/backend/api/uploads.ts:22-25` · function · ×1 files · ×1 uses

```ts
export async function parseFiles(chatId: string, filenames: string[], slug: string | null = null): Promise<ParsedAttachment[]>
```

**`pastePiVideo`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-pastePiVideo)

**`pastePiVideo`** · `src/frontend/lib/backend/api/pi.ts:116-119` · function · ×1 files · ×1 uses

```ts
export async function pastePiVideo(video: File, scope: PiFileScope): Promise<string>
```

Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`).

**`pinPiSession`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-pinPiSession)

**`pinPiSession`** · `src/frontend/lib/backend/api/pi.ts:180-183` · function · ×1 files · ×1 uses

```ts
export async function pinPiSession(sessionId: string, pinned: boolean): Promise<PiSessionInfo>
```

Pin or unpin a session: pinned ones are never evicted or archived automatically (M20).

**`promoteToTexProject`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-promoteToTexProject)

**`promoteToTexProject`** · `src/frontend/lib/backend/api/latex.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function promoteToTexProject(slug: string, path: string): Promise<string>
```

Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder.

**`readArchitecture`** · `src/frontend/lib/backend/api/architecture.ts:13-15` · function · ×1 files · ×1 uses

```ts
export function readArchitecture(slug: string): Promise<ArchitectureWorkspace>
```

The whole model: every view, with saved positions applied; empty for a project without an architecture.

**`readArchitecture`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](api/architecture.ts.md#interface-readArchitecture)

**`readFileRootRendered`** · `src/frontend/lib/backend/api/fileroots.ts:41-44` · function · ×1 files · ×1 uses

```ts
export async function readFileRootRendered(path: string): Promise<string>
```

**`readFileRootRendered`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](api/fileroots.ts.md#interface-readFileRootRendered)

**`readShareAccess`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](api/shareLinks.ts.md#interface-readShareAccess)

**`readShareAccess`** · `src/frontend/lib/backend/api/shareLinks.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function readShareAccess(target: ShareTarget): Promise<ShareAccess | null>
```

What the target's live link allows, null without one.

**`readSharedResource`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](api/shareLinks.ts.md#interface-readSharedResource)

**`readSharedResource`** · `src/frontend/lib/backend/api/shareLinks.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function readSharedResource(secret: string): Promise<SharedResource>
```

**`removeFileRoot`** · `src/frontend/lib/backend/api/fileroots.ts:32-34` · function · ×1 files · ×1 uses

```ts
export async function removeFileRoot(path: string): Promise<RootTree>
```

**`removeFileRoot`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](api/fileroots.ts.md#interface-removeFileRoot)

**`removeWorktree`** · `src/frontend/lib/backend/api/git.ts:21-23` · function · ×1 files · ×2 uses

```ts
export async function removeWorktree(root: string, path: string, force = false): Promise<void>
```

Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off.

**`removeWorktree`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](api/git.ts.md#interface-removeWorktree)

**`renameDocument`** · `src/frontend/lib/backend/api/documents.ts:47-49` · function · ×1 files · ×1 uses

```ts
export async function renameDocument(slug: string, path: string, name: string): Promise<RenamedDocument>
```

**`renameDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](api/documents.ts.md#interface-renameDocument)

**`renameLearnSession`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](api/learn.ts.md#interface-renameLearnSession)

**`renameLearnSession`** · `src/frontend/lib/backend/api/learn.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function renameLearnSession(sessionId: string, title: string): Promise<string>
```

Rename a learn session in LearnHarness, resolving to the title it stored.

**`renameProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](api/projects.ts.md#interface-renameProject)

**`renameProject`** · `src/frontend/lib/backend/api/projects.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function renameProject(slug: string, name: string): Promise<{ name: string; slug: string; archived: boolean }>
```

**`restorePiSession`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-restorePiSession)

**`restorePiSession`** · `src/frontend/lib/backend/api/pi.ts:174-177` · function · ×1 files · ×1 uses

```ts
export async function restorePiSession(sessionId: string): Promise<PiSessionInfo>
```

Move an archived session file back (M9).

**`revokeShare`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](api/shareLinks.ts.md#interface-revokeShare)

**`revokeShare`** · `src/frontend/lib/backend/api/shareLinks.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function revokeShare(target: ShareTarget): Promise<void>
```

**`saveAnimatedBackground`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](api/system.ts.md#interface-saveAnimatedBackground)

**`saveAnimatedBackground`** · `src/frontend/lib/backend/api/system.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function saveAnimatedBackground(enabled: boolean): Promise<void>
```

Store whether the animated app background shows, for this user.

**`saveChat`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](api/projects.ts.md#interface-saveChat)

**`saveChat`** · `src/frontend/lib/backend/api/projects.ts:60-64` · function · ×1 files · ×2 uses

```ts
export async function saveChat(historyFile: string, projectSlug: string | null, messages: Message[], opts: { chatId: string; title: string; usage?: Usage }): Promise<void>
```

Save a chat to `historyFile`: through its project's tab when it belongs to `projectSlug`, as a plain history otherwise.

**`saveModelDefaults`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md#interface-saveModelDefaults)

**`saveModelDefaults`** · `src/frontend/lib/backend/api/models.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function saveModelDefaults(defaults: ModelDefaults): Promise<ModelsResponse>
```

**`saveModelProviders`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md#interface-saveModelProviders)

**`saveModelProviders`** · `src/frontend/lib/backend/api/models.ts:14-20` · function · ×1 files · ×1 uses

```ts
export async function saveModelProviders(providers: ModelProvider[]): Promise<ModelsResponse>
```

**`saveModelTabOrder`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md#interface-saveModelTabOrder)

**`saveModelTabOrder`** · `src/frontend/lib/backend/api/models.ts:22-24` · function · ×1 files · ×1 uses

```ts
export async function saveModelTabOrder(order: string[]): Promise<ModelsResponse>
```

**`savePiSettings`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-savePiSettings)

**`savePiSettings`** · `src/frontend/lib/backend/api/pi.ts:215-217` · function · ×1 files · ×1 uses

```ts
export async function savePiSettings(settings: PiSettings): Promise<void>
```

**`savePrompt`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md#interface-savePrompt)

**`savePrompt`** · `src/frontend/lib/backend/api/models.ts:51-53` · function · ×1 files · ×2 uses

```ts
export async function savePrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

**`savePromptOrder`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md#interface-savePromptOrder)

**`savePromptOrder`** · `src/frontend/lib/backend/api/models.ts:59-61` · function · ×1 files · ×1 uses

```ts
export async function savePromptOrder(order: string[]): Promise<void>
```

**`searchChats`** · `src/frontend/lib/backend/api/chat.ts:98-101` · function · ×1 files · ×1 uses

```ts
export async function searchChats(query: string, limit = 20, signal?: AbortSignal): Promise<ChatSearchHit[]>
```

Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats.

**`searchChats`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md#interface-searchChats)

**`searchPiSessions`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-searchPiSessions)

**`searchPiSessions`** · `src/frontend/lib/backend/api/pi.ts:98-101` · function · ×1 files · ×1 uses

```ts
export async function searchPiSessions(query: string, signal?: AbortSignal): Promise<PiSearchHit[]>
```

Sessions of every repo whose entries match `query`, best first.

**`setProjectArchived`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](api/projects.ts.md#interface-setProjectArchived)

**`setProjectArchived`** · `src/frontend/lib/backend/api/projects.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function setProjectArchived(slug: string, archived: boolean): Promise<void>
```

**`shareLinkUrl`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](api/shareLinks.ts.md#interface-shareLinkUrl)

**`shareLinkUrl`** · `src/frontend/lib/backend/api/shareLinks.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function shareLinkUrl(secret: string): string
```

The page opening a link. The secret rides in the fragment, which browsers never send to the page's host.

**`sharedCanvasEndpoint`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](api/shareLinks.ts.md#interface-sharedCanvasEndpoint)

**`sharedCanvasEndpoint`** · `src/frontend/lib/backend/api/shareLinks.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function sharedCanvasEndpoint(secret: string): CanvasEndpoint
```

**`sharedContentUrl`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](api/shareLinks.ts.md#interface-sharedContentUrl)

**`sharedContentUrl`** · `src/frontend/lib/backend/api/shareLinks.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function sharedContentUrl(secret: string): string
```

**`shutdownKernel`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/jupyter.ts`](api/jupyter.ts.md#interface-shutdownKernel)

**`shutdownKernel`** · `src/frontend/lib/backend/api/jupyter.ts:17-19` · function · ×1 files · ×1 uses

```ts
export function shutdownKernel(path: string): Promise<void>
```

Shut the kernel of the notebook at `path` down, whether or not one runs.

**`startFactoryPreview`** · `src/frontend/lib/backend/api/factory.ts:40-42` · function · ×1 files · ×1 uses

```ts
export function startFactoryPreview(id: string): Promise<FactoryPreview>
```

**`startFactoryPreview`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](api/factory.ts.md#interface-startFactoryPreview)

**`startKernel`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/jupyter.ts`](api/jupyter.ts.md#interface-startKernel)

**`startKernel`** · `src/frontend/lib/backend/api/jupyter.ts:12-14` · function · ×1 files · ×2 uses

```ts
export function startKernel(path: string, name: string): Promise<RunningKernel>
```

Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one.

**`startRedeploy`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](api/system.ts.md#interface-startRedeploy)

**`startRedeploy`** · `src/frontend/lib/backend/api/system.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function startRedeploy(): Promise<void>
```

Start the production redeploy, the backend restarts shortly after. Host-access logins only.

**`stopFactoryPreview`** · `src/frontend/lib/backend/api/factory.ts:44-46` · function · ×1 files · ×1 uses

```ts
export function stopFactoryPreview(id: string): Promise<FactoryPreview>
```

**`stopFactoryPreview`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](api/factory.ts.md#interface-stopFactoryPreview)

**`storeDrawing`** · `src/frontend/lib/backend/api/documents.ts:63-65` · function · ×1 files · ×1 uses

```ts
export async function storeDrawing(filename: string, blob: Blob): Promise<void>
```

Store a rendered canvas (.jpg) as a database asset.

**`storeDrawing`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](api/documents.ts.md#interface-storeDrawing)

**`storeWorkbenchImage`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-storeWorkbenchImage)

**`storeWorkbenchImage`** · `src/frontend/lib/backend/api/workbench.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchImage(path: string, image: Blob): Promise<StoredImage>
```

Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder path and the line to insert.

**`submitCanvasMutations`** · `src/frontend/lib/backend/api/canvases.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function submitCanvasMutations(endpoint: CanvasEndpoint, mutations: CanvasMutation[]): Promise<{ revision: number }>
```

Resolves with the revision holding these mutations; the stream delivers their content.

**`submitCanvasMutations`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](api/canvases.ts.md#interface-submitCanvasMutations)

**`transcribeDictation`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](api/system.ts.md#interface-transcribeDictation)

**`transcribeDictation`** · `src/frontend/lib/backend/api/system.ts:29-31` · function · ×1 files · ×2 uses

```ts
export async function transcribeDictation(wav: Blob): Promise<string>
```

Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence.

**`uploadFactoryImage`** · `src/frontend/lib/backend/api/factory.ts:49-52` · function · ×1 files · ×1 uses

```ts
export async function uploadFactoryImage(image: File): Promise<string>
```

Store an image for a task's request or message on the host, resolves to its absolute path.

**`uploadFactoryImage`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](api/factory.ts.md#interface-uploadFactoryImage)
