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
| [`pi.ts`](api/pi.ts.md)                     | Pi agent routes: repositories, `@` completion, pasted videos, Pi packages and pi-host settings (`backend/routes/pi.py`). |
| [`projects.ts`](api/projects.ts.md)         | Project, kanban card and project tab routes under /projects. |
| [`shareLinks.ts`](api/shareLinks.ts.md)     | Share links (`backend/routes/share_links.py`): the owner's `/shares` routes and a secret's `/shared/&lt;secret>` routes. |
| [`system.ts`](api/system.ts.md)             | Backend config, provider usage, OCR stream, dictation and redeploy routes. |
| [`threads.ts`](api/threads.ts.md)           | Agent-thread routes (`backend/routes/threads.py`, contract threads-http-api): the only browser code that knows their… |
| [`uploads.ts`](api/uploads.ts.md)           | Chat upload routes under /files. |
| [`workbench.ts`](api/workbench.ts.md)       | Workbench preparation, chat and image routes (`backend/routes/workbench.py`, contract workbench-chat). |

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
- [`src/frontend/features/threads/`](../../features/threads.md)
- [`src/frontend/features/workbench/`](../../features/workbench.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/backend/`](../backend.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callFactory`](api/factory.ts.md#interface-callFactory) | function | ×18 | ×33 | Run the core's action `action` with `params` and answer its result as is. A refusal throws `ApiError` with the core's… | `src/frontend/lib/backend/api/factory.ts:12-19` |
| [`callFactory`](api/factory.ts.md#interface-callFactory) | re-export | ×18 | ×33 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`ApiError`](api/http.ts.md#interface-ApiError) | class | ×14 | ×14 | Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and `detail`… | `src/frontend/lib/backend/api/http.ts:11-16` |
| [`ApiError`](api/http.ts.md#interface-ApiError) | re-export | ×14 | ×14 | from src/frontend/lib/backend/api/http.ts | `src/frontend/lib/backend/api/index.ts:2` |
| [`loadFileViewerText`](api/fileroots.ts.md#interface-loadFileViewerText) | function | ×8 | ×13 | Read a file's text content (markdown / unknown-treated-as-text). | `src/frontend/lib/backend/api/fileroots.ts:51-54` |
| [`loadFileViewerText`](api/fileroots.ts.md#interface-loadFileViewerText) | re-export | ×8 | ×13 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`writeRootFile`](api/fileroots.ts.md#interface-writeRootFile) | function | ×6 | ×6 |  | `src/frontend/lib/backend/api/fileroots.ts:46-48` |
| [`writeRootFile`](api/fileroots.ts.md#interface-writeRootFile) | re-export | ×6 | ×6 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`sendToThread`](api/threads.ts.md#interface-sendToThread) | re-export | ×5 | ×5 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`sendToThread`](api/threads.ts.md#interface-sendToThread) | function | ×5 | ×5 |  | `src/frontend/lib/backend/api/threads.ts:116-118` |
| [`writeDocument`](api/documents.ts.md#interface-writeDocument) | function | ×5 | ×6 |  | `src/frontend/lib/backend/api/documents.ts:51-53` |
| [`writeDocument`](api/documents.ts.md#interface-writeDocument) | re-export | ×5 | ×6 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`CanvasEndpoint`](api/canvases.ts.md#interface-CanvasEndpoint) | type | ×4 | ×7 | API path of one canvas's snapshot, `/mutations` and `/stream` routes: the owner's by key, or a share link's. | `src/frontend/lib/backend/api/canvases.ts:13` |
| [`PiRepository`](api/pi.ts.md#interface-PiRepository) | re-export | ×4 | ×13 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiRepository`](api/pi.ts.md#interface-PiRepository) | interface | ×4 | ×13 |  | `src/frontend/lib/backend/api/pi.ts:5-8` |
| [`ChatListing`](api/chat.ts.md#interface-ChatListing) | interface | ×3 | ×10 | A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take. | `src/frontend/lib/backend/api/chat.ts:71-76` |
| [`ChatListing`](api/chat.ts.md#interface-ChatListing) | re-export | ×3 | ×10 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`archiveThread`](api/threads.ts.md#interface-archiveThread) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`archiveThread`](api/threads.ts.md#interface-archiveThread) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/threads.ts:144-146` |
| [`canvasEndpoint`](api/canvases.ts.md#interface-canvasEndpoint) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/canvases.ts:15-17` |
| [`canvasEndpoint`](api/canvases.ts.md#interface-canvasEndpoint) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`fetchLegacySessionItems`](api/threads.ts.md#interface-fetchLegacySessionItems) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchLegacySessionItems`](api/threads.ts.md#interface-fetchLegacySessionItems) | function | ×3 | ×3 | The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript). | `src/frontend/lib/backend/api/threads.ts:93-97` |
| [`fetchThreadItems`](api/threads.ts.md#interface-fetchThreadItems) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadItems`](api/threads.ts.md#interface-fetchThreadItems) | function | ×3 | ×3 | The whole persisted transcript, oldest first. | `src/frontend/lib/backend/api/threads.ts:64-67` |
| [`uploadFile`](api/uploads.ts.md#interface-uploadFile) | re-export | ×3 | ×4 | from src/frontend/lib/backend/api/uploads.ts | `src/frontend/lib/backend/api/index.ts:6` |
| [`uploadFile`](api/uploads.ts.md#interface-uploadFile) | function | ×3 | ×4 |  | `src/frontend/lib/backend/api/uploads.ts:12-15` |
| [`writeArchitectureSource`](api/architecture.ts.md#interface-writeArchitectureSource) | function | ×3 | ×3 | Replaces `path` with `content`; rejected unless the model then parses without errors. | `src/frontend/lib/backend/api/architecture.ts:23-25` |
| [`writeArchitectureSource`](api/architecture.ts.md#interface-writeArchitectureSource) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`writeBinaryDocument`](api/documents.ts.md#interface-writeBinaryDocument) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/documents.ts:55-60` |
| [`writeBinaryDocument`](api/documents.ts.md#interface-writeBinaryDocument) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`CanvasEndpoint`](api/canvases.ts.md#interface-CanvasEndpoint) | re-export | ×2 | ×5 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`PiFileScope`](api/pi.ts.md#interface-PiFileScope) | re-export | ×2 | ×4 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiFileScope`](api/pi.ts.md#interface-PiFileScope) | type | ×2 | ×4 | Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd). | `src/frontend/lib/backend/api/pi.ts:11` |
| [`ThreadListFilter`](api/threads.ts.md#interface-ThreadListFilter) | re-export | ×2 | ×7 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`ThreadListFilter`](api/threads.ts.md#interface-ThreadListFilter) | interface | ×2 | ×7 |  | `src/frontend/lib/backend/api/threads.ts:11-14` |
| [`addFileRoot`](api/fileroots.ts.md#interface-addFileRoot) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/fileroots.ts:23-25` |
| [`addFileRoot`](api/fileroots.ts.md#interface-addFileRoot) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`applyArchitectureOperations`](api/architecture.ts.md#interface-applyArchitectureOperations) | function | ×2 | ×3 | `file` is the editing window's source, where top-level elements drawn there are written; null for ops that name their… | `src/frontend/lib/backend/api/architecture.ts:18-20` |
| [`applyArchitectureOperations`](api/architecture.ts.md#interface-applyArchitectureOperations) | re-export | ×2 | ×3 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`createChatStream`](api/chat.ts.md#interface-createChatStream) | function | ×2 | ×2 | Tools and tool options are sent only when at least one tool is offered. | `src/frontend/lib/backend/api/chat.ts:9-28` |
| [`createChatStream`](api/chat.ts.md#interface-createChatStream) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`currentConnectionPool`](api/http.ts.md#interface-currentConnectionPool) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/http.ts:52-54` |
| [`currentConnectionPool`](api/http.ts.md#interface-currentConnectionPool) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/http.ts | `src/frontend/lib/backend/api/index.ts:2` |
| [`deleteThread`](api/threads.ts.md#interface-deleteThread) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`deleteThread`](api/threads.ts.md#interface-deleteThread) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:148-150` |
| [`fetchModels`](api/models.ts.md#interface-fetchModels) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchModels`](api/models.ts.md#interface-fetchModels) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/models.ts:6-8` |
| [`fetchPiCatalog`](api/models.ts.md#interface-fetchPiCatalog) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPiCatalog`](api/models.ts.md#interface-fetchPiCatalog) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/models.ts:26-28` |
| [`fetchPrompts`](api/models.ts.md#interface-fetchPrompts) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPrompts`](api/models.ts.md#interface-fetchPrompts) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/models.ts:34-37` |
| [`fetchRootDiffFiles`](api/git.ts.md#interface-fetchRootDiffFiles) | function | ×2 | ×2 | Files of the git working tree at a mounted root that differ from HEAD. | `src/frontend/lib/backend/api/git.ts:31-33` |
| [`fetchRootDiffFiles`](api/git.ts.md#interface-fetchRootDiffFiles) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fetchThreadHistory`](api/threads.ts.md#interface-fetchThreadHistory) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadHistory`](api/threads.ts.md#interface-fetchThreadHistory) | function | ×2 | ×2 | An imported thread's history before the import, read from its original file (contract imported-threads). | `src/frontend/lib/backend/api/threads.ts:100-103` |
| [`fetchThreads`](api/threads.ts.md#interface-fetchThreads) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreads`](api/threads.ts.md#interface-fetchThreads) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:46-48` |
| [`fileRootTree`](api/fileroots.ts.md#interface-fileRootTree) | function | ×2 | ×2 | Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead. | `src/frontend/lib/backend/api/fileroots.ts:19-21` |
| [`fileRootTree`](api/fileroots.ts.md#interface-fileRootTree) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`interruptThread`](api/threads.ts.md#interface-interruptThread) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`interruptThread`](api/threads.ts.md#interface-interruptThread) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:132-134` |
| [`leaveConnectionPool`](api/http.ts.md#interface-leaveConnectionPool) | function | ×2 | ×2 | Send later requests over a fresh connection, once per stuck pool however many callers report it. | `src/frontend/lib/backend/api/http.ts:57-59` |
| [`leaveConnectionPool`](api/http.ts.md#interface-leaveConnectionPool) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/http.ts | `src/frontend/lib/backend/api/index.ts:2` |
| [`loadChatHistory`](api/chat.ts.md#interface-loadChatHistory) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/chat.ts:38-40` |
| [`loadChatHistory`](api/chat.ts.md#interface-loadChatHistory) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`pinThread`](api/threads.ts.md#interface-pinThread) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`pinThread`](api/threads.ts.md#interface-pinThread) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:140-142` |
| [`prepareWorkbench`](api/workbench.ts.md#interface-prepareWorkbench) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`prepareWorkbench`](api/workbench.ts.md#interface-prepareWorkbench) | function | ×2 | ×2 | Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back. | `src/frontend/lib/backend/api/workbench.ts:16-18` |
| [`readMemory`](api/memory.ts.md#interface-readMemory) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/memory.ts | `src/frontend/lib/backend/api/index.ts:14` |
| [`readMemory`](api/memory.ts.md#interface-readMemory) | function | ×2 | ×2 | A memory's description and active facts, or a document's text when `path` ends in `.md`. | `src/frontend/lib/backend/api/memory.ts:12-14` |
| [`removeDocument`](api/documents.ts.md#interface-removeDocument) | function | ×2 | ×2 | Delete `path` from project `slug`; resolves with the keys and absolute paths that are gone (a mounted file only… | `src/frontend/lib/backend/api/documents.ts:31-33` |
| [`removeDocument`](api/documents.ts.md#interface-removeDocument) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`ChatSearchHit`](api/chat.ts.md#interface-ChatSearchHit) | interface | ×1 | ×1 | A chat holding the query, with its matches (capped per chat by the backend). | `src/frontend/lib/backend/api/chat.ts:87-89` |
| [`ChatSearchHit`](api/chat.ts.md#interface-ChatSearchHit) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`ChatSearchMatch`](api/chat.ts.md#interface-ChatSearchMatch) | interface | ×1 | ×1 | One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text. | `src/frontend/lib/backend/api/chat.ts:79-84` |
| [`ChatSearchMatch`](api/chat.ts.md#interface-ChatSearchMatch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`LearnDeleteMode`](api/learn.ts.md#interface-LearnDeleteMode) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`LearnDeleteMode`](api/learn.ts.md#interface-LearnDeleteMode) | type | ×1 | ×2 | How a learn session is deleted: its Knowledge stays in the graph, or (LearnHarness's "Also remove its graph traces")… | `src/frontend/lib/backend/api/learn.ts:22` |
| [`LegacySessionItems`](api/threads.ts.md#interface-LegacySessionItems) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`LegacySessionItems`](api/threads.ts.md#interface-LegacySessionItems) | interface | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:69-73` |
| [`NewThread`](api/threads.ts.md#interface-NewThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`NewThread`](api/threads.ts.md#interface-NewThread) | interface | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:16-22` |
| [`OpenedWorkbenchChat`](api/workbench.ts.md#interface-OpenedWorkbenchChat) | re-export | ×1 | ×4 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`OpenedWorkbenchChat`](api/workbench.ts.md#interface-OpenedWorkbenchChat) | interface | ×1 | ×4 | An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute… | `src/frontend/lib/backend/api/workbench.ts:52-61` |
| [`PreparedWorkbench`](api/workbench.ts.md#interface-PreparedWorkbench) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`PreparedWorkbench`](api/workbench.ts.md#interface-PreparedWorkbench) | interface | ×1 | ×2 | What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives… | `src/frontend/lib/backend/api/workbench.ts:11-13` |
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
| [`answerAsk`](api/decisions.ts.md#interface-answerAsk) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`answerThreadDialog`](api/threads.ts.md#interface-answerThreadDialog) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`answerThreadDialog`](api/threads.ts.md#interface-answerThreadDialog) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:160-162` |
| [`answerThreadSecret`](api/threads.ts.md#interface-answerThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`answerThreadSecret`](api/threads.ts.md#interface-answerThreadSecret) | function | ×1 | ×1 | Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer… | `src/frontend/lib/backend/api/threads.ts:210-214` |
| [`applyMemoryOps`](api/memory.ts.md#interface-applyMemoryOps) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/memory.ts | `src/frontend/lib/backend/api/index.ts:14` |
| [`applyMemoryOps`](api/memory.ts.md#interface-applyMemoryOps) | function | ×1 | ×1 | Apply `ops` in order; a failing op is reported in its result and the others still apply. | `src/frontend/lib/backend/api/memory.ts:17-20` |
| [`assignLearnSession`](api/learn.ts.md#interface-assignLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`assignLearnSession`](api/learn.ts.md#interface-assignLearnSession) | function | ×1 | ×1 | Group a learn session under `projectSlug` (out of any other project), or under none. | `src/frontend/lib/backend/api/learn.ts:12-14` |
| [`attachRootFile`](api/fileroots.ts.md#interface-attachRootFile) | function | ×1 | ×1 | Attach a FileRoots file as a live reference: no copy, content is read from the source. | `src/frontend/lib/backend/api/fileroots.ts:57-63` |
| [`attachRootFile`](api/fileroots.ts.md#interface-attachRootFile) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`browseDirectories`](api/fileroots.ts.md#interface-browseDirectories) | function | ×1 | ×1 | List a backend directory for picking a workspace; `~` is the backend user's home. | `src/frontend/lib/backend/api/fileroots.ts:37-39` |
| [`browseDirectories`](api/fileroots.ts.md#interface-browseDirectories) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`buildLatex`](api/latex.ts.md#interface-buildLatex) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`buildLatex`](api/latex.ts.md#interface-buildLatex) | function | ×1 | ×1 | Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError… | `src/frontend/lib/backend/api/latex.ts:7-9` |
| [`cascadeDelete`](api/chat.ts.md#interface-cascadeDelete) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:66-68` |
| [`cascadeDelete`](api/chat.ts.md#interface-cascadeDelete) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`chooseTexRoot`](api/latex.ts.md#interface-chooseTexRoot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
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
| [`createTexProjectFile`](api/latex.ts.md#interface-createTexProjectFile) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`createTexProjectFile`](api/latex.ts.md#interface-createTexProjectFile) | function | ×1 | ×1 | Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path. | `src/frontend/lib/backend/api/latex.ts:37-39` |
| [`createWorkbenchDocument`](api/workbench.ts.md#interface-createWorkbenchDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`createWorkbenchDocument`](api/workbench.ts.md#interface-createWorkbenchDocument) | function | ×1 | ×1 | Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path. | `src/frontend/lib/backend/api/workbench.ts:25-27` |
| [`createWorktree`](api/git.ts.md#interface-createWorktree) | function | ×1 | ×1 | Pull `base`, then branch worktree `name` off it, returns the new worktree's path. | `src/frontend/lib/backend/api/git.ts:11-13` |
| [`createWorktree`](api/git.ts.md#interface-createWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`declineThreadSecret`](api/threads.ts.md#interface-declineThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`declineThreadSecret`](api/threads.ts.md#interface-declineThreadSecret) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:216-218` |
| [`deleteArchitectureSources`](api/architecture.ts.md#interface-deleteArchitectureSources) | function | ×1 | ×1 | Deletes the files together, rejected while the remaining files still use what they declare. | `src/frontend/lib/backend/api/architecture.ts:33-35` |
| [`deleteArchitectureSources`](api/architecture.ts.md#interface-deleteArchitectureSources) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`deleteAttachment`](api/uploads.ts.md#interface-deleteAttachment) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/uploads.ts | `src/frontend/lib/backend/api/index.ts:6` |
| [`deleteAttachment`](api/uploads.ts.md#interface-deleteAttachment) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/uploads.ts:27-29` |
| [`deleteLearnSession`](api/learn.ts.md#interface-deleteLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`deleteLearnSession`](api/learn.ts.md#interface-deleteLearnSession) | function | ×1 | ×1 | Delete a learn session in LearnHarness and drop it from its project. | `src/frontend/lib/backend/api/learn.ts:25-27` |
| [`deleteProject`](api/projects.ts.md#interface-deleteProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`deleteProject`](api/projects.ts.md#interface-deleteProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:23-25` |
| [`deleteProjectCard`](api/projects.ts.md#interface-deleteProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`deleteProjectCard`](api/projects.ts.md#interface-deleteProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:43-45` |
| [`deletePrompt`](api/models.ts.md#interface-deletePrompt) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`deletePrompt`](api/models.ts.md#interface-deletePrompt) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:55-57` |
| [`deleteWorktreeBranch`](api/git.ts.md#interface-deleteWorktreeBranch) | function | ×1 | ×1 | Throws ApiError 409 when the branch is not fully merged and `force` is off. | `src/frontend/lib/backend/api/git.ts:26-28` |
| [`deleteWorktreeBranch`](api/git.ts.md#interface-deleteWorktreeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`exportLearnSession`](api/learn.ts.md#interface-exportLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`exportLearnSession`](api/learn.ts.md#interface-exportLearnSession) | function | ×1 | ×1 | A learn session as LearnHarness exports it: one Markdown document and the file name it suggests. | `src/frontend/lib/backend/api/learn.ts:30-32` |
| [`fetchBackendConfig`](api/system.ts.md#interface-fetchBackendConfig) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`fetchBackendConfig`](api/system.ts.md#interface-fetchBackendConfig) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/system.ts:12-14` |
| [`fetchBranchMeta`](api/chat.ts.md#interface-fetchBranchMeta) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:34-36` |
| [`fetchBranchMeta`](api/chat.ts.md#interface-fetchBranchMeta) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`fetchHarnessUsage`](api/threads.ts.md#interface-fetchHarnessUsage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchHarnessUsage`](api/threads.ts.md#interface-fetchHarnessUsage) | function | ×1 | ×1 | Quota meters per harness that reports them. | `src/frontend/lib/backend/api/threads.ts:233-235` |
| [`fetchHarnesses`](api/threads.ts.md#interface-fetchHarnesses) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchHarnesses`](api/threads.ts.md#interface-fetchHarnesses) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:42-44` |
| [`fetchImportableSessions`](api/threads.ts.md#interface-fetchImportableSessions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchImportableSessions`](api/threads.ts.md#interface-fetchImportableSessions) | function | ×1 | ×1 | Interactive Pi and OMP session files not imported yet, newest first. | `src/frontend/lib/backend/api/threads.ts:106-109` |
| [`fetchKernelSpecs`](api/jupyter.ts.md#interface-fetchKernelSpecs) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/jupyter.ts | `src/frontend/lib/backend/api/index.ts:22` |
| [`fetchKernelSpecs`](api/jupyter.ts.md#interface-fetchKernelSpecs) | function | ×1 | ×1 | The kernel environments for the notebook at absolute `path`, and the one it opens with. | `src/frontend/lib/backend/api/jupyter.ts:7-9` |
| [`fetchLearnSessions`](api/learn.ts.md#interface-fetchLearnSessions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`fetchLearnSessions`](api/learn.ts.md#interface-fetchLearnSessions) | function | ×1 | ×1 | Every learn session with the project it is grouped under. Host-access logins only. | `src/frontend/lib/backend/api/learn.ts:7-9` |
| [`fetchPiFiles`](api/pi.ts.md#interface-fetchPiFiles) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiFiles`](api/pi.ts.md#interface-fetchPiFiles) | function | ×1 | ×1 | Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion. | `src/frontend/lib/backend/api/pi.ts:19-23` |
| [`fetchPiPackages`](api/pi.ts.md#interface-fetchPiPackages) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiPackages`](api/pi.ts.md#interface-fetchPiPackages) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/pi.ts:37-39` |
| [`fetchPiRepositories`](api/pi.ts.md#interface-fetchPiRepositories) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiRepositories`](api/pi.ts.md#interface-fetchPiRepositories) | function | ×1 | ×1 | Git checkouts directly under `~/git` a Pi session may start in. | `src/frontend/lib/backend/api/pi.ts:14-16` |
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
| [`fetchSideQuestions`](api/threads.ts.md#interface-fetchSideQuestions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchSideQuestions`](api/threads.ts.md#interface-fetchSideQuestions) | function | ×1 | ×1 | The thread's side-question forks, oldest first. | `src/frontend/lib/backend/api/threads.ts:193-195` |
| [`fetchThread`](api/threads.ts.md#interface-fetchThread) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThread`](api/threads.ts.md#interface-fetchThread) | function | ×1 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:59-61` |
| [`fetchThreadCheckpoints`](api/threads.ts.md#interface-fetchThreadCheckpoints) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadCheckpoints`](api/threads.ts.md#interface-fetchThreadCheckpoints) | function | ×1 | ×1 | The turns the thread can return to, one checkpoint per completed turn, oldest first. | `src/frontend/lib/backend/api/threads.ts:170-172` |
| [`fetchThreadCommands`](api/threads.ts.md#interface-fetchThreadCommands) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadCommands`](api/threads.ts.md#interface-fetchThreadCommands) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:152-154` |
| [`fetchThreadSecrets`](api/threads.ts.md#interface-fetchThreadSecrets) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadSecrets`](api/threads.ts.md#interface-fetchThreadSecrets) | function | ×1 | ×1 | The thread's open secret requests, oldest first. | `src/frontend/lib/backend/api/threads.ts:202-205` |
| [`fetchThreadUiParts`](api/threads.ts.md#interface-fetchThreadUiParts) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadUiParts`](api/threads.ts.md#interface-fetchThreadUiParts) | function | ×1 | ×1 | The thread's UI-only tool output, oldest first. | `src/frontend/lib/backend/api/threads.ts:221-226` |
| [`fetchThreadUsage`](api/threads.ts.md#interface-fetchThreadUsage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadUsage`](api/threads.ts.md#interface-fetchThreadUsage) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:228-230` |
| [`fetchWorkbenchChats`](api/workbench.ts.md#interface-fetchWorkbenchChats) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`fetchWorkbenchChats`](api/workbench.ts.md#interface-fetchWorkbenchChats) | function | ×1 | ×1 | The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order. | `src/frontend/lib/backend/api/workbench.ts:100-103` |
| [`fetchWorktrees`](api/git.ts.md#interface-fetchWorktrees) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/git.ts:6-8` |
| [`fetchWorktrees`](api/git.ts.md#interface-fetchWorktrees) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fileRootsEnabled`](api/fileroots.ts.md#interface-fileRootsEnabled) | function | ×1 | ×1 | Whether any file root is mounted, without listing its files. | `src/frontend/lib/backend/api/fileroots.ts:12-14` |
| [`fileRootsEnabled`](api/fileroots.ts.md#interface-fileRootsEnabled) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`findSlideEnd`](api/latex.ts.md#interface-findSlideEnd) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`findSlideEnd`](api/latex.ts.md#interface-findSlideEnd) | function | ×1 | ×1 | The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor… | `src/frontend/lib/backend/api/latex.ts:27-29` |
| [`findSynctexSource`](api/latex.ts.md#interface-findSynctexSource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`findSynctexSource`](api/latex.ts.md#interface-findSynctexSource) | function | ×1 | ×1 | The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page*… | `src/frontend/lib/backend/api/latex.ts:17-19` |
| [`findSynctexView`](api/latex.ts.md#interface-findSynctexView) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`findSynctexView`](api/latex.ts.md#interface-findSynctexView) | function | ×1 | ×1 | The PDF spot SyncTeX finds for 1-based *line* of the source *file* (absolute) in the PDF the root at absolute *root*… | `src/frontend/lib/backend/api/latex.ts:22-24` |
| [`forkThread`](api/threads.ts.md#interface-forkThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`forkThread`](api/threads.ts.md#interface-forkThread) | function | ×1 | ×1 | A new thread holding the transcript up to the checkpoint, registered to the current user. | `src/frontend/lib/backend/api/threads.ts:183-185` |
| [`getFactoryActions`](api/factory.ts.md#interface-getFactoryActions) | function | ×1 | ×1 | The core's actions with their parameter schemas. | `src/frontend/lib/backend/api/factory.ts:22-24` |
| [`getFactoryActions`](api/factory.ts.md#interface-getFactoryActions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`getFactoryPreview`](api/factory.ts.md#interface-getFactoryPreview) | function | ×1 | ×2 | The task's preview, null when none was started. | `src/frontend/lib/backend/api/factory.ts:36-38` |
| [`getFactoryPreview`](api/factory.ts.md#interface-getFactoryPreview) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`getFactoryTaskDiff`](api/factory.ts.md#interface-getFactoryTaskDiff) | function | ×1 | ×1 | The backend's diff of the task's code against where it branched off its target. | `src/frontend/lib/backend/api/factory.ts:27-29` |
| [`getFactoryTaskDiff`](api/factory.ts.md#interface-getFactoryTaskDiff) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`importSession`](api/threads.ts.md#interface-importSession) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`importSession`](api/threads.ts.md#interface-importSession) | function | ×1 | ×2 | The session file's thread, imported now when it was not yet; registered to the current user. | `src/frontend/lib/backend/api/threads.ts:112-114` |
| [`injectThreadContext`](api/threads.ts.md#interface-injectThreadContext) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`injectThreadContext`](api/threads.ts.md#interface-injectThreadContext) | function | ×1 | ×1 | Context the next turn sees, not a user message. | `src/frontend/lib/backend/api/threads.ts:165-167` |
| [`listAllChats`](api/chat.ts.md#interface-listAllChats) | function | ×1 | ×1 | Every chat of the login, newest first. | `src/frontend/lib/backend/api/chat.ts:92-95` |
| [`listAllChats`](api/chat.ts.md#interface-listAllChats) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`listAllDocuments`](api/documents.ts.md#interface-listAllDocuments) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:18-20` |
| [`listAllDocuments`](api/documents.ts.md#interface-listAllDocuments) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`listChatHistories`](api/chat.ts.md#interface-listChatHistories) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:30-32` |
| [`listChatHistories`](api/chat.ts.md#interface-listChatHistories) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`listDecided`](api/decisions.ts.md#interface-listDecided) | function | ×1 | ×1 | Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first. | `src/frontend/lib/backend/api/decisions.ts:28-31` |
| [`listDecided`](api/decisions.ts.md#interface-listDecided) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`listMemories`](api/memory.ts.md#interface-listMemories) | re-export | ×1 | ×3 | from src/frontend/lib/backend/api/memory.ts | `src/frontend/lib/backend/api/index.ts:14` |
| [`listMemories`](api/memory.ts.md#interface-listMemories) | function | ×1 | ×3 | Top-level memory_stores of the root when `memoryStore` is empty, else one level of that memory_store. | `src/frontend/lib/backend/api/memory.ts:7-9` |
| [`listNotes`](api/documents.ts.md#interface-listNotes) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:22-24` |
| [`listNotes`](api/documents.ts.md#interface-listNotes) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`listOpenAsks`](api/decisions.ts.md#interface-listOpenAsks) | function | ×1 | ×1 | The open asks, oldest first. | `src/frontend/lib/backend/api/decisions.ts:13-16` |
| [`listOpenAsks`](api/decisions.ts.md#interface-listOpenAsks) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`listProjectDocuments`](api/documents.ts.md#interface-listProjectDocuments) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:14-16` |
| [`listProjectDocuments`](api/documents.ts.md#interface-listProjectDocuments) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`listProjects`](api/projects.ts.md#interface-listProjects) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`listProjects`](api/projects.ts.md#interface-listProjects) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:8-11` |
| [`listRootFiles`](api/fileroots.ts.md#interface-listRootFiles) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/fileroots.ts:7-9` |
| [`listRootFiles`](api/fileroots.ts.md#interface-listRootFiles) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`loadCanvasSnapshot`](api/canvases.ts.md#interface-loadCanvasSnapshot) | function | ×1 | ×1 | Canvas snapshots carry their durable mutation revision for gapless stream resume. | `src/frontend/lib/backend/api/canvases.ts:20-22` |
| [`loadCanvasSnapshot`](api/canvases.ts.md#interface-loadCanvasSnapshot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`loadLatexTemplates`](api/latex.ts.md#interface-loadLatexTemplates) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`loadLatexTemplates`](api/latex.ts.md#interface-loadLatexTemplates) | function | ×1 | ×1 | The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation. | `src/frontend/lib/backend/api/latex.ts:47-49` |
| [`loadProject`](api/projects.ts.md#interface-loadProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`loadProject`](api/projects.ts.md#interface-loadProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:15-17` |
| [`loadTemplateSets`](api/latex.ts.md#interface-loadTemplateSets) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`loadTemplateSets`](api/latex.ts.md#interface-loadTemplateSets) | function | ×1 | ×1 | The template sets a new presentation can start from. | `src/frontend/lib/backend/api/latex.ts:52-54` |
| [`loadTexProject`](api/latex.ts.md#interface-loadTexProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`loadTexProject`](api/latex.ts.md#interface-loadTexProject) | function | ×1 | ×1 | The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates. | `src/frontend/lib/backend/api/latex.ts:12-14` |
| [`markWorkbenchChatInformed`](api/workbench.ts.md#interface-markWorkbenchChatInformed) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`markWorkbenchChatInformed`](api/workbench.ts.md#interface-markWorkbenchChatInformed) | function | ×1 | ×1 | Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link. | `src/frontend/lib/backend/api/workbench.ts:106-108` |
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
| [`openWorkbenchChat`](api/workbench.ts.md#interface-openWorkbenchChat) | re-export | ×1 | ×4 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`openWorkbenchChat`](api/workbench.ts.md#interface-openWorkbenchChat) | function | ×1 | ×4 | Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the… | `src/frontend/lib/backend/api/workbench.ts:79-88` |
| [`overruleDecided`](api/decisions.ts.md#interface-overruleDecided) | function | ×1 | ×1 | Stores the overrule, then delivers it to the decider. 409 once overruled. | `src/frontend/lib/backend/api/decisions.ts:38-40` |
| [`overruleDecided`](api/decisions.ts.md#interface-overruleDecided) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`parseFiles`](api/uploads.ts.md#interface-parseFiles) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/uploads.ts | `src/frontend/lib/backend/api/index.ts:6` |
| [`parseFiles`](api/uploads.ts.md#interface-parseFiles) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/uploads.ts:22-25` |
| [`pastePiVideo`](api/pi.ts.md#interface-pastePiVideo) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`pastePiVideo`](api/pi.ts.md#interface-pastePiVideo) | function | ×1 | ×1 | Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`). | `src/frontend/lib/backend/api/pi.ts:26-29` |
| [`postSideQuestion`](api/threads.ts.md#interface-postSideQuestion) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`postSideQuestion`](api/threads.ts.md#interface-postSideQuestion) | function | ×1 | ×1 | A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. | `src/frontend/lib/backend/api/threads.ts:188-190` |
| [`postThread`](api/threads.ts.md#interface-postThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`postThread`](api/threads.ts.md#interface-postThread) | function | ×1 | ×1 | Start a thread, registered to the current user. | `src/frontend/lib/backend/api/threads.ts:51-53` |
| [`promoteToTexProject`](api/latex.ts.md#interface-promoteToTexProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`promoteToTexProject`](api/latex.ts.md#interface-promoteToTexProject) | function | ×1 | ×1 | Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder. | `src/frontend/lib/backend/api/latex.ts:42-44` |
| [`putThreadModel`](api/threads.ts.md#interface-putThreadModel) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`putThreadModel`](api/threads.ts.md#interface-putThreadModel) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:136-138` |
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
| [`renameLearnSession`](api/learn.ts.md#interface-renameLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`renameLearnSession`](api/learn.ts.md#interface-renameLearnSession) | function | ×1 | ×1 | Rename a learn session in LearnHarness, resolving to the title it stored. | `src/frontend/lib/backend/api/learn.ts:17-19` |
| [`renameProject`](api/projects.ts.md#interface-renameProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`renameProject`](api/projects.ts.md#interface-renameProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:31-33` |
| [`revokeShare`](api/shareLinks.ts.md#interface-revokeShare) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`revokeShare`](api/shareLinks.ts.md#interface-revokeShare) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:34-36` |
| [`rewindThread`](api/threads.ts.md#interface-rewindThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`rewindThread`](api/threads.ts.md#interface-rewindThread) | function | ×1 | ×1 | Drop every turn after the checkpoint's turn, with `restoreFiles` the workspace changes too. Answers once done; the… | `src/frontend/lib/backend/api/threads.ts:178-180` |
| [`runThreadCommand`](api/threads.ts.md#interface-runThreadCommand) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`runThreadCommand`](api/threads.ts.md#interface-runThreadCommand) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:156-158` |
| [`runThreadShell`](api/threads.ts.md#interface-runThreadShell) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`runThreadShell`](api/threads.ts.md#interface-runThreadShell) | function | ×1 | ×1 | Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next… | `src/frontend/lib/backend/api/threads.ts:128-130` |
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
| [`savePrompt`](api/models.ts.md#interface-savePrompt) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`savePrompt`](api/models.ts.md#interface-savePrompt) | function | ×1 | ×2 |  | `src/frontend/lib/backend/api/models.ts:51-53` |
| [`savePromptOrder`](api/models.ts.md#interface-savePromptOrder) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`savePromptOrder`](api/models.ts.md#interface-savePromptOrder) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:59-61` |
| [`searchChats`](api/chat.ts.md#interface-searchChats) | function | ×1 | ×1 | Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats. | `src/frontend/lib/backend/api/chat.ts:98-101` |
| [`searchChats`](api/chat.ts.md#interface-searchChats) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`searchThreads`](api/threads.ts.md#interface-searchThreads) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`searchThreads`](api/threads.ts.md#interface-searchThreads) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:55-57` |
| [`setProjectArchived`](api/projects.ts.md#interface-setProjectArchived) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`setProjectArchived`](api/projects.ts.md#interface-setProjectArchived) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:27-29` |
| [`shareLinkUrl`](api/shareLinks.ts.md#interface-shareLinkUrl) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`shareLinkUrl`](api/shareLinks.ts.md#interface-shareLinkUrl) | function | ×1 | ×1 | The page opening a link. The secret rides in the fragment, which browsers never send to the page's host. | `src/frontend/lib/backend/api/shareLinks.ts:51-53` |
| [`sharedCanvasEndpoint`](api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`sharedCanvasEndpoint`](api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:46-48` |
| [`sharedContentUrl`](api/shareLinks.ts.md#interface-sharedContentUrl) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`sharedContentUrl`](api/shareLinks.ts.md#interface-sharedContentUrl) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:42-44` |
| [`shutdownKernel`](api/jupyter.ts.md#interface-shutdownKernel) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/jupyter.ts | `src/frontend/lib/backend/api/index.ts:22` |
| [`shutdownKernel`](api/jupyter.ts.md#interface-shutdownKernel) | function | ×1 | ×1 | Shut the kernel of the notebook at `path` down, whether or not one runs. | `src/frontend/lib/backend/api/jupyter.ts:17-19` |
| [`startFactoryPreview`](api/factory.ts.md#interface-startFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/factory.ts:40-42` |
| [`startFactoryPreview`](api/factory.ts.md#interface-startFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`startKernel`](api/jupyter.ts.md#interface-startKernel) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/jupyter.ts | `src/frontend/lib/backend/api/index.ts:22` |
| [`startKernel`](api/jupyter.ts.md#interface-startKernel) | function | ×1 | ×2 | Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one. | `src/frontend/lib/backend/api/jupyter.ts:12-14` |
| [`startRedeploy`](api/system.ts.md#interface-startRedeploy) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`startRedeploy`](api/system.ts.md#interface-startRedeploy) | function | ×1 | ×1 | Start the production redeploy, the backend restarts shortly after. Host-access logins only. | `src/frontend/lib/backend/api/system.ts:34-36` |
| [`stopFactoryPreview`](api/factory.ts.md#interface-stopFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/factory.ts:44-46` |
| [`stopFactoryPreview`](api/factory.ts.md#interface-stopFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`storeDrawing`](api/documents.ts.md#interface-storeDrawing) | function | ×1 | ×1 | Store a rendered canvas (.jpg) as a database asset. | `src/frontend/lib/backend/api/documents.ts:63-65` |
| [`storeDrawing`](api/documents.ts.md#interface-storeDrawing) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`storeWorkbenchImage`](api/workbench.ts.md#interface-storeWorkbenchImage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`storeWorkbenchImage`](api/workbench.ts.md#interface-storeWorkbenchImage) | function | ×1 | ×1 | Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder… | `src/frontend/lib/backend/api/workbench.ts:30-32` |
| [`submitCanvasMutations`](api/canvases.ts.md#interface-submitCanvasMutations) | function | ×1 | ×1 | Resolves with the revision holding these mutations; the stream delivers their content. | `src/frontend/lib/backend/api/canvases.ts:25-27` |
| [`submitCanvasMutations`](api/canvases.ts.md#interface-submitCanvasMutations) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`threadImageUrl`](api/threads.ts.md#interface-threadImageUrl) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`threadImageUrl`](api/threads.ts.md#interface-threadImageUrl) | function | ×1 | ×1 | URL of an image a transcript item refers to, usable as an `&lt;img>` src; the backend serves it as the ref's type. | `src/frontend/lib/backend/api/threads.ts:37-40` |
| [`transcribeDictation`](api/system.ts.md#interface-transcribeDictation) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`transcribeDictation`](api/system.ts.md#interface-transcribeDictation) | function | ×1 | ×2 | Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence. | `src/frontend/lib/backend/api/system.ts:29-31` |
| [`uploadFactoryImage`](api/factory.ts.md#interface-uploadFactoryImage) | function | ×1 | ×1 | Store an image for a task's request or message on the host, resolves to its absolute path. | `src/frontend/lib/backend/api/factory.ts:49-52` |
| [`uploadFactoryImage`](api/factory.ts.md#interface-uploadFactoryImage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |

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

**`callFactory`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×18 files · ×33 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](api/factory.ts.md#interface-callFactory)

**`ApiError`** · `src/frontend/lib/backend/api/http.ts:11-16` · class · ×14 files · ×14 uses

```ts
export class ApiError extends Error
```

Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and
`detail` of a `{detail: {code, message, detail?}}` body (the factory core's refusals).

**`ApiError`** · `src/frontend/lib/backend/api/index.ts:2` · re-export · ×14 files · ×14 uses

Defined in [`src/frontend/lib/backend/api/http.ts`](api/http.ts.md#interface-ApiError)

**`loadFileViewerText`** · `src/frontend/lib/backend/api/fileroots.ts:51-54` · function · ×8 files · ×13 uses

```ts
export async function loadFileViewerText(path: string): Promise<string>
```

Read a file's text content (markdown / unknown-treated-as-text).

**`loadFileViewerText`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×8 files · ×13 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](api/fileroots.ts.md#interface-loadFileViewerText)

**`writeRootFile`** · `src/frontend/lib/backend/api/fileroots.ts:46-48` · function · ×6 files · ×6 uses

```ts
export async function writeRootFile(path: string, content: string): Promise<void>
```

**`writeRootFile`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×6 files · ×6 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](api/fileroots.ts.md#interface-writeRootFile)

**`sendToThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×5 files · ×5 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-sendToThread)

**`sendToThread`** · `src/frontend/lib/backend/api/threads.ts:116-118` · function · ×5 files · ×5 uses

```ts
export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode): Promise<void>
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

**`PiRepository`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×4 files · ×13 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-PiRepository)

**`PiRepository`** · `src/frontend/lib/backend/api/pi.ts:5-8` · interface · ×4 files · ×13 uses

```ts
export interface PiRepository
```

**`ChatListing`** · `src/frontend/lib/backend/api/chat.ts:71-76` · interface · ×3 files · ×10 uses

```ts
export interface ChatListing
```

A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take.

**`ChatListing`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×3 files · ×10 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md#interface-ChatListing)

**`archiveThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-archiveThread)

**`archiveThread`** · `src/frontend/lib/backend/api/threads.ts:144-146` · function · ×3 files · ×3 uses

```ts
export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void>
```

**`canvasEndpoint`** · `src/frontend/lib/backend/api/canvases.ts:15-17` · function · ×3 files · ×3 uses

```ts
export function canvasEndpoint(canvasKey: string): CanvasEndpoint
```

**`canvasEndpoint`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](api/canvases.ts.md#interface-canvasEndpoint)

**`fetchLegacySessionItems`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-fetchLegacySessionItems)

**`fetchLegacySessionItems`** · `src/frontend/lib/backend/api/threads.ts:93-97` · function · ×3 files · ×3 uses

```ts
export async function fetchLegacySessionItems(sessionId: string, signal?: AbortSignal): Promise<LegacySessionItems>
```

The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript).

**`fetchThreadItems`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-fetchThreadItems)

**`fetchThreadItems`** · `src/frontend/lib/backend/api/threads.ts:64-67` · function · ×3 files · ×3 uses

```ts
export async function fetchThreadItems(threadId: ThreadId, signal?: AbortSignal): Promise<TranscriptItem[]>
```

The whole persisted transcript, oldest first.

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

**`PiFileScope`** · `src/frontend/lib/backend/api/pi.ts:11` · type · ×2 files · ×4 uses

```ts
export type PiFileScope
```

Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd).

**`ThreadListFilter`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-ThreadListFilter)

**`ThreadListFilter`** · `src/frontend/lib/backend/api/threads.ts:11-14` · interface · ×2 files · ×7 uses

```ts
export interface ThreadListFilter
```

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

**`deleteThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-deleteThread)

**`deleteThread`** · `src/frontend/lib/backend/api/threads.ts:148-150` · function · ×2 files · ×2 uses

```ts
export function deleteThread(threadId: ThreadId): Promise<void>
```

**`fetchModels`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md#interface-fetchModels)

**`fetchModels`** · `src/frontend/lib/backend/api/models.ts:6-8` · function · ×2 files · ×2 uses

```ts
export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse>
```

**`fetchPiCatalog`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md#interface-fetchPiCatalog)

**`fetchPiCatalog`** · `src/frontend/lib/backend/api/models.ts:26-28` · function · ×2 files · ×2 uses

```ts
export async function fetchPiCatalog(refresh = false): Promise<PiCatalog>
```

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

**`fetchThreadHistory`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-fetchThreadHistory)

**`fetchThreadHistory`** · `src/frontend/lib/backend/api/threads.ts:100-103` · function · ×2 files · ×2 uses

```ts
export async function fetchThreadHistory(threadId: ThreadId, signal?: AbortSignal): Promise<LegacySessionItems>
```

An imported thread's history before the import, read from its original file (contract imported-threads).

**`fetchThreads`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-fetchThreads)

**`fetchThreads`** · `src/frontend/lib/backend/api/threads.ts:46-48` · function · ×2 files · ×2 uses

```ts
export function fetchThreads(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ThreadSummary[]>
```

**`fileRootTree`** · `src/frontend/lib/backend/api/fileroots.ts:19-21` · function · ×2 files · ×2 uses

```ts
export async function fileRootTree(worktrees: string[] = [], signal?: AbortSignal): Promise<RootTree>
```

Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead.

**`fileRootTree`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](api/fileroots.ts.md#interface-fileRootTree)

**`interruptThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-interruptThread)

**`interruptThread`** · `src/frontend/lib/backend/api/threads.ts:132-134` · function · ×2 files · ×2 uses

```ts
export function interruptThread(threadId: ThreadId): Promise<void>
```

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

**`pinThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-pinThread)

**`pinThread`** · `src/frontend/lib/backend/api/threads.ts:140-142` · function · ×2 files · ×2 uses

```ts
export function pinThread(threadId: ThreadId, pinned: boolean): Promise<void>
```

**`prepareWorkbench`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-prepareWorkbench)

**`prepareWorkbench`** · `src/frontend/lib/backend/api/workbench.ts:16-18` · function · ×2 files · ×2 uses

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

**`LearnDeleteMode`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](api/learn.ts.md#interface-LearnDeleteMode)

**`LearnDeleteMode`** · `src/frontend/lib/backend/api/learn.ts:22` · type · ×1 files · ×2 uses

```ts
export type LearnDeleteMode
```

How a learn session is deleted: its Knowledge stays in the graph, or (LearnHarness's "Also remove its graph traces") goes too.

**`LegacySessionItems`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-LegacySessionItems)

**`LegacySessionItems`** · `src/frontend/lib/backend/api/threads.ts:69-73` · interface · ×1 files · ×1 uses

```ts
export interface LegacySessionItems
```

**`NewThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-NewThread)

**`NewThread`** · `src/frontend/lib/backend/api/threads.ts:16-22` · interface · ×1 files · ×1 uses

```ts
export interface NewThread
```

**`OpenedWorkbenchChat`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-OpenedWorkbenchChat)

**`OpenedWorkbenchChat`** · `src/frontend/lib/backend/api/workbench.ts:52-61` · interface · ×1 files · ×4 uses

```ts
export interface OpenedWorkbenchChat
```

An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute folder of the template sets.

**`PreparedWorkbench`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-PreparedWorkbench)

**`PreparedWorkbench`** · `src/frontend/lib/backend/api/workbench.ts:11-13` · interface · ×1 files · ×2 uses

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

**`answerAsk`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/decisions.ts`](api/decisions.ts.md#interface-answerAsk)

**`answerThreadDialog`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-answerThreadDialog)

**`answerThreadDialog`** · `src/frontend/lib/backend/api/threads.ts:160-162` · function · ×1 files · ×1 uses

```ts
export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void>
```

**`answerThreadSecret`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-answerThreadSecret)

**`answerThreadSecret`** · `src/frontend/lib/backend/api/threads.ts:210-214` · function · ×1 files · ×1 uses

```ts
export function answerThreadSecret(threadId: ThreadId, requestId: string, answer: string): Promise<void>
```

Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer throws its 422 message.

**`applyMemoryOps`** · `src/frontend/lib/backend/api/index.ts:14` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/memory.ts`](api/memory.ts.md#interface-applyMemoryOps)

**`applyMemoryOps`** · `src/frontend/lib/backend/api/memory.ts:17-20` · function · ×1 files · ×1 uses

```ts
export async function applyMemoryOps(memoryStore: string, ops: MemoryOp[]): Promise<MemoryOpResult[]>
```

Apply `ops` in order; a failing op is reported in its result and the others still apply.

**`assignLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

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

**`buildLatex`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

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

**`chooseTexRoot`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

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

**`createTexProjectFile`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-createTexProjectFile)

**`createTexProjectFile`** · `src/frontend/lib/backend/api/latex.ts:37-39` · function · ×1 files · ×1 uses

```ts
export async function createTexProjectFile(folder: string, name: string): Promise<string>
```

Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path.

**`createWorkbenchDocument`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-createWorkbenchDocument)

**`createWorkbenchDocument`** · `src/frontend/lib/backend/api/workbench.ts:25-27` · function · ×1 files · ×1 uses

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

**`declineThreadSecret`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-declineThreadSecret)

**`declineThreadSecret`** · `src/frontend/lib/backend/api/threads.ts:216-218` · function · ×1 files · ×1 uses

```ts
export function declineThreadSecret(threadId: ThreadId, requestId: string): Promise<void>
```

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

**`deleteLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](api/learn.ts.md#interface-deleteLearnSession)

**`deleteLearnSession`** · `src/frontend/lib/backend/api/learn.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function deleteLearnSession(sessionId: string, mode: LearnDeleteMode = "preserve-graph"): Promise<void>
```

Delete a learn session in LearnHarness and drop it from its project.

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

**`exportLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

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

**`fetchHarnessUsage`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-fetchHarnessUsage)

**`fetchHarnessUsage`** · `src/frontend/lib/backend/api/threads.ts:233-235` · function · ×1 files · ×1 uses

```ts
export function fetchHarnessUsage(signal?: AbortSignal): Promise<HarnessUsage[]>
```

Quota meters per harness that reports them.

**`fetchHarnesses`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-fetchHarnesses)

**`fetchHarnesses`** · `src/frontend/lib/backend/api/threads.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function fetchHarnesses(signal?: AbortSignal): Promise<Harness[]>
```

**`fetchImportableSessions`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-fetchImportableSessions)

**`fetchImportableSessions`** · `src/frontend/lib/backend/api/threads.ts:106-109` · function · ×1 files · ×1 uses

```ts
export function fetchImportableSessions(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ImportableSession[]>
```

Interactive Pi and OMP session files not imported yet, newest first.

**`fetchKernelSpecs`** · `src/frontend/lib/backend/api/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/jupyter.ts`](api/jupyter.ts.md#interface-fetchKernelSpecs)

**`fetchKernelSpecs`** · `src/frontend/lib/backend/api/jupyter.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function fetchKernelSpecs(path: string, signal?: AbortSignal): Promise<KernelSpecs>
```

The kernel environments for the notebook at absolute `path`, and the one it opens with.

**`fetchLearnSessions`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](api/learn.ts.md#interface-fetchLearnSessions)

**`fetchLearnSessions`** · `src/frontend/lib/backend/api/learn.ts:7-9` · function · ×1 files · ×1 uses

```ts
export async function fetchLearnSessions(signal?: AbortSignal): Promise<LearnSession[]>
```

Every learn session with the project it is grouped under. Host-access logins only.

**`fetchPiFiles`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-fetchPiFiles)

**`fetchPiFiles`** · `src/frontend/lib/backend/api/pi.ts:19-23` · function · ×1 files · ×1 uses

```ts
export async function fetchPiFiles(scope: PiFileScope): Promise<string[]>
```

Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion.

**`fetchPiPackages`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-fetchPiPackages)

**`fetchPiPackages`** · `src/frontend/lib/backend/api/pi.ts:37-39` · function · ×1 files · ×1 uses

```ts
export async function fetchPiPackages(signal?: AbortSignal): Promise<PiInstalledPackage[]>
```

**`fetchPiRepositories`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-fetchPiRepositories)

**`fetchPiRepositories`** · `src/frontend/lib/backend/api/pi.ts:14-16` · function · ×1 files · ×1 uses

```ts
export async function fetchPiRepositories(): Promise<PiRepository[]>
```

Git checkouts directly under `~/git` a Pi session may start in.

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

**`fetchSideQuestions`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-fetchSideQuestions)

**`fetchSideQuestions`** · `src/frontend/lib/backend/api/threads.ts:193-195` · function · ×1 files · ×1 uses

```ts
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]>
```

The thread's side-question forks, oldest first.

**`fetchThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-fetchThread)

**`fetchThread`** · `src/frontend/lib/backend/api/threads.ts:59-61` · function · ×1 files · ×2 uses

```ts
export function fetchThread(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary>
```

**`fetchThreadCheckpoints`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-fetchThreadCheckpoints)

**`fetchThreadCheckpoints`** · `src/frontend/lib/backend/api/threads.ts:170-172` · function · ×1 files · ×1 uses

```ts
export function fetchThreadCheckpoints(threadId: ThreadId, signal?: AbortSignal): Promise<Checkpoint[]>
```

The turns the thread can return to, one checkpoint per completed turn, oldest first.

**`fetchThreadCommands`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-fetchThreadCommands)

**`fetchThreadCommands`** · `src/frontend/lib/backend/api/threads.ts:152-154` · function · ×1 files · ×1 uses

```ts
export function fetchThreadCommands(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadCommand[]>
```

**`fetchThreadSecrets`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-fetchThreadSecrets)

**`fetchThreadSecrets`** · `src/frontend/lib/backend/api/threads.ts:202-205` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadSecrets(threadId: ThreadId, signal?: AbortSignal): Promise<OpenSecretRequest[]>
```

The thread's open secret requests, oldest first.

**`fetchThreadUiParts`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-fetchThreadUiParts)

**`fetchThreadUiParts`** · `src/frontend/lib/backend/api/threads.ts:221-226` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadUiParts(threadId: ThreadId, signal?: AbortSignal): Promise<UiPart[]>
```

The thread's UI-only tool output, oldest first.

**`fetchThreadUsage`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-fetchThreadUsage)

**`fetchThreadUsage`** · `src/frontend/lib/backend/api/threads.ts:228-230` · function · ×1 files · ×1 uses

```ts
export function fetchThreadUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadUsage>
```

**`fetchWorkbenchChats`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-fetchWorkbenchChats)

**`fetchWorkbenchChats`** · `src/frontend/lib/backend/api/workbench.ts:100-103` · function · ×1 files · ×1 uses

```ts
export async function fetchWorkbenchChats(path: string): Promise<{ link: WorkbenchChatLink; threads: ThreadSummary[] }>
```

The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order.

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

**`findSlideEnd`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-findSlideEnd)

**`findSlideEnd`** · `src/frontend/lib/backend/api/latex.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function findSlideEnd(root: string, page: number): Promise<SynctexSource>
```

The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor makes "Add slide" put the next frame: the slide's `\end{frame}`, or the heading of a theme's chapter slide. Rejects with ApiError 404 when there is none, 403 for a file outside the roots.

**`findSynctexSource`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-findSynctexSource)

**`findSynctexSource`** · `src/frontend/lib/backend/api/latex.ts:17-19` · function · ×1 files · ×1 uses

```ts
export function findSynctexSource(root: string, page: number, x: number, y: number, word = "", offset = 0, occurrence = 0): Promise<SynctexClickedSource>
```

The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page* of the PDF the root at absolute *root* built. The double-clicked *word* picks its own line of a beamer frame, whose whole body SyncTeX puts on `\end{frame}`, then the clicked character's 0-based *offset* in it and the word's 0-based *occurrence* among equal words of its rendered line give the column. Rejects with ApiError 404 when there is none, 503 without `synctex`.

**`findSynctexView`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-findSynctexView)

**`findSynctexView`** · `src/frontend/lib/backend/api/latex.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function findSynctexView(root: string, file: string, line: number): Promise<SynctexView>
```

The PDF spot SyncTeX finds for 1-based *line* of the source *file* (absolute) in the PDF the root at absolute *root* built. Rejects with ApiError 404 when there is none, 403 for a file outside the roots, 503 without `synctex`.

**`forkThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-forkThread)

**`forkThread`** · `src/frontend/lib/backend/api/threads.ts:183-185` · function · ×1 files · ×1 uses

```ts
export function forkThread(threadId: ThreadId, checkpointId: CheckpointId): Promise<ThreadSummary>
```

A new thread holding the transcript up to the checkpoint, registered to the current user.

**`getFactoryActions`** · `src/frontend/lib/backend/api/factory.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function getFactoryActions(): Promise<FactoryActions>
```

The core's actions with their parameter schemas.

**`getFactoryActions`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](api/factory.ts.md#interface-getFactoryActions)

**`getFactoryPreview`** · `src/frontend/lib/backend/api/factory.ts:36-38` · function · ×1 files · ×2 uses

```ts
export function getFactoryPreview(id: string): Promise<FactoryPreview | null>
```

The task's preview, null when none was started.

**`getFactoryPreview`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](api/factory.ts.md#interface-getFactoryPreview)

**`getFactoryTaskDiff`** · `src/frontend/lib/backend/api/factory.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function getFactoryTaskDiff(id: string): Promise<FactoryTaskDiff>
```

The backend's diff of the task's code against where it branched off its target.

**`getFactoryTaskDiff`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](api/factory.ts.md#interface-getFactoryTaskDiff)

**`importSession`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-importSession)

**`importSession`** · `src/frontend/lib/backend/api/threads.ts:112-114` · function · ×1 files · ×2 uses

```ts
export function importSession(sessionId: string): Promise<ThreadSummary>
```

The session file's thread, imported now when it was not yet; registered to the current user.

**`injectThreadContext`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-injectThreadContext)

**`injectThreadContext`** · `src/frontend/lib/backend/api/threads.ts:165-167` · function · ×1 files · ×1 uses

```ts
export function injectThreadContext(threadId: ThreadId, text: string): Promise<void>
```

Context the next turn sees, not a user message.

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

**`listDecided`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×1 uses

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

**`listOpenAsks`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×1 uses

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

**`loadLatexTemplates`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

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

**`loadTemplateSets`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-loadTemplateSets)

**`loadTemplateSets`** · `src/frontend/lib/backend/api/latex.ts:52-54` · function · ×1 files · ×1 uses

```ts
export function loadTemplateSets(): Promise<TemplateSetInfo[]>
```

The template sets a new presentation can start from.

**`loadTexProject`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-loadTexProject)

**`loadTexProject`** · `src/frontend/lib/backend/api/latex.ts:12-14` · function · ×1 files · ×1 uses

```ts
export function loadTexProject(path: string): Promise<TexProject>
```

The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates.

**`markWorkbenchChatInformed`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-markWorkbenchChatInformed)

**`markWorkbenchChatInformed`** · `src/frontend/lib/backend/api/workbench.ts:106-108` · function · ×1 files · ×1 uses

```ts
export async function markWorkbenchChatInformed(path: string, threadId: string): Promise<WorkbenchChatLink>
```

Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link.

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

**`openWorkbenchChat`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-openWorkbenchChat)

**`openWorkbenchChat`** · `src/frontend/lib/backend/api/workbench.ts:79-88` · function · ×1 files · ×4 uses

```ts
export async function openWorkbenchChat({ path, threadId, new: fresh = false, model }: { path: string; threadId?: string; new?: boolean; model?: ModelRef | null }): Promise<OpenedWorkbenchChat>
```

Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the file's active one.

- *threadId* resumes that thread, *new* starts one, otherwise the active thread resumes (a new one without)
- *model* applies to a new thread only (none: the role's defaults), a resumed one keeps its own

**`overruleDecided`** · `src/frontend/lib/backend/api/decisions.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function overruleDecided(overrule: OverruleRequest): Promise<DecidedEntry>
```

Stores the overrule, then delivers it to the decider. 409 once overruled.

**`overruleDecided`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/decisions.ts`](api/decisions.ts.md#interface-overruleDecided)

**`parseFiles`** · `src/frontend/lib/backend/api/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/uploads.ts`](api/uploads.ts.md#interface-parseFiles)

**`parseFiles`** · `src/frontend/lib/backend/api/uploads.ts:22-25` · function · ×1 files · ×1 uses

```ts
export async function parseFiles(chatId: string, filenames: string[], slug: string | null = null): Promise<ParsedAttachment[]>
```

**`pastePiVideo`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md#interface-pastePiVideo)

**`pastePiVideo`** · `src/frontend/lib/backend/api/pi.ts:26-29` · function · ×1 files · ×1 uses

```ts
export async function pastePiVideo(video: File, scope: PiFileScope): Promise<string>
```

Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`).

**`postSideQuestion`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-postSideQuestion)

**`postSideQuestion`** · `src/frontend/lib/backend/api/threads.ts:188-190` · function · ×1 files · ×1 uses

```ts
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary>
```

A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it.

**`postThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-postThread)

**`postThread`** · `src/frontend/lib/backend/api/threads.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function postThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

**`promoteToTexProject`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md#interface-promoteToTexProject)

**`promoteToTexProject`** · `src/frontend/lib/backend/api/latex.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function promoteToTexProject(slug: string, path: string): Promise<string>
```

Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder.

**`putThreadModel`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-putThreadModel)

**`putThreadModel`** · `src/frontend/lib/backend/api/threads.ts:136-138` · function · ×1 files · ×1 uses

```ts
export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void>
```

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

**`renameLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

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

**`revokeShare`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](api/shareLinks.ts.md#interface-revokeShare)

**`revokeShare`** · `src/frontend/lib/backend/api/shareLinks.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function revokeShare(target: ShareTarget): Promise<void>
```

**`rewindThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-rewindThread)

**`rewindThread`** · `src/frontend/lib/backend/api/threads.ts:178-180` · function · ×1 files · ×1 uses

```ts
export function rewindThread(threadId: ThreadId, checkpointId: CheckpointId, restoreFiles: boolean): Promise<void>
```

Drop every turn after the checkpoint's turn, with `restoreFiles` the workspace changes too. Answers once done;
the engine emits no item removal, so the caller re-reads the items.

**`runThreadCommand`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-runThreadCommand)

**`runThreadCommand`** · `src/frontend/lib/backend/api/threads.ts:156-158` · function · ×1 files · ×1 uses

```ts
export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void>
```

**`runThreadShell`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-runThreadShell)

**`runThreadShell`** · `src/frontend/lib/backend/api/threads.ts:128-130` · function · ×1 files · ×1 uses

```ts
export function runThreadShell(threadId: ThreadId, command: string, context: boolean): Promise<ThreadShellRun>
```

Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next send.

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

**`searchThreads`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-searchThreads)

**`searchThreads`** · `src/frontend/lib/backend/api/threads.ts:55-57` · function · ×1 files · ×1 uses

```ts
export function searchThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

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

**`shutdownKernel`** · `src/frontend/lib/backend/api/index.ts:22` · re-export · ×1 files · ×1 uses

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

**`startFactoryPreview`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](api/factory.ts.md#interface-startFactoryPreview)

**`startKernel`** · `src/frontend/lib/backend/api/index.ts:22` · re-export · ×1 files · ×2 uses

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

**`stopFactoryPreview`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](api/factory.ts.md#interface-stopFactoryPreview)

**`storeDrawing`** · `src/frontend/lib/backend/api/documents.ts:63-65` · function · ×1 files · ×1 uses

```ts
export async function storeDrawing(filename: string, blob: Blob): Promise<void>
```

Store a rendered canvas (.jpg) as a database asset.

**`storeDrawing`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](api/documents.ts.md#interface-storeDrawing)

**`storeWorkbenchImage`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md#interface-storeWorkbenchImage)

**`storeWorkbenchImage`** · `src/frontend/lib/backend/api/workbench.ts:30-32` · function · ×1 files · ×1 uses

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

**`threadImageUrl`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md#interface-threadImageUrl)

**`threadImageUrl`** · `src/frontend/lib/backend/api/threads.ts:37-40` · function · ×1 files · ×1 uses

```ts
export function threadImageUrl(threadId: ThreadId, image: ImageRef): string
```

URL of an image a transcript item refers to, usable as an `<img>` src; the backend serves it as the ref's type.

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

**`uploadFactoryImage`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](api/factory.ts.md#interface-uploadFactoryImage)
