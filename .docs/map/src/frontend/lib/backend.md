# `src/frontend/lib/backend`

?

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`api/`](backend/api.md)                            | ? |
| [`canvasStream.ts`](backend/canvasStream.ts.md)     | ? |
| [`config.ts`](backend/config.ts.md)                 | The backend's address for every HTTP, SSE and WebSocket client (`getApiBase()`, read at call time), plus app-wide… |
| [`deviceId.ts`](backend/deviceId.ts.md)             | ? |
| [`factoryChanges.ts`](backend/factoryChanges.ts.md) | The page's one WebSocket to the backend's factory change notices (`WS /api/factory/changes`,… |
| [`fileEvents.ts`](backend/fileEvents.ts.md)         | ? |
| [`fileWatch.ts`](backend/fileWatch.ts.md)           | ? |
| [`references.ts`](backend/references.ts.md)         | ? |
| [`resources.ts`](backend/resources.ts.md)           | The user-global backend values every tab shows: models, prompts, provider usage, reasoning levels per model, whether… |
| [`sse.ts`](backend/sse.ts.md)                       | ? |
| [`streaming.ts`](backend/streaming.ts.md)           | ? |
| [`syncStream.ts`](backend/syncStream.ts.md)         | ? |
| [`tokenPacer.ts`](backend/tokenPacer.ts.md)         | Jitter buffer for streamed text: chunks go in as they arrive, `emit` gets them at a steady pace. |
| [`urls.ts`](backend/urls.ts.md)                     | URL builders for the backend: query strings, asset and media URLs, SSE streams and WebSocket endpoints. |

## Imports from

- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/domain/`](domain.md)
- [`src/frontend/lib/platform/`](platform.md)

## Imported by

- [`src/frontend/app/`](../app.md)
- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/app/share/`](../app/share.md)
- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/chat/`](../features/chat.md)
- [`src/frontend/features/chat/composer/`](../features/chat/composer.md)
- [`src/frontend/features/chat/messages/`](../features/chat/messages.md)
- [`src/frontend/features/chat/preview/`](../features/chat/preview.md)
- [`src/frontend/features/editor/`](../features/editor.md)
- [`src/frontend/features/editor/architecture/`](../features/editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](../features/editor/canvas.md)
- [`src/frontend/features/editor/canvas/attachments/`](../features/editor/canvas/attachments.md)
- [`src/frontend/features/editor/diff/`](../features/editor/diff.md)
- [`src/frontend/features/editor/pdf/`](../features/editor/pdf.md)
- [`src/frontend/features/factory/`](../features/factory.md)
- [`src/frontend/features/latex/`](../features/latex.md)
- [`src/frontend/features/latex/present/`](../features/latex/present.md)
- [`src/frontend/features/learn/`](../features/learn.md)
- [`src/frontend/features/memory/`](../features/memory.md)
- [`src/frontend/features/navigation/`](../features/navigation.md)
- [`src/frontend/features/notebook/`](../features/notebook.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/projects/`](../features/projects.md)
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/features/sharing/`](../features/sharing.md)
- [`src/frontend/features/threads/`](../features/threads.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/domain/`](domain.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callFactory`](backend/api/factory.ts.md#interface-callFactory) | function | ×18 | ×33 | Run the core's action `action` with `params` and answer its result as is. A refusal throws `ApiError` with the core's… | `src/frontend/lib/backend/api/factory.ts:12-19` |
| [`callFactory`](backend/api/factory.ts.md#interface-callFactory) | re-export | ×18 | ×33 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`ApiError`](backend/api/http.ts.md#interface-ApiError) | class | ×13 | ×13 | Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and `detail`… | `src/frontend/lib/backend/api/http.ts:11-16` |
| [`ApiError`](backend/api/http.ts.md#interface-ApiError) | re-export | ×13 | ×13 | from src/frontend/lib/backend/api/http.ts | `src/frontend/lib/backend/api/index.ts:2` |
| [`fileViewerRawUrl`](backend/urls.ts.md#interface-fileViewerRawUrl) | function | ×8 | ×13 | Direct URL to a file's raw bytes (images, PDFs), usable as an `&lt;img>`/PDF src. | `src/frontend/lib/backend/urls.ts:52-54` |
| [`loadFileViewerText`](backend/api/fileroots.ts.md#interface-loadFileViewerText) | function | ×7 | ×12 | Read a file's text content (markdown / unknown-treated-as-text). | `src/frontend/lib/backend/api/fileroots.ts:51-54` |
| [`loadFileViewerText`](backend/api/fileroots.ts.md#interface-loadFileViewerText) | re-export | ×7 | ×12 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`sendToThread`](backend/api/threads.ts.md#interface-sendToThread) | re-export | ×5 | ×5 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`sendToThread`](backend/api/threads.ts.md#interface-sendToThread) | function | ×5 | ×5 |  | `src/frontend/lib/backend/api/threads.ts:116-118` |
| [`writeRootFile`](backend/api/fileroots.ts.md#interface-writeRootFile) | function | ×5 | ×5 |  | `src/frontend/lib/backend/api/fileroots.ts:46-48` |
| [`writeRootFile`](backend/api/fileroots.ts.md#interface-writeRootFile) | re-export | ×5 | ×5 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`PiRepository`](backend/api/pi.ts.md#interface-PiRepository) | re-export | ×4 | ×13 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiRepository`](backend/api/pi.ts.md#interface-PiRepository) | interface | ×4 | ×13 |  | `src/frontend/lib/backend/api/pi.ts:5-8` |
| [`attachReference`](backend/references.ts.md#interface-attachReference) | function | ×4 | ×5 | Attach any document as a live reference, re-read on every send. | `src/frontend/lib/backend/references.ts:21-26` |
| [`observeFactoryChanges`](backend/factoryChanges.ts.md#interface-observeFactoryChanges) | function | ×4 | ×4 | Run `listener` on every factory change notice and every (re)open of the socket. Returns the unobserve. | `src/frontend/lib/backend/factoryChanges.ts:77-89` |
| [`syncCursorReady`](backend/syncStream.ts.md#interface-syncCursorReady) | function | ×4 | ×4 | Resolve once the change feed knows the head it starts from, opening the feed if needed. | `src/frontend/lib/backend/syncStream.ts:108-115` |
| [`writeDocument`](backend/api/documents.ts.md#interface-writeDocument) | function | ×4 | ×4 |  | `src/frontend/lib/backend/api/documents.ts:51-53` |
| [`writeDocument`](backend/api/documents.ts.md#interface-writeDocument) | re-export | ×4 | ×4 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`ChatListing`](backend/api/chat.ts.md#interface-ChatListing) | interface | ×3 | ×10 | A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take. | `src/frontend/lib/backend/api/chat.ts:71-76` |
| [`ChatListing`](backend/api/chat.ts.md#interface-ChatListing) | re-export | ×3 | ×10 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`archiveThread`](backend/api/threads.ts.md#interface-archiveThread) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`archiveThread`](backend/api/threads.ts.md#interface-archiveThread) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/threads.ts:144-146` |
| [`canvasEndpoint`](backend/api/canvases.ts.md#interface-canvasEndpoint) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/canvases.ts:15-17` |
| [`canvasEndpoint`](backend/api/canvases.ts.md#interface-canvasEndpoint) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`fetchLegacySessionItems`](backend/api/threads.ts.md#interface-fetchLegacySessionItems) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchLegacySessionItems`](backend/api/threads.ts.md#interface-fetchLegacySessionItems) | function | ×3 | ×3 | The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript). | `src/frontend/lib/backend/api/threads.ts:93-97` |
| [`fetchThreadItems`](backend/api/threads.ts.md#interface-fetchThreadItems) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadItems`](backend/api/threads.ts.md#interface-fetchThreadItems) | function | ×3 | ×3 | The whole persisted transcript, oldest first. | `src/frontend/lib/backend/api/threads.ts:64-67` |
| [`onFileMove`](backend/fileEvents.ts.md#interface-onFileMove) | function | ×3 | ×3 | Call `listener` for every file moved by this device (`announceFileMove`) or by another one (a `moved_to` change event).… | `src/frontend/lib/backend/fileEvents.ts:24-33` |
| [`projectDocumentsResource`](backend/resources.ts.md#interface-projectDocumentsResource) | constant | ×3 | ×3 | The files each project lists, by project slug, none for a project that no longer exists. | `src/frontend/lib/backend/resources.ts:76-84` |
| [`promptsResource`](backend/resources.ts.md#interface-promptsResource) | constant | ×3 | ×3 | Resolved system prompt per prompt slug. | `src/frontend/lib/backend/resources.ts:34` |
| [`rewriteImages`](backend/urls.ts.md#interface-rewriteImages) | function | ×3 | ×3 | Point MinerU's relative `images/&lt;name>` markdown refs at the per-user library cache, keyed by the PDF's stem. | `src/frontend/lib/backend/urls.ts:42-45` |
| [`uploadFile`](backend/api/uploads.ts.md#interface-uploadFile) | re-export | ×3 | ×4 | from src/frontend/lib/backend/api/uploads.ts | `src/frontend/lib/backend/api/index.ts:6` |
| [`uploadFile`](backend/api/uploads.ts.md#interface-uploadFile) | function | ×3 | ×4 |  | `src/frontend/lib/backend/api/uploads.ts:12-15` |
| [`writeBinaryDocument`](backend/api/documents.ts.md#interface-writeBinaryDocument) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/documents.ts:55-60` |
| [`writeBinaryDocument`](backend/api/documents.ts.md#interface-writeBinaryDocument) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`CanvasEndpoint`](backend/api/canvases.ts.md#interface-CanvasEndpoint) | type | ×2 | ×5 | API path of one canvas's snapshot, `/mutations` and `/stream` routes: the owner's by key, or a share link's. | `src/frontend/lib/backend/api/canvases.ts:13` |
| [`CanvasEndpoint`](backend/api/canvases.ts.md#interface-CanvasEndpoint) | re-export | ×2 | ×5 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`PiFileScope`](backend/api/pi.ts.md#interface-PiFileScope) | re-export | ×2 | ×4 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiFileScope`](backend/api/pi.ts.md#interface-PiFileScope) | type | ×2 | ×4 | Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd). | `src/frontend/lib/backend/api/pi.ts:11` |
| [`ThreadListFilter`](backend/api/threads.ts.md#interface-ThreadListFilter) | re-export | ×2 | ×7 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`ThreadListFilter`](backend/api/threads.ts.md#interface-ThreadListFilter) | interface | ×2 | ×7 |  | `src/frontend/lib/backend/api/threads.ts:11-14` |
| [`addFileRoot`](backend/api/fileroots.ts.md#interface-addFileRoot) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/fileroots.ts:23-25` |
| [`addFileRoot`](backend/api/fileroots.ts.md#interface-addFileRoot) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`announceFileChange`](backend/fileEvents.ts.md#interface-announceFileChange) | function | ×2 | ×2 | Tell every `onFileChange` listener that the file at `path` changed. The file watcher announces what it sees on disk,… | `src/frontend/lib/backend/fileEvents.ts:36-38` |
| [`announceFileRemoval`](backend/fileEvents.ts.md#interface-announceFileRemoval) | function | ×2 | ×2 | Tell every `onFileRemoval` listener that this device deleted `path` (a file or a folder). Its own change events never… | `src/frontend/lib/backend/fileEvents.ts:57-59` |
| [`apiRoot`](backend/urls.ts.md#interface-apiRoot) | function | ×2 | ×2 | What the backend's root-relative paths (`/api/assets/...`) resolve against: its origin, plus the prefix a proxy serves… | `src/frontend/lib/backend/urls.ts:27-29` |
| [`applyArchitectureOperations`](backend/api/architecture.ts.md#interface-applyArchitectureOperations) | function | ×2 | ×3 | `file` is the editing window's source, where top-level elements drawn there are written; null for ops that name their… | `src/frontend/lib/backend/api/architecture.ts:18-20` |
| [`applyArchitectureOperations`](backend/api/architecture.ts.md#interface-applyArchitectureOperations) | re-export | ×2 | ×3 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`architectureResource`](backend/resources.ts.md#interface-architectureResource) | constant | ×2 | ×6 | A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives. | `src/frontend/lib/backend/resources.ts:99` |
| [`createChatStream`](backend/api/chat.ts.md#interface-createChatStream) | function | ×2 | ×2 | Tools and tool options are sent only when at least one tool is offered. | `src/frontend/lib/backend/api/chat.ts:9-28` |
| [`createChatStream`](backend/api/chat.ts.md#interface-createChatStream) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`currentConnectionPool`](backend/api/http.ts.md#interface-currentConnectionPool) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/http.ts:52-54` |
| [`currentConnectionPool`](backend/api/http.ts.md#interface-currentConnectionPool) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/http.ts | `src/frontend/lib/backend/api/index.ts:2` |
| [`deleteThread`](backend/api/threads.ts.md#interface-deleteThread) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`deleteThread`](backend/api/threads.ts.md#interface-deleteThread) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:148-150` |
| [`fetchRootDiffFiles`](backend/api/git.ts.md#interface-fetchRootDiffFiles) | function | ×2 | ×2 | Files of the git working tree at a mounted root that differ from HEAD. | `src/frontend/lib/backend/api/git.ts:31-33` |
| [`fetchRootDiffFiles`](backend/api/git.ts.md#interface-fetchRootDiffFiles) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fetchThreadHistory`](backend/api/threads.ts.md#interface-fetchThreadHistory) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadHistory`](backend/api/threads.ts.md#interface-fetchThreadHistory) | function | ×2 | ×2 | An imported thread's history before the import, read from its original file (contract imported-threads). | `src/frontend/lib/backend/api/threads.ts:100-103` |
| [`fetchThreads`](backend/api/threads.ts.md#interface-fetchThreads) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreads`](backend/api/threads.ts.md#interface-fetchThreads) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:46-48` |
| [`fileRootsEnabledResource`](backend/resources.ts.md#interface-fileRootsEnabledResource) | constant | ×2 | ×3 | Whether any file root is mounted. | `src/frontend/lib/backend/resources.ts:40` |
| [`interruptThread`](backend/api/threads.ts.md#interface-interruptThread) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`interruptThread`](backend/api/threads.ts.md#interface-interruptThread) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:132-134` |
| [`leaveConnectionPool`](backend/api/http.ts.md#interface-leaveConnectionPool) | function | ×2 | ×2 | Send later requests over a fresh connection, once per stuck pool however many callers report it. | `src/frontend/lib/backend/api/http.ts:57-59` |
| [`leaveConnectionPool`](backend/api/http.ts.md#interface-leaveConnectionPool) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/http.ts | `src/frontend/lib/backend/api/index.ts:2` |
| [`loadChatHistory`](backend/api/chat.ts.md#interface-loadChatHistory) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/chat.ts:38-40` |
| [`loadChatHistory`](backend/api/chat.ts.md#interface-loadChatHistory) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`modelsResource`](backend/resources.ts.md#interface-modelsResource) | constant | ×2 | ×3 |  | `src/frontend/lib/backend/resources.ts:28` |
| [`notesResource`](backend/resources.ts.md#interface-notesResource) | constant | ×2 | ×2 | Canvases and notes outside any project. | `src/frontend/lib/backend/resources.ts:73` |
| [`pinThread`](backend/api/threads.ts.md#interface-pinThread) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`pinThread`](backend/api/threads.ts.md#interface-pinThread) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:140-142` |
| [`prepareWorkbench`](backend/api/workbench.ts.md#interface-prepareWorkbench) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`prepareWorkbench`](backend/api/workbench.ts.md#interface-prepareWorkbench) | function | ×2 | ×2 | Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back. | `src/frontend/lib/backend/api/workbench.ts:16-18` |
| [`readMemory`](backend/api/memory.ts.md#interface-readMemory) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/memory.ts | `src/frontend/lib/backend/api/index.ts:14` |
| [`readMemory`](backend/api/memory.ts.md#interface-readMemory) | function | ×2 | ×2 | A memory's description and active facts, or a document's text when `path` ends in `.md`. | `src/frontend/lib/backend/api/memory.ts:12-14` |
| [`refreshProjectDocuments`](backend/resources.ts.md#interface-refreshProjectDocuments) | function | ×2 | ×11 | Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it. | `src/frontend/lib/backend/resources.ts:108-110` |
| [`refreshRootTree`](backend/resources.ts.md#interface-refreshRootTree) | function | ×2 | ×3 | Read the file mount tree again, after this device mounted, unmounted or changed files on disk. | `src/frontend/lib/backend/resources.ts:127-129` |
| [`removeDocument`](backend/api/documents.ts.md#interface-removeDocument) | function | ×2 | ×2 | Delete `path` from project `slug`; resolves with the keys and absolute paths that are gone (a mounted file only… | `src/frontend/lib/backend/api/documents.ts:31-33` |
| [`removeDocument`](backend/api/documents.ts.md#interface-removeDocument) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`rootTreeResource`](backend/resources.ts.md#interface-rootTreeResource) | constant | ×2 | ×2 | The file mounts' tree, keyed by the worktree paths shown instead of their clones joined with newlines. | `src/frontend/lib/backend/resources.ts:90` |
| [`subscribeToChanges`](backend/syncStream.ts.md#interface-subscribeToChanges) | function | ×2 | ×2 | Subscribe to this user's change feed, to other devices' changes only unless `ownDevice`. Returns an unsubscribe… | `src/frontend/lib/backend/syncStream.ts:118-126` |
| [`writeArchitectureSource`](backend/api/architecture.ts.md#interface-writeArchitectureSource) | function | ×2 | ×2 | Replaces `path` with `content`; rejected unless the model then parses without errors. | `src/frontend/lib/backend/api/architecture.ts:23-25` |
| [`writeArchitectureSource`](backend/api/architecture.ts.md#interface-writeArchitectureSource) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`ChangeEvent`](backend/syncStream.ts.md#interface-ChangeEvent) | interface | ×1 | ×1 |  | `src/frontend/lib/backend/syncStream.ts:6-16` |
| [`ChatSearchHit`](backend/api/chat.ts.md#interface-ChatSearchHit) | interface | ×1 | ×1 | A chat holding the query, with its matches (capped per chat by the backend). | `src/frontend/lib/backend/api/chat.ts:87-89` |
| [`ChatSearchHit`](backend/api/chat.ts.md#interface-ChatSearchHit) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`ChatSearchMatch`](backend/api/chat.ts.md#interface-ChatSearchMatch) | interface | ×1 | ×1 | One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text. | `src/frontend/lib/backend/api/chat.ts:79-84` |
| [`ChatSearchMatch`](backend/api/chat.ts.md#interface-ChatSearchMatch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`FileMove`](backend/fileEvents.ts.md#interface-FileMove) | interface | ×1 | ×1 | A file that changed its path: `from` and `to` are absolute paths. | `src/frontend/lib/backend/fileEvents.ts:6-9` |
| [`LOCAL_BACKEND_API_BASE`](backend/config.ts.md#interface-LOCAL_BACKEND_API_BASE) | constant | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:12` |
| [`LOOPBACK_HOSTNAMES`](backend/config.ts.md#interface-LOOPBACK_HOSTNAMES) | constant | ×1 | ×1 | Page hostnames on which the browser talks to the local dev backend directly. | `src/frontend/lib/backend/config.ts:11` |
| [`LearnDeleteMode`](backend/api/learn.ts.md#interface-LearnDeleteMode) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`LearnDeleteMode`](backend/api/learn.ts.md#interface-LearnDeleteMode) | type | ×1 | ×2 | How a learn session is deleted: its Knowledge stays in the graph, or (LearnHarness's "Also remove its graph traces")… | `src/frontend/lib/backend/api/learn.ts:22` |
| [`LegacySessionItems`](backend/api/threads.ts.md#interface-LegacySessionItems) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`LegacySessionItems`](backend/api/threads.ts.md#interface-LegacySessionItems) | interface | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:69-73` |
| [`NewThread`](backend/api/threads.ts.md#interface-NewThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`NewThread`](backend/api/threads.ts.md#interface-NewThread) | interface | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:16-22` |
| [`OpenedWorkbenchChat`](backend/api/workbench.ts.md#interface-OpenedWorkbenchChat) | re-export | ×1 | ×4 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`OpenedWorkbenchChat`](backend/api/workbench.ts.md#interface-OpenedWorkbenchChat) | interface | ×1 | ×4 | An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute… | `src/frontend/lib/backend/api/workbench.ts:52-61` |
| [`PreparedWorkbench`](backend/api/workbench.ts.md#interface-PreparedWorkbench) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`PreparedWorkbench`](backend/api/workbench.ts.md#interface-PreparedWorkbench) | interface | ×1 | ×2 | What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives… | `src/frontend/lib/backend/api/workbench.ts:11-13` |
| [`REASONING_LEVELS`](backend/config.ts.md#interface-REASONING_LEVELS) | constant | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:40` |
| [`RenamedDocument`](backend/api/documents.ts.md#interface-RenamedDocument) | type | ×1 | ×1 | The renamed document, and the absolute paths of other files the rename rewrote to follow it (references to it). | `src/frontend/lib/backend/api/documents.ts:45` |
| [`RenamedDocument`](backend/api/documents.ts.md#interface-RenamedDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`STORAGE_KEY_GLASS`](backend/config.ts.md#interface-STORAGE_KEY_GLASS) | constant | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:43` |
| [`STORAGE_KEY_NEOVIM`](backend/config.ts.md#interface-STORAGE_KEY_NEOVIM) | constant | ×1 | ×2 |  | `src/frontend/lib/backend/config.ts:44` |
| [`STORAGE_KEY_THEME`](backend/config.ts.md#interface-STORAGE_KEY_THEME) | constant | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:42` |
| [`ShareAccess`](backend/api/shareLinks.ts.md#interface-ShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`ShareAccess`](backend/api/shareLinks.ts.md#interface-ShareAccess) | type | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:7` |
| [`ShareTarget`](backend/api/shareLinks.ts.md#interface-ShareTarget) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`ShareTarget`](backend/api/shareLinks.ts.md#interface-ShareTarget) | interface | ×1 | ×2 | One shareable resource of the owner: a document key or an asset path. | `src/frontend/lib/backend/api/shareLinks.ts:10-13` |
| [`SharedResource`](backend/api/shareLinks.ts.md#interface-SharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`SharedResource`](backend/api/shareLinks.ts.md#interface-SharedResource) | interface | ×1 | ×1 | What a link opens and how. Only the resource's name is shown, never the owner's key. | `src/frontend/lib/backend/api/shareLinks.ts:16-19` |
| [`addDocument`](backend/api/documents.ts.md#interface-addDocument) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:26-28` |
| [`addDocument`](backend/api/documents.ts.md#interface-addDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`addProjectCard`](backend/api/projects.ts.md#interface-addProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`addProjectCard`](backend/api/projects.ts.md#interface-addProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:35-37` |
| [`addRootFilesToProject`](backend/api/documents.ts.md#interface-addRootFilesToProject) | function | ×1 | ×1 | Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders… | `src/frontend/lib/backend/api/documents.ts:10-12` |
| [`addRootFilesToProject`](backend/api/documents.ts.md#interface-addRootFilesToProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`allDocumentsResource`](backend/resources.ts.md#interface-allDocumentsResource) | constant | ×1 | ×1 | Every document any project references, the document picker's global list. | `src/frontend/lib/backend/resources.ts:87` |
| [`announceFileClosed`](backend/fileEvents.ts.md#interface-announceFileClosed) | function | ×1 | ×1 | Tell every `onFileClosed` listener that no tab shows the file at `path` any more. | `src/frontend/lib/backend/fileEvents.ts:74-76` |
| [`announceFileMove`](backend/fileEvents.ts.md#interface-announceFileMove) | function | ×1 | ×1 | Tell every `onFileMove` listener that this device renamed a file, before any tab follows the new path. | `src/frontend/lib/backend/fileEvents.ts:19-21` |
| [`answerAsk`](backend/api/decisions.ts.md#interface-answerAsk) | function | ×1 | ×1 | Stores the answer, then delivers it; the returned ask's `delivery` says whether it reached the asker. 409 once answered. | `src/frontend/lib/backend/api/decisions.ts:23-25` |
| [`answerAsk`](backend/api/decisions.ts.md#interface-answerAsk) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`answerThreadDialog`](backend/api/threads.ts.md#interface-answerThreadDialog) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`answerThreadDialog`](backend/api/threads.ts.md#interface-answerThreadDialog) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:160-162` |
| [`answerThreadSecret`](backend/api/threads.ts.md#interface-answerThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`answerThreadSecret`](backend/api/threads.ts.md#interface-answerThreadSecret) | function | ×1 | ×1 | Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer… | `src/frontend/lib/backend/api/threads.ts:210-214` |
| [`apiWsUrl`](backend/urls.ts.md#interface-apiWsUrl) | function | ×1 | ×1 | WebSocket URL of the backend route at `path` (with its leading slash): the backend base URL with its scheme switched to… | `src/frontend/lib/backend/urls.ts:70-72` |
| [`applyChatStreamEvent`](backend/streaming.ts.md#interface-applyChatStreamEvent) | function | ×1 | ×2 | Mutates `msg` in place; the chat store publishes the copy. | `src/frontend/lib/backend/streaming.ts:69-87` |
| [`applyMemoryOps`](backend/api/memory.ts.md#interface-applyMemoryOps) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/memory.ts | `src/frontend/lib/backend/api/index.ts:14` |
| [`applyMemoryOps`](backend/api/memory.ts.md#interface-applyMemoryOps) | function | ×1 | ×1 | Apply `ops` in order; a failing op is reported in its result and the others still apply. | `src/frontend/lib/backend/api/memory.ts:17-20` |
| [`assignLearnSession`](backend/api/learn.ts.md#interface-assignLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`assignLearnSession`](backend/api/learn.ts.md#interface-assignLearnSession) | function | ×1 | ×1 | Group a learn session under `projectSlug` (out of any other project), or under none. | `src/frontend/lib/backend/api/learn.ts:12-14` |
| [`backendConfigResource`](backend/resources.ts.md#interface-backendConfigResource) | constant | ×1 | ×1 | The backend's config for this login: default models, host access, Neovim, LearnHarness, the animated background. | `src/frontend/lib/backend/resources.ts:26` |
| [`browseDirectories`](backend/api/fileroots.ts.md#interface-browseDirectories) | function | ×1 | ×1 | List a backend directory for picking a workspace; `~` is the backend user's home. | `src/frontend/lib/backend/api/fileroots.ts:37-39` |
| [`browseDirectories`](backend/api/fileroots.ts.md#interface-browseDirectories) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`buildLatex`](backend/api/latex.ts.md#interface-buildLatex) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`buildLatex`](backend/api/latex.ts.md#interface-buildLatex) | function | ×1 | ×1 | Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError… | `src/frontend/lib/backend/api/latex.ts:7-9` |
| [`cascadeDelete`](backend/api/chat.ts.md#interface-cascadeDelete) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:66-68` |
| [`cascadeDelete`](backend/api/chat.ts.md#interface-cascadeDelete) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`chatFileUrl`](backend/urls.ts.md#interface-chatFileUrl) | function | ×1 | ×1 |  | `src/frontend/lib/backend/urls.ts:47-49` |
| [`chooseTexRoot`](backend/api/latex.ts.md#interface-chooseTexRoot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`chooseTexRoot`](backend/api/latex.ts.md#interface-chooseTexRoot) | function | ×1 | ×1 | Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project. | `src/frontend/lib/backend/api/latex.ts:32-34` |
| [`cloneFileRoot`](backend/api/fileroots.ts.md#interface-cloneFileRoot) | function | ×1 | ×1 | Clone an https or ssh git link into `~/git/&lt;repository>` on the backend host and mount it. | `src/frontend/lib/backend/api/fileroots.ts:28-30` |
| [`cloneFileRoot`](backend/api/fileroots.ts.md#interface-cloneFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`createArchitectureSource`](backend/api/architecture.ts.md#interface-createArchitectureSource) | function | ×1 | ×1 | Adds a source file exactly as named, empty: for writing `.c4` by hand. | `src/frontend/lib/backend/api/architecture.ts:28-30` |
| [`createArchitectureSource`](backend/api/architecture.ts.md#interface-createArchitectureSource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`createBranch`](backend/api/chat.ts.md#interface-createBranch) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:58-60` |
| [`createBranch`](backend/api/chat.ts.md#interface-createBranch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`createOCRStream`](backend/api/system.ts.md#interface-createOCRStream) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`createOCRStream`](backend/api/system.ts.md#interface-createOCRStream) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/system.ts:21-26` |
| [`createProject`](backend/api/projects.ts.md#interface-createProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`createProject`](backend/api/projects.ts.md#interface-createProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:19-21` |
| [`createShare`](backend/api/shareLinks.ts.md#interface-createShare) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`createShare`](backend/api/shareLinks.ts.md#interface-createShare) | function | ×1 | ×1 | Issue the target's link secret, replacing any previous link. The backend never shows it again. | `src/frontend/lib/backend/api/shareLinks.ts:30-32` |
| [`createTexProjectFile`](backend/api/latex.ts.md#interface-createTexProjectFile) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`createTexProjectFile`](backend/api/latex.ts.md#interface-createTexProjectFile) | function | ×1 | ×1 | Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path. | `src/frontend/lib/backend/api/latex.ts:37-39` |
| [`createTokenPacer`](backend/tokenPacer.ts.md#interface-createTokenPacer) | function | ×1 | ×1 |  | `src/frontend/lib/backend/tokenPacer.ts:56-138` |
| [`createWorkbenchDocument`](backend/api/workbench.ts.md#interface-createWorkbenchDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`createWorkbenchDocument`](backend/api/workbench.ts.md#interface-createWorkbenchDocument) | function | ×1 | ×1 | Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path. | `src/frontend/lib/backend/api/workbench.ts:25-27` |
| [`createWorktree`](backend/api/git.ts.md#interface-createWorktree) | function | ×1 | ×1 | Pull `base`, then branch worktree `name` off it, returns the new worktree's path. | `src/frontend/lib/backend/api/git.ts:11-13` |
| [`createWorktree`](backend/api/git.ts.md#interface-createWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`declineThreadSecret`](backend/api/threads.ts.md#interface-declineThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`declineThreadSecret`](backend/api/threads.ts.md#interface-declineThreadSecret) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:216-218` |
| [`decodeChatStreamEvent`](backend/streaming.ts.md#interface-decodeChatStreamEvent) | function | ×1 | ×1 | Malformed JSON throws: the stream loop's catch treats it as a failed turn, not a skipped event. | `src/frontend/lib/backend/streaming.ts:16-35` |
| [`deleteArchitectureSources`](backend/api/architecture.ts.md#interface-deleteArchitectureSources) | function | ×1 | ×1 | Deletes the files together, rejected while the remaining files still use what they declare. | `src/frontend/lib/backend/api/architecture.ts:33-35` |
| [`deleteArchitectureSources`](backend/api/architecture.ts.md#interface-deleteArchitectureSources) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`deleteAttachment`](backend/api/uploads.ts.md#interface-deleteAttachment) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/uploads.ts | `src/frontend/lib/backend/api/index.ts:6` |
| [`deleteAttachment`](backend/api/uploads.ts.md#interface-deleteAttachment) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/uploads.ts:27-29` |
| [`deleteLearnSession`](backend/api/learn.ts.md#interface-deleteLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`deleteLearnSession`](backend/api/learn.ts.md#interface-deleteLearnSession) | function | ×1 | ×1 | Delete a learn session in LearnHarness and drop it from its project. | `src/frontend/lib/backend/api/learn.ts:25-27` |
| [`deleteProject`](backend/api/projects.ts.md#interface-deleteProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`deleteProject`](backend/api/projects.ts.md#interface-deleteProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:23-25` |
| [`deleteProjectCard`](backend/api/projects.ts.md#interface-deleteProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`deleteProjectCard`](backend/api/projects.ts.md#interface-deleteProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:43-45` |
| [`deletePrompt`](backend/api/models.ts.md#interface-deletePrompt) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`deletePrompt`](backend/api/models.ts.md#interface-deletePrompt) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:55-57` |
| [`deleteWorktreeBranch`](backend/api/git.ts.md#interface-deleteWorktreeBranch) | function | ×1 | ×1 | Throws ApiError 409 when the branch is not fully merged and `force` is off. | `src/frontend/lib/backend/api/git.ts:26-28` |
| [`deleteWorktreeBranch`](backend/api/git.ts.md#interface-deleteWorktreeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`deviceHeaders`](backend/deviceId.ts.md#interface-deviceHeaders) | function | ×1 | ×1 |  | `src/frontend/lib/backend/deviceId.ts:17-20` |
| [`exportLearnSession`](backend/api/learn.ts.md#interface-exportLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`exportLearnSession`](backend/api/learn.ts.md#interface-exportLearnSession) | function | ×1 | ×1 | A learn session as LearnHarness exports it: one Markdown document and the file name it suggests. | `src/frontend/lib/backend/api/learn.ts:30-32` |
| [`fetchHarnessUsage`](backend/api/threads.ts.md#interface-fetchHarnessUsage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchHarnessUsage`](backend/api/threads.ts.md#interface-fetchHarnessUsage) | function | ×1 | ×1 | Quota meters per harness that reports them. | `src/frontend/lib/backend/api/threads.ts:233-235` |
| [`fetchHarnesses`](backend/api/threads.ts.md#interface-fetchHarnesses) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchHarnesses`](backend/api/threads.ts.md#interface-fetchHarnesses) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:42-44` |
| [`fetchImportableSessions`](backend/api/threads.ts.md#interface-fetchImportableSessions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchImportableSessions`](backend/api/threads.ts.md#interface-fetchImportableSessions) | function | ×1 | ×1 | Interactive Pi and OMP session files not imported yet, newest first. | `src/frontend/lib/backend/api/threads.ts:106-109` |
| [`fetchKernelSpecs`](backend/api/jupyter.ts.md#interface-fetchKernelSpecs) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/jupyter.ts | `src/frontend/lib/backend/api/index.ts:22` |
| [`fetchKernelSpecs`](backend/api/jupyter.ts.md#interface-fetchKernelSpecs) | function | ×1 | ×1 | The kernel environments for the notebook at absolute `path`, and the one it opens with. | `src/frontend/lib/backend/api/jupyter.ts:7-9` |
| [`fetchLearnSessions`](backend/api/learn.ts.md#interface-fetchLearnSessions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`fetchLearnSessions`](backend/api/learn.ts.md#interface-fetchLearnSessions) | function | ×1 | ×1 | Every learn session with the project it is grouped under. Host-access logins only. | `src/frontend/lib/backend/api/learn.ts:7-9` |
| [`fetchModels`](backend/api/models.ts.md#interface-fetchModels) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchModels`](backend/api/models.ts.md#interface-fetchModels) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:6-8` |
| [`fetchPiCatalog`](backend/api/models.ts.md#interface-fetchPiCatalog) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPiCatalog`](backend/api/models.ts.md#interface-fetchPiCatalog) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:26-28` |
| [`fetchPiFiles`](backend/api/pi.ts.md#interface-fetchPiFiles) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiFiles`](backend/api/pi.ts.md#interface-fetchPiFiles) | function | ×1 | ×1 | Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion. | `src/frontend/lib/backend/api/pi.ts:19-23` |
| [`fetchPiPackages`](backend/api/pi.ts.md#interface-fetchPiPackages) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiPackages`](backend/api/pi.ts.md#interface-fetchPiPackages) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/pi.ts:37-39` |
| [`fetchPiRepositories`](backend/api/pi.ts.md#interface-fetchPiRepositories) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiRepositories`](backend/api/pi.ts.md#interface-fetchPiRepositories) | function | ×1 | ×1 | Git checkouts directly under `~/git` a Pi session may start in. | `src/frontend/lib/backend/api/pi.ts:14-16` |
| [`fetchPromptBlocks`](backend/api/models.ts.md#interface-fetchPromptBlocks) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPromptBlocks`](backend/api/models.ts.md#interface-fetchPromptBlocks) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:43-45` |
| [`fetchPromptList`](backend/api/models.ts.md#interface-fetchPromptList) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPromptList`](backend/api/models.ts.md#interface-fetchPromptList) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:39-41` |
| [`fetchPromptRaw`](backend/api/models.ts.md#interface-fetchPromptRaw) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPromptRaw`](backend/api/models.ts.md#interface-fetchPromptRaw) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:47-49` |
| [`fetchPrompts`](backend/api/models.ts.md#interface-fetchPrompts) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPrompts`](backend/api/models.ts.md#interface-fetchPrompts) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:34-37` |
| [`fetchRootDiffContent`](backend/api/git.ts.md#interface-fetchRootDiffContent) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/git.ts:40-42` |
| [`fetchRootDiffContent`](backend/api/git.ts.md#interface-fetchRootDiffContent) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fetchRootFileDiff`](backend/api/git.ts.md#interface-fetchRootFileDiff) | function | ×1 | ×1 | Unified patch of one changed file, `supported` is false for binary or oversized files. | `src/frontend/lib/backend/api/git.ts:36-38` |
| [`fetchRootFileDiff`](backend/api/git.ts.md#interface-fetchRootFileDiff) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fetchSideQuestions`](backend/api/threads.ts.md#interface-fetchSideQuestions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchSideQuestions`](backend/api/threads.ts.md#interface-fetchSideQuestions) | function | ×1 | ×1 | The thread's side-question forks, oldest first. | `src/frontend/lib/backend/api/threads.ts:193-195` |
| [`fetchThread`](backend/api/threads.ts.md#interface-fetchThread) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThread`](backend/api/threads.ts.md#interface-fetchThread) | function | ×1 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:59-61` |
| [`fetchThreadCheckpoints`](backend/api/threads.ts.md#interface-fetchThreadCheckpoints) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadCheckpoints`](backend/api/threads.ts.md#interface-fetchThreadCheckpoints) | function | ×1 | ×1 | The turns the thread can return to, one checkpoint per completed turn, oldest first. | `src/frontend/lib/backend/api/threads.ts:170-172` |
| [`fetchThreadCommands`](backend/api/threads.ts.md#interface-fetchThreadCommands) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadCommands`](backend/api/threads.ts.md#interface-fetchThreadCommands) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:152-154` |
| [`fetchThreadSecrets`](backend/api/threads.ts.md#interface-fetchThreadSecrets) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadSecrets`](backend/api/threads.ts.md#interface-fetchThreadSecrets) | function | ×1 | ×1 | The thread's open secret requests, oldest first. | `src/frontend/lib/backend/api/threads.ts:202-205` |
| [`fetchThreadUiParts`](backend/api/threads.ts.md#interface-fetchThreadUiParts) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadUiParts`](backend/api/threads.ts.md#interface-fetchThreadUiParts) | function | ×1 | ×1 | The thread's UI-only tool output, oldest first. | `src/frontend/lib/backend/api/threads.ts:221-226` |
| [`fetchThreadUsage`](backend/api/threads.ts.md#interface-fetchThreadUsage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadUsage`](backend/api/threads.ts.md#interface-fetchThreadUsage) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:228-230` |
| [`fetchWorkbenchChats`](backend/api/workbench.ts.md#interface-fetchWorkbenchChats) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`fetchWorkbenchChats`](backend/api/workbench.ts.md#interface-fetchWorkbenchChats) | function | ×1 | ×1 | The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order. | `src/frontend/lib/backend/api/workbench.ts:100-103` |
| [`fileRootTree`](backend/api/fileroots.ts.md#interface-fileRootTree) | function | ×1 | ×1 | Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead. | `src/frontend/lib/backend/api/fileroots.ts:19-21` |
| [`fileRootTree`](backend/api/fileroots.ts.md#interface-fileRootTree) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`findSlideEnd`](backend/api/latex.ts.md#interface-findSlideEnd) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`findSlideEnd`](backend/api/latex.ts.md#interface-findSlideEnd) | function | ×1 | ×1 | The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor… | `src/frontend/lib/backend/api/latex.ts:27-29` |
| [`findSynctexSource`](backend/api/latex.ts.md#interface-findSynctexSource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`findSynctexSource`](backend/api/latex.ts.md#interface-findSynctexSource) | function | ×1 | ×1 | The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page*… | `src/frontend/lib/backend/api/latex.ts:17-19` |
| [`findSynctexView`](backend/api/latex.ts.md#interface-findSynctexView) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`findSynctexView`](backend/api/latex.ts.md#interface-findSynctexView) | function | ×1 | ×1 | The PDF spot SyncTeX finds for 1-based *line* of the source *file* (absolute) in the PDF the root at absolute *root*… | `src/frontend/lib/backend/api/latex.ts:22-24` |
| [`forgetProjectDocuments`](backend/resources.ts.md#interface-forgetProjectDocuments) | function | ×1 | ×2 | Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away. | `src/frontend/lib/backend/resources.ts:121-124` |
| [`forkThread`](backend/api/threads.ts.md#interface-forkThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`forkThread`](backend/api/threads.ts.md#interface-forkThread) | function | ×1 | ×1 | A new thread holding the transcript up to the checkpoint, registered to the current user. | `src/frontend/lib/backend/api/threads.ts:183-185` |
| [`getApiBase`](backend/config.ts.md#interface-getApiBase) | function | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:33-38` |
| [`getFactoryActions`](backend/api/factory.ts.md#interface-getFactoryActions) | function | ×1 | ×1 | The core's actions with their parameter schemas. | `src/frontend/lib/backend/api/factory.ts:22-24` |
| [`getFactoryActions`](backend/api/factory.ts.md#interface-getFactoryActions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`getFactoryPreview`](backend/api/factory.ts.md#interface-getFactoryPreview) | function | ×1 | ×2 | The task's preview, null when none was started. | `src/frontend/lib/backend/api/factory.ts:36-38` |
| [`getFactoryPreview`](backend/api/factory.ts.md#interface-getFactoryPreview) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`getFactoryTaskDiff`](backend/api/factory.ts.md#interface-getFactoryTaskDiff) | function | ×1 | ×1 | The backend's diff of the task's code against where it branched off its target. | `src/frontend/lib/backend/api/factory.ts:27-29` |
| [`getFactoryTaskDiff`](backend/api/factory.ts.md#interface-getFactoryTaskDiff) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`historiesResource`](backend/resources.ts.md#interface-historiesResource) | constant | ×1 | ×3 | Every chat history file and the branch metadata of each, read together. | `src/frontend/lib/backend/resources.ts:102-105` |
| [`importSession`](backend/api/threads.ts.md#interface-importSession) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`importSession`](backend/api/threads.ts.md#interface-importSession) | function | ×1 | ×2 | The session file's thread, imported now when it was not yet; registered to the current user. | `src/frontend/lib/backend/api/threads.ts:112-114` |
| [`injectThreadContext`](backend/api/threads.ts.md#interface-injectThreadContext) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`injectThreadContext`](backend/api/threads.ts.md#interface-injectThreadContext) | function | ×1 | ×1 | Context the next turn sees, not a user message. | `src/frontend/lib/backend/api/threads.ts:165-167` |
| [`latexPreviewUrl`](backend/urls.ts.md#interface-latexPreviewUrl) | function | ×1 | ×1 | URL of the preview image of slide primitive `id` (`&lt;group>/&lt;name>`) of template set `theme`, `version` changes whenever… | `src/frontend/lib/backend/urls.ts:57-59` |
| [`listAllChats`](backend/api/chat.ts.md#interface-listAllChats) | function | ×1 | ×1 | Every chat of the login, newest first. | `src/frontend/lib/backend/api/chat.ts:92-95` |
| [`listAllChats`](backend/api/chat.ts.md#interface-listAllChats) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`listDecided`](backend/api/decisions.ts.md#interface-listDecided) | function | ×1 | ×1 | Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first. | `src/frontend/lib/backend/api/decisions.ts:28-31` |
| [`listDecided`](backend/api/decisions.ts.md#interface-listDecided) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`listMemories`](backend/api/memory.ts.md#interface-listMemories) | re-export | ×1 | ×3 | from src/frontend/lib/backend/api/memory.ts | `src/frontend/lib/backend/api/index.ts:14` |
| [`listMemories`](backend/api/memory.ts.md#interface-listMemories) | function | ×1 | ×3 | Top-level memory_stores of the root when `memoryStore` is empty, else one level of that memory_store. | `src/frontend/lib/backend/api/memory.ts:7-9` |
| [`listOpenAsks`](backend/api/decisions.ts.md#interface-listOpenAsks) | function | ×1 | ×1 | The open asks, oldest first. | `src/frontend/lib/backend/api/decisions.ts:13-16` |
| [`listOpenAsks`](backend/api/decisions.ts.md#interface-listOpenAsks) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`listRootFiles`](backend/api/fileroots.ts.md#interface-listRootFiles) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/fileroots.ts:7-9` |
| [`listRootFiles`](backend/api/fileroots.ts.md#interface-listRootFiles) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`loadCanvasSnapshot`](backend/api/canvases.ts.md#interface-loadCanvasSnapshot) | function | ×1 | ×1 | Canvas snapshots carry their durable mutation revision for gapless stream resume. | `src/frontend/lib/backend/api/canvases.ts:20-22` |
| [`loadCanvasSnapshot`](backend/api/canvases.ts.md#interface-loadCanvasSnapshot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`loadLatexTemplates`](backend/api/latex.ts.md#interface-loadLatexTemplates) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`loadLatexTemplates`](backend/api/latex.ts.md#interface-loadLatexTemplates) | function | ×1 | ×1 | The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation. | `src/frontend/lib/backend/api/latex.ts:47-49` |
| [`loadProject`](backend/api/projects.ts.md#interface-loadProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`loadProject`](backend/api/projects.ts.md#interface-loadProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:15-17` |
| [`loadTexProject`](backend/api/latex.ts.md#interface-loadTexProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`loadTexProject`](backend/api/latex.ts.md#interface-loadTexProject) | function | ×1 | ×1 | The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates. | `src/frontend/lib/backend/api/latex.ts:12-14` |
| [`markWorkbenchChatInformed`](backend/api/workbench.ts.md#interface-markWorkbenchChatInformed) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`markWorkbenchChatInformed`](backend/api/workbench.ts.md#interface-markWorkbenchChatInformed) | function | ×1 | ×1 | Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link. | `src/frontend/lib/backend/api/workbench.ts:106-108` |
| [`mergeBranch`](backend/api/chat.ts.md#interface-mergeBranch) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:62-64` |
| [`mergeBranch`](backend/api/chat.ts.md#interface-mergeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`moveDocument`](backend/api/documents.ts.md#interface-moveDocument) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:35-37` |
| [`moveDocument`](backend/api/documents.ts.md#interface-moveDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`moveDocumentToFolder`](backend/api/documents.ts.md#interface-moveDocumentToFolder) | function | ×1 | ×1 | Move the stored project file `path` into the file-root `folder`, every project then references the file on disk. | `src/frontend/lib/backend/api/documents.ts:40-42` |
| [`moveDocumentToFolder`](backend/api/documents.ts.md#interface-moveDocumentToFolder) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`moveHistoryItem`](backend/api/chat.ts.md#interface-moveHistoryItem) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:54-56` |
| [`moveHistoryItem`](backend/api/chat.ts.md#interface-moveHistoryItem) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`moveProjectCard`](backend/api/projects.ts.md#interface-moveProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`moveProjectCard`](backend/api/projects.ts.md#interface-moveProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:39-41` |
| [`neovimSessionUrl`](backend/urls.ts.md#interface-neovimSessionUrl) | function | ×1 | ×1 | WebSocket for one Neovim terminal session, see `backend/routes/neovim.py`. | `src/frontend/lib/backend/urls.ts:75-77` |
| [`onFileChange`](backend/fileEvents.ts.md#interface-onFileChange) | function | ×1 | ×1 | Call `listener` with the path of every file the predicate (or the exact path) accepts whose content changed: on another… | `src/frontend/lib/backend/fileEvents.ts:41-54` |
| [`onFileClosed`](backend/fileEvents.ts.md#interface-onFileClosed) | function | ×1 | ×1 | Call `listener` with the path of every file the last tab showing it left: that tab closed, was deleted, or opened… | `src/frontend/lib/backend/fileEvents.ts:79-82` |
| [`onFileRemoval`](backend/fileEvents.ts.md#interface-onFileRemoval) | function | ×1 | ×1 | Call `listener` with the path (a file or a folder) of everything deleted by this device (`announceFileRemoval`) or by… | `src/frontend/lib/backend/fileEvents.ts:62-71` |
| [`openDefaultWorktree`](backend/api/git.ts.md#interface-openDefaultWorktree) | function | ×1 | ×1 | Open the inferred default branch without pulling or switching the main checkout. | `src/frontend/lib/backend/api/git.ts:16-18` |
| [`openDefaultWorktree`](backend/api/git.ts.md#interface-openDefaultWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`openPdfAnnotations`](backend/api/canvases.ts.md#interface-openPdfAnnotations) | function | ×1 | ×1 | Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use. | `src/frontend/lib/backend/api/canvases.ts:7-10` |
| [`openPdfAnnotations`](backend/api/canvases.ts.md#interface-openPdfAnnotations) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`openWorkbenchChat`](backend/api/workbench.ts.md#interface-openWorkbenchChat) | re-export | ×1 | ×4 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`openWorkbenchChat`](backend/api/workbench.ts.md#interface-openWorkbenchChat) | function | ×1 | ×4 | Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the… | `src/frontend/lib/backend/api/workbench.ts:79-88` |
| [`overruleDecided`](backend/api/decisions.ts.md#interface-overruleDecided) | function | ×1 | ×1 | Stores the overrule, then delivers it to the decider. 409 once overruled. | `src/frontend/lib/backend/api/decisions.ts:38-40` |
| [`overruleDecided`](backend/api/decisions.ts.md#interface-overruleDecided) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`parseFiles`](backend/api/uploads.ts.md#interface-parseFiles) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/uploads.ts | `src/frontend/lib/backend/api/index.ts:6` |
| [`parseFiles`](backend/api/uploads.ts.md#interface-parseFiles) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/uploads.ts:22-25` |
| [`pastePiVideo`](backend/api/pi.ts.md#interface-pastePiVideo) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`pastePiVideo`](backend/api/pi.ts.md#interface-pastePiVideo) | function | ×1 | ×1 | Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`). | `src/frontend/lib/backend/api/pi.ts:26-29` |
| [`piCatalogResource`](backend/resources.ts.md#interface-piCatalogResource) | constant | ×1 | ×1 | Models the Pi gateway serves, with each one's context window and thinking ladder. | `src/frontend/lib/backend/resources.ts:31` |
| [`postSideQuestion`](backend/api/threads.ts.md#interface-postSideQuestion) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`postSideQuestion`](backend/api/threads.ts.md#interface-postSideQuestion) | function | ×1 | ×1 | A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. | `src/frontend/lib/backend/api/threads.ts:188-190` |
| [`postThread`](backend/api/threads.ts.md#interface-postThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`postThread`](backend/api/threads.ts.md#interface-postThread) | function | ×1 | ×1 | Start a thread, registered to the current user. | `src/frontend/lib/backend/api/threads.ts:51-53` |
| [`projectsResource`](backend/resources.ts.md#interface-projectsResource) | constant | ×1 | ×2 | The projects, kept current by `watchDocumentLists`. | `src/frontend/lib/backend/resources.ts:70` |
| [`promoteToTexProject`](backend/api/latex.ts.md#interface-promoteToTexProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`promoteToTexProject`](backend/api/latex.ts.md#interface-promoteToTexProject) | function | ×1 | ×1 | Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder. | `src/frontend/lib/backend/api/latex.ts:42-44` |
| [`providerUsageResource`](backend/resources.ts.md#interface-providerUsageResource) | constant | ×1 | ×2 |  | `src/frontend/lib/backend/resources.ts:57` |
| [`putThreadModel`](backend/api/threads.ts.md#interface-putThreadModel) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`putThreadModel`](backend/api/threads.ts.md#interface-putThreadModel) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:136-138` |
| [`readFileRootRendered`](backend/api/fileroots.ts.md#interface-readFileRootRendered) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/fileroots.ts:41-44` |
| [`readFileRootRendered`](backend/api/fileroots.ts.md#interface-readFileRootRendered) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`readShareAccess`](backend/api/shareLinks.ts.md#interface-readShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`readShareAccess`](backend/api/shareLinks.ts.md#interface-readShareAccess) | function | ×1 | ×1 | What the target's live link allows, null without one. | `src/frontend/lib/backend/api/shareLinks.ts:25-27` |
| [`readSharedResource`](backend/api/shareLinks.ts.md#interface-readSharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`readSharedResource`](backend/api/shareLinks.ts.md#interface-readSharedResource) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:38-40` |
| [`reasoningLevelsResource`](backend/resources.ts.md#interface-reasoningLevelsResource) | constant | ×1 | ×1 | Reasoning levels a model accepts, `[]` when it cannot reason. | `src/frontend/lib/backend/resources.ts:37` |
| [`refreshDocumentLists`](backend/resources.ts.md#interface-refreshDocumentLists) | function | ×1 | ×1 | Read every document list again, after a change that can reach any project's list. | `src/frontend/lib/backend/resources.ts:116-118` |
| [`refreshProviderUsage`](backend/resources.ts.md#interface-refreshProviderUsage) | function | ×1 | ×1 | Read usage past the server's cache into `providerUsageResource`. | `src/frontend/lib/backend/resources.ts:60-62` |
| [`removeFileRoot`](backend/api/fileroots.ts.md#interface-removeFileRoot) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/fileroots.ts:32-34` |
| [`removeFileRoot`](backend/api/fileroots.ts.md#interface-removeFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`removeWorktree`](backend/api/git.ts.md#interface-removeWorktree) | function | ×1 | ×2 | Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off. | `src/frontend/lib/backend/api/git.ts:21-23` |
| [`removeWorktree`](backend/api/git.ts.md#interface-removeWorktree) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`renameDocument`](backend/api/documents.ts.md#interface-renameDocument) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:47-49` |
| [`renameDocument`](backend/api/documents.ts.md#interface-renameDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`renameLearnSession`](backend/api/learn.ts.md#interface-renameLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`renameLearnSession`](backend/api/learn.ts.md#interface-renameLearnSession) | function | ×1 | ×1 | Rename a learn session in LearnHarness, resolving to the title it stored. | `src/frontend/lib/backend/api/learn.ts:17-19` |
| [`renameProject`](backend/api/projects.ts.md#interface-renameProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`renameProject`](backend/api/projects.ts.md#interface-renameProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:31-33` |
| [`revalidateMounts`](backend/resources.ts.md#interface-revalidateMounts) | function | ×1 | ×1 | Read every loaded mount tree and every mount's loaded worktrees again, which change without a change event. | `src/frontend/lib/backend/resources.ts:144-146` |
| [`revalidateOnActivation`](backend/resources.ts.md#interface-revalidateOnActivation) | function | ×1 | ×1 | Read again what changes without a change event, once a tab comes to the front. Tabs calling it in one task share one… | `src/frontend/lib/backend/resources.ts:137-141` |
| [`revokeShare`](backend/api/shareLinks.ts.md#interface-revokeShare) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`revokeShare`](backend/api/shareLinks.ts.md#interface-revokeShare) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:34-36` |
| [`rewindThread`](backend/api/threads.ts.md#interface-rewindThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`rewindThread`](backend/api/threads.ts.md#interface-rewindThread) | function | ×1 | ×1 | Drop every turn after the checkpoint's turn, with `restoreFiles` the workspace changes too. Answers once done; the… | `src/frontend/lib/backend/api/threads.ts:178-180` |
| [`runThreadCommand`](backend/api/threads.ts.md#interface-runThreadCommand) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`runThreadCommand`](backend/api/threads.ts.md#interface-runThreadCommand) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:156-158` |
| [`runThreadShell`](backend/api/threads.ts.md#interface-runThreadShell) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`runThreadShell`](backend/api/threads.ts.md#interface-runThreadShell) | function | ×1 | ×1 | Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next… | `src/frontend/lib/backend/api/threads.ts:128-130` |
| [`sandboxAssetUrl`](backend/urls.ts.md#interface-sandboxAssetUrl) | function | ×1 | ×2 |  | `src/frontend/lib/backend/urls.ts:61-63` |
| [`saveAnimatedBackground`](backend/api/system.ts.md#interface-saveAnimatedBackground) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`saveAnimatedBackground`](backend/api/system.ts.md#interface-saveAnimatedBackground) | function | ×1 | ×1 | Store whether the animated app background shows, for this user. | `src/frontend/lib/backend/api/system.ts:17-19` |
| [`saveChat`](backend/api/projects.ts.md#interface-saveChat) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`saveChat`](backend/api/projects.ts.md#interface-saveChat) | function | ×1 | ×2 | Save a chat to `historyFile`: through its project's tab when it belongs to `projectSlug`, as a plain history otherwise. | `src/frontend/lib/backend/api/projects.ts:60-64` |
| [`saveModelDefaults`](backend/api/models.ts.md#interface-saveModelDefaults) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`saveModelDefaults`](backend/api/models.ts.md#interface-saveModelDefaults) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:30-32` |
| [`saveModelProviders`](backend/api/models.ts.md#interface-saveModelProviders) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`saveModelProviders`](backend/api/models.ts.md#interface-saveModelProviders) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:14-20` |
| [`saveModelTabOrder`](backend/api/models.ts.md#interface-saveModelTabOrder) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`saveModelTabOrder`](backend/api/models.ts.md#interface-saveModelTabOrder) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:22-24` |
| [`savePrompt`](backend/api/models.ts.md#interface-savePrompt) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`savePrompt`](backend/api/models.ts.md#interface-savePrompt) | function | ×1 | ×2 |  | `src/frontend/lib/backend/api/models.ts:51-53` |
| [`savePromptOrder`](backend/api/models.ts.md#interface-savePromptOrder) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`savePromptOrder`](backend/api/models.ts.md#interface-savePromptOrder) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:59-61` |
| [`searchChats`](backend/api/chat.ts.md#interface-searchChats) | function | ×1 | ×1 | Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats. | `src/frontend/lib/backend/api/chat.ts:98-101` |
| [`searchChats`](backend/api/chat.ts.md#interface-searchChats) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`searchThreads`](backend/api/threads.ts.md#interface-searchThreads) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`searchThreads`](backend/api/threads.ts.md#interface-searchThreads) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:55-57` |
| [`setProjectArchived`](backend/api/projects.ts.md#interface-setProjectArchived) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`setProjectArchived`](backend/api/projects.ts.md#interface-setProjectArchived) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:27-29` |
| [`settleRunningToolCalls`](backend/streaming.ts.md#interface-settleRunningToolCalls) | function | ×1 | ×1 | Terminal sweep for tool records the turn never resolved (abort, transport failure, SSE error or stream end). Marked… | `src/frontend/lib/backend/streaming.ts:92-110` |
| [`shareLinkUrl`](backend/api/shareLinks.ts.md#interface-shareLinkUrl) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`shareLinkUrl`](backend/api/shareLinks.ts.md#interface-shareLinkUrl) | function | ×1 | ×1 | The page opening a link. The secret rides in the fragment, which browsers never send to the page's host. | `src/frontend/lib/backend/api/shareLinks.ts:51-53` |
| [`sharedCanvasEndpoint`](backend/api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`sharedCanvasEndpoint`](backend/api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:46-48` |
| [`sharedContentUrl`](backend/api/shareLinks.ts.md#interface-sharedContentUrl) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`sharedContentUrl`](backend/api/shareLinks.ts.md#interface-sharedContentUrl) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:42-44` |
| [`shutdownKernel`](backend/api/jupyter.ts.md#interface-shutdownKernel) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/jupyter.ts | `src/frontend/lib/backend/api/index.ts:22` |
| [`shutdownKernel`](backend/api/jupyter.ts.md#interface-shutdownKernel) | function | ×1 | ×1 | Shut the kernel of the notebook at `path` down, whether or not one runs. | `src/frontend/lib/backend/api/jupyter.ts:17-19` |
| [`startFactoryPreview`](backend/api/factory.ts.md#interface-startFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/factory.ts:40-42` |
| [`startFactoryPreview`](backend/api/factory.ts.md#interface-startFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`startKernel`](backend/api/jupyter.ts.md#interface-startKernel) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/jupyter.ts | `src/frontend/lib/backend/api/index.ts:22` |
| [`startKernel`](backend/api/jupyter.ts.md#interface-startKernel) | function | ×1 | ×2 | Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one. | `src/frontend/lib/backend/api/jupyter.ts:12-14` |
| [`startRedeploy`](backend/api/system.ts.md#interface-startRedeploy) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`startRedeploy`](backend/api/system.ts.md#interface-startRedeploy) | function | ×1 | ×1 | Start the production redeploy, the backend restarts shortly after. Host-access logins only. | `src/frontend/lib/backend/api/system.ts:34-36` |
| [`stopFactoryPreview`](backend/api/factory.ts.md#interface-stopFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/factory.ts:44-46` |
| [`stopFactoryPreview`](backend/api/factory.ts.md#interface-stopFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`storeDrawing`](backend/api/documents.ts.md#interface-storeDrawing) | function | ×1 | ×1 | Store a rendered canvas (.jpg) as a database asset. | `src/frontend/lib/backend/api/documents.ts:63-65` |
| [`storeDrawing`](backend/api/documents.ts.md#interface-storeDrawing) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`storeWorkbenchImage`](backend/api/workbench.ts.md#interface-storeWorkbenchImage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`storeWorkbenchImage`](backend/api/workbench.ts.md#interface-storeWorkbenchImage) | function | ×1 | ×1 | Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder… | `src/frontend/lib/backend/api/workbench.ts:30-32` |
| [`submitCanvasMutations`](backend/api/canvases.ts.md#interface-submitCanvasMutations) | function | ×1 | ×1 | Resolves with the revision holding these mutations; the stream delivers their content. | `src/frontend/lib/backend/api/canvases.ts:25-27` |
| [`submitCanvasMutations`](backend/api/canvases.ts.md#interface-submitCanvasMutations) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`subscribeToCanvasMutationBatches`](backend/canvasStream.ts.md#interface-subscribeToCanvasMutationBatches) | function | ×1 | ×1 | Subscribe to one canvas's gapless batch feed. Every (re)connect resumes after `sinceRevision()`, so a dropped… | `src/frontend/lib/backend/canvasStream.ts:14-44` |
| [`templateSetsResource`](backend/resources.ts.md#interface-templateSetsResource) | constant | ×1 | ×1 | The LaTeX template sets a new file can start from. | `src/frontend/lib/backend/resources.ts:96` |
| [`terminalSessionUrl`](backend/urls.ts.md#interface-terminalSessionUrl) | function | ×1 | ×1 | WebSocket for one shell terminal session, see `backend/routes/terminal.py`. | `src/frontend/lib/backend/urls.ts:80-82` |
| [`threadImageUrl`](backend/api/threads.ts.md#interface-threadImageUrl) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`threadImageUrl`](backend/api/threads.ts.md#interface-threadImageUrl) | function | ×1 | ×1 | URL of an image a transcript item refers to, usable as an `&lt;img>` src; the backend serves it as the ref's type. | `src/frontend/lib/backend/api/threads.ts:37-40` |
| [`threadsSocketUrl`](backend/urls.ts.md#interface-threadsSocketUrl) | function | ×1 | ×1 | The page's one WebSocket for agent threads, every watched thread multiplexed by `threadId`, see… | `src/frontend/lib/backend/urls.ts:85-87` |
| [`transcribeDictation`](backend/api/system.ts.md#interface-transcribeDictation) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`transcribeDictation`](backend/api/system.ts.md#interface-transcribeDictation) | function | ×1 | ×2 | Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence. | `src/frontend/lib/backend/api/system.ts:29-31` |
| [`uploadFactoryImage`](backend/api/factory.ts.md#interface-uploadFactoryImage) | function | ×1 | ×1 | Store an image for a task's request or message on the host, resolves to its absolute path. | `src/frontend/lib/backend/api/factory.ts:49-52` |
| [`uploadFactoryImage`](backend/api/factory.ts.md#interface-uploadFactoryImage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`watchDocumentLists`](backend/resources.ts.md#interface-watchDocumentLists) | function | ×1 | ×1 | Keep the document lists and the mount tree current for every tab with one subscription. Returns the unsubscribe. | `src/frontend/lib/backend/resources.ts:174-234` |
| [`watchFiles`](backend/fileWatch.ts.md#interface-watchFiles) | function | ×1 | ×1 | Follow the disk changes of absolute files and folders until the returned function is called. | `src/frontend/lib/backend/fileWatch.ts:124-138` |
| [`worktreesResource`](backend/resources.ts.md#interface-worktreesResource) | constant | ×1 | ×2 | Worktrees of each mount, by mount path. | `src/frontend/lib/backend/resources.ts:93` |
| [`writeReference`](backend/references.ts.md#interface-writeReference) | function | ×1 | ×1 | Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`). | `src/frontend/lib/backend/references.ts:34-52` |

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

Defined in [`src/frontend/lib/backend/api/factory.ts`](backend/api/factory.ts.md#interface-callFactory)

**`ApiError`** · `src/frontend/lib/backend/api/http.ts:11-16` · class · ×13 files · ×13 uses

```ts
export class ApiError extends Error
```

Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and
`detail` of a `{detail: {code, message, detail?}}` body (the factory core's refusals).

**`ApiError`** · `src/frontend/lib/backend/api/index.ts:2` · re-export · ×13 files · ×13 uses

Defined in [`src/frontend/lib/backend/api/http.ts`](backend/api/http.ts.md#interface-ApiError)

**`fileViewerRawUrl`** · `src/frontend/lib/backend/urls.ts:52-54` · function · ×8 files · ×13 uses

```ts
export function fileViewerRawUrl(path: string): string
```

Direct URL to a file's raw bytes (images, PDFs), usable as an `<img>`/PDF src.

**`loadFileViewerText`** · `src/frontend/lib/backend/api/fileroots.ts:51-54` · function · ×7 files · ×12 uses

```ts
export async function loadFileViewerText(path: string): Promise<string>
```

Read a file's text content (markdown / unknown-treated-as-text).

**`loadFileViewerText`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×7 files · ×12 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](backend/api/fileroots.ts.md#interface-loadFileViewerText)

**`sendToThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×5 files · ×5 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-sendToThread)

**`sendToThread`** · `src/frontend/lib/backend/api/threads.ts:116-118` · function · ×5 files · ×5 uses

```ts
export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode): Promise<void>
```

**`writeRootFile`** · `src/frontend/lib/backend/api/fileroots.ts:46-48` · function · ×5 files · ×5 uses

```ts
export async function writeRootFile(path: string, content: string): Promise<void>
```

**`writeRootFile`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×5 files · ×5 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](backend/api/fileroots.ts.md#interface-writeRootFile)

**`PiRepository`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×4 files · ×13 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](backend/api/pi.ts.md#interface-PiRepository)

**`PiRepository`** · `src/frontend/lib/backend/api/pi.ts:5-8` · interface · ×4 files · ×13 uses

```ts
export interface PiRepository
```

**`attachReference`** · `src/frontend/lib/backend/references.ts:21-26` · function · ×4 files · ×5 uses

```ts
export async function attachReference(path: string): Promise<Attachment>
```

Attach any document as a live reference, re-read on every send.

- Mount files (absolute paths) and library PDFs (`PDFs/<name>`) go through the file roots, which follow moved files
- App documents (logical keys) are read by key, text only

**`observeFactoryChanges`** · `src/frontend/lib/backend/factoryChanges.ts:77-89` · function · ×4 files · ×4 uses

```ts
export function observeFactoryChanges(listener: () => void): () => void
```

Run `listener` on every factory change notice and every (re)open of the socket. Returns the unobserve.

**`syncCursorReady`** · `src/frontend/lib/backend/syncStream.ts:108-115` · function · ×4 files · ×4 uses

```ts
export function syncCursorReady(): Promise<void>
```

Resolve once the change feed knows the head it starts from, opening the feed if needed.

- Await it before reading state that change events refresh: every change after the read then arrives as an event
- Resolves at once without EventSource (tests, server rendering), and after a failed or slow first connection

**`writeDocument`** · `src/frontend/lib/backend/api/documents.ts:51-53` · function · ×4 files · ×4 uses

```ts
export async function writeDocument(slug: string, name: string, content: string = ""): Promise<ProjectDocument>
```

**`writeDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](backend/api/documents.ts.md#interface-writeDocument)

**`ChatListing`** · `src/frontend/lib/backend/api/chat.ts:71-76` · interface · ×3 files · ×10 uses

```ts
export interface ChatListing
```

A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take.

**`ChatListing`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×3 files · ×10 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](backend/api/chat.ts.md#interface-ChatListing)

**`archiveThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-archiveThread)

**`archiveThread`** · `src/frontend/lib/backend/api/threads.ts:144-146` · function · ×3 files · ×3 uses

```ts
export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void>
```

**`canvasEndpoint`** · `src/frontend/lib/backend/api/canvases.ts:15-17` · function · ×3 files · ×3 uses

```ts
export function canvasEndpoint(canvasKey: string): CanvasEndpoint
```

**`canvasEndpoint`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](backend/api/canvases.ts.md#interface-canvasEndpoint)

**`fetchLegacySessionItems`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-fetchLegacySessionItems)

**`fetchLegacySessionItems`** · `src/frontend/lib/backend/api/threads.ts:93-97` · function · ×3 files · ×3 uses

```ts
export async function fetchLegacySessionItems(sessionId: string, signal?: AbortSignal): Promise<LegacySessionItems>
```

The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript).

**`fetchThreadItems`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-fetchThreadItems)

**`fetchThreadItems`** · `src/frontend/lib/backend/api/threads.ts:64-67` · function · ×3 files · ×3 uses

```ts
export async function fetchThreadItems(threadId: ThreadId, signal?: AbortSignal): Promise<TranscriptItem[]>
```

The whole persisted transcript, oldest first.

**`onFileMove`** · `src/frontend/lib/backend/fileEvents.ts:24-33` · function · ×3 files · ×3 uses

```ts
export function onFileMove(listener: FileMoveListener): () => void
```

Call `listener` for every file moved by this device (`announceFileMove`) or by another one (a `moved_to` change event). Returns the unsubscribe.

**`projectDocumentsResource`** · `src/frontend/lib/backend/resources.ts:76-84` · constant · ×3 files · ×3 uses

```ts
export const projectDocumentsResource
```

The files each project lists, by project slug, none for a project that no longer exists.

**`promptsResource`** · `src/frontend/lib/backend/resources.ts:34` · constant · ×3 files · ×3 uses

```ts
export const promptsResource
```

Resolved system prompt per prompt slug.

**`rewriteImages`** · `src/frontend/lib/backend/urls.ts:42-45` · function · ×3 files · ×3 uses

```ts
export function rewriteImages(content: string, pdfName: string): string
```

Point MinerU's relative `images/<name>` markdown refs at the per-user library cache, keyed by the PDF's stem.

**`uploadFile`** · `src/frontend/lib/backend/api/index.ts:6` · re-export · ×3 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/uploads.ts`](backend/api/uploads.ts.md#interface-uploadFile)

**`uploadFile`** · `src/frontend/lib/backend/api/uploads.ts:12-15` · function · ×3 files · ×4 uses

```ts
export async function uploadFile(chatId: string, file: File, slug: string | null = null, overwrite = false): Promise<Attachment>
```

**`writeBinaryDocument`** · `src/frontend/lib/backend/api/documents.ts:55-60` · function · ×3 files · ×3 uses

```ts
export async function writeBinaryDocument(slug: string, filename: string, blob: Blob): Promise<ProjectDocument>
```

**`writeBinaryDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](backend/api/documents.ts.md#interface-writeBinaryDocument)

**`CanvasEndpoint`** · `src/frontend/lib/backend/api/canvases.ts:13` · type · ×2 files · ×5 uses

```ts
export type CanvasEndpoint
```

API path of one canvas's snapshot, `/mutations` and `/stream` routes: the owner's by key, or a share link's.

**`CanvasEndpoint`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](backend/api/canvases.ts.md#interface-CanvasEndpoint)

**`PiFileScope`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](backend/api/pi.ts.md#interface-PiFileScope)

**`PiFileScope`** · `src/frontend/lib/backend/api/pi.ts:11` · type · ×2 files · ×4 uses

```ts
export type PiFileScope
```

Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd).

**`ThreadListFilter`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-ThreadListFilter)

**`ThreadListFilter`** · `src/frontend/lib/backend/api/threads.ts:11-14` · interface · ×2 files · ×7 uses

```ts
export interface ThreadListFilter
```

**`addFileRoot`** · `src/frontend/lib/backend/api/fileroots.ts:23-25` · function · ×2 files · ×2 uses

```ts
export async function addFileRoot(path: string): Promise<RootTree>
```

**`addFileRoot`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](backend/api/fileroots.ts.md#interface-addFileRoot)

**`announceFileChange`** · `src/frontend/lib/backend/fileEvents.ts:36-38` · function · ×2 files · ×2 uses

```ts
export function announceFileChange(path: string): void
```

Tell every `onFileChange` listener that the file at `path` changed. The file watcher announces what it sees on disk, and this device announces its own changes through the backend (their change events never come back).

**`announceFileRemoval`** · `src/frontend/lib/backend/fileEvents.ts:57-59` · function · ×2 files · ×2 uses

```ts
export function announceFileRemoval(path: string): void
```

Tell every `onFileRemoval` listener that this device deleted `path` (a file or a folder). Its own change events never come back.

**`apiRoot`** · `src/frontend/lib/backend/urls.ts:27-29` · function · ×2 files · ×2 uses

```ts
export function apiRoot(): string
```

What the backend's root-relative paths (`/api/assets/...`) resolve against: its origin, plus the prefix a proxy serves it under.

**`applyArchitectureOperations`** · `src/frontend/lib/backend/api/architecture.ts:18-20` · function · ×2 files · ×3 uses

```ts
export function applyArchitectureOperations(slug: string, ops: ArchitectureOperation[], file: string | null): Promise<ArchitectureWorkspace>
```

`file` is the editing window's source, where top-level elements drawn there are written; null for ops that name their own file, e.g. creating a system.

**`applyArchitectureOperations`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](backend/api/architecture.ts.md#interface-applyArchitectureOperations)

**`architectureResource`** · `src/frontend/lib/backend/resources.ts:99` · constant · ×2 files · ×6 uses

```ts
export const architectureResource
```

A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives.

**`createChatStream`** · `src/frontend/lib/backend/api/chat.ts:9-28` · function · ×2 files · ×2 uses

```ts
export function createChatStream(req: ChatRequest): SSEStreamResult
```

Tools and tool options are sent only when at least one tool is offered.

**`createChatStream`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](backend/api/chat.ts.md#interface-createChatStream)

**`currentConnectionPool`** · `src/frontend/lib/backend/api/http.ts:52-54` · function · ×2 files · ×2 uses

```ts
export function currentConnectionPool(): number
```

**`currentConnectionPool`** · `src/frontend/lib/backend/api/index.ts:2` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/http.ts`](backend/api/http.ts.md#interface-currentConnectionPool)

**`deleteThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-deleteThread)

**`deleteThread`** · `src/frontend/lib/backend/api/threads.ts:148-150` · function · ×2 files · ×2 uses

```ts
export function deleteThread(threadId: ThreadId): Promise<void>
```

**`fetchRootDiffFiles`** · `src/frontend/lib/backend/api/git.ts:31-33` · function · ×2 files · ×2 uses

```ts
export async function fetchRootDiffFiles(root: string, counts = true): Promise<RootDiffFiles>
```

Files of the git working tree at a mounted root that differ from HEAD.

**`fetchRootDiffFiles`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](backend/api/git.ts.md#interface-fetchRootDiffFiles)

**`fetchThreadHistory`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-fetchThreadHistory)

**`fetchThreadHistory`** · `src/frontend/lib/backend/api/threads.ts:100-103` · function · ×2 files · ×2 uses

```ts
export async function fetchThreadHistory(threadId: ThreadId, signal?: AbortSignal): Promise<LegacySessionItems>
```

An imported thread's history before the import, read from its original file (contract imported-threads).

**`fetchThreads`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-fetchThreads)

**`fetchThreads`** · `src/frontend/lib/backend/api/threads.ts:46-48` · function · ×2 files · ×2 uses

```ts
export function fetchThreads(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ThreadSummary[]>
```

**`fileRootsEnabledResource`** · `src/frontend/lib/backend/resources.ts:40` · constant · ×2 files · ×3 uses

```ts
export const fileRootsEnabledResource
```

Whether any file root is mounted.

**`interruptThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-interruptThread)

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

Defined in [`src/frontend/lib/backend/api/http.ts`](backend/api/http.ts.md#interface-leaveConnectionPool)

**`loadChatHistory`** · `src/frontend/lib/backend/api/chat.ts:38-40` · function · ×2 files · ×2 uses

```ts
export async function loadChatHistory(filename: string): Promise<ChatHistory>
```

**`loadChatHistory`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](backend/api/chat.ts.md#interface-loadChatHistory)

**`modelsResource`** · `src/frontend/lib/backend/resources.ts:28` · constant · ×2 files · ×3 uses

```ts
export const modelsResource
```

**`notesResource`** · `src/frontend/lib/backend/resources.ts:73` · constant · ×2 files · ×2 uses

```ts
export const notesResource
```

Canvases and notes outside any project.

**`pinThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-pinThread)

**`pinThread`** · `src/frontend/lib/backend/api/threads.ts:140-142` · function · ×2 files · ×2 uses

```ts
export function pinThread(threadId: ThreadId, pinned: boolean): Promise<void>
```

**`prepareWorkbench`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](backend/api/workbench.ts.md#interface-prepareWorkbench)

**`prepareWorkbench`** · `src/frontend/lib/backend/api/workbench.ts:16-18` · function · ×2 files · ×2 uses

```ts
export function prepareWorkbench(path: string): Promise<PreparedWorkbench>
```

Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back.

**`readMemory`** · `src/frontend/lib/backend/api/index.ts:14` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/memory.ts`](backend/api/memory.ts.md#interface-readMemory)

**`readMemory`** · `src/frontend/lib/backend/api/memory.ts:12-14` · function · ×2 files · ×2 uses

```ts
export async function readMemory(memoryStore: string, path: string): Promise<MemoryRead>
```

A memory's description and active facts, or a document's text when `path` ends in `.md`.

**`refreshProjectDocuments`** · `src/frontend/lib/backend/resources.ts:108-110` · function · ×2 files · ×11 uses

```ts
export async function refreshProjectDocuments(scope: string): Promise<void>
```

Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it.

**`refreshRootTree`** · `src/frontend/lib/backend/resources.ts:127-129` · function · ×2 files · ×3 uses

```ts
export async function refreshRootTree(): Promise<void>
```

Read the file mount tree again, after this device mounted, unmounted or changed files on disk.

**`removeDocument`** · `src/frontend/lib/backend/api/documents.ts:31-33` · function · ×2 files · ×2 uses

```ts
export async function removeDocument(slug: string, path: string): Promise<string[]>
```

Delete `path` from project `slug`; resolves with the keys and absolute paths that are gone (a mounted file only unlinked stays out).

**`removeDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](backend/api/documents.ts.md#interface-removeDocument)

**`rootTreeResource`** · `src/frontend/lib/backend/resources.ts:90` · constant · ×2 files · ×2 uses

```ts
export const rootTreeResource
```

The file mounts' tree, keyed by the worktree paths shown instead of their clones joined with newlines.

**`subscribeToChanges`** · `src/frontend/lib/backend/syncStream.ts:118-126` · function · ×2 files · ×2 uses

```ts
export function subscribeToChanges(listener: Listener, { ownDevice = false }: { ownDevice?: boolean } = {}): () => void
```

Subscribe to this user's change feed, to other devices' changes only unless `ownDevice`. Returns an unsubscribe function.

**`writeArchitectureSource`** · `src/frontend/lib/backend/api/architecture.ts:23-25` · function · ×2 files · ×2 uses

```ts
export function writeArchitectureSource(slug: string, path: string, content: string): Promise<ArchitectureWorkspace>
```

Replaces `path` with `content`; rejected unless the model then parses without errors.

**`writeArchitectureSource`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](backend/api/architecture.ts.md#interface-writeArchitectureSource)

**`ChangeEvent`** · `src/frontend/lib/backend/syncStream.ts:6-16` · interface · ×1 files · ×1 uses

```ts
export interface ChangeEvent
```

**`ChatSearchHit`** · `src/frontend/lib/backend/api/chat.ts:87-89` · interface · ×1 files · ×1 uses

```ts
export interface ChatSearchHit extends ChatListing
```

A chat holding the query, with its matches (capped per chat by the backend).

**`ChatSearchHit`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](backend/api/chat.ts.md#interface-ChatSearchHit)

**`ChatSearchMatch`** · `src/frontend/lib/backend/api/chat.ts:79-84` · interface · ×1 files · ×1 uses

```ts
export interface ChatSearchMatch
```

One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text.

**`ChatSearchMatch`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](backend/api/chat.ts.md#interface-ChatSearchMatch)

**`FileMove`** · `src/frontend/lib/backend/fileEvents.ts:6-9` · interface · ×1 files · ×1 uses

```ts
export interface FileMove
```

A file that changed its path: `from` and `to` are absolute paths.

**`LOCAL_BACKEND_API_BASE`** · `src/frontend/lib/backend/config.ts:12` · constant · ×1 files · ×1 uses

```ts
export const LOCAL_BACKEND_API_BASE
```

**`LOOPBACK_HOSTNAMES`** · `src/frontend/lib/backend/config.ts:11` · constant · ×1 files · ×1 uses

```ts
export const LOOPBACK_HOSTNAMES
```

Page hostnames on which the browser talks to the local dev backend directly.

**`LearnDeleteMode`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](backend/api/learn.ts.md#interface-LearnDeleteMode)

**`LearnDeleteMode`** · `src/frontend/lib/backend/api/learn.ts:22` · type · ×1 files · ×2 uses

```ts
export type LearnDeleteMode
```

How a learn session is deleted: its Knowledge stays in the graph, or (LearnHarness's "Also remove its graph traces") goes too.

**`LegacySessionItems`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-LegacySessionItems)

**`LegacySessionItems`** · `src/frontend/lib/backend/api/threads.ts:69-73` · interface · ×1 files · ×1 uses

```ts
export interface LegacySessionItems
```

**`NewThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-NewThread)

**`NewThread`** · `src/frontend/lib/backend/api/threads.ts:16-22` · interface · ×1 files · ×1 uses

```ts
export interface NewThread
```

**`OpenedWorkbenchChat`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](backend/api/workbench.ts.md#interface-OpenedWorkbenchChat)

**`OpenedWorkbenchChat`** · `src/frontend/lib/backend/api/workbench.ts:52-61` · interface · ×1 files · ×4 uses

```ts
export interface OpenedWorkbenchChat
```

An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute folder of the template sets.

**`PreparedWorkbench`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](backend/api/workbench.ts.md#interface-PreparedWorkbench)

**`PreparedWorkbench`** · `src/frontend/lib/backend/api/workbench.ts:11-13` · interface · ×1 files · ×2 uses

```ts
export interface PreparedWorkbench
```

What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives it from the path.

**`REASONING_LEVELS`** · `src/frontend/lib/backend/config.ts:40` · constant · ×1 files · ×1 uses

```ts
export const REASONING_LEVELS
```

**`RenamedDocument`** · `src/frontend/lib/backend/api/documents.ts:45` · type · ×1 files · ×1 uses

```ts
export type RenamedDocument
```

The renamed document, and the absolute paths of other files the rename rewrote to follow it (references to it).

**`RenamedDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](backend/api/documents.ts.md#interface-RenamedDocument)

**`STORAGE_KEY_GLASS`** · `src/frontend/lib/backend/config.ts:43` · constant · ×1 files · ×1 uses

```ts
export const STORAGE_KEY_GLASS
```

**`STORAGE_KEY_NEOVIM`** · `src/frontend/lib/backend/config.ts:44` · constant · ×1 files · ×2 uses

```ts
export const STORAGE_KEY_NEOVIM
```

**`STORAGE_KEY_THEME`** · `src/frontend/lib/backend/config.ts:42` · constant · ×1 files · ×1 uses

```ts
export const STORAGE_KEY_THEME
```

**`ShareAccess`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](backend/api/shareLinks.ts.md#interface-ShareAccess)

**`ShareAccess`** · `src/frontend/lib/backend/api/shareLinks.ts:7` · type · ×1 files · ×1 uses

```ts
export type ShareAccess
```

**`ShareTarget`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](backend/api/shareLinks.ts.md#interface-ShareTarget)

**`ShareTarget`** · `src/frontend/lib/backend/api/shareLinks.ts:10-13` · interface · ×1 files · ×2 uses

```ts
export interface ShareTarget
```

One shareable resource of the owner: a document key or an asset path.

**`SharedResource`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](backend/api/shareLinks.ts.md#interface-SharedResource)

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

Defined in [`src/frontend/lib/backend/api/documents.ts`](backend/api/documents.ts.md#interface-addDocument)

**`addProjectCard`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](backend/api/projects.ts.md#interface-addProjectCard)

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

Defined in [`src/frontend/lib/backend/api/documents.ts`](backend/api/documents.ts.md#interface-addRootFilesToProject)

**`allDocumentsResource`** · `src/frontend/lib/backend/resources.ts:87` · constant · ×1 files · ×1 uses

```ts
export const allDocumentsResource
```

Every document any project references, the document picker's global list.

**`announceFileClosed`** · `src/frontend/lib/backend/fileEvents.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function announceFileClosed(path: string): void
```

Tell every `onFileClosed` listener that no tab shows the file at `path` any more.

**`announceFileMove`** · `src/frontend/lib/backend/fileEvents.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function announceFileMove(move: FileMove): void
```

Tell every `onFileMove` listener that this device renamed a file, before any tab follows the new path.

**`answerAsk`** · `src/frontend/lib/backend/api/decisions.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function answerAsk(askId: string, choice: AskAnswerChoice): Promise<Ask>
```

Stores the answer, then delivers it; the returned ask's `delivery` says whether it reached the asker. 409 once answered.

**`answerAsk`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/decisions.ts`](backend/api/decisions.ts.md#interface-answerAsk)

**`answerThreadDialog`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-answerThreadDialog)

**`answerThreadDialog`** · `src/frontend/lib/backend/api/threads.ts:160-162` · function · ×1 files · ×1 uses

```ts
export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void>
```

**`answerThreadSecret`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-answerThreadSecret)

**`answerThreadSecret`** · `src/frontend/lib/backend/api/threads.ts:210-214` · function · ×1 files · ×1 uses

```ts
export function answerThreadSecret(threadId: ThreadId, requestId: string, answer: string): Promise<void>
```

Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer throws its 422 message.

**`apiWsUrl`** · `src/frontend/lib/backend/urls.ts:70-72` · function · ×1 files · ×1 uses

```ts
export function apiWsUrl(path: string): string
```

WebSocket URL of the backend route at `path` (with its leading slash): the backend base URL with its scheme switched to ws(s).

**`applyChatStreamEvent`** · `src/frontend/lib/backend/streaming.ts:69-87` · function · ×1 files · ×2 uses

```ts
export function applyChatStreamEvent(msg: Message, event: MessageStreamEvent): void
```

Mutates `msg` in place; the chat store publishes the copy.

**`applyMemoryOps`** · `src/frontend/lib/backend/api/index.ts:14` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/memory.ts`](backend/api/memory.ts.md#interface-applyMemoryOps)

**`applyMemoryOps`** · `src/frontend/lib/backend/api/memory.ts:17-20` · function · ×1 files · ×1 uses

```ts
export async function applyMemoryOps(memoryStore: string, ops: MemoryOp[]): Promise<MemoryOpResult[]>
```

Apply `ops` in order; a failing op is reported in its result and the others still apply.

**`assignLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](backend/api/learn.ts.md#interface-assignLearnSession)

**`assignLearnSession`** · `src/frontend/lib/backend/api/learn.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function assignLearnSession(sessionId: string, projectSlug: string | null): Promise<void>
```

Group a learn session under `projectSlug` (out of any other project), or under none.

**`backendConfigResource`** · `src/frontend/lib/backend/resources.ts:26` · constant · ×1 files · ×1 uses

```ts
export const backendConfigResource
```

The backend's config for this login: default models, host access, Neovim, LearnHarness, the animated background.

**`browseDirectories`** · `src/frontend/lib/backend/api/fileroots.ts:37-39` · function · ×1 files · ×1 uses

```ts
export async function browseDirectories(path: string): Promise<DirectoryListing>
```

List a backend directory for picking a workspace; `~` is the backend user's home.

**`browseDirectories`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](backend/api/fileroots.ts.md#interface-browseDirectories)

**`buildLatex`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](backend/api/latex.ts.md#interface-buildLatex)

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

Defined in [`src/frontend/lib/backend/api/chat.ts`](backend/api/chat.ts.md#interface-cascadeDelete)

**`chatFileUrl`** · `src/frontend/lib/backend/urls.ts:47-49` · function · ×1 files · ×1 uses

```ts
export function chatFileUrl(chatId: string, filename: string, slug: string | null = null): string
```

**`chooseTexRoot`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](backend/api/latex.ts.md#interface-chooseTexRoot)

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

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](backend/api/fileroots.ts.md#interface-cloneFileRoot)

**`createArchitectureSource`** · `src/frontend/lib/backend/api/architecture.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function createArchitectureSource(slug: string, path: string): Promise<ArchitectureWorkspace>
```

Adds a source file exactly as named, empty: for writing `.c4` by hand.

**`createArchitectureSource`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](backend/api/architecture.ts.md#interface-createArchitectureSource)

**`createBranch`** · `src/frontend/lib/backend/api/chat.ts:58-60` · function · ×1 files · ×1 uses

```ts
export async function createBranch(parentFile: string, branchMessageIdx: number): Promise<{ status: string; child_file: string; chat_id: string }>
```

**`createBranch`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](backend/api/chat.ts.md#interface-createBranch)

**`createOCRStream`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](backend/api/system.ts.md#interface-createOCRStream)

**`createOCRStream`** · `src/frontend/lib/backend/api/system.ts:21-26` · function · ×1 files · ×1 uses

```ts
export function createOCRStream(
  imgBase64: string,
  model?: string
): SSEStreamResult
```

**`createProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](backend/api/projects.ts.md#interface-createProject)

**`createProject`** · `src/frontend/lib/backend/api/projects.ts:19-21` · function · ×1 files · ×1 uses

```ts
export async function createProject(name: string): Promise<ProjectData>
```

**`createShare`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](backend/api/shareLinks.ts.md#interface-createShare)

**`createShare`** · `src/frontend/lib/backend/api/shareLinks.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function createShare(target: ShareTarget): Promise<{ secret: string; access: ShareAccess }>
```

Issue the target's link secret, replacing any previous link. The backend never shows it again.

**`createTexProjectFile`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](backend/api/latex.ts.md#interface-createTexProjectFile)

**`createTexProjectFile`** · `src/frontend/lib/backend/api/latex.ts:37-39` · function · ×1 files · ×1 uses

```ts
export async function createTexProjectFile(folder: string, name: string): Promise<string>
```

Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path.

**`createTokenPacer`** · `src/frontend/lib/backend/tokenPacer.ts:56-138` · function · ×1 files · ×1 uses

```ts
export function createTokenPacer(emit: (text: string) => void, scheduler: Scheduler = browserScheduler): TokenPacer
```

**`createWorkbenchDocument`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](backend/api/workbench.ts.md#interface-createWorkbenchDocument)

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

Defined in [`src/frontend/lib/backend/api/git.ts`](backend/api/git.ts.md#interface-createWorktree)

**`declineThreadSecret`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-declineThreadSecret)

**`declineThreadSecret`** · `src/frontend/lib/backend/api/threads.ts:216-218` · function · ×1 files · ×1 uses

```ts
export function declineThreadSecret(threadId: ThreadId, requestId: string): Promise<void>
```

**`decodeChatStreamEvent`** · `src/frontend/lib/backend/streaming.ts:16-35` · function · ×1 files · ×1 uses

```ts
export function decodeChatStreamEvent(event: SSEEvent): ChatStreamEvent | null
```

Malformed JSON throws: the stream loop's catch treats it as a failed turn, not a skipped event.

**`deleteArchitectureSources`** · `src/frontend/lib/backend/api/architecture.ts:33-35` · function · ×1 files · ×1 uses

```ts
export function deleteArchitectureSources(slug: string, paths: string[]): Promise<ArchitectureWorkspace>
```

Deletes the files together, rejected while the remaining files still use what they declare.

**`deleteArchitectureSources`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](backend/api/architecture.ts.md#interface-deleteArchitectureSources)

**`deleteAttachment`** · `src/frontend/lib/backend/api/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/uploads.ts`](backend/api/uploads.ts.md#interface-deleteAttachment)

**`deleteAttachment`** · `src/frontend/lib/backend/api/uploads.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function deleteAttachment(chatId: string, filename: string, slug: string | null = null): Promise<void>
```

**`deleteLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](backend/api/learn.ts.md#interface-deleteLearnSession)

**`deleteLearnSession`** · `src/frontend/lib/backend/api/learn.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function deleteLearnSession(sessionId: string, mode: LearnDeleteMode = "preserve-graph"): Promise<void>
```

Delete a learn session in LearnHarness and drop it from its project.

**`deleteProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](backend/api/projects.ts.md#interface-deleteProject)

**`deleteProject`** · `src/frontend/lib/backend/api/projects.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function deleteProject(name: string): Promise<void>
```

**`deleteProjectCard`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](backend/api/projects.ts.md#interface-deleteProjectCard)

**`deleteProjectCard`** · `src/frontend/lib/backend/api/projects.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function deleteProjectCard(name: string, cardId: string): Promise<void>
```

**`deletePrompt`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](backend/api/models.ts.md#interface-deletePrompt)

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

Defined in [`src/frontend/lib/backend/api/git.ts`](backend/api/git.ts.md#interface-deleteWorktreeBranch)

**`deviceHeaders`** · `src/frontend/lib/backend/deviceId.ts:17-20` · function · ×1 files · ×1 uses

```ts
export function deviceHeaders(): Record<string, string>
```

**`exportLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](backend/api/learn.ts.md#interface-exportLearnSession)

**`exportLearnSession`** · `src/frontend/lib/backend/api/learn.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function exportLearnSession(sessionId: string): Promise<{ filename: string; markdown: string }>
```

A learn session as LearnHarness exports it: one Markdown document and the file name it suggests.

**`fetchHarnessUsage`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-fetchHarnessUsage)

**`fetchHarnessUsage`** · `src/frontend/lib/backend/api/threads.ts:233-235` · function · ×1 files · ×1 uses

```ts
export function fetchHarnessUsage(signal?: AbortSignal): Promise<HarnessUsage[]>
```

Quota meters per harness that reports them.

**`fetchHarnesses`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-fetchHarnesses)

**`fetchHarnesses`** · `src/frontend/lib/backend/api/threads.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function fetchHarnesses(signal?: AbortSignal): Promise<Harness[]>
```

**`fetchImportableSessions`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-fetchImportableSessions)

**`fetchImportableSessions`** · `src/frontend/lib/backend/api/threads.ts:106-109` · function · ×1 files · ×1 uses

```ts
export function fetchImportableSessions(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ImportableSession[]>
```

Interactive Pi and OMP session files not imported yet, newest first.

**`fetchKernelSpecs`** · `src/frontend/lib/backend/api/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/jupyter.ts`](backend/api/jupyter.ts.md#interface-fetchKernelSpecs)

**`fetchKernelSpecs`** · `src/frontend/lib/backend/api/jupyter.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function fetchKernelSpecs(path: string, signal?: AbortSignal): Promise<KernelSpecs>
```

The kernel environments for the notebook at absolute `path`, and the one it opens with.

**`fetchLearnSessions`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](backend/api/learn.ts.md#interface-fetchLearnSessions)

**`fetchLearnSessions`** · `src/frontend/lib/backend/api/learn.ts:7-9` · function · ×1 files · ×1 uses

```ts
export async function fetchLearnSessions(signal?: AbortSignal): Promise<LearnSession[]>
```

Every learn session with the project it is grouped under. Host-access logins only.

**`fetchModels`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](backend/api/models.ts.md#interface-fetchModels)

**`fetchModels`** · `src/frontend/lib/backend/api/models.ts:6-8` · function · ×1 files · ×1 uses

```ts
export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse>
```

**`fetchPiCatalog`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](backend/api/models.ts.md#interface-fetchPiCatalog)

**`fetchPiCatalog`** · `src/frontend/lib/backend/api/models.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function fetchPiCatalog(refresh = false): Promise<PiCatalog>
```

**`fetchPiFiles`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](backend/api/pi.ts.md#interface-fetchPiFiles)

**`fetchPiFiles`** · `src/frontend/lib/backend/api/pi.ts:19-23` · function · ×1 files · ×1 uses

```ts
export async function fetchPiFiles(scope: PiFileScope): Promise<string[]>
```

Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion.

**`fetchPiPackages`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](backend/api/pi.ts.md#interface-fetchPiPackages)

**`fetchPiPackages`** · `src/frontend/lib/backend/api/pi.ts:37-39` · function · ×1 files · ×1 uses

```ts
export async function fetchPiPackages(signal?: AbortSignal): Promise<PiInstalledPackage[]>
```

**`fetchPiRepositories`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](backend/api/pi.ts.md#interface-fetchPiRepositories)

**`fetchPiRepositories`** · `src/frontend/lib/backend/api/pi.ts:14-16` · function · ×1 files · ×1 uses

```ts
export async function fetchPiRepositories(): Promise<PiRepository[]>
```

Git checkouts directly under `~/git` a Pi session may start in.

**`fetchPromptBlocks`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](backend/api/models.ts.md#interface-fetchPromptBlocks)

**`fetchPromptBlocks`** · `src/frontend/lib/backend/api/models.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptBlocks(): Promise<Record<string, string>>
```

**`fetchPromptList`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](backend/api/models.ts.md#interface-fetchPromptList)

**`fetchPromptList`** · `src/frontend/lib/backend/api/models.ts:39-41` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptList(): Promise<PromptMeta[]>
```

**`fetchPromptRaw`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](backend/api/models.ts.md#interface-fetchPromptRaw)

**`fetchPromptRaw`** · `src/frontend/lib/backend/api/models.ts:47-49` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptRaw(slug: string): Promise<{ slug: string; content: string }>
```

**`fetchPrompts`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](backend/api/models.ts.md#interface-fetchPrompts)

**`fetchPrompts`** · `src/frontend/lib/backend/api/models.ts:34-37` · function · ×1 files · ×1 uses

```ts
export async function fetchPrompts(signal?: AbortSignal): Promise<Record<string, string>>
```

**`fetchRootDiffContent`** · `src/frontend/lib/backend/api/git.ts:40-42` · function · ×1 files · ×1 uses

```ts
export async function fetchRootDiffContent(root: string, path: string): Promise<{ base_content: string; content: string }>
```

**`fetchRootDiffContent`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](backend/api/git.ts.md#interface-fetchRootDiffContent)

**`fetchRootFileDiff`** · `src/frontend/lib/backend/api/git.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function fetchRootFileDiff(root: string, path: string): Promise<{ supported: boolean; status?: DiffStatus; patch?: string }>
```

Unified patch of one changed file, `supported` is false for binary or oversized files.

**`fetchRootFileDiff`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](backend/api/git.ts.md#interface-fetchRootFileDiff)

**`fetchSideQuestions`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-fetchSideQuestions)

**`fetchSideQuestions`** · `src/frontend/lib/backend/api/threads.ts:193-195` · function · ×1 files · ×1 uses

```ts
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]>
```

The thread's side-question forks, oldest first.

**`fetchThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-fetchThread)

**`fetchThread`** · `src/frontend/lib/backend/api/threads.ts:59-61` · function · ×1 files · ×2 uses

```ts
export function fetchThread(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary>
```

**`fetchThreadCheckpoints`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-fetchThreadCheckpoints)

**`fetchThreadCheckpoints`** · `src/frontend/lib/backend/api/threads.ts:170-172` · function · ×1 files · ×1 uses

```ts
export function fetchThreadCheckpoints(threadId: ThreadId, signal?: AbortSignal): Promise<Checkpoint[]>
```

The turns the thread can return to, one checkpoint per completed turn, oldest first.

**`fetchThreadCommands`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-fetchThreadCommands)

**`fetchThreadCommands`** · `src/frontend/lib/backend/api/threads.ts:152-154` · function · ×1 files · ×1 uses

```ts
export function fetchThreadCommands(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadCommand[]>
```

**`fetchThreadSecrets`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-fetchThreadSecrets)

**`fetchThreadSecrets`** · `src/frontend/lib/backend/api/threads.ts:202-205` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadSecrets(threadId: ThreadId, signal?: AbortSignal): Promise<OpenSecretRequest[]>
```

The thread's open secret requests, oldest first.

**`fetchThreadUiParts`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-fetchThreadUiParts)

**`fetchThreadUiParts`** · `src/frontend/lib/backend/api/threads.ts:221-226` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadUiParts(threadId: ThreadId, signal?: AbortSignal): Promise<UiPart[]>
```

The thread's UI-only tool output, oldest first.

**`fetchThreadUsage`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-fetchThreadUsage)

**`fetchThreadUsage`** · `src/frontend/lib/backend/api/threads.ts:228-230` · function · ×1 files · ×1 uses

```ts
export function fetchThreadUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadUsage>
```

**`fetchWorkbenchChats`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](backend/api/workbench.ts.md#interface-fetchWorkbenchChats)

**`fetchWorkbenchChats`** · `src/frontend/lib/backend/api/workbench.ts:100-103` · function · ×1 files · ×1 uses

```ts
export async function fetchWorkbenchChats(path: string): Promise<{ link: WorkbenchChatLink; threads: ThreadSummary[] }>
```

The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order.

**`fileRootTree`** · `src/frontend/lib/backend/api/fileroots.ts:19-21` · function · ×1 files · ×1 uses

```ts
export async function fileRootTree(worktrees: string[] = [], signal?: AbortSignal): Promise<RootTree>
```

Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead.

**`fileRootTree`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](backend/api/fileroots.ts.md#interface-fileRootTree)

**`findSlideEnd`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](backend/api/latex.ts.md#interface-findSlideEnd)

**`findSlideEnd`** · `src/frontend/lib/backend/api/latex.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function findSlideEnd(root: string, page: number): Promise<SynctexSource>
```

The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor makes "Add slide" put the next frame: the slide's `\end{frame}`, or the heading of a theme's chapter slide. Rejects with ApiError 404 when there is none, 403 for a file outside the roots.

**`findSynctexSource`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](backend/api/latex.ts.md#interface-findSynctexSource)

**`findSynctexSource`** · `src/frontend/lib/backend/api/latex.ts:17-19` · function · ×1 files · ×1 uses

```ts
export function findSynctexSource(root: string, page: number, x: number, y: number, word = "", offset = 0, occurrence = 0): Promise<SynctexClickedSource>
```

The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page* of the PDF the root at absolute *root* built. The double-clicked *word* picks its own line of a beamer frame, whose whole body SyncTeX puts on `\end{frame}`, then the clicked character's 0-based *offset* in it and the word's 0-based *occurrence* among equal words of its rendered line give the column. Rejects with ApiError 404 when there is none, 503 without `synctex`.

**`findSynctexView`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](backend/api/latex.ts.md#interface-findSynctexView)

**`findSynctexView`** · `src/frontend/lib/backend/api/latex.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function findSynctexView(root: string, file: string, line: number): Promise<SynctexView>
```

The PDF spot SyncTeX finds for 1-based *line* of the source *file* (absolute) in the PDF the root at absolute *root* built. Rejects with ApiError 404 when there is none, 403 for a file outside the roots, 503 without `synctex`.

**`forgetProjectDocuments`** · `src/frontend/lib/backend/resources.ts:121-124` · function · ×1 files · ×2 uses

```ts
export function forgetProjectDocuments(slug: string): void
```

Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away.

**`forkThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-forkThread)

**`forkThread`** · `src/frontend/lib/backend/api/threads.ts:183-185` · function · ×1 files · ×1 uses

```ts
export function forkThread(threadId: ThreadId, checkpointId: CheckpointId): Promise<ThreadSummary>
```

A new thread holding the transcript up to the checkpoint, registered to the current user.

**`getApiBase`** · `src/frontend/lib/backend/config.ts:33-38` · function · ×1 files · ×1 uses

```ts
export function getApiBase(): string
```

**`getFactoryActions`** · `src/frontend/lib/backend/api/factory.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function getFactoryActions(): Promise<FactoryActions>
```

The core's actions with their parameter schemas.

**`getFactoryActions`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](backend/api/factory.ts.md#interface-getFactoryActions)

**`getFactoryPreview`** · `src/frontend/lib/backend/api/factory.ts:36-38` · function · ×1 files · ×2 uses

```ts
export function getFactoryPreview(id: string): Promise<FactoryPreview | null>
```

The task's preview, null when none was started.

**`getFactoryPreview`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](backend/api/factory.ts.md#interface-getFactoryPreview)

**`getFactoryTaskDiff`** · `src/frontend/lib/backend/api/factory.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function getFactoryTaskDiff(id: string): Promise<FactoryTaskDiff>
```

The backend's diff of the task's code against where it branched off its target.

**`getFactoryTaskDiff`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](backend/api/factory.ts.md#interface-getFactoryTaskDiff)

**`historiesResource`** · `src/frontend/lib/backend/resources.ts:102-105` · constant · ×1 files · ×3 uses

```ts
export const historiesResource
```

Every chat history file and the branch metadata of each, read together.

**`importSession`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-importSession)

**`importSession`** · `src/frontend/lib/backend/api/threads.ts:112-114` · function · ×1 files · ×2 uses

```ts
export function importSession(sessionId: string): Promise<ThreadSummary>
```

The session file's thread, imported now when it was not yet; registered to the current user.

**`injectThreadContext`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-injectThreadContext)

**`injectThreadContext`** · `src/frontend/lib/backend/api/threads.ts:165-167` · function · ×1 files · ×1 uses

```ts
export function injectThreadContext(threadId: ThreadId, text: string): Promise<void>
```

Context the next turn sees, not a user message.

**`latexPreviewUrl`** · `src/frontend/lib/backend/urls.ts:57-59` · function · ×1 files · ×1 uses

```ts
export function latexPreviewUrl(theme: string, id: string, version: number): string
```

URL of the preview image of slide primitive `id` (`<group>/<name>`) of template set `theme`, `version` changes whenever it is re-rendered.

**`listAllChats`** · `src/frontend/lib/backend/api/chat.ts:92-95` · function · ×1 files · ×1 uses

```ts
export async function listAllChats(signal?: AbortSignal): Promise<ChatListing[]>
```

Every chat of the login, newest first.

**`listAllChats`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](backend/api/chat.ts.md#interface-listAllChats)

**`listDecided`** · `src/frontend/lib/backend/api/decisions.ts:28-31` · function · ×1 files · ×1 uses

```ts
export async function listDecided(origin: string | null = null): Promise<DecidedEntry[]>
```

Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first.

**`listDecided`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/decisions.ts`](backend/api/decisions.ts.md#interface-listDecided)

**`listMemories`** · `src/frontend/lib/backend/api/index.ts:14` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/memory.ts`](backend/api/memory.ts.md#interface-listMemories)

**`listMemories`** · `src/frontend/lib/backend/api/memory.ts:7-9` · function · ×1 files · ×3 uses

```ts
export async function listMemories(memoryStore = "", path = ""): Promise<MemoryListing>
```

Top-level memory_stores of the root when `memoryStore` is empty, else one level of that memory_store.

**`listOpenAsks`** · `src/frontend/lib/backend/api/decisions.ts:13-16` · function · ×1 files · ×1 uses

```ts
export async function listOpenAsks(): Promise<Ask[]>
```

The open asks, oldest first.

**`listOpenAsks`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/decisions.ts`](backend/api/decisions.ts.md#interface-listOpenAsks)

**`listRootFiles`** · `src/frontend/lib/backend/api/fileroots.ts:7-9` · function · ×1 files · ×1 uses

```ts
export async function listRootFiles(signal?: AbortSignal): Promise<{ enabled: boolean; files: RootFile[] }>
```

**`listRootFiles`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](backend/api/fileroots.ts.md#interface-listRootFiles)

**`loadCanvasSnapshot`** · `src/frontend/lib/backend/api/canvases.ts:20-22` · function · ×1 files · ×1 uses

```ts
export async function loadCanvasSnapshot(endpoint: CanvasEndpoint): Promise<CanvasSnapshot>
```

Canvas snapshots carry their durable mutation revision for gapless stream resume.

**`loadCanvasSnapshot`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](backend/api/canvases.ts.md#interface-loadCanvasSnapshot)

**`loadLatexTemplates`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](backend/api/latex.ts.md#interface-loadLatexTemplates)

**`loadLatexTemplates`** · `src/frontend/lib/backend/api/latex.ts:47-49` · function · ×1 files · ×1 uses

```ts
export function loadLatexTemplates(root: string): Promise<LatexTemplates>
```

The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation.

**`loadProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](backend/api/projects.ts.md#interface-loadProject)

**`loadProject`** · `src/frontend/lib/backend/api/projects.ts:15-17` · function · ×1 files · ×1 uses

```ts
export async function loadProject(name: string): Promise<ProjectData>
```

**`loadTexProject`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](backend/api/latex.ts.md#interface-loadTexProject)

**`loadTexProject`** · `src/frontend/lib/backend/api/latex.ts:12-14` · function · ×1 files · ×1 uses

```ts
export function loadTexProject(path: string): Promise<TexProject>
```

The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates.

**`markWorkbenchChatInformed`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](backend/api/workbench.ts.md#interface-markWorkbenchChatInformed)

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

Defined in [`src/frontend/lib/backend/api/chat.ts`](backend/api/chat.ts.md#interface-mergeBranch)

**`moveDocument`** · `src/frontend/lib/backend/api/documents.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function moveDocument(path: string, fromSlug: string, toSlug: string): Promise<ProjectDocument>
```

**`moveDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](backend/api/documents.ts.md#interface-moveDocument)

**`moveDocumentToFolder`** · `src/frontend/lib/backend/api/documents.ts:40-42` · function · ×1 files · ×1 uses

```ts
export async function moveDocumentToFolder(path: string, folder: string): Promise<ProjectDocument>
```

Move the stored project file `path` into the file-root `folder`, every project then references the file on disk.

**`moveDocumentToFolder`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](backend/api/documents.ts.md#interface-moveDocumentToFolder)

**`moveHistoryItem`** · `src/frontend/lib/backend/api/chat.ts:54-56` · function · ×1 files · ×1 uses

```ts
export async function moveHistoryItem(filename: string, targetDir: string): Promise<{ status: string; new_path: string }>
```

**`moveHistoryItem`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](backend/api/chat.ts.md#interface-moveHistoryItem)

**`moveProjectCard`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](backend/api/projects.ts.md#interface-moveProjectCard)

**`moveProjectCard`** · `src/frontend/lib/backend/api/projects.ts:39-41` · function · ×1 files · ×1 uses

```ts
export async function moveProjectCard(name: string, cardId: string, state: string): Promise<KanbanCard>
```

**`neovimSessionUrl`** · `src/frontend/lib/backend/urls.ts:75-77` · function · ×1 files · ×1 uses

```ts
export function neovimSessionUrl(): string
```

WebSocket for one Neovim terminal session, see `backend/routes/neovim.py`.

**`onFileChange`** · `src/frontend/lib/backend/fileEvents.ts:41-54` · function · ×1 files · ×1 uses

```ts
export function onFileChange(match: string | ((path: string) => boolean), listener: (path: string) => void): () => void
```

Call `listener` with the path of every file the predicate (or the exact path) accepts whose content changed: on another device, through the backend, on disk (file watcher), or announced by this device. Returns the unsubscribe.

**`onFileClosed`** · `src/frontend/lib/backend/fileEvents.ts:79-82` · function · ×1 files · ×1 uses

```ts
export function onFileClosed(listener: (path: string) => void): () => void
```

Call `listener` with the path of every file the last tab showing it left: that tab closed, was deleted, or opened another file. A file only hidden (its editor closed in a tab that still holds it) is not closed. Returns the unsubscribe.

**`onFileRemoval`** · `src/frontend/lib/backend/fileEvents.ts:62-71` · function · ×1 files · ×1 uses

```ts
export function onFileRemoval(listener: (path: string) => void): () => void
```

Call `listener` with the path (a file or a folder) of everything deleted by this device (`announceFileRemoval`) or by another one (a `delete` change event). Returns the unsubscribe.

**`openDefaultWorktree`** · `src/frontend/lib/backend/api/git.ts:16-18` · function · ×1 files · ×1 uses

```ts
export async function openDefaultWorktree(root: string): Promise<RootFile>
```

Open the inferred default branch without pulling or switching the main checkout.

**`openDefaultWorktree`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](backend/api/git.ts.md#interface-openDefaultWorktree)

**`openPdfAnnotations`** · `src/frontend/lib/backend/api/canvases.ts:7-10` · function · ×1 files · ×1 uses

```ts
export async function openPdfAnnotations(path: string): Promise<string>
```

Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use.

**`openPdfAnnotations`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](backend/api/canvases.ts.md#interface-openPdfAnnotations)

**`openWorkbenchChat`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](backend/api/workbench.ts.md#interface-openWorkbenchChat)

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

Defined in [`src/frontend/lib/backend/api/decisions.ts`](backend/api/decisions.ts.md#interface-overruleDecided)

**`parseFiles`** · `src/frontend/lib/backend/api/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/uploads.ts`](backend/api/uploads.ts.md#interface-parseFiles)

**`parseFiles`** · `src/frontend/lib/backend/api/uploads.ts:22-25` · function · ×1 files · ×1 uses

```ts
export async function parseFiles(chatId: string, filenames: string[], slug: string | null = null): Promise<ParsedAttachment[]>
```

**`pastePiVideo`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](backend/api/pi.ts.md#interface-pastePiVideo)

**`pastePiVideo`** · `src/frontend/lib/backend/api/pi.ts:26-29` · function · ×1 files · ×1 uses

```ts
export async function pastePiVideo(video: File, scope: PiFileScope): Promise<string>
```

Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`).

**`piCatalogResource`** · `src/frontend/lib/backend/resources.ts:31` · constant · ×1 files · ×1 uses

```ts
export const piCatalogResource
```

Models the Pi gateway serves, with each one's context window and thinking ladder.

**`postSideQuestion`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-postSideQuestion)

**`postSideQuestion`** · `src/frontend/lib/backend/api/threads.ts:188-190` · function · ×1 files · ×1 uses

```ts
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary>
```

A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it.

**`postThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-postThread)

**`postThread`** · `src/frontend/lib/backend/api/threads.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function postThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

**`projectsResource`** · `src/frontend/lib/backend/resources.ts:70` · constant · ×1 files · ×2 uses

```ts
export const projectsResource
```

The projects, kept current by `watchDocumentLists`.

**`promoteToTexProject`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](backend/api/latex.ts.md#interface-promoteToTexProject)

**`promoteToTexProject`** · `src/frontend/lib/backend/api/latex.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function promoteToTexProject(slug: string, path: string): Promise<string>
```

Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder.

**`providerUsageResource`** · `src/frontend/lib/backend/resources.ts:57` · constant · ×1 files · ×2 uses

```ts
export const providerUsageResource: Resource<ProviderUsageState>
```

**`putThreadModel`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-putThreadModel)

**`putThreadModel`** · `src/frontend/lib/backend/api/threads.ts:136-138` · function · ×1 files · ×1 uses

```ts
export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void>
```

**`readFileRootRendered`** · `src/frontend/lib/backend/api/fileroots.ts:41-44` · function · ×1 files · ×1 uses

```ts
export async function readFileRootRendered(path: string): Promise<string>
```

**`readFileRootRendered`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](backend/api/fileroots.ts.md#interface-readFileRootRendered)

**`readShareAccess`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](backend/api/shareLinks.ts.md#interface-readShareAccess)

**`readShareAccess`** · `src/frontend/lib/backend/api/shareLinks.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function readShareAccess(target: ShareTarget): Promise<ShareAccess | null>
```

What the target's live link allows, null without one.

**`readSharedResource`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](backend/api/shareLinks.ts.md#interface-readSharedResource)

**`readSharedResource`** · `src/frontend/lib/backend/api/shareLinks.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function readSharedResource(secret: string): Promise<SharedResource>
```

**`reasoningLevelsResource`** · `src/frontend/lib/backend/resources.ts:37` · constant · ×1 files · ×1 uses

```ts
export const reasoningLevelsResource
```

Reasoning levels a model accepts, `[]` when it cannot reason.

**`refreshDocumentLists`** · `src/frontend/lib/backend/resources.ts:116-118` · function · ×1 files · ×1 uses

```ts
export async function refreshDocumentLists(): Promise<void>
```

Read every document list again, after a change that can reach any project's list.

**`refreshProviderUsage`** · `src/frontend/lib/backend/resources.ts:60-62` · function · ×1 files · ×1 uses

```ts
export async function refreshProviderUsage(): Promise<void>
```

Read usage past the server's cache into `providerUsageResource`.

**`removeFileRoot`** · `src/frontend/lib/backend/api/fileroots.ts:32-34` · function · ×1 files · ×1 uses

```ts
export async function removeFileRoot(path: string): Promise<RootTree>
```

**`removeFileRoot`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](backend/api/fileroots.ts.md#interface-removeFileRoot)

**`removeWorktree`** · `src/frontend/lib/backend/api/git.ts:21-23` · function · ×1 files · ×2 uses

```ts
export async function removeWorktree(root: string, path: string, force = false): Promise<void>
```

Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off.

**`removeWorktree`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](backend/api/git.ts.md#interface-removeWorktree)

**`renameDocument`** · `src/frontend/lib/backend/api/documents.ts:47-49` · function · ×1 files · ×1 uses

```ts
export async function renameDocument(slug: string, path: string, name: string): Promise<RenamedDocument>
```

**`renameDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](backend/api/documents.ts.md#interface-renameDocument)

**`renameLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](backend/api/learn.ts.md#interface-renameLearnSession)

**`renameLearnSession`** · `src/frontend/lib/backend/api/learn.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function renameLearnSession(sessionId: string, title: string): Promise<string>
```

Rename a learn session in LearnHarness, resolving to the title it stored.

**`renameProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](backend/api/projects.ts.md#interface-renameProject)

**`renameProject`** · `src/frontend/lib/backend/api/projects.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function renameProject(slug: string, name: string): Promise<{ name: string; slug: string; archived: boolean }>
```

**`revalidateMounts`** · `src/frontend/lib/backend/resources.ts:144-146` · function · ×1 files · ×1 uses

```ts
export function revalidateMounts(): void
```

Read every loaded mount tree and every mount's loaded worktrees again, which change without a change event.

**`revalidateOnActivation`** · `src/frontend/lib/backend/resources.ts:137-141` · function · ×1 files · ×1 uses

```ts
export function revalidateOnActivation(): void
```

Read again what changes without a change event, once a tab comes to the front. Tabs calling it in one task share one request per value.

- Every project list holding a folder entry, whose disk tree it embeds, or architecture sources, which a file mount keeps on disk
- Every value whose latest re-read failed

**`revokeShare`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](backend/api/shareLinks.ts.md#interface-revokeShare)

**`revokeShare`** · `src/frontend/lib/backend/api/shareLinks.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function revokeShare(target: ShareTarget): Promise<void>
```

**`rewindThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-rewindThread)

**`rewindThread`** · `src/frontend/lib/backend/api/threads.ts:178-180` · function · ×1 files · ×1 uses

```ts
export function rewindThread(threadId: ThreadId, checkpointId: CheckpointId, restoreFiles: boolean): Promise<void>
```

Drop every turn after the checkpoint's turn, with `restoreFiles` the workspace changes too. Answers once done;
the engine emits no item removal, so the caller re-reads the items.

**`runThreadCommand`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-runThreadCommand)

**`runThreadCommand`** · `src/frontend/lib/backend/api/threads.ts:156-158` · function · ×1 files · ×1 uses

```ts
export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void>
```

**`runThreadShell`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-runThreadShell)

**`runThreadShell`** · `src/frontend/lib/backend/api/threads.ts:128-130` · function · ×1 files · ×1 uses

```ts
export function runThreadShell(threadId: ThreadId, command: string, context: boolean): Promise<ThreadShellRun>
```

Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next send.

**`sandboxAssetUrl`** · `src/frontend/lib/backend/urls.ts:61-63` · function · ×1 files · ×2 uses

```ts
export function sandboxAssetUrl(assetPath: string): string
```

**`saveAnimatedBackground`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](backend/api/system.ts.md#interface-saveAnimatedBackground)

**`saveAnimatedBackground`** · `src/frontend/lib/backend/api/system.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function saveAnimatedBackground(enabled: boolean): Promise<void>
```

Store whether the animated app background shows, for this user.

**`saveChat`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](backend/api/projects.ts.md#interface-saveChat)

**`saveChat`** · `src/frontend/lib/backend/api/projects.ts:60-64` · function · ×1 files · ×2 uses

```ts
export async function saveChat(historyFile: string, projectSlug: string | null, messages: Message[], opts: { chatId: string; title: string; usage?: Usage }): Promise<void>
```

Save a chat to `historyFile`: through its project's tab when it belongs to `projectSlug`, as a plain history otherwise.

**`saveModelDefaults`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](backend/api/models.ts.md#interface-saveModelDefaults)

**`saveModelDefaults`** · `src/frontend/lib/backend/api/models.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function saveModelDefaults(defaults: ModelDefaults): Promise<ModelsResponse>
```

**`saveModelProviders`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](backend/api/models.ts.md#interface-saveModelProviders)

**`saveModelProviders`** · `src/frontend/lib/backend/api/models.ts:14-20` · function · ×1 files · ×1 uses

```ts
export async function saveModelProviders(providers: ModelProvider[]): Promise<ModelsResponse>
```

**`saveModelTabOrder`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](backend/api/models.ts.md#interface-saveModelTabOrder)

**`saveModelTabOrder`** · `src/frontend/lib/backend/api/models.ts:22-24` · function · ×1 files · ×1 uses

```ts
export async function saveModelTabOrder(order: string[]): Promise<ModelsResponse>
```

**`savePrompt`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](backend/api/models.ts.md#interface-savePrompt)

**`savePrompt`** · `src/frontend/lib/backend/api/models.ts:51-53` · function · ×1 files · ×2 uses

```ts
export async function savePrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

**`savePromptOrder`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](backend/api/models.ts.md#interface-savePromptOrder)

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

Defined in [`src/frontend/lib/backend/api/chat.ts`](backend/api/chat.ts.md#interface-searchChats)

**`searchThreads`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-searchThreads)

**`searchThreads`** · `src/frontend/lib/backend/api/threads.ts:55-57` · function · ×1 files · ×1 uses

```ts
export function searchThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

**`setProjectArchived`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](backend/api/projects.ts.md#interface-setProjectArchived)

**`setProjectArchived`** · `src/frontend/lib/backend/api/projects.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function setProjectArchived(slug: string, archived: boolean): Promise<void>
```

**`settleRunningToolCalls`** · `src/frontend/lib/backend/streaming.ts:92-110` · function · ×1 files · ×1 uses

```ts
export function settleRunningToolCalls(msg: Message, reason: string): void
```

Terminal sweep for tool records the turn never resolved (abort, transport failure,
 SSE error or stream end). Marked `error` rather than a new status so a saved chat
 reloads a stated failure instead of a spinner. Mutates `msg` in place.

**`shareLinkUrl`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](backend/api/shareLinks.ts.md#interface-shareLinkUrl)

**`shareLinkUrl`** · `src/frontend/lib/backend/api/shareLinks.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function shareLinkUrl(secret: string): string
```

The page opening a link. The secret rides in the fragment, which browsers never send to the page's host.

**`sharedCanvasEndpoint`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](backend/api/shareLinks.ts.md#interface-sharedCanvasEndpoint)

**`sharedCanvasEndpoint`** · `src/frontend/lib/backend/api/shareLinks.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function sharedCanvasEndpoint(secret: string): CanvasEndpoint
```

**`sharedContentUrl`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](backend/api/shareLinks.ts.md#interface-sharedContentUrl)

**`sharedContentUrl`** · `src/frontend/lib/backend/api/shareLinks.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function sharedContentUrl(secret: string): string
```

**`shutdownKernel`** · `src/frontend/lib/backend/api/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/jupyter.ts`](backend/api/jupyter.ts.md#interface-shutdownKernel)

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

Defined in [`src/frontend/lib/backend/api/factory.ts`](backend/api/factory.ts.md#interface-startFactoryPreview)

**`startKernel`** · `src/frontend/lib/backend/api/index.ts:22` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/jupyter.ts`](backend/api/jupyter.ts.md#interface-startKernel)

**`startKernel`** · `src/frontend/lib/backend/api/jupyter.ts:12-14` · function · ×1 files · ×2 uses

```ts
export function startKernel(path: string, name: string): Promise<RunningKernel>
```

Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one.

**`startRedeploy`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](backend/api/system.ts.md#interface-startRedeploy)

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

Defined in [`src/frontend/lib/backend/api/factory.ts`](backend/api/factory.ts.md#interface-stopFactoryPreview)

**`storeDrawing`** · `src/frontend/lib/backend/api/documents.ts:63-65` · function · ×1 files · ×1 uses

```ts
export async function storeDrawing(filename: string, blob: Blob): Promise<void>
```

Store a rendered canvas (.jpg) as a database asset.

**`storeDrawing`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](backend/api/documents.ts.md#interface-storeDrawing)

**`storeWorkbenchImage`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](backend/api/workbench.ts.md#interface-storeWorkbenchImage)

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

Defined in [`src/frontend/lib/backend/api/canvases.ts`](backend/api/canvases.ts.md#interface-submitCanvasMutations)

**`subscribeToCanvasMutationBatches`** · `src/frontend/lib/backend/canvasStream.ts:14-44` · function · ×1 files · ×1 uses

```ts
export function subscribeToCanvasMutationBatches(
  endpoint: CanvasEndpoint,
  sinceRevision: () => number,
  onBatch: (batch: CanvasAcceptedBatch) => void,
  onError: () => void,
  onOpen: () => void,
): () => void
```

Subscribe to one canvas's gapless batch feed. Every (re)connect resumes after
`sinceRevision()`, so a dropped connection never replays or skips batches.

**`templateSetsResource`** · `src/frontend/lib/backend/resources.ts:96` · constant · ×1 files · ×1 uses

```ts
export const templateSetsResource
```

The LaTeX template sets a new file can start from.

**`terminalSessionUrl`** · `src/frontend/lib/backend/urls.ts:80-82` · function · ×1 files · ×1 uses

```ts
export function terminalSessionUrl(): string
```

WebSocket for one shell terminal session, see `backend/routes/terminal.py`.

**`threadImageUrl`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](backend/api/threads.ts.md#interface-threadImageUrl)

**`threadImageUrl`** · `src/frontend/lib/backend/api/threads.ts:37-40` · function · ×1 files · ×1 uses

```ts
export function threadImageUrl(threadId: ThreadId, image: ImageRef): string
```

URL of an image a transcript item refers to, usable as an `<img>` src; the backend serves it as the ref's type.

**`threadsSocketUrl`** · `src/frontend/lib/backend/urls.ts:85-87` · function · ×1 files · ×1 uses

```ts
export function threadsSocketUrl(): string
```

The page's one WebSocket for agent threads, every watched thread multiplexed by `threadId`, see `backend/routes/threads.py`.

**`transcribeDictation`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](backend/api/system.ts.md#interface-transcribeDictation)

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

Defined in [`src/frontend/lib/backend/api/factory.ts`](backend/api/factory.ts.md#interface-uploadFactoryImage)

**`watchDocumentLists`** · `src/frontend/lib/backend/resources.ts:174-234` · function · ×1 files · ×1 uses

```ts
export function watchDocumentLists(): () => void
```

Keep the document lists and the mount tree current for every tab with one subscription. Returns the unsubscribe.

- A mount added or removed, on any device or by listing Pi sessions (which mounts their repositories), reads the mounts again
- A change to the project catalog, on any device, reads the projects again
- A change to a project's file list, on any device, reads that project's documents and all documents again
- A deleted project lists nothing, all documents read again
- A note created or moved on any device reads the notes again
- An architecture source created or moved on any device reads its project's list again, a deleted one leaves it
- A change to a project's architecture on another device reads its workspace again (this device's writes set their answer), or forgets it while no window shows it
- A file deleted here or elsewhere leaves every list at once, a list reads again when the file lay in one of its folder entries
- A file created inside a folder entry or a mount, or a mounted file renamed, reads the lists that show it again
- New chat histories read the projects again, whose entries show the chats' labels; not the first histories read, which the projects' own startup read already reflects

**`watchFiles`** · `src/frontend/lib/backend/fileWatch.ts:124-138` · function · ×1 files · ×1 uses

```ts
export function watchFiles({ files, folders }: WatchTargets): () => void
```

Follow the disk changes of absolute files and folders until the returned function is called.

- One lazy WebSocket per browser tab serves every registration. It opens on the first and closes after the last leaves
- A path held by several registrations is sent once and unwatched only when the last one leaves
- Each change goes to the `onFileChange` listeners, a folder watch reports the changed file inside it
- After a reconnect every watched path is reported once more, since writes during the outage were missed

**`worktreesResource`** · `src/frontend/lib/backend/resources.ts:93` · constant · ×1 files · ×2 uses

```ts
export const worktreesResource
```

Worktrees of each mount, by mount path.

**`writeReference`** · `src/frontend/lib/backend/references.ts:34-52` · function · ×1 files · ×1 uses

```ts
export async function writeReference(path: string, content: string): Promise<void>
```

Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`).

- Mount files in place, project documents (`project/<slug>/document/<name>`) and loose notes (`note/<name>`) by name, architecture sources in their workspace
- Throws for sources that are not text documents (PDFs, images), so a text edit never overwrites them
