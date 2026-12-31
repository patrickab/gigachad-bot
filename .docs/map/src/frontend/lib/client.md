# `src/frontend/lib/client`

The web frontend's data layer: the shared code through which screens read, change and follow backend data.

Desktop and phone pages get their projects, documents, chats and agent threads (conversations with a coding agent) from here, and share pages what their link opens, so routes, reconnecting and shared copies are handled once instead of in each feature. The layer holds no interface code. The app hands it an adapter for the server address, storage and network signals, which lets the same code run in the browser, the desktop app and tests.

The app installs that adapter through `setup.ts` before the first request; using it earlier throws. A feature then imports from `index.ts` and calls a function in `api`, which sends its request through `http`, subscribes to a value in `state`, which reads it through `api` and keeps one copy in memory for all views, or follows a connection in `streams` itself, as a drawing canvas does for its edits; deleting, renaming and moving a document go through `state`, which also announces the change. Connections in `streams` report changes as they happen: for a shared value, `state` then reads an outdated value again if a view still watches it (a list of the agent factory, which runs coding agents in the background, only while a view of it is visible), or, for an open agent thread, applies the event directly, while a thread's code workspace has no such event and is polled. A request answered with an error status throws one uniform error (the check whether the backend is reachable answers instead), a failed re-read keeps the old value, and a dropped connection in `streams` is reopened while it is in use, except one to an agent's browser that the backend refused.

## Boundaries

- Must not use React, DOM-only globals, Tauri or `lib/platform` (`index.ts`); platform features come through the installed adapter (`setup.ts`)
- Of the app's code outside it, imports from `lib/domain`, `lib/factory-answers` and helper files directly in `lib/`, not from features, components or app pages
- Features import `@/lib/client`, not the files behind it (`index.ts`)
- Files inside import each other by relative path, never through `index.ts`, or import cycles arise (`index.ts`)

## Where to change

- Make a new module of the layer available to features: `src/frontend/lib/client/api/index.ts`, `src/frontend/lib/client/index.ts`
- Share a backend value between views and keep it current: `src/frontend/lib/client/state/resource.ts`, `src/frontend/lib/client/state/resources.ts`
- Change how live connections retry after a drop or report their status: `src/frontend/lib/client/streams/connection.ts`
- Change how requests wait for an unreachable backend or report errors: `src/frontend/lib/client/http/request.ts`
- Adapt to a changed agent transcript format: `src/frontend/lib/client/state/liveThread.ts`, `src/frontend/lib/client/state/transcript.ts`
- Give the layer another platform feature, such as a new network or storage signal: `src/frontend/lib/client/setup.ts`

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                             | Description |
| -------------------------------- | --- |
| [`api/`](client/api.md)          | The web frontend's typed calls to the backend's HTTP routes, grouped into files by topic. |
| [`http/`](client/http.md)        | The frontend's HTTP access to the backend: typed requests, file downloads, streamed replies and the device id. |
| [`state/`](client/state.md)      | Shared in-browser copies of backend data, such as projects, documents and agent threads, kept current for all views. |
| [`streams/`](client/streams.md)  | The frontend's live connections to the backend, which report changes and agent activity as they happen. |
| [`index.ts`](client/index.ts.md) | The single public entry through which frontend features read and write backend data. |
| [`setup.ts`](client/setup.ts.md) | Defines what the data layer needs from its platform (API address, storage, network signals) and holds the installed one. |
| [`urls.ts`](client/urls.ts.md)   | Builds the backend URLs the frontend uses directly: files, images, embedded pages, event streams and WebSockets. |

## Entry points

- [`src/frontend/lib/client/index.ts`](client/index.ts.md) — The frontend's data layer, `@/lib/client`

## Imports from

- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/domain/`](domain.md)
- [`src/frontend/lib/factory-answers/`](factory-answers.md)

## Imported by

- [`src/frontend/`](../../frontend.md)
- [`src/frontend/app/`](../app.md)
- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/app/present/`](../app/present.md)
- [`src/frontend/app/share/`](../app/share.md)
- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/markdown/`](../components/content/markdown.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../components/ui/snap-view.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/chat/`](../features/chat.md)
- [`src/frontend/features/conversation/`](../features/conversation.md)
- [`src/frontend/features/conversation/composer/`](../features/conversation/composer.md)
- [`src/frontend/features/conversation/preview/`](../features/conversation/preview.md)
- [`src/frontend/features/editor/`](../features/editor.md)
- [`src/frontend/features/editor/architecture/`](../features/editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](../features/editor/canvas.md)
- [`src/frontend/features/editor/canvas/attachments/`](../features/editor/canvas/attachments.md)
- [`src/frontend/features/editor/diff/`](../features/editor/diff.md)
- [`src/frontend/features/editor/pdf/`](../features/editor/pdf.md)
- [`src/frontend/features/factory/`](../features/factory.md)
- [`src/frontend/features/factory/panel/`](../features/factory/panel.md)
- [`src/frontend/features/factory/panel/setup/`](../features/factory/panel/setup.md)
- [`src/frontend/features/latex/`](../features/latex.md)
- [`src/frontend/features/latex/present/`](../features/latex/present.md)
- [`src/frontend/features/memory/`](../features/memory.md)
- [`src/frontend/features/mobile/`](../features/mobile.md)
- [`src/frontend/features/mobile/canvas/`](../features/mobile/canvas.md)
- [`src/frontend/features/mobile/chat/`](../features/mobile/chat.md)
- [`src/frontend/features/mobile/factory/`](../features/mobile/factory.md)
- [`src/frontend/features/mobile/files/`](../features/mobile/files.md)
- [`src/frontend/features/mobile/new/`](../features/mobile/new.md)
- [`src/frontend/features/mobile/sessions/`](../features/mobile/sessions.md)
- [`src/frontend/features/mobile/thread/`](../features/mobile/thread.md)
- [`src/frontend/features/mobile/workbench/`](../features/mobile/workbench.md)
- [`src/frontend/features/navigation/`](../features/navigation.md)
- [`src/frontend/features/notebook/`](../features/notebook.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/pi/factory/`](../features/pi/factory.md)
- [`src/frontend/features/pi/findings/`](../features/pi/findings.md)
- [`src/frontend/features/pi/repo-map/`](../features/pi/repo-map.md)
- [`src/frontend/features/pi/session-page/`](../features/pi/session-page.md)
- [`src/frontend/features/plugins/`](../features/plugins.md)
- [`src/frontend/features/projects/`](../features/projects.md)
- [`src/frontend/features/schedules/`](../features/schedules.md)
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/features/sharing/`](../features/sharing.md)
- [`src/frontend/features/sign-in/`](../features/sign-in.md)
- [`src/frontend/features/store/`](../features/store.md)
- [`src/frontend/features/threads/`](../features/threads.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)
- [`src/frontend/features/zettelkasten/`](../features/zettelkasten.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/perf/`](perf.md)
- [`src/frontend/lib/settings/`](settings.md)
- [`src/frontend/lib/theme/`](theme.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ApiError`](client/http/request.ts.md#interface-ApiError) | class | ×22 | ×30 | A non-2xx answer: its status, and the `code` and `detail` where the backend's refusal names them. | `src/frontend/lib/client/http/request.ts:13-18` |
| [`ApiError`](client/http/request.ts.md#interface-ApiError) | re-export | ×22 | ×30 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/index.ts:9` |
| [`callFactory`](client/api/factory.ts.md#interface-callFactory) | function | ×22 | ×34 | Run a factory action and answer its result unchecked as `T`. | `src/frontend/lib/client/api/factory.ts:16-26` |
| [`callFactory`](client/api/factory.ts.md#interface-callFactory) | re-export | ×22 | ×34 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`LiveThreadState`](client/state/liveThread.ts.md#interface-LiveThreadState) | re-export | ×20 | ×68 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:24` |
| [`LiveThreadState`](client/state/liveThread.ts.md#interface-LiveThreadState) | interface | ×20 | ×68 |  | `src/frontend/lib/client/state/liveThread.ts:26-41` |
| [`liveThread`](client/state/liveThread.ts.md#interface-liveThread) | re-export | ×17 | ×22 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:24` |
| [`liveThread`](client/state/liveThread.ts.md#interface-liveThread) | function | ×17 | ×22 |  | `src/frontend/lib/client/state/liveThread.ts:85-92` |
| [`ThreadItem`](domain/threads.ts.md#interface-ThreadItem) | re-export | ×13 | ×49 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`SessionRow`](client/state/sessionRows.ts.md#interface-SessionRow) | re-export | ×12 | ×54 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`SessionRow`](client/state/sessionRows.ts.md#interface-SessionRow) | interface | ×12 | ×54 | One row of a session list: a thread. | `src/frontend/lib/client/state/sessionRows.ts:24-32` |
| [`fileViewerRawUrl`](client/urls.ts.md#interface-fileViewerRawUrl) | re-export | ×12 | ×15 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`fileViewerRawUrl`](client/urls.ts.md#interface-fileViewerRawUrl) | function | ×12 | ×15 | Direct URL to a file's raw bytes (images, PDFs), usable as an `&lt;img>`/PDF src; a new `version` makes the browser read a… | `src/frontend/lib/client/urls.ts:48-51` |
| [`loadFileViewerText`](client/api/fileroots.ts.md#interface-loadFileViewerText) | function | ×11 | ×19 |  | `src/frontend/lib/client/api/fileroots.ts:80-83` |
| [`loadFileViewerText`](client/api/fileroots.ts.md#interface-loadFileViewerText) | re-export | ×11 | ×19 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`FACTORY_VIEWS`](client/state/factoryViews.ts.md#interface-FACTORY_VIEWS) | re-export | ×7 | ×12 | from src/frontend/lib/client/state/factoryViews.ts | `src/frontend/lib/client/index.ts:22` |
| [`FACTORY_VIEWS`](client/state/factoryViews.ts.md#interface-FACTORY_VIEWS) | constant | ×7 | ×12 |  | `src/frontend/lib/client/state/factoryViews.ts:38-67` |
| [`ModelRef`](domain/threads.ts.md#interface-ModelRef) | re-export | ×7 | ×17 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`TakenBackMessage`](domain/threads.ts.md#interface-TakenBackMessage) | re-export | ×7 | ×8 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadSummary`](domain/threads.ts.md#interface-ThreadSummary) | re-export | ×7 | ×12 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`Transcript`](client/state/threadTypes.ts.md#interface-Transcript) | re-export | ×7 | ×10 | from src/frontend/lib/client/state/threadTypes.ts | `src/frontend/lib/client/index.ts:30` |
| [`Transcript`](client/state/threadTypes.ts.md#interface-Transcript) | interface | ×7 | ×10 |  | `src/frontend/lib/client/state/threadTypes.ts:16-23` |
| [`projectDocumentsResource`](client/state/resources.ts.md#interface-projectDocumentsResource) | re-export | ×7 | ×7 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`projectDocumentsResource`](client/state/resources.ts.md#interface-projectDocumentsResource) | constant | ×7 | ×7 | The files each project lists, by project slug, none for a project that no longer exists. | `src/frontend/lib/client/state/resources.ts:128-136` |
| [`refresh`](client/state/resource.ts.md#interface-refresh) | re-export | ×7 | ×7 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`refresh`](client/state/resource.ts.md#interface-refresh) | function | ×7 | ×7 | Invalidate `resource` and wait for the re-read of a subscribed value. A failed read keeps the value and rejects nothing. | `src/frontend/lib/client/state/resource.ts:208-212` |
| [`sendToThread`](client/api/threads.ts.md#interface-sendToThread) | function | ×7 | ×9 | Send a message; one with a `messageKey` can be sent again with it, in mode `prompt` only, without arriving twice. | `src/frontend/lib/client/api/threads.ts:145-148` |
| [`sendToThread`](client/api/threads.ts.md#interface-sendToThread) | re-export | ×7 | ×9 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`writeRootFile`](client/api/fileroots.ts.md#interface-writeRootFile) | function | ×7 | ×7 | Write a mounted file. | `src/frontend/lib/client/api/fileroots.ts:75-78` |
| [`writeRootFile`](client/api/fileroots.ts.md#interface-writeRootFile) | re-export | ×7 | ×7 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`OutgoingImage`](domain/threads.ts.md#interface-OutgoingImage) | re-export | ×6 | ×10 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`PiRepository`](client/api/pi.ts.md#interface-PiRepository) | type | ×6 | ×21 |  | `src/frontend/lib/client/api/pi.ts:8` |
| [`PiRepository`](client/api/pi.ts.md#interface-PiRepository) | re-export | ×6 | ×21 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`SessionStatus`](client/state/sessionRows.ts.md#interface-SessionStatus) | re-export | ×6 | ×17 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`SessionStatus`](client/state/sessionRows.ts.md#interface-SessionStatus) | interface | ×6 | ×17 | What a row's dot shows. | `src/frontend/lib/client/state/sessionRows.ts:49-66` |
| [`factoryRead`](client/state/factoryReads.ts.md#interface-factoryRead) | re-export | ×6 | ×6 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`factoryRead`](client/state/factoryReads.ts.md#interface-factoryRead) | function | ×6 | ×6 | The shared read of a view's declaration: equal action and params give the same one. | `src/frontend/lib/client/state/factoryReads.ts:178-185` |
| [`fetchBytes`](client/http/bytes.ts.md#interface-fetchBytes) | function | ×6 | ×6 | The bytes behind `url`, absolute (also `blob:` and `data:`) or a backend path from `/api` on. Rejects with `ApiError`… | `src/frontend/lib/client/http/bytes.ts:6-8` |
| [`fetchBytes`](client/http/bytes.ts.md#interface-fetchBytes) | re-export | ×6 | ×6 | from src/frontend/lib/client/http/bytes.ts | `src/frontend/lib/client/index.ts:5` |
| [`onFileMove`](client/state/fileEvents.ts.md#interface-onFileMove) | re-export | ×6 | ×7 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`onFileMove`](client/state/fileEvents.ts.md#interface-onFileMove) | function | ×6 | ×7 | Call `listener` for every file moved on any device. Returns the unsubscribe. | `src/frontend/lib/client/state/fileEvents.ts:23-32` |
| [`projectsResource`](client/state/resources.ts.md#interface-projectsResource) | re-export | ×6 | ×9 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`projectsResource`](client/state/resources.ts.md#interface-projectsResource) | constant | ×6 | ×9 |  | `src/frontend/lib/client/state/resources.ts:122` |
| [`ChatListing`](client/api/chat.ts.md#interface-ChatListing) | type | ×5 | ×16 | A chat of the user, project chats included. | `src/frontend/lib/client/api/chat.ts:93` |
| [`ChatListing`](client/api/chat.ts.md#interface-ChatListing) | re-export | ×5 | ×16 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`ZettelkastenEntry`](client/api/zettelkasten.ts.md#interface-ZettelkastenEntry) | type | ×5 | ×11 | A note as the list shows it; `name` identifies it and is what `[[name]]` links to. | `src/frontend/lib/client/api/zettelkasten.ts:6` |
| [`ZettelkastenEntry`](client/api/zettelkasten.ts.md#interface-ZettelkastenEntry) | re-export | ×5 | ×11 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`briefingsResource`](client/state/threadWorkspace.ts.md#interface-briefingsResource) | re-export | ×5 | ×5 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`briefingsResource`](client/state/threadWorkspace.ts.md#interface-briefingsResource) | constant | ×5 | ×5 | The last report of each thread that has one, by its id. | `src/frontend/lib/client/state/threadWorkspace.ts:97-100` |
| [`canvasEndpoint`](client/api/canvases.ts.md#interface-canvasEndpoint) | function | ×5 | ×5 |  | `src/frontend/lib/client/api/canvases.ts:15-17` |
| [`canvasEndpoint`](client/api/canvases.ts.md#interface-canvasEndpoint) | re-export | ×5 | ×5 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:9` |
| [`configureClient`](client/setup.ts.md#interface-configureClient) | function | ×5 | ×6 |  | `src/frontend/lib/client/setup.ts:41-43` |
| [`threadWorkspaceResource`](client/state/threadWorkspace.ts.md#interface-threadWorkspaceResource) | re-export | ×5 | ×10 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`threadWorkspaceResource`](client/state/threadWorkspace.ts.md#interface-threadWorkspaceResource) | constant | ×5 | ×10 | The workspace and preview of each thread, by its id. A thread without a value is read by itself, held ones share a… | `src/frontend/lib/client/state/threadWorkspace.ts:9-14` |
| [`ConnectionState`](client/streams/connection.ts.md#interface-ConnectionState) | re-export | ×4 | ×6 | from src/frontend/lib/client/streams/connection.ts | `src/frontend/lib/client/index.ts:13` |
| [`ConnectionState`](client/streams/connection.ts.md#interface-ConnectionState) | type | ×4 | ×6 |  | `src/frontend/lib/client/streams/connection.ts:5` |
| [`Json`](domain/threads.ts.md#interface-Json) | re-export | ×4 | ×7 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadImage`](domain/threads.ts.md#interface-ThreadImage) | re-export | ×4 | ×10 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`attachReference`](client/api/references.ts.md#interface-attachReference) | function | ×4 | ×5 | Attach any document as a live reference, which is read again on every send. `path` is an absolute path or a stored… | `src/frontend/lib/client/api/references.ts:20-26` |
| [`attachReference`](client/api/references.ts.md#interface-attachReference) | re-export | ×4 | ×5 | from src/frontend/lib/client/api/references.ts | `src/frontend/lib/client/index.ts:10` |
| [`configureClient`](client/setup.ts.md#interface-configureClient) | re-export | ×4 | ×4 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:3` |
| [`fetchThreadBranches`](client/api/threads.ts.md#interface-fetchThreadBranches) | function | ×4 | ×5 | The branches a new thread in `cwd` can start from; null when it gets no workspace of its own. | `src/frontend/lib/client/api/threads.ts:51-53` |
| [`fetchThreadBranches`](client/api/threads.ts.md#interface-fetchThreadBranches) | re-export | ×4 | ×5 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadChatHistory`](client/api/chat.ts.md#interface-loadChatHistory) | function | ×4 | ×6 |  | `src/frontend/lib/client/api/chat.ts:47-51` |
| [`loadChatHistory`](client/api/chat.ts.md#interface-loadChatHistory) | re-export | ×4 | ×6 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`mediaSource`](client/api/uploads.ts.md#interface-mediaSource) | function | ×4 | ×7 | The source to show an attachment from: the uploaded file while this page has it, else `url`. | `src/frontend/lib/client/api/uploads.ts:56-59` |
| [`mediaSource`](client/api/uploads.ts.md#interface-mediaSource) | re-export | ×4 | ×7 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`modelsResource`](client/state/resources.ts.md#interface-modelsResource) | re-export | ×4 | ×5 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`modelsResource`](client/state/resources.ts.md#interface-modelsResource) | constant | ×4 | ×5 |  | `src/frontend/lib/client/state/resources.ts:71` |
| [`notesResource`](client/state/resources.ts.md#interface-notesResource) | re-export | ×4 | ×5 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`notesResource`](client/state/resources.ts.md#interface-notesResource) | constant | ×4 | ×5 | Canvases and notes outside any project. | `src/frontend/lib/client/state/resources.ts:125` |
| [`rootTreeKey`](client/state/resources.ts.md#interface-rootTreeKey) | re-export | ×4 | ×6 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`rootTreeKey`](client/state/resources.ts.md#interface-rootTreeKey) | constant | ×4 | ×6 | The key of `rootTreeResource`; the same folders in another order are the same key. | `src/frontend/lib/client/state/resources.ts:142-143` |
| [`rootTreeResource`](client/state/resources.ts.md#interface-rootTreeResource) | re-export | ×4 | ×6 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`rootTreeResource`](client/state/resources.ts.md#interface-rootTreeResource) | constant | ×4 | ×6 | The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is… | `src/frontend/lib/client/state/resources.ts:146` |
| [`syncCursorReady`](client/streams/changes.ts.md#interface-syncCursorReady) | re-export | ×4 | ×4 | from src/frontend/lib/client/streams/changes.ts | `src/frontend/lib/client/index.ts:12` |
| [`syncCursorReady`](client/streams/changes.ts.md#interface-syncCursorReady) | function | ×4 | ×4 | Resolves once the change feed delivers every later change. Await it before reading state that change events refresh, or… | `src/frontend/lib/client/streams/changes.ts:97-103` |
| [`uploadFile`](client/api/uploads.ts.md#interface-uploadFile) | function | ×4 | ×5 |  | `src/frontend/lib/client/api/uploads.ts:72-78` |
| [`uploadFile`](client/api/uploads.ts.md#interface-uploadFile) | re-export | ×4 | ×5 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`watchCheckouts`](client/streams/fileWatch.ts.md#interface-watchCheckouts) | re-export | ×4 | ×4 | from src/frontend/lib/client/streams/fileWatch.ts | `src/frontend/lib/client/index.ts:15` |
| [`watchCheckouts`](client/streams/fileWatch.ts.md#interface-watchCheckouts) | function | ×4 | ×4 | Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its… | `src/frontend/lib/client/streams/fileWatch.ts:160-175` |
| [`FindingRef`](client/api/findings.ts.md#interface-FindingRef) | type | ×3 | ×21 |  | `src/frontend/lib/client/api/findings.ts:8` |
| [`FindingRef`](client/api/findings.ts.md#interface-FindingRef) | re-export | ×3 | ×21 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`FindingsPanel`](client/api/findings.ts.md#interface-FindingsPanel) | type | ×3 | ×11 |  | `src/frontend/lib/client/api/findings.ts:6` |
| [`FindingsPanel`](client/api/findings.ts.md#interface-FindingsPanel) | re-export | ×3 | ×11 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`Harness`](domain/threads.ts.md#interface-Harness) | re-export | ×3 | ×5 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`Login`](client/api/logins.ts.md#interface-Login) | type | ×3 | ×7 |  | `src/frontend/lib/client/api/logins.ts:6` |
| [`Login`](client/api/logins.ts.md#interface-Login) | re-export | ×3 | ×7 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`UserSettingsData`](client/api/system.ts.md#interface-UserSettingsData) | type | ×3 | ×24 |  | `src/frontend/lib/client/api/system.ts:83` |
| [`UserSettingsData`](client/api/system.ts.md#interface-UserSettingsData) | re-export | ×3 | ×24 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`agentsResource`](client/state/resources.ts.md#interface-agentsResource) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`agentsResource`](client/state/resources.ts.md#interface-agentsResource) | constant | ×3 | ×3 | The agents a new thread can start with, whose files the owner edits outside the app. | `src/frontend/lib/client/state/resources.ts:77` |
| [`archiveSessionRow`](client/state/sessionRows.ts.md#interface-archiveSessionRow) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`archiveSessionRow`](client/state/sessionRows.ts.md#interface-archiveSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:335-341` |
| [`claudeApiKeysResource`](client/state/resources.ts.md#interface-claudeApiKeysResource) | re-export | ×3 | ×5 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`claudeApiKeysResource`](client/state/resources.ts.md#interface-claudeApiKeysResource) | constant | ×3 | ×5 | The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only. | `src/frontend/lib/client/state/resources.ts:112` |
| [`createDocument`](client/api/documents.ts.md#interface-createDocument) | function | ×3 | ×3 | Store the new document `name`, rejected with 409 when the name is taken. | `src/frontend/lib/client/api/documents.ts:59-61` |
| [`createDocument`](client/api/documents.ts.md#interface-createDocument) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:9` |
| [`interruptThread`](client/api/threads.ts.md#interface-interruptThread) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/threads.ts:158-160` |
| [`interruptThread`](client/api/threads.ts.md#interface-interruptThread) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`markThreadRead`](client/state/sessionRows.ts.md#interface-markThreadRead) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`markThreadRead`](client/state/sessionRows.ts.md#interface-markThreadRead) | function | ×3 | ×3 | Clear the unread mark of `threadId`, e.g. while it is in view. | `src/frontend/lib/client/state/sessionRows.ts:169-174` |
| [`onFileRemoval`](client/state/fileEvents.ts.md#interface-onFileRemoval) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`onFileRemoval`](client/state/fileEvents.ts.md#interface-onFileRemoval) | function | ×3 | ×3 | Call `listener` with every path (a file or a folder) deleted on any device. Returns the unsubscribe. | `src/frontend/lib/client/state/fileEvents.ts:61-70` |
| [`pinSessionRow`](client/state/sessionRows.ts.md#interface-pinSessionRow) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`pinSessionRow`](client/state/sessionRows.ts.md#interface-pinSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:305-320` |
| [`prepareWorkbench`](client/api/workbench.ts.md#interface-prepareWorkbench) | function | ×3 | ×3 | Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back. | `src/frontend/lib/client/api/workbench.ts:13-15` |
| [`prepareWorkbench`](client/api/workbench.ts.md#interface-prepareWorkbench) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`promptsResource`](client/state/resources.ts.md#interface-promptsResource) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`promptsResource`](client/state/resources.ts.md#interface-promptsResource) | constant | ×3 | ×3 | Resolved system prompt per prompt slug. | `src/frontend/lib/client/state/resources.ts:80` |
| [`resourceFamily`](client/state/resource.ts.md#interface-resourceFamily) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`resourceFamily`](client/state/resource.ts.md#interface-resourceFamily) | function | ×3 | ×3 | Share `read`'s result per key, e.g. the reasoning levels of each model. | `src/frontend/lib/client/state/resource.ts:191-205` |
| [`rewriteImages`](client/urls.ts.md#interface-rewriteImages) | re-export | ×3 | ×3 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`rewriteImages`](client/urls.ts.md#interface-rewriteImages) | function | ×3 | ×3 | Point MinerU's relative `images/&lt;name>` markdown refs at the per-user library cache, keyed by the PDF's stem. | `src/frontend/lib/client/urls.ts:38-41` |
| [`saveChat`](client/api/projects.ts.md#interface-saveChat) | function | ×3 | ×3 | Save a chat to `historyFile`, as a tab of project `projectSlug` when it belongs to that one. Resolves to the chat's new… | `src/frontend/lib/client/api/projects.ts:64-72` |
| [`saveChat`](client/api/projects.ts.md#interface-saveChat) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`watchDocumentLists`](client/state/resources.ts.md#interface-watchDocumentLists) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`watchDocumentLists`](client/state/resources.ts.md#interface-watchDocumentLists) | function | ×3 | ×3 | Keep the projects, the document lists, the file mounts and the chat histories current with changes made on any device,… | `src/frontend/lib/client/state/resources.ts:244-310` |
| [`writeBinaryDocument`](client/api/documents.ts.md#interface-writeBinaryDocument) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/documents.ts:74-77` |
| [`writeBinaryDocument`](client/api/documents.ts.md#interface-writeBinaryDocument) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:9` |
| [`ApiCredit`](client/api/system.ts.md#interface-ApiCredit) | type | ×2 | ×5 |  | `src/frontend/lib/client/api/system.ts:37` |
| [`ApiCredit`](client/api/system.ts.md#interface-ApiCredit) | re-export | ×2 | ×5 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`BrowserPage`](client/streams/threadBrowser.ts.md#interface-BrowserPage) | re-export | ×2 | ×3 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserPage`](client/streams/threadBrowser.ts.md#interface-BrowserPage) | interface | ×2 | ×3 | A page the agent has open in its browser; the stream shows the active one. | `src/frontend/lib/client/streams/threadBrowser.ts:32-37` |
| [`BrowserStatus`](client/streams/threadBrowser.ts.md#interface-BrowserStatus) | re-export | ×2 | ×4 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserStatus`](client/streams/threadBrowser.ts.md#interface-BrowserStatus) | interface | ×2 | ×4 | Whether a browser runs and who controls it. | `src/frontend/lib/client/streams/threadBrowser.ts:11-21` |
| [`CanvasEndpoint`](client/api/canvases.ts.md#interface-CanvasEndpoint) | type | ×2 | ×5 | The encoded API path of one canvas, as its owner or a share link reaches it. | `src/frontend/lib/client/api/canvases.ts:13` |
| [`CanvasEndpoint`](client/api/canvases.ts.md#interface-CanvasEndpoint) | re-export | ×2 | ×5 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:9` |
| [`FactoryTopic`](client/streams/factoryChanges.ts.md#interface-FactoryTopic) | re-export | ×2 | ×3 | from src/frontend/lib/client/streams/factoryChanges.ts | `src/frontend/lib/client/index.ts:14` |
| [`FactoryTopic`](client/streams/factoryChanges.ts.md#interface-FactoryTopic) | type | ×2 | ×3 | What a notice says changed; a wave goes by the first 8 characters of its id, a task and a session by the whole id. | `src/frontend/lib/client/streams/factoryChanges.ts:12-20` |
| [`FindingHead`](client/api/findings.ts.md#interface-FindingHead) | type | ×2 | ×17 |  | `src/frontend/lib/client/api/findings.ts:9` |
| [`FindingHead`](client/api/findings.ts.md#interface-FindingHead) | re-export | ×2 | ×17 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`HostChoice`](client/api/system.ts.md#interface-HostChoice) | type | ×2 | ×3 |  | `src/frontend/lib/client/api/system.ts:115` |
| [`HostChoice`](client/api/system.ts.md#interface-HostChoice) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`IDLE_SESSION_STATUS`](client/state/sessionRows.ts.md#interface-IDLE_SESSION_STATUS) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`IDLE_SESSION_STATUS`](client/state/sessionRows.ts.md#interface-IDLE_SESSION_STATUS) | constant | ×2 | ×2 |  | `src/frontend/lib/client/state/sessionRows.ts:68` |
| [`LoginMethod`](client/api/logins.ts.md#interface-LoginMethod) | type | ×2 | ×4 |  | `src/frontend/lib/client/api/logins.ts:7` |
| [`LoginMethod`](client/api/logins.ts.md#interface-LoginMethod) | re-export | ×2 | ×4 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`MachineStatus`](client/api/system.ts.md#interface-MachineStatus) | type | ×2 | ×4 |  | `src/frontend/lib/client/api/system.ts:114` |
| [`MachineStatus`](client/api/system.ts.md#interface-MachineStatus) | re-export | ×2 | ×4 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`NOTICE_REST_MS`](client/streams/pacedRuns.ts.md#interface-NOTICE_REST_MS) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/pacedRuns.ts | `src/frontend/lib/client/index.ts:16` |
| [`NOTICE_REST_MS`](client/streams/pacedRuns.ts.md#interface-NOTICE_REST_MS) | constant | ×2 | ×2 | The rest between two reads of factory state: each takes seconds and starts a process on the host. | `src/frontend/lib/client/streams/pacedRuns.ts:4` |
| [`OpenedWorkbenchChat`](client/api/workbench.ts.md#interface-OpenedWorkbenchChat) | interface | ×2 | ×9 | An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute… | `src/frontend/lib/client/api/workbench.ts:59-66` |
| [`OpenedWorkbenchChat`](client/api/workbench.ts.md#interface-OpenedWorkbenchChat) | re-export | ×2 | ×9 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`PacedRuns`](client/streams/pacedRuns.ts.md#interface-PacedRuns) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/pacedRuns.ts | `src/frontend/lib/client/index.ts:16` |
| [`PacedRuns`](client/streams/pacedRuns.ts.md#interface-PacedRuns) | interface | ×2 | ×2 |  | `src/frontend/lib/client/streams/pacedRuns.ts:6-13` |
| [`PageRecord`](client/api/perf.ts.md#interface-PageRecord) | interface | ×2 | ×4 | One measurement: numbers are finite and not negative, `bytes` and `count` whole, `count` at least 1; what is unknown is… | `src/frontend/lib/client/api/perf.ts:8-18` |
| [`PageRecord`](client/api/perf.ts.md#interface-PageRecord) | re-export | ×2 | ×4 | from src/frontend/lib/client/api/perf.ts | `src/frontend/lib/client/index.ts:9` |
| [`PendingMessage`](domain/threads.ts.md#interface-PendingMessage) | re-export | ×2 | ×5 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`PiFileScope`](client/api/pi.ts.md#interface-PiFileScope) | type | ×2 | ×4 | Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder. | `src/frontend/lib/client/api/pi.ts:11` |
| [`PiFileScope`](client/api/pi.ts.md#interface-PiFileScope) | re-export | ×2 | ×4 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`Resource`](client/state/resource.ts.md#interface-Resource) | re-export | ×2 | ×8 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`Resource`](client/state/resource.ts.md#interface-Resource) | interface | ×2 | ×8 | One backend value shared by every subscriber. | `src/frontend/lib/client/state/resource.ts:4-19` |
| [`SendMode`](domain/threads.ts.md#interface-SendMode) | re-export | ×2 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`SignInFlow`](client/api/logins.ts.md#interface-SignInFlow) | type | ×2 | ×6 |  | `src/frontend/lib/client/api/logins.ts:8` |
| [`SignInFlow`](client/api/logins.ts.md#interface-SignInFlow) | re-export | ×2 | ×6 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`StoreItem`](client/api/library.ts.md#interface-StoreItem) | type | ×2 | ×7 |  | `src/frontend/lib/client/api/library.ts:6` |
| [`StoreItem`](client/api/library.ts.md#interface-StoreItem) | re-export | ×2 | ×7 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`StoreItemDetail`](client/api/library.ts.md#interface-StoreItemDetail) | type | ×2 | ×2 |  | `src/frontend/lib/client/api/library.ts:7` |
| [`StoreItemDetail`](client/api/library.ts.md#interface-StoreItemDetail) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`WorkspaceJob`](client/state/sessionRows.ts.md#interface-WorkspaceJob) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`WorkspaceJob`](client/state/sessionRows.ts.md#interface-WorkspaceJob) | type | ×2 | ×2 | The review or merge of a session's work that runs, or is due, without its agent. | `src/frontend/lib/client/state/sessionRows.ts:40` |
| [`addFileRoot`](client/api/fileroots.ts.md#interface-addFileRoot) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/fileroots.ts:46-48` |
| [`addFileRoot`](client/api/fileroots.ts.md#interface-addFileRoot) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`allDocumentsResource`](client/state/resources.ts.md#interface-allDocumentsResource) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`allDocumentsResource`](client/state/resources.ts.md#interface-allDocumentsResource) | constant | ×2 | ×2 | Every document any project references, the document picker's global list. | `src/frontend/lib/client/state/resources.ts:139` |
| [`announceFileChange`](client/state/fileEvents.ts.md#interface-announceFileChange) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`announceFileChange`](client/state/fileEvents.ts.md#interface-announceFileChange) | function | ×2 | ×2 | Tell every `onFileChange` listener that the file at `path` changed on disk or by this device, whose own change events… | `src/frontend/lib/client/state/fileEvents.ts:35-37` |
| [`apiRoot`](client/urls.ts.md#interface-apiRoot) | re-export | ×2 | ×2 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`apiRoot`](client/urls.ts.md#interface-apiRoot) | function | ×2 | ×2 | What the backend's root-relative paths (`/api/assets/...`) resolve against: its origin, plus the prefix a proxy serves… | `src/frontend/lib/client/urls.ts:25-27` |
| [`applyArchitectureOperations`](client/api/architecture.ts.md#interface-applyArchitectureOperations) | function | ×2 | ×3 | Apply `ops` to the current model; rejects with ApiError 400 and a reason when one no longer fits it. `file` is where… | `src/frontend/lib/client/api/architecture.ts:22-24` |
| [`applyArchitectureOperations`](client/api/architecture.ts.md#interface-applyArchitectureOperations) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:9` |
| [`architectureResource`](client/state/resources.ts.md#interface-architectureResource) | re-export | ×2 | ×7 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`architectureResource`](client/state/resources.ts.md#interface-architectureResource) | constant | ×2 | ×7 | A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives. | `src/frontend/lib/client/state/resources.ts:161-164` |
| [`cascadeDelete`](client/api/chat.ts.md#interface-cascadeDelete) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/chat.ts:87-90` |
| [`cascadeDelete`](client/api/chat.ts.md#interface-cascadeDelete) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`claudeAccountsResource`](client/state/resources.ts.md#interface-claudeAccountsResource) | re-export | ×2 | ×4 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`claudeAccountsResource`](client/state/resources.ts.md#interface-claudeAccountsResource) | constant | ×2 | ×4 | The Claude subscriptions Pi can use; a switch on another host shows with the next read. | `src/frontend/lib/client/state/resources.ts:109` |
| [`createThread`](client/state/threadLists.ts.md#interface-createThread) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/threadLists.ts | `src/frontend/lib/client/index.ts:29` |
| [`createThread`](client/state/threadLists.ts.md#interface-createThread) | function | ×2 | ×2 | Start a thread, registered to the current user. | `src/frontend/lib/client/state/threadLists.ts:11-15` |
| [`currentConnectionPool`](client/http/request.ts.md#interface-currentConnectionPool) | function | ×2 | ×2 |  | `src/frontend/lib/client/http/request.ts:45-47` |
| [`currentConnectionPool`](client/http/request.ts.md#interface-currentConnectionPool) | re-export | ×2 | ×2 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/index.ts:9` |
| [`currentReadMarks`](client/state/sessionRows.ts.md#interface-currentReadMarks) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`currentReadMarks`](client/state/sessionRows.ts.md#interface-currentReadMarks) | function | ×2 | ×3 | Per thread id the `updatedAt` the user last read; the same object until the marks change. | `src/frontend/lib/client/state/sessionRows.ts:146-149` |
| [`deleteDocument`](client/state/documentChanges.ts.md#interface-deleteDocument) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:20` |
| [`deleteDocument`](client/state/documentChanges.ts.md#interface-deleteDocument) | function | ×2 | ×2 | Delete `path` from project `scope` (the loose notes for ""). | `src/frontend/lib/client/state/documentChanges.ts:9-12` |
| [`deleteSessionRow`](client/state/sessionRows.ts.md#interface-deleteSessionRow) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`deleteSessionRow`](client/state/sessionRows.ts.md#interface-deleteSessionRow) | function | ×2 | ×2 |  | `src/frontend/lib/client/state/sessionRows.ts:343-347` |
| [`deleteThread`](client/api/threads.ts.md#interface-deleteThread) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/threads.ts:178-180` |
| [`deleteThread`](client/api/threads.ts.md#interface-deleteThread) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchLegacySessionItems`](client/api/threads.ts.md#interface-fetchLegacySessionItems) | function | ×2 | ×3 | The whole transcript of a Pi or OMP session file that is not a thread. `held`, the items of an earlier read, saves… | `src/frontend/lib/client/api/threads.ts:126-135` |
| [`fetchLegacySessionItems`](client/api/threads.ts.md#interface-fetchLegacySessionItems) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPiRepositories`](client/api/pi.ts.md#interface-fetchPiRepositories) | function | ×2 | ×2 | Git checkouts directly under `~/git` a Pi session may start in. | `src/frontend/lib/client/api/pi.ts:14-16` |
| [`fetchPiRepositories`](client/api/pi.ts.md#interface-fetchPiRepositories) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchRootDiffFiles`](client/api/git.ts.md#interface-fetchRootDiffFiles) | function | ×2 | ×2 | Files of the git working tree at a mounted root that differ from HEAD. | `src/frontend/lib/client/api/git.ts:33-35` |
| [`fetchRootDiffFiles`](client/api/git.ts.md#interface-fetchRootDiffFiles) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadCommands`](client/api/threads.ts.md#interface-fetchThreadCommands) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:182-185` |
| [`fetchThreadCommands`](client/api/threads.ts.md#interface-fetchThreadCommands) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadDefaults`](client/api/threads.ts.md#interface-fetchThreadDefaults) | function | ×2 | ×2 | The harness, model and thinking a new coding thread in `cwd`, with `agent` if given, starts on when created without a… | `src/frontend/lib/client/api/threads.ts:41-43` |
| [`fetchThreadDefaults`](client/api/threads.ts.md#interface-fetchThreadDefaults) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fileRootsEnabledResource`](client/state/resources.ts.md#interface-fileRootsEnabledResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`fileRootsEnabledResource`](client/state/resources.ts.md#interface-fileRootsEnabledResource) | constant | ×2 | ×3 | Whether any file root is mounted. | `src/frontend/lib/client/state/resources.ts:89` |
| [`findSynctexSource`](client/api/latex.ts.md#interface-findSynctexSource) | function | ×2 | ×2 | The source spot of a double-click in the PDF built from *root*. Rejects with ApiError 404 when there is none, 503… | `src/frontend/lib/client/api/latex.ts:20-23` |
| [`findSynctexSource`](client/api/latex.ts.md#interface-findSynctexSource) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`getApiBase`](client/setup.ts.md#interface-getApiBase) | re-export | ×2 | ×2 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:3` |
| [`getApiBase`](client/setup.ts.md#interface-getApiBase) | function | ×2 | ×2 |  | `src/frontend/lib/client/setup.ts:51-53` |
| [`harnessesResource`](client/state/threadLists.ts.md#interface-harnessesResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/threadLists.ts | `src/frontend/lib/client/index.ts:29` |
| [`harnessesResource`](client/state/threadLists.ts.md#interface-harnessesResource) | constant | ×2 | ×3 | Every harness and its models: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/lib/client/state/threadLists.ts:8` |
| [`hostKey`](client/api/system.ts.md#interface-hostKey) | constant | ×2 | ×5 | Tells hosts of one name apart. | `src/frontend/lib/client/api/system.ts:118` |
| [`hostKey`](client/api/system.ts.md#interface-hostKey) | re-export | ×2 | ×5 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`hostsResource`](client/state/resources.ts.md#interface-hostsResource) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`hostsResource`](client/state/resources.ts.md#interface-hostsResource) | constant | ×2 | ×2 | The hosts of the network; each read asks them again whether they answer. | `src/frontend/lib/client/state/resources.ts:120` |
| [`leaveConnectionPool`](client/http/request.ts.md#interface-leaveConnectionPool) | function | ×2 | ×2 | Send later requests over a fresh connection. Does nothing when `pool` was left already. | `src/frontend/lib/client/http/request.ts:50-52` |
| [`leaveConnectionPool`](client/http/request.ts.md#interface-leaveConnectionPool) | re-export | ×2 | ×2 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/index.ts:9` |
| [`listAllChats`](client/api/chat.ts.md#interface-listAllChats) | function | ×2 | ×2 | Every chat of the user, newest first. | `src/frontend/lib/client/api/chat.ts:102-105` |
| [`listAllChats`](client/api/chat.ts.md#interface-listAllChats) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`listRootFiles`](client/api/fileroots.ts.md#interface-listRootFiles) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/fileroots.ts:10-12` |
| [`listRootFiles`](client/api/fileroots.ts.md#interface-listRootFiles) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadCanvasSnapshot`](client/api/canvases.ts.md#interface-loadCanvasSnapshot) | function | ×2 | ×2 | The canvas and its `revision`, from which the change stream can go on without a gap. | `src/frontend/lib/client/api/canvases.ts:41-46` |
| [`loadCanvasSnapshot`](client/api/canvases.ts.md#interface-loadCanvasSnapshot) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadTexProject`](client/api/latex.ts.md#interface-loadTexProject) | function | ×2 | ×2 | The LaTeX project the file at absolute *path* belongs to. | `src/frontend/lib/client/api/latex.ts:11-13` |
| [`loadTexProject`](client/api/latex.ts.md#interface-loadTexProject) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`markWorkbenchChatInformed`](client/api/workbench.ts.md#interface-markWorkbenchChatInformed) | function | ×2 | ×2 | Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link. | `src/frontend/lib/client/api/workbench.ts:96-99` |
| [`markWorkbenchChatInformed`](client/api/workbench.ts.md#interface-markWorkbenchChatInformed) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`markZettelkastenNoteRead`](client/api/zettelkasten.ts.md#interface-markZettelkastenNoteRead) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/zettelkasten.ts:19-21` |
| [`markZettelkastenNoteRead`](client/api/zettelkasten.ts.md#interface-markZettelkastenNoteRead) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`observeFactoryChanges`](client/streams/factoryChanges.ts.md#interface-observeFactoryChanges) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/factoryChanges.ts | `src/frontend/lib/client/index.ts:14` |
| [`observeFactoryChanges`](client/streams/factoryChanges.ts.md#interface-observeFactoryChanges) | function | ×2 | ×2 | Run `listener` after each change notice, with `topics` only after those that may concern one of them, and after a… | `src/frontend/lib/client/streams/factoryChanges.ts:49-62` |
| [`observeThreadSocket`](client/streams/threadSocket.ts.md#interface-observeThreadSocket) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/threadSocket.ts | `src/frontend/lib/client/index.ts:19` |
| [`observeThreadSocket`](client/streams/threadSocket.ts.md#interface-observeThreadSocket) | function | ×2 | ×2 | Hear of changes in any thread while a thread is watched, with `hold` also otherwise. Returns the unobserve. | `src/frontend/lib/client/streams/threadSocket.ts:214-224` |
| [`onResourcesReset`](client/state/resource.ts.md#interface-onResourcesReset) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`onResourcesReset`](client/state/resource.ts.md#interface-onResourcesReset) | function | ×2 | ×2 | Run `forget` with every `resetResources`, for state kept beside a resource. | `src/frontend/lib/client/state/resource.ts:228-230` |
| [`pacedRuns`](client/streams/pacedRuns.ts.md#interface-pacedRuns) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/pacedRuns.ts | `src/frontend/lib/client/index.ts:16` |
| [`pacedRuns`](client/streams/pacedRuns.ts.md#interface-pacedRuns) | function | ×2 | ×2 | `run` with at least `restMs` between the end of a run and the next one. A run that answers undefined did nothing and… | `src/frontend/lib/client/streams/pacedRuns.ts:16-58` |
| [`parseFiles`](client/api/uploads.ts.md#interface-parseFiles) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/uploads.ts:87-91` |
| [`parseFiles`](client/api/uploads.ts.md#interface-parseFiles) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`piCatalogResource`](client/state/resources.ts.md#interface-piCatalogResource) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`piCatalogResource`](client/state/resources.ts.md#interface-piCatalogResource) | constant | ×2 | ×2 | Models the Pi gateway serves, with each one's context window and thinking ladder. | `src/frontend/lib/client/state/resources.ts:74` |
| [`postSideQuestion`](client/api/threads.ts.md#interface-postSideQuestion) | function | ×2 | ×2 | A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. | `src/frontend/lib/client/api/threads.ts:245-247` |
| [`postSideQuestion`](client/api/threads.ts.md#interface-postSideQuestion) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`readThreadWorkspaceDiff`](client/api/threadWorkspace.ts.md#interface-readThreadWorkspaceDiff) | function | ×2 | ×2 | The workspace's code changes, uncommitted ones included, against where its branch left the target or the thread started. | `src/frontend/lib/client/api/threadWorkspace.ts:80-82` |
| [`readThreadWorkspaceDiff`](client/api/threadWorkspace.ts.md#interface-readThreadWorkspaceDiff) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`refreshProviderUsage`](client/state/resources.ts.md#interface-refreshProviderUsage) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`refreshProviderUsage`](client/state/resources.ts.md#interface-refreshProviderUsage) | function | ×2 | ×3 | Read usage past the server's cache into `providerUsageResource`. | `src/frontend/lib/client/state/resources.ts:115-117` |
| [`refreshRootTree`](client/state/resources.ts.md#interface-refreshRootTree) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`refreshRootTree`](client/state/resources.ts.md#interface-refreshRootTree) | function | ×2 | ×3 | Read the file mount tree again, after this device mounted, unmounted or changed files on disk. | `src/frontend/lib/client/state/resources.ts:192-194` |
| [`renameDocument`](client/state/documentChanges.ts.md#interface-renameDocument) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:20` |
| [`renameDocument`](client/state/documentChanges.ts.md#interface-renameDocument) | function | ×2 | ×2 | Rename `path` of project `scope` (a note when empty) and resolve with the renamed document. | `src/frontend/lib/client/state/documentChanges.ts:15-25` |
| [`reportWidgetError`](client/api/threads.ts.md#interface-reportWidgetError) | function | ×2 | ×2 | Hand a script error of a shown widget to the thread's agent with the next message. | `src/frontend/lib/client/api/threads.ts:326-329` |
| [`reportWidgetError`](client/api/threads.ts.md#interface-reportWidgetError) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`retryThreadWorkspace`](client/api/threadWorkspace.ts.md#interface-retryThreadWorkspace) | function | ×2 | ×2 | Merge the workspace again after a failed merge, checks included. | `src/frontend/lib/client/api/threadWorkspace.ts:55-57` |
| [`retryThreadWorkspace`](client/api/threadWorkspace.ts.md#interface-retryThreadWorkspace) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`revalidateMounts`](client/state/resources.ts.md#interface-revalidateMounts) | re-export | ×2 | ×4 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`revalidateMounts`](client/state/resources.ts.md#interface-revalidateMounts) | function | ×2 | ×4 | Read every loaded mount tree and every mount's loaded worktrees again. | `src/frontend/lib/client/state/resources.ts:215-217` |
| [`runThreadCommand`](client/api/threads.ts.md#interface-runThreadCommand) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:192-194` |
| [`runThreadCommand`](client/api/threads.ts.md#interface-runThreadCommand) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`searchChats`](client/api/chat.ts.md#interface-searchChats) | function | ×2 | ×2 | Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats. | `src/frontend/lib/client/api/chat.ts:108-111` |
| [`searchChats`](client/api/chat.ts.md#interface-searchChats) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`searchSessionThreads`](client/state/sessionRows.ts.md#interface-searchSessionThreads) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`searchSessionThreads`](client/state/sessionRows.ts.md#interface-searchSessionThreads) | function | ×2 | ×2 | Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it. | `src/frontend/lib/client/state/sessionRows.ts:363-366` |
| [`sessionRowsResource`](client/state/sessionRows.ts.md#interface-sessionRowsResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`sessionRowsResource`](client/state/sessionRows.ts.md#interface-sessionRowsResource) | constant | ×2 | ×3 | The rows of every session, newest first. A change re-reads the changed threads only. | `src/frontend/lib/client/state/sessionRows.ts:233` |
| [`sessionStatus`](client/state/sessionRows.ts.md#interface-sessionStatus) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`sessionStatus`](client/state/sessionRows.ts.md#interface-sessionStatus) | function | ×2 | ×3 | The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change. | `src/frontend/lib/client/state/sessionRows.ts:115-126` |
| [`subagentThreadsResource`](client/state/threadWorkspace.ts.md#interface-subagentThreadsResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`subagentThreadsResource`](client/state/threadWorkspace.ts.md#interface-subagentThreadsResource) | constant | ×2 | ×3 | The ids of the threads whose subagents still work. | `src/frontend/lib/client/state/threadWorkspace.ts:79-82` |
| [`subscribeFactoryReads`](client/state/factoryReads.ts.md#interface-subscribeFactoryReads) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`subscribeFactoryReads`](client/state/factoryReads.ts.md#interface-subscribeFactoryReads) | function | ×2 | ×3 | Run `listener` when the value or failure of any factory read changed. | `src/frontend/lib/client/state/factoryReads.ts:199-202` |
| [`subscribeToCanvasMutationBatches`](client/streams/canvas.ts.md#interface-subscribeToCanvasMutationBatches) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/canvas.ts | `src/frontend/lib/client/index.ts:11` |
| [`subscribeToCanvasMutationBatches`](client/streams/canvas.ts.md#interface-subscribeToCanvasMutationBatches) | function | ×2 | ×2 | Receive every batch of a canvas after `sinceRevision` (the snapshot's revision) once and in order. Returns the… | `src/frontend/lib/client/streams/canvas.ts:113-142` |
| [`threadWidgetPageUrl`](client/urls.ts.md#interface-threadWidgetPageUrl) | re-export | ×2 | ×2 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`threadWidgetPageUrl`](client/urls.ts.md#interface-threadWidgetPageUrl) | function | ×2 | ×2 | A widget of a thread as a page of its own, in a sandbox without access to the app. | `src/frontend/lib/client/urls.ts:54-56` |
| [`unmergedThreadsResource`](client/state/threadWorkspace.ts.md#interface-unmergedThreadsResource) | re-export | ×2 | ×4 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`unmergedThreadsResource`](client/state/threadWorkspace.ts.md#interface-unmergedThreadsResource) | constant | ×2 | ×4 | The ids of the threads whose workspace holds work not merged yet, also once its worktree was released. | `src/frontend/lib/client/state/threadWorkspace.ts:73-76` |
| [`uploadFactoryImage`](client/api/factory.ts.md#interface-uploadFactoryImage) | function | ×2 | ×2 | Store an image for a task's request or message on the host, resolves to its absolute path. | `src/frontend/lib/client/api/factory.ts:54-57` |
| [`uploadFactoryImage`](client/api/factory.ts.md#interface-uploadFactoryImage) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`writeArchitectureSource`](client/api/architecture.ts.md#interface-writeArchitectureSource) | function | ×2 | ×2 | Replaces `path` with `content`; rejected unless the model then parses without errors. | `src/frontend/lib/client/api/architecture.ts:32-35` |
| [`writeArchitectureSource`](client/api/architecture.ts.md#interface-writeArchitectureSource) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:9` |
| [`zettelkastenNote`](client/api/zettelkasten.ts.md#interface-zettelkastenNote) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/zettelkasten.ts:15-17` |
| [`zettelkastenNote`](client/api/zettelkasten.ts.md#interface-zettelkastenNote) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`BrowserConnection`](client/streams/threadBrowser.ts.md#interface-BrowserConnection) | re-export | ×1 | ×3 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserConnection`](client/streams/threadBrowser.ts.md#interface-BrowserConnection) | interface | ×1 | ×3 |  | `src/frontend/lib/client/streams/threadBrowser.ts:58-62` |
| [`BrowserFrame`](client/streams/threadBrowser.ts.md#interface-BrowserFrame) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserFrame`](client/streams/threadBrowser.ts.md#interface-BrowserFrame) | interface | ×1 | ×1 | One screencast frame: a base64 JPEG of the page at its device size in CSS pixels. | `src/frontend/lib/client/streams/threadBrowser.ts:24-29` |
| [`BrowserInput`](client/streams/threadBrowser.ts.md#interface-BrowserInput) | re-export | ×1 | ×2 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserInput`](client/streams/threadBrowser.ts.md#interface-BrowserInput) | type | ×1 | ×2 | Owner input in page coordinates. | `src/frontend/lib/client/streams/threadBrowser.ts:48-53` |
| [`BrowserPageCopy`](client/streams/threadBrowser.ts.md#interface-BrowserPageCopy) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserPageCopy`](client/streams/threadBrowser.ts.md#interface-BrowserPageCopy) | interface | ×1 | ×1 | The shown page's address and `sessionStorage`: what a copy of it in another browser starts from. | `src/frontend/lib/client/streams/threadBrowser.ts:40-43` |
| [`Capability`](domain/threads.ts.md#interface-Capability) | re-export | ×1 | ×3 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ChatSearchHit`](client/api/chat.ts.md#interface-ChatSearchHit) | type | ×1 | ×1 | A chat holding the query, with its first matches. | `src/frontend/lib/client/api/chat.ts:99` |
| [`ChatSearchHit`](client/api/chat.ts.md#interface-ChatSearchHit) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`ChatSearchMatch`](client/api/chat.ts.md#interface-ChatSearchMatch) | type | ×1 | ×1 | One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text. | `src/frontend/lib/client/api/chat.ts:96` |
| [`ChatSearchMatch`](client/api/chat.ts.md#interface-ChatSearchMatch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`ClientPlatform`](client/setup.ts.md#interface-ClientPlatform) | re-export | ×1 | ×1 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:3` |
| [`ClientPlatform`](client/setup.ts.md#interface-ClientPlatform) | interface | ×1 | ×1 |  | `src/frontend/lib/client/setup.ts:11-33` |
| [`ContextBreakdown`](domain/threads.ts.md#interface-ContextBreakdown) | re-export | ×1 | ×5 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ContextUsage`](domain/threads.ts.md#interface-ContextUsage) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`Dialog`](client/state/threadTypes.ts.md#interface-Dialog) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadTypes.ts | `src/frontend/lib/client/index.ts:30` |
| [`Dialog`](client/state/threadTypes.ts.md#interface-Dialog) | type | ×1 | ×1 | An open request for the user's answer: an extension dialog (select, confirm, input). | `src/frontend/lib/client/state/threadTypes.ts:14` |
| [`Explanation`](client/api/findings.ts.md#interface-Explanation) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:11` |
| [`Explanation`](client/api/findings.ts.md#interface-Explanation) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`FactoryReadAction`](client/state/factoryReads.ts.md#interface-FactoryReadAction) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`FactoryReadAction`](client/state/factoryReads.ts.md#interface-FactoryReadAction) | type | ×1 | ×1 |  | `src/frontend/lib/client/state/factoryReads.ts:16` |
| [`FactoryReadAnswers`](client/state/factoryReads.ts.md#interface-FactoryReadAnswers) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`FactoryReadAnswers`](client/state/factoryReads.ts.md#interface-FactoryReadAnswers) | type | ×1 | ×2 | The factory reads views share, by action, with the answer each gives. | `src/frontend/lib/client/state/factoryReads.ts:14` |
| [`FactoryViewRead`](client/state/factoryViews.ts.md#interface-FactoryViewRead) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryViews.ts | `src/frontend/lib/client/index.ts:22` |
| [`FactoryViewRead`](client/state/factoryViews.ts.md#interface-FactoryViewRead) | interface | ×1 | ×1 | One read a view declares in `FACTORY_VIEWS`. | `src/frontend/lib/client/state/factoryViews.ts:20-27` |
| [`FactoryWork`](client/state/sessionRows.ts.md#interface-FactoryWork) | re-export | ×1 | ×7 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`FactoryWork`](client/state/sessionRows.ts.md#interface-FactoryWork) | interface | ×1 | ×7 | What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one. | `src/frontend/lib/client/state/sessionRows.ts:43-46` |
| [`FileMove`](client/state/fileEvents.ts.md#interface-FileMove) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`FileMove`](client/state/fileEvents.ts.md#interface-FileMove) | interface | ×1 | ×1 | A file that changed its path: `from` and `to` are absolute paths. | `src/frontend/lib/client/state/fileEvents.ts:5-8` |
| [`FindingDetails`](client/api/findings.ts.md#interface-FindingDetails) | type | ×1 | ×3 |  | `src/frontend/lib/client/api/findings.ts:10` |
| [`FindingDetails`](client/api/findings.ts.md#interface-FindingDetails) | re-export | ×1 | ×3 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`LegacySessionItems`](client/api/threads.ts.md#interface-LegacySessionItems) | interface | ×1 | ×2 |  | `src/frontend/lib/client/api/threads.ts:99-103` |
| [`LegacySessionItems`](client/api/threads.ts.md#interface-LegacySessionItems) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`LiveNotice`](client/state/liveThread.ts.md#interface-LiveNotice) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:24` |
| [`LiveNotice`](client/state/liveThread.ts.md#interface-LiveNotice) | interface | ×1 | ×1 | A notice shown live, as a toast: from the harness or a tool server. | `src/frontend/lib/client/state/liveThread.ts:19-24` |
| [`LiveThread`](client/state/liveThread.ts.md#interface-LiveThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:24` |
| [`LiveThread`](client/state/liveThread.ts.md#interface-LiveThread) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/liveThread.ts:43-53` |
| [`Machine`](client/api/system.ts.md#interface-Machine) | type | ×1 | ×12 |  | `src/frontend/lib/client/api/system.ts:113` |
| [`Machine`](client/api/system.ts.md#interface-Machine) | re-export | ×1 | ×12 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`MouseButton`](client/streams/threadBrowser.ts.md#interface-MouseButton) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`MouseButton`](client/streams/threadBrowser.ts.md#interface-MouseButton) | type | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:45` |
| [`NestedToolCall`](domain/threads.ts.md#interface-NestedToolCall) | re-export | ×1 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`NoticeAction`](domain/threads.ts.md#interface-NoticeAction) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`PanelSection`](client/api/findings.ts.md#interface-PanelSection) | type | ×1 | ×1 | A collapsed section, filled only when asked for. | `src/frontend/lib/client/api/findings.ts:15` |
| [`PanelSection`](client/api/findings.ts.md#interface-PanelSection) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`PluginEntry`](client/api/plugins.ts.md#interface-PluginEntry) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/plugins.ts:5` |
| [`PluginEntry`](client/api/plugins.ts.md#interface-PluginEntry) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/plugins.ts | `src/frontend/lib/client/index.ts:9` |
| [`PreparedWorkbench`](client/api/workbench.ts.md#interface-PreparedWorkbench) | interface | ×1 | ×2 |  | `src/frontend/lib/client/api/workbench.ts:7-10` |
| [`PreparedWorkbench`](client/api/workbench.ts.md#interface-PreparedWorkbench) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`RemoveTurnOptions`](client/api/threads.ts.md#interface-RemoveTurnOptions) | interface | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:201-204` |
| [`RemoveTurnOptions`](client/api/threads.ts.md#interface-RemoveTurnOptions) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`ResourceFamily`](client/state/resource.ts.md#interface-ResourceFamily) | re-export | ×1 | ×5 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`ResourceFamily`](client/state/resource.ts.md#interface-ResourceFamily) | interface | ×1 | ×5 | One resource per key, created on first use. | `src/frontend/lib/client/state/resource.ts:184-188` |
| [`SESSION_WAVE_PARTS`](client/state/factoryViews.ts.md#interface-SESSION_WAVE_PARTS) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryViews.ts | `src/frontend/lib/client/index.ts:22` |
| [`SESSION_WAVE_PARTS`](client/state/factoryViews.ts.md#interface-SESSION_WAVE_PARTS) | constant | ×1 | ×1 | The parts of `waves.list` a session's readers show. | `src/frontend/lib/client/state/factoryViews.ts:15` |
| [`SessionNode`](client/state/sessionRows.ts.md#interface-SessionNode) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`SessionNode`](client/state/sessionRows.ts.md#interface-SessionNode) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:34-37` |
| [`ShareAccess`](client/api/shareLinks.ts.md#interface-ShareAccess) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:9` |
| [`ShareAccess`](client/api/shareLinks.ts.md#interface-ShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`ShareTarget`](client/api/shareLinks.ts.md#interface-ShareTarget) | type | ×1 | ×2 | One shareable resource of the owner: a document key or an asset path. | `src/frontend/lib/client/api/shareLinks.ts:12` |
| [`ShareTarget`](client/api/shareLinks.ts.md#interface-ShareTarget) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`SharedResource`](client/api/shareLinks.ts.md#interface-SharedResource) | type | ×1 | ×1 | What a link opens and how. Only the resource's name is shown, never the owner's key. | `src/frontend/lib/client/api/shareLinks.ts:15` |
| [`SharedResource`](client/api/shareLinks.ts.md#interface-SharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`SignInQuestion`](client/api/logins.ts.md#interface-SignInQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/logins.ts:9` |
| [`SignInQuestion`](client/api/logins.ts.md#interface-SignInQuestion) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`StoreItemIdentity`](client/api/library.ts.md#interface-StoreItemIdentity) | type | ×1 | ×2 | What tells an item from every other, installed or not. | `src/frontend/lib/client/api/library.ts:11` |
| [`StoreItemIdentity`](client/api/library.ts.md#interface-StoreItemIdentity) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`StoreItemKind`](client/api/library.ts.md#interface-StoreItemKind) | type | ×1 | ×2 |  | `src/frontend/lib/client/api/library.ts:9` |
| [`StoreItemKind`](client/api/library.ts.md#interface-StoreItemKind) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`ThreadBrowserSession`](client/streams/threadBrowser.ts.md#interface-ThreadBrowserSession) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`ThreadBrowserSession`](client/streams/threadBrowser.ts.md#interface-ThreadBrowserSession) | interface | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:74-86` |
| [`ThreadCommand`](domain/threads.ts.md#interface-ThreadCommand) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadContextFold`](domain/threads.ts.md#interface-ThreadContextFold) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadId`](domain/threads.ts.md#interface-ThreadId) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadStatus`](domain/threads.ts.md#interface-ThreadStatus) | re-export | ×1 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadUsage`](domain/threads.ts.md#interface-ThreadUsage) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`TurnId`](domain/threads.ts.md#interface-TurnId) | re-export | ×1 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`UnansweredRequestError`](client/http/sse.ts.md#interface-UnansweredRequestError) | class | ×1 | ×1 | No answer came to the request that opens a stream: a stream that breaks once answered throws a plain `TypeError`. | `src/frontend/lib/client/http/sse.ts:15` |
| [`UnansweredRequestError`](client/http/sse.ts.md#interface-UnansweredRequestError) | re-export | ×1 | ×1 | from src/frontend/lib/client/http/sse.ts | `src/frontend/lib/client/index.ts:7` |
| [`UsageReset`](client/api/system.ts.md#interface-UsageReset) | type | ×1 | ×4 |  | `src/frontend/lib/client/api/system.ts:19` |
| [`UsageReset`](client/api/system.ts.md#interface-UsageReset) | re-export | ×1 | ×4 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`VaultAccessEntry`](client/api/vaultAccess.ts.md#interface-VaultAccessEntry) | type | ×1 | ×2 |  | `src/frontend/lib/client/api/vaultAccess.ts:5` |
| [`VaultAccessEntry`](client/api/vaultAccess.ts.md#interface-VaultAccessEntry) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/vaultAccess.ts | `src/frontend/lib/client/index.ts:9` |
| [`ZettelkastenNote`](client/api/zettelkasten.ts.md#interface-ZettelkastenNote) | type | ×1 | ×1 | A note with its Markdown text. | `src/frontend/lib/client/api/zettelkasten.ts:8` |
| [`ZettelkastenNote`](client/api/zettelkasten.ts.md#interface-ZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`addDocument`](client/api/documents.ts.md#interface-addDocument) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/documents.ts:30-32` |
| [`addDocument`](client/api/documents.ts.md#interface-addDocument) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:9` |
| [`addProjectCard`](client/api/projects.ts.md#interface-addProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:39-42` |
| [`addProjectCard`](client/api/projects.ts.md#interface-addProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`addRootFilesToProject`](client/api/documents.ts.md#interface-addRootFilesToProject) | function | ×1 | ×1 | Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders… | `src/frontend/lib/client/api/documents.ts:14-16` |
| [`addRootFilesToProject`](client/api/documents.ts.md#interface-addRootFilesToProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:9` |
| [`announceFileClosed`](client/state/fileEvents.ts.md#interface-announceFileClosed) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`announceFileClosed`](client/state/fileEvents.ts.md#interface-announceFileClosed) | function | ×1 | ×1 | Tell every `onFileClosed` listener that no tab shows the file at `path` any more. | `src/frontend/lib/client/state/fileEvents.ts:73-75` |
| [`answerSignIn`](client/api/logins.ts.md#interface-answerSignIn) | function | ×1 | ×1 | Answer an open question; rejects with ApiError 409 when it is no longer open. | `src/frontend/lib/client/api/logins.ts:27-29` |
| [`answerSignIn`](client/api/logins.ts.md#interface-answerSignIn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`answerThreadDialog`](client/api/threads.ts.md#interface-answerThreadDialog) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:196-199` |
| [`answerThreadDialog`](client/api/threads.ts.md#interface-answerThreadDialog) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`answerThreadSecret`](client/api/threads.ts.md#interface-answerThreadSecret) | function | ×1 | ×1 | Answer with a `bw://` or `op://` reference, which the backend resolves, or the literal value; rejects with ApiError 422… | `src/frontend/lib/client/api/threads.ts:277-282` |
| [`answerThreadSecret`](client/api/threads.ts.md#interface-answerThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`apiWsUrl`](client/urls.ts.md#interface-apiWsUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`apiWsUrl`](client/urls.ts.md#interface-apiWsUrl) | function | ×1 | ×1 | WebSocket URL of the backend route at `path`, which starts with a slash below `/api`. | `src/frontend/lib/client/urls.ts:73-75` |
| [`applyToolCallEvent`](client/http/streaming.ts.md#interface-applyToolCallEvent) | function | ×1 | ×1 | Changes the tool calls of `msg` in place; progress or a result of a call it does not hold is dropped. | `src/frontend/lib/client/http/streaming.ts:40-59` |
| [`applyToolCallEvent`](client/http/streaming.ts.md#interface-applyToolCallEvent) | re-export | ×1 | ×1 | from src/frontend/lib/client/http/streaming.ts | `src/frontend/lib/client/index.ts:8` |
| [`approveThreadPasskey`](client/api/threads.ts.md#interface-approveThreadPasskey) | function | ×1 | ×1 | Approve a passkey request; rejects with ApiError 422 and the reason when the vault cannot be used now. | `src/frontend/lib/client/api/threads.ts:285-288` |
| [`approveThreadPasskey`](client/api/threads.ts.md#interface-approveThreadPasskey) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`archiveThread`](client/api/threads.ts.md#interface-archiveThread) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:174-176` |
| [`archiveThread`](client/api/threads.ts.md#interface-archiveThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`backendConfigResource`](client/state/resources.ts.md#interface-backendConfigResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`backendConfigResource`](client/state/resources.ts.md#interface-backendConfigResource) | constant | ×1 | ×1 | The backend's config for this login: default models, host access, Neovim, the animated background. | `src/frontend/lib/client/state/resources.ts:26` |
| [`browseDirectories`](client/api/fileroots.ts.md#interface-browseDirectories) | function | ×1 | ×1 | List a backend directory for picking a workspace; `~` is the backend user's home. | `src/frontend/lib/client/api/fileroots.ts:60-62` |
| [`browseDirectories`](client/api/fileroots.ts.md#interface-browseDirectories) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`buildLatex`](client/api/latex.ts.md#interface-buildLatex) | function | ×1 | ×1 | Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError… | `src/frontend/lib/client/api/latex.ts:6-8` |
| [`buildLatex`](client/api/latex.ts.md#interface-buildLatex) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`cacheHitRateOf`](client/state/threadUsage.ts.md#interface-cacheHitRateOf) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadUsage.ts | `src/frontend/lib/client/index.ts:31` |
| [`cacheHitRateOf`](client/state/threadUsage.ts.md#interface-cacheHitRateOf) | function | ×1 | ×1 | Share of the prompt tokens served from cache, null while there are none. | `src/frontend/lib/client/state/threadUsage.ts:53-56` |
| [`callPluginAction`](client/api/plugins.ts.md#interface-callPluginAction) | function | ×1 | ×1 | The JSON result of `action`; a failure rejects with an `ApiError` that carries the plugin's message. | `src/frontend/lib/client/api/plugins.ts:18-21` |
| [`callPluginAction`](client/api/plugins.ts.md#interface-callPluginAction) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/plugins.ts | `src/frontend/lib/client/index.ts:9` |
| [`cancelSignIn`](client/api/logins.ts.md#interface-cancelSignIn) | function | ×1 | ×1 | Resolves once the sign-in has ended; one cancelled at the last moment can still be `done`. | `src/frontend/lib/client/api/logins.ts:32-34` |
| [`cancelSignIn`](client/api/logins.ts.md#interface-cancelSignIn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`chatFileUrl`](client/urls.ts.md#interface-chatFileUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`chatFileUrl`](client/urls.ts.md#interface-chatFileUrl) | function | ×1 | ×1 |  | `src/frontend/lib/client/urls.ts:43-45` |
| [`chatToolsResource`](client/state/resources.ts.md#interface-chatToolsResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`chatToolsResource`](client/state/resources.ts.md#interface-chatToolsResource) | constant | ×1 | ×1 | The names of the tools a chat may enable. | `src/frontend/lib/client/state/resources.ts:69` |
| [`chooseTexRoot`](client/api/latex.ts.md#interface-chooseTexRoot) | function | ×1 | ×1 | Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project. | `src/frontend/lib/client/api/latex.ts:36-38` |
| [`chooseTexRoot`](client/api/latex.ts.md#interface-chooseTexRoot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`cloneFileRoot`](client/api/fileroots.ts.md#interface-cloneFileRoot) | function | ×1 | ×1 | Clone an https or ssh git link into `~/git/&lt;repository>` on the backend host and mount it. | `src/frontend/lib/client/api/fileroots.ts:51-53` |
| [`cloneFileRoot`](client/api/fileroots.ts.md#interface-cloneFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`connectionState`](client/streams/connection.ts.md#interface-connectionState) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/connection.ts | `src/frontend/lib/client/index.ts:13` |
| [`connectionState`](client/streams/connection.ts.md#interface-connectionState) | function | ×1 | ×1 | The worst state among streams with subscribers, `open` when none has any. | `src/frontend/lib/client/streams/connection.ts:78-82` |
| [`createArchitectureSource`](client/api/architecture.ts.md#interface-createArchitectureSource) | function | ×1 | ×1 | Adds a source file exactly as named, empty: for writing `.c4` by hand. | `src/frontend/lib/client/api/architecture.ts:38-41` |
| [`createArchitectureSource`](client/api/architecture.ts.md#interface-createArchitectureSource) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:9` |
| [`createBranch`](client/api/chat.ts.md#interface-createBranch) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:79-81` |
| [`createBranch`](client/api/chat.ts.md#interface-createBranch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`createChatStream`](client/api/chat.ts.md#interface-createChatStream) | function | ×1 | ×1 | Stream the model's answer. Tool options are sent only when a tool is offered. | `src/frontend/lib/client/api/chat.ts:12-22` |
| [`createChatStream`](client/api/chat.ts.md#interface-createChatStream) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`createOCRStream`](client/api/system.ts.md#interface-createOCRStream) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:95-100` |
| [`createOCRStream`](client/api/system.ts.md#interface-createOCRStream) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`createProject`](client/api/projects.ts.md#interface-createProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:23-25` |
| [`createProject`](client/api/projects.ts.md#interface-createProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`createPrompt`](client/api/models.ts.md#interface-createPrompt) | function | ×1 | ×1 | Store the new prompt `slug`, rejected with 409 when the slug is taken. | `src/frontend/lib/client/api/models.ts:50-52` |
| [`createPrompt`](client/api/models.ts.md#interface-createPrompt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`createResource`](client/state/resource.ts.md#interface-createResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`createResource`](client/state/resource.ts.md#interface-createResource) | function | ×1 | ×1 | Share `read`'s result between every caller and subscriber. | `src/frontend/lib/client/state/resource.ts:50-181` |
| [`createScheduledTask`](client/api/schedules.ts.md#interface-createScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:11-13` |
| [`createScheduledTask`](client/api/schedules.ts.md#interface-createScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`createShare`](client/api/shareLinks.ts.md#interface-createShare) | function | ×1 | ×1 | Issue the target's link secret, replacing any previous link. The backend never shows it again. | `src/frontend/lib/client/api/shareLinks.ts:27-29` |
| [`createShare`](client/api/shareLinks.ts.md#interface-createShare) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`createTexProjectFile`](client/api/latex.ts.md#interface-createTexProjectFile) | function | ×1 | ×1 | Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path. | `src/frontend/lib/client/api/latex.ts:41-44` |
| [`createTexProjectFile`](client/api/latex.ts.md#interface-createTexProjectFile) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`createWorkbenchDocument`](client/api/workbench.ts.md#interface-createWorkbenchDocument) | function | ×1 | ×1 | Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path. | `src/frontend/lib/client/api/workbench.ts:22-25` |
| [`createWorkbenchDocument`](client/api/workbench.ts.md#interface-createWorkbenchDocument) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`createWorktree`](client/api/git.ts.md#interface-createWorktree) | function | ×1 | ×1 | Pull `base`, then branch worktree `name` off it, returns the new worktree's path. | `src/frontend/lib/client/api/git.ts:12-14` |
| [`createWorktree`](client/api/git.ts.md#interface-createWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`createZettelkastenFolder`](client/api/zettelkasten.ts.md#interface-createZettelkastenFolder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:47-49` |
| [`createZettelkastenFolder`](client/api/zettelkasten.ts.md#interface-createZettelkastenFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`declineThreadSecret`](client/api/threads.ts.md#interface-declineThreadSecret) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:290-293` |
| [`declineThreadSecret`](client/api/threads.ts.md#interface-declineThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`decodeChatStreamEvent`](client/http/streaming.ts.md#interface-decodeChatStreamEvent) | function | ×1 | ×1 | Null for an event name this app does not know, as a newer backend may send. Throws on malformed JSON. | `src/frontend/lib/client/http/streaming.ts:18-37` |
| [`decodeChatStreamEvent`](client/http/streaming.ts.md#interface-decodeChatStreamEvent) | re-export | ×1 | ×1 | from src/frontend/lib/client/http/streaming.ts | `src/frontend/lib/client/index.ts:8` |
| [`deleteArchitectureSources`](client/api/architecture.ts.md#interface-deleteArchitectureSources) | function | ×1 | ×1 | Deletes the files together, rejected while the remaining files still use what they declare. | `src/frontend/lib/client/api/architecture.ts:44-47` |
| [`deleteArchitectureSources`](client/api/architecture.ts.md#interface-deleteArchitectureSources) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteAttachment`](client/api/uploads.ts.md#interface-deleteAttachment) | function | ×1 | ×3 |  | `src/frontend/lib/client/api/uploads.ts:93-96` |
| [`deleteAttachment`](client/api/uploads.ts.md#interface-deleteAttachment) | re-export | ×1 | ×3 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteProject`](client/api/projects.ts.md#interface-deleteProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:27-29` |
| [`deleteProject`](client/api/projects.ts.md#interface-deleteProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteProjectCard`](client/api/projects.ts.md#interface-deleteProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:49-52` |
| [`deleteProjectCard`](client/api/projects.ts.md#interface-deleteProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`deletePrompt`](client/api/models.ts.md#interface-deletePrompt) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:59-61` |
| [`deletePrompt`](client/api/models.ts.md#interface-deletePrompt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteScheduledTask`](client/api/schedules.ts.md#interface-deleteScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:27-29` |
| [`deleteScheduledTask`](client/api/schedules.ts.md#interface-deleteScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteWorktreeBranch`](client/api/git.ts.md#interface-deleteWorktreeBranch) | function | ×1 | ×1 | Throws ApiError 409 when the branch is not fully merged and `force` is off. | `src/frontend/lib/client/api/git.ts:27-30` |
| [`deleteWorktreeBranch`](client/api/git.ts.md#interface-deleteWorktreeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteZettelkastenFolder`](client/api/zettelkasten.ts.md#interface-deleteZettelkastenFolder) | function | ×1 | ×1 | Delete an empty folder; one that holds anything is refused. | `src/frontend/lib/client/api/zettelkasten.ts:56-58` |
| [`deleteZettelkastenFolder`](client/api/zettelkasten.ts.md#interface-deleteZettelkastenFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteZettelkastenNote`](client/api/zettelkasten.ts.md#interface-deleteZettelkastenNote) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:23-25` |
| [`deleteZettelkastenNote`](client/api/zettelkasten.ts.md#interface-deleteZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`deviceHeaders`](client/http/deviceId.ts.md#interface-deviceHeaders) | function | ×1 | ×1 |  | `src/frontend/lib/client/http/deviceId.ts:15-18` |
| [`deviceHeaders`](client/http/deviceId.ts.md#interface-deviceHeaders) | re-export | ×1 | ×1 | from src/frontend/lib/client/http/deviceId.ts | `src/frontend/lib/client/index.ts:6` |
| [`dismissFindings`](client/api/findings.ts.md#interface-dismissFindings) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:34-36` |
| [`dismissFindings`](client/api/findings.ts.md#interface-dismissFindings) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`editTopics`](client/api/memory.ts.md#interface-editTopics) | function | ×1 | ×1 | Apply `edits` as the user; edits on one topic are all-or-nothing, each reports its result in order. | `src/frontend/lib/client/api/memory.ts:16-19` |
| [`editTopics`](client/api/memory.ts.md#interface-editTopics) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/memory.ts | `src/frontend/lib/client/index.ts:9` |
| [`editZettelkastenNote`](client/api/zettelkasten.ts.md#interface-editZettelkastenNote) | function | ×1 | ×1 | Replace a note's whole file, header included; refused when it no longer is `replaced`, the `source` it was read with. | `src/frontend/lib/client/api/zettelkasten.ts:28-30` |
| [`editZettelkastenNote`](client/api/zettelkasten.ts.md#interface-editZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`enableScheduledTask`](client/api/schedules.ts.md#interface-enableScheduledTask) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/schedules.ts:19-21` |
| [`enableScheduledTask`](client/api/schedules.ts.md#interface-enableScheduledTask) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchChatSkills`](client/api/chat.ts.md#interface-fetchChatSkills) | function | ×1 | ×1 | The skills a plain chat calls by opening a message with `$&lt;name>`. | `src/frontend/lib/client/api/chat.ts:25-27` |
| [`fetchChatSkills`](client/api/chat.ts.md#interface-fetchChatSkills) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchHosts`](client/api/system.ts.md#interface-fetchHosts) | function | ×1 | ×1 | The hosts of the network, each asked now whether its gigachad answers. | `src/frontend/lib/client/api/system.ts:121-123` |
| [`fetchHosts`](client/api/system.ts.md#interface-fetchHosts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchKernelSpecs`](client/api/jupyter.ts.md#interface-fetchKernelSpecs) | function | ×1 | ×1 | The kernel environments for the notebook at absolute `path`, and the one it opens with. | `src/frontend/lib/client/api/jupyter.ts:6-8` |
| [`fetchKernelSpecs`](client/api/jupyter.ts.md#interface-fetchKernelSpecs) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/jupyter.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchLogins`](client/api/logins.ts.md#interface-fetchLogins) | function | ×1 | ×1 | What can be signed in to, of one `kind` such as `provider`. | `src/frontend/lib/client/api/logins.ts:12-14` |
| [`fetchLogins`](client/api/logins.ts.md#interface-fetchLogins) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchMachineStatuses`](client/api/system.ts.md#interface-fetchMachineStatuses) | function | ×1 | ×1 | Asks every machine now; takes seconds when one does not answer. | `src/frontend/lib/client/api/system.ts:136-138` |
| [`fetchMachineStatuses`](client/api/system.ts.md#interface-fetchMachineStatuses) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchMachines`](client/api/system.ts.md#interface-fetchMachines) | function | ×1 | ×1 | The machines whose compute agents may use. | `src/frontend/lib/client/api/system.ts:126-128` |
| [`fetchMachines`](client/api/system.ts.md#interface-fetchMachines) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchModels`](client/api/models.ts.md#interface-fetchModels) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:5-7` |
| [`fetchModels`](client/api/models.ts.md#interface-fetchModels) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPiCatalog`](client/api/models.ts.md#interface-fetchPiCatalog) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/models.ts:24-26` |
| [`fetchPiCatalog`](client/api/models.ts.md#interface-fetchPiCatalog) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPiFiles`](client/api/pi.ts.md#interface-fetchPiFiles) | function | ×1 | ×1 | Up to 500 files of `scope`, unranked. | `src/frontend/lib/client/api/pi.ts:24-27` |
| [`fetchPiFiles`](client/api/pi.ts.md#interface-fetchPiFiles) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPiPackages`](client/api/pi.ts.md#interface-fetchPiPackages) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/pi.ts:38-40` |
| [`fetchPiPackages`](client/api/pi.ts.md#interface-fetchPiPackages) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPlotFigure`](client/api/chat.ts.md#interface-fetchPlotFigure) | function | ×1 | ×1 | The figure of a plot stored as the sandbox file `assetPath`, which never changes. | `src/frontend/lib/client/api/chat.ts:30-32` |
| [`fetchPlotFigure`](client/api/chat.ts.md#interface-fetchPlotFigure) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPromptBlocks`](client/api/models.ts.md#interface-fetchPromptBlocks) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:41-43` |
| [`fetchPromptBlocks`](client/api/models.ts.md#interface-fetchPromptBlocks) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPromptList`](client/api/models.ts.md#interface-fetchPromptList) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:37-39` |
| [`fetchPromptList`](client/api/models.ts.md#interface-fetchPromptList) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPromptRaw`](client/api/models.ts.md#interface-fetchPromptRaw) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:45-47` |
| [`fetchPromptRaw`](client/api/models.ts.md#interface-fetchPromptRaw) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPrompts`](client/api/models.ts.md#interface-fetchPrompts) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:32-35` |
| [`fetchPrompts`](client/api/models.ts.md#interface-fetchPrompts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchRootDiffContent`](client/api/git.ts.md#interface-fetchRootDiffContent) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/git.ts:42-44` |
| [`fetchRootDiffContent`](client/api/git.ts.md#interface-fetchRootDiffContent) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchRootFileDiff`](client/api/git.ts.md#interface-fetchRootFileDiff) | function | ×1 | ×1 | Unified patch of one changed file, `supported` is false for binary or oversized files. | `src/frontend/lib/client/api/git.ts:38-40` |
| [`fetchRootFileDiff`](client/api/git.ts.md#interface-fetchRootFileDiff) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchScheduledTasks`](client/api/schedules.ts.md#interface-fetchScheduledTasks) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:7-9` |
| [`fetchScheduledTasks`](client/api/schedules.ts.md#interface-fetchScheduledTasks) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchSessionLog`](client/api/threads.ts.md#interface-fetchSessionLog) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:307-309` |
| [`fetchSessionLog`](client/api/threads.ts.md#interface-fetchSessionLog) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchSideQuestions`](client/api/threads.ts.md#interface-fetchSideQuestions) | function | ×1 | ×1 | The thread's side-question forks, oldest first. | `src/frontend/lib/client/api/threads.ts:250-252` |
| [`fetchSideQuestions`](client/api/threads.ts.md#interface-fetchSideQuestions) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchSignIn`](client/api/logins.ts.md#interface-fetchSignIn) | function | ×1 | ×2 | The state of a running sign-in; no event announces a change, so ask again. | `src/frontend/lib/client/api/logins.ts:22-24` |
| [`fetchSignIn`](client/api/logins.ts.md#interface-fetchSignIn) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchSkills`](client/api/threads.ts.md#interface-fetchSkills) | function | ×1 | ×1 | The user's skill library; it belongs to no thread. | `src/frontend/lib/client/api/threads.ts:188-190` |
| [`fetchSkills`](client/api/threads.ts.md#interface-fetchSkills) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchStoreItem`](client/api/library.ts.md#interface-fetchStoreItem) | function | ×1 | ×1 | An item that is not installed is downloaded first, which can take over a minute; ApiError 503 when it takes too long. | `src/frontend/lib/client/api/library.ts:21-23` |
| [`fetchStoreItem`](client/api/library.ts.md#interface-fetchStoreItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchStoreItems`](client/api/library.ts.md#interface-fetchStoreItems) | function | ×1 | ×1 | `source`: a catalogue's id, `installed` or `own`; absent: everything but the catalogues that only their own search… | `src/frontend/lib/client/api/library.ts:14-18` |
| [`fetchStoreItems`](client/api/library.ts.md#interface-fetchStoreItems) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchTaskRuns`](client/api/schedules.ts.md#interface-fetchTaskRuns) | function | ×1 | ×1 | The task's last runs, newest first. | `src/frontend/lib/client/api/schedules.ts:32-34` |
| [`fetchTaskRuns`](client/api/schedules.ts.md#interface-fetchTaskRuns) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThread`](client/api/threads.ts.md#interface-fetchThread) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:68-70` |
| [`fetchThread`](client/api/threads.ts.md#interface-fetchThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadConfiguration`](client/api/threads.ts.md#interface-fetchThreadConfiguration) | function | ×1 | ×1 | What the thread runs on now; rejects with ApiError 404 or 400 once its agent was deleted or became invalid. | `src/frontend/lib/client/api/threads.ts:46-48` |
| [`fetchThreadConfiguration`](client/api/threads.ts.md#interface-fetchThreadConfiguration) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadContextBreakdown`](client/api/threads.ts.md#interface-fetchThreadContextBreakdown) | function | ×1 | ×1 | Where the thread's context tokens go; rejects with ApiError 409 when the harness cannot tell. | `src/frontend/lib/client/api/threads.ts:234-236` |
| [`fetchThreadContextBreakdown`](client/api/threads.ts.md#interface-fetchThreadContextBreakdown) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadPlot`](client/api/threads.ts.md#interface-fetchThreadPlot) | function | ×1 | ×1 | The figure of a plot the thread's agent showed, by the id of its part. | `src/frontend/lib/client/api/threads.ts:332-335` |
| [`fetchThreadPlot`](client/api/threads.ts.md#interface-fetchThreadPlot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadSecrets`](client/api/threads.ts.md#interface-fetchThreadSecrets) | function | ×1 | ×1 | The thread's open secret requests, oldest first. | `src/frontend/lib/client/api/threads.ts:269-272` |
| [`fetchThreadSecrets`](client/api/threads.ts.md#interface-fetchThreadSecrets) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadUsage`](client/api/threads.ts.md#interface-fetchThreadUsage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:321-323` |
| [`fetchThreadUsage`](client/api/threads.ts.md#interface-fetchThreadUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchToolOutput`](client/api/threads.ts.md#interface-fetchToolOutput) | function | ×1 | ×1 | The whole text of a tool output that the items carry shortened. | `src/frontend/lib/client/api/threads.ts:94-97` |
| [`fetchToolOutput`](client/api/threads.ts.md#interface-fetchToolOutput) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchUsageReport`](client/api/threads.ts.md#interface-fetchUsageReport) | function | ×1 | ×1 | The usage dashboard's report; `refresh` counts sessions that changed since the last refresh too. | `src/frontend/lib/client/api/threads.ts:255-262` |
| [`fetchUsageReport`](client/api/threads.ts.md#interface-fetchUsageReport) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchUserSettings`](client/api/system.ts.md#interface-fetchUserSettings) | function | ×1 | ×1 | The signed-in user's settings; unset ones are absent. | `src/frontend/lib/client/api/system.ts:86-88` |
| [`fetchUserSettings`](client/api/system.ts.md#interface-fetchUserSettings) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchVaultAccess`](client/api/vaultAccess.ts.md#interface-fetchVaultAccess) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/vaultAccess.ts:7-9` |
| [`fetchVaultAccess`](client/api/vaultAccess.ts.md#interface-fetchVaultAccess) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/vaultAccess.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchWorkbenchChats`](client/api/workbench.ts.md#interface-fetchWorkbenchChats) | function | ×1 | ×1 | The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order. | `src/frontend/lib/client/api/workbench.ts:90-93` |
| [`fetchWorkbenchChats`](client/api/workbench.ts.md#interface-fetchWorkbenchChats) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`fileRootPaths`](client/api/fileroots.ts.md#interface-fileRootPaths) | function | ×1 | ×1 | The absolute paths of the mounts that exist, without listing their files. | `src/frontend/lib/client/api/fileroots.ts:26-29` |
| [`fileRootPaths`](client/api/fileroots.ts.md#interface-fileRootPaths) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`fileRootTree`](client/api/fileroots.ts.md#interface-fileRootTree) | function | ×1 | ×1 | Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead. | `src/frontend/lib/client/api/fileroots.ts:42-44` |
| [`fileRootTree`](client/api/fileroots.ts.md#interface-fileRootTree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`findSlideEnd`](client/api/latex.ts.md#interface-findSlideEnd) | function | ×1 | ×1 | The source line where a new slide after the one on 1-based *page* goes. Rejects with ApiError 404 when there is none,… | `src/frontend/lib/client/api/latex.ts:31-33` |
| [`findSlideEnd`](client/api/latex.ts.md#interface-findSlideEnd) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`findSynctexView`](client/api/latex.ts.md#interface-findSynctexView) | function | ×1 | ×1 | The spot of 1-based *line* of *file* in the PDF built from *root*. Rejects with ApiError 404 when there is none, 403… | `src/frontend/lib/client/api/latex.ts:26-28` |
| [`findSynctexView`](client/api/latex.ts.md#interface-findSynctexView) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`forgetProjectDocuments`](client/state/resources.ts.md#interface-forgetProjectDocuments) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`forgetProjectDocuments`](client/state/resources.ts.md#interface-forgetProjectDocuments) | function | ×1 | ×2 | Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away. | `src/frontend/lib/client/state/resources.ts:186-189` |
| [`getFactoryPreview`](client/api/factory.ts.md#interface-getFactoryPreview) | function | ×1 | ×1 | The task's preview, null when none was started. | `src/frontend/lib/client/api/factory.ts:41-43` |
| [`getFactoryPreview`](client/api/factory.ts.md#interface-getFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`getFactoryTaskDiff`](client/api/factory.ts.md#interface-getFactoryTaskDiff) | function | ×1 | ×1 | The task's code changes against its target branch or the commit it started on. | `src/frontend/lib/client/api/factory.ts:31-33` |
| [`getFactoryTaskDiff`](client/api/factory.ts.md#interface-getFactoryTaskDiff) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`heldFactoryAnswers`](client/state/factoryReads.ts.md#interface-heldFactoryAnswers) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`heldFactoryAnswers`](client/state/factoryReads.ts.md#interface-heldFactoryAnswers) | function | ×1 | ×1 | The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there. | `src/frontend/lib/client/state/factoryReads.ts:193-196` |
| [`historiesResource`](client/state/resources.ts.md#interface-historiesResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`historiesResource`](client/state/resources.ts.md#interface-historiesResource) | constant | ×1 | ×2 | Every chat history file and the branch metadata of each, read together. | `src/frontend/lib/client/state/resources.ts:167-170` |
| [`holdsUnmergedWork`](client/state/threadWorkspace.ts.md#interface-holdsUnmergedWork) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`holdsUnmergedWork`](client/state/threadWorkspace.ts.md#interface-holdsUnmergedWork) | function | ×1 | ×1 | Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer… | `src/frontend/lib/client/state/threadWorkspace.ts:106-109` |
| [`installConnectorAt`](client/api/library.ts.md#interface-installConnectorAt) | function | ×1 | ×1 | Install the MCP server that answers at `url`. | `src/frontend/lib/client/api/library.ts:31-33` |
| [`installConnectorAt`](client/api/library.ts.md#interface-installConnectorAt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`installStoreItem`](client/api/library.ts.md#interface-installStoreItem) | function | ×1 | ×1 | Install the item, or update it to its present version; as slow as `fetchStoreItem`. | `src/frontend/lib/client/api/library.ts:26-28` |
| [`installStoreItem`](client/api/library.ts.md#interface-installStoreItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`isBackendReachable`](client/api/system.ts.md#interface-isBackendReachable) | function | ×1 | ×1 | Whether the backend and its database answer requests right now; never rejects. | `src/frontend/lib/client/api/system.ts:72-81` |
| [`isBackendReachable`](client/api/system.ts.md#interface-isBackendReachable) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`isThreadSocketOpen`](client/streams/threadSocket.ts.md#interface-isThreadSocketOpen) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadSocket.ts | `src/frontend/lib/client/index.ts:19` |
| [`isThreadSocketOpen`](client/streams/threadSocket.ts.md#interface-isThreadSocketOpen) | function | ×1 | ×1 | Whether changes are heard now: one made while the socket is not open is announced to nobody here. | `src/frontend/lib/client/streams/threadSocket.ts:190-192` |
| [`keepLocalFile`](client/api/uploads.ts.md#interface-keepLocalFile) | function | ×1 | ×1 | Show and read the attachment at `url` from `file` from now on. | `src/frontend/lib/client/api/uploads.ts:39-48` |
| [`keepLocalFile`](client/api/uploads.ts.md#interface-keepLocalFile) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`keepThreadPreview`](client/api/threadWorkspace.ts.md#interface-keepThreadPreview) | function | ×1 | ×1 | Count the running preview as used, so the backend does not stop it as idle; starts nothing. | `src/frontend/lib/client/api/threadWorkspace.ts:70-72` |
| [`keepThreadPreview`](client/api/threadWorkspace.ts.md#interface-keepThreadPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`landThreadWorkspace`](client/api/threadWorkspace.ts.md#interface-landThreadWorkspace) | function | ×1 | ×1 | Land the thread's workspace on its target branch. | `src/frontend/lib/client/api/threadWorkspace.ts:50-52` |
| [`landThreadWorkspace`](client/api/threadWorkspace.ts.md#interface-landThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`latexPreviewUrl`](client/urls.ts.md#interface-latexPreviewUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`latexPreviewUrl`](client/urls.ts.md#interface-latexPreviewUrl) | function | ×1 | ×1 | The preview image of slide primitive `id` (`&lt;group>/&lt;name>`) of template set `theme`; `version` changes whenever it is… | `src/frontend/lib/client/urls.ts:59-61` |
| [`listDecided`](client/api/decisions.ts.md#interface-listDecided) | function | ×1 | ×1 | The factory's decisions of the session `origin`, newest first. | `src/frontend/lib/client/api/decisions.ts:6-9` |
| [`listDecided`](client/api/decisions.ts.md#interface-listDecided) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/decisions.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadBackendConfigAtStart`](client/state/resources.ts.md#interface-loadBackendConfigAtStart) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`loadBackendConfigAtStart`](client/state/resources.ts.md#interface-loadBackendConfigAtStart) | function | ×1 | ×1 | Load the config for a page without a `SettingsProvider`, again until it is read; a refused login (401, 403) is not… | `src/frontend/lib/client/state/resources.ts:37-66` |
| [`loadLatexTemplates`](client/api/latex.ts.md#interface-loadLatexTemplates) | function | ×1 | ×1 | The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation. | `src/frontend/lib/client/api/latex.ts:53-55` |
| [`loadLatexTemplates`](client/api/latex.ts.md#interface-loadLatexTemplates) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadPluginPage`](client/api/plugins.ts.md#interface-loadPluginPage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/plugins.ts:13-15` |
| [`loadPluginPage`](client/api/plugins.ts.md#interface-loadPluginPage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/plugins.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadProject`](client/api/projects.ts.md#interface-loadProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:19-21` |
| [`loadProject`](client/api/projects.ts.md#interface-loadProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`localFile`](client/api/uploads.ts.md#interface-localFile) | function | ×1 | ×1 | The file this page uploaded as the attachment at `url`, undefined once it is no longer kept. | `src/frontend/lib/client/api/uploads.ts:51-53` |
| [`localFile`](client/api/uploads.ts.md#interface-localFile) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`markReportsSeen`](client/api/threads.ts.md#interface-markReportsSeen) | function | ×1 | ×1 | The user has read the reports up to the one made at `until`. | `src/frontend/lib/client/api/threads.ts:312-314` |
| [`markReportsSeen`](client/api/threads.ts.md#interface-markReportsSeen) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`mergeBranch`](client/api/chat.ts.md#interface-mergeBranch) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:83-85` |
| [`mergeBranch`](client/api/chat.ts.md#interface-mergeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`moveDocument`](client/state/documentChanges.ts.md#interface-moveDocument) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:20` |
| [`moveDocument`](client/state/documentChanges.ts.md#interface-moveDocument) | function | ×1 | ×1 | Move `path` from project `fromScope` into project `toScope`, "" being the loose notes. | `src/frontend/lib/client/state/documentChanges.ts:28-32` |
| [`moveDocumentToFolder`](client/state/documentChanges.ts.md#interface-moveDocumentToFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:20` |
| [`moveDocumentToFolder`](client/state/documentChanges.ts.md#interface-moveDocumentToFolder) | function | ×1 | ×1 | Move the stored project file `path` into the mounted `folder`, where it behaves as a mounted file. | `src/frontend/lib/client/state/documentChanges.ts:35-40` |
| [`moveHistoryItem`](client/api/chat.ts.md#interface-moveHistoryItem) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:75-77` |
| [`moveHistoryItem`](client/api/chat.ts.md#interface-moveHistoryItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`moveProjectCard`](client/api/projects.ts.md#interface-moveProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:44-47` |
| [`moveProjectCard`](client/api/projects.ts.md#interface-moveProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`moveZettelkastenNote`](client/api/zettelkasten.ts.md#interface-moveZettelkastenNote) | function | ×1 | ×1 | Move a note into `folder`, "" for unsorted. | `src/frontend/lib/client/api/zettelkasten.ts:38-40` |
| [`moveZettelkastenNote`](client/api/zettelkasten.ts.md#interface-moveZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`neovimSessionUrl`](client/urls.ts.md#interface-neovimSessionUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`neovimSessionUrl`](client/urls.ts.md#interface-neovimSessionUrl) | function | ×1 | ×1 |  | `src/frontend/lib/client/urls.ts:81-83` |
| [`objectUrlOf`](client/api/uploads.ts.md#interface-objectUrlOf) | function | ×1 | ×1 | The `blob:` URL of `file`, the same one until `releaseObjectUrl`. | `src/frontend/lib/client/api/uploads.ts:22-28` |
| [`objectUrlOf`](client/api/uploads.ts.md#interface-objectUrlOf) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`observeSessionThreads`](client/state/sessionRows.ts.md#interface-observeSessionThreads) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`observeSessionThreads`](client/state/sessionRows.ts.md#interface-observeSessionThreads) | function | ×1 | ×1 | Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the… | `src/frontend/lib/client/state/sessionRows.ts:281-293` |
| [`onFileChange`](client/state/fileEvents.ts.md#interface-onFileChange) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`onFileChange`](client/state/fileEvents.ts.md#interface-onFileChange) | function | ×1 | ×1 | Call `listener` with every accepted path whose content changed, on any device or on disk. Returns the unsubscribe. | `src/frontend/lib/client/state/fileEvents.ts:40-53` |
| [`onFileClosed`](client/state/fileEvents.ts.md#interface-onFileClosed) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`onFileClosed`](client/state/fileEvents.ts.md#interface-onFileClosed) | function | ×1 | ×1 | Call `listener` with every file that no tab holds any more; one only hidden in its tab is not closed. Returns the… | `src/frontend/lib/client/state/fileEvents.ts:78-81` |
| [`onForeground`](client/setup.ts.md#interface-onForeground) | re-export | ×1 | ×1 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:3` |
| [`onForeground`](client/setup.ts.md#interface-onForeground) | function | ×1 | ×1 | `listener` on every return to the foreground; a no-op stop when the platform reports none. | `src/frontend/lib/client/setup.ts:80-82` |
| [`onOnline`](client/setup.ts.md#interface-onOnline) | re-export | ×1 | ×2 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:3` |
| [`onOnline`](client/setup.ts.md#interface-onOnline) | function | ×1 | ×2 | `listener` on every network return; a no-op stop when the platform reports none. | `src/frontend/lib/client/setup.ts:70-72` |
| [`openDefaultWorktree`](client/api/git.ts.md#interface-openDefaultWorktree) | function | ×1 | ×1 | Open the inferred default branch without pulling or switching the main checkout. | `src/frontend/lib/client/api/git.ts:17-19` |
| [`openDefaultWorktree`](client/api/git.ts.md#interface-openDefaultWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`openPdfAnnotations`](client/api/canvases.ts.md#interface-openPdfAnnotations) | function | ×1 | ×1 | Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use. | `src/frontend/lib/client/api/canvases.ts:7-10` |
| [`openPdfAnnotations`](client/api/canvases.ts.md#interface-openPdfAnnotations) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:9` |
| [`openThreadBrowser`](client/streams/threadBrowser.ts.md#interface-openThreadBrowser) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`openThreadBrowser`](client/streams/threadBrowser.ts.md#interface-openThreadBrowser) | function | ×1 | ×1 | Follow the browser of `threadId`, reconnecting until `close()` or a refusal. | `src/frontend/lib/client/streams/threadBrowser.ts:132-300` |
| [`openWorkbenchChat`](client/api/workbench.ts.md#interface-openWorkbenchChat) | function | ×1 | ×4 | Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the… | `src/frontend/lib/client/api/workbench.ts:80-87` |
| [`openWorkbenchChat`](client/api/workbench.ts.md#interface-openWorkbenchChat) | re-export | ×1 | ×4 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`overruleDecided`](client/api/decisions.ts.md#interface-overruleDecided) | function | ×1 | ×1 | Overrule a decision and tell its decider. Rejects with ApiError 409 once overruled. | `src/frontend/lib/client/api/decisions.ts:12-14` |
| [`overruleDecided`](client/api/decisions.ts.md#interface-overruleDecided) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/decisions.ts | `src/frontend/lib/client/index.ts:9` |
| [`pastePiVideo`](client/api/pi.ts.md#interface-pastePiVideo) | function | ×1 | ×1 | Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`). | `src/frontend/lib/client/api/pi.ts:30-33` |
| [`pastePiVideo`](client/api/pi.ts.md#interface-pastePiVideo) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`pickPreviewModel`](client/api/system.ts.md#interface-pickPreviewModel) | function | ×1 | ×1 | Let this preview run `model`, a stored selector. Only for a pick in a model menu. | `src/frontend/lib/client/api/system.ts:61-63` |
| [`pickPreviewModel`](client/api/system.ts.md#interface-pickPreviewModel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`pluginsResource`](client/state/resources.ts.md#interface-pluginsResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`pluginsResource`](client/state/resources.ts.md#interface-pluginsResource) | constant | ×1 | ×2 | The plugins of every project that has one, by project slug; their folders change without an event. | `src/frontend/lib/client/state/resources.ts:86` |
| [`postTaskQuestion`](client/api/factory.ts.md#interface-postTaskQuestion) | function | ×1 | ×1 | A hidden thread that reads the task's folder, for a question about its changes; the caller deletes it. | `src/frontend/lib/client/api/factory.ts:36-38` |
| [`postTaskQuestion`](client/api/factory.ts.md#interface-postTaskQuestion) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`previewModelsResource`](client/state/resources.ts.md#interface-previewModelsResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`previewModelsResource`](client/state/resources.ts.md#interface-previewModelsResource) | constant | ×1 | ×2 | What a preview's model calls run on, null outside a preview. | `src/frontend/lib/client/state/resources.ts:29` |
| [`promoteToTexProject`](client/api/latex.ts.md#interface-promoteToTexProject) | function | ×1 | ×1 | Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder. | `src/frontend/lib/client/api/latex.ts:47-50` |
| [`promoteToTexProject`](client/api/latex.ts.md#interface-promoteToTexProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`providerUsageResource`](client/state/resources.ts.md#interface-providerUsageResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`providerUsageResource`](client/state/resources.ts.md#interface-providerUsageResource) | constant | ×1 | ×2 |  | `src/frontend/lib/client/state/resources.ts:106` |
| [`putThreadModel`](client/api/threads.ts.md#interface-putThreadModel) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:162-164` |
| [`putThreadModel`](client/api/threads.ts.md#interface-putThreadModel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`readArchitecture`](client/api/architecture.ts.md#interface-readArchitecture) | function | ×1 | ×1 | The whole model: every view, with saved positions applied; empty for a project without an architecture. | `src/frontend/lib/client/api/architecture.ts:14-16` |
| [`readArchitecture`](client/api/architecture.ts.md#interface-readArchitecture) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:9` |
| [`readFileRootRendered`](client/api/fileroots.ts.md#interface-readFileRootRendered) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/fileroots.ts:64-67` |
| [`readFileRootRendered`](client/api/fileroots.ts.md#interface-readFileRootRendered) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`readFindingDetails`](client/api/findings.ts.md#interface-readFindingDetails) | function | ×1 | ×1 | The details of `findings` in the order asked. | `src/frontend/lib/client/api/findings.ts:28-32` |
| [`readFindingDetails`](client/api/findings.ts.md#interface-readFindingDetails) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`readFindingsPanel`](client/api/findings.ts.md#interface-readFindingsPanel) | function | ×1 | ×1 | With `sessions` narrowed to the findings these agent sessions saw; `open` names the collapsed sections to fill. | `src/frontend/lib/client/api/findings.ts:18-25` |
| [`readFindingsPanel`](client/api/findings.ts.md#interface-readFindingsPanel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`readOnThreadChanges`](client/state/threadChanges.ts.md#interface-readOnThreadChanges) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadChanges.ts | `src/frontend/lib/client/index.ts:28` |
| [`readOnThreadChanges`](client/state/threadChanges.ts.md#interface-readOnThreadChanges) | function | ×1 | ×1 | Run `read` now, after changes of threads, when some may have gone unheard, and again after a rejection; never twice at… | `src/frontend/lib/client/state/threadChanges.ts:44-52` |
| [`readRepoMapGraph`](client/api/repoMap.ts.md#interface-readRepoMapGraph) | constant | ×1 | ×1 |  | `src/frontend/lib/client/api/repoMap.ts:22-23` |
| [`readRepoMapGraph`](client/api/repoMap.ts.md#interface-readRepoMapGraph) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/repoMap.ts | `src/frontend/lib/client/index.ts:9` |
| [`readRepoMapPage`](client/api/repoMap.ts.md#interface-readRepoMapPage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/repoMap.ts:25-27` |
| [`readRepoMapPage`](client/api/repoMap.ts.md#interface-readRepoMapPage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/repoMap.ts | `src/frontend/lib/client/index.ts:9` |
| [`readRepoMapSearchIndex`](client/api/repoMap.ts.md#interface-readRepoMapSearchIndex) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/repoMap.ts:29-31` |
| [`readRepoMapSearchIndex`](client/api/repoMap.ts.md#interface-readRepoMapSearchIndex) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/repoMap.ts | `src/frontend/lib/client/index.ts:9` |
| [`readSessionTranscript`](client/state/sessionRows.ts.md#interface-readSessionTranscript) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`readSessionTranscript`](client/state/sessionRows.ts.md#interface-readSessionTranscript) | function | ×1 | ×1 | The newest page of `row`'s thread, or all that is loaded while it is held live. An imported thread's history leads it… | `src/frontend/lib/client/state/sessionRows.ts:350-360` |
| [`readShareAccess`](client/api/shareLinks.ts.md#interface-readShareAccess) | function | ×1 | ×1 | What the target's live link allows, null without one. | `src/frontend/lib/client/api/shareLinks.ts:21-24` |
| [`readShareAccess`](client/api/shareLinks.ts.md#interface-readShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`readSharedResource`](client/api/shareLinks.ts.md#interface-readSharedResource) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:35-37` |
| [`readSharedResource`](client/api/shareLinks.ts.md#interface-readSharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`readTopic`](client/api/memory.ts.md#interface-readTopic) | function | ×1 | ×1 | A topic with its facts. | `src/frontend/lib/client/api/memory.ts:11-13` |
| [`readTopic`](client/api/memory.ts.md#interface-readTopic) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/memory.ts | `src/frontend/lib/client/index.ts:9` |
| [`reasoningLevelsResource`](client/state/resources.ts.md#interface-reasoningLevelsResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`reasoningLevelsResource`](client/state/resources.ts.md#interface-reasoningLevelsResource) | constant | ×1 | ×1 | Reasoning levels a model accepts, `[]` when it cannot reason. | `src/frontend/lib/client/state/resources.ts:83` |
| [`refreshDocumentLists`](client/state/resources.ts.md#interface-refreshDocumentLists) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`refreshDocumentLists`](client/state/resources.ts.md#interface-refreshDocumentLists) | function | ×1 | ×1 | Read every document list again, after a change that can reach any project's list. | `src/frontend/lib/client/state/resources.ts:181-183` |
| [`refreshProjectDocuments`](client/state/resources.ts.md#interface-refreshProjectDocuments) | re-export | ×1 | ×6 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`refreshProjectDocuments`](client/state/resources.ts.md#interface-refreshProjectDocuments) | function | ×1 | ×6 | Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it. | `src/frontend/lib/client/state/resources.ts:173-175` |
| [`refreshShownFactoryReads`](client/state/factoryReads.ts.md#interface-refreshShownFactoryReads) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`refreshShownFactoryReads`](client/state/factoryReads.ts.md#interface-refreshShownFactoryReads) | function | ×1 | ×1 | Read `action` again for every view showing it, without the rest after a notice: for a change the user just made. | `src/frontend/lib/client/state/factoryReads.ts:188-190` |
| [`rejectDecision`](client/api/threads.ts.md#interface-rejectDecision) | function | ×1 | ×1 | Close an open decision without an answer; another question asked under its code meanwhile stays open. | `src/frontend/lib/client/api/threads.ts:317-319` |
| [`rejectDecision`](client/api/threads.ts.md#interface-rejectDecision) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`releaseObjectUrl`](client/api/uploads.ts.md#interface-releaseObjectUrl) | function | ×1 | ×1 | Drop the `blob:` URL of `file`, unless the file is kept for its attachment (`keepLocalFile`). | `src/frontend/lib/client/api/uploads.ts:31-36` |
| [`releaseObjectUrl`](client/api/uploads.ts.md#interface-releaseObjectUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeClaudeAccount`](client/api/system.ts.md#interface-removeClaudeAccount) | function | ×1 | ×1 | Forget a subscription Pi does not use now. | `src/frontend/lib/client/api/system.ts:33-35` |
| [`removeClaudeAccount`](client/api/system.ts.md#interface-removeClaudeAccount) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeClaudeApiKey`](client/api/system.ts.md#interface-removeClaudeApiKey) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:49-51` |
| [`removeClaudeApiKey`](client/api/system.ts.md#interface-removeClaudeApiKey) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeFileRoot`](client/api/fileroots.ts.md#interface-removeFileRoot) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/fileroots.ts:55-57` |
| [`removeFileRoot`](client/api/fileroots.ts.md#interface-removeFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeStoreItem`](client/api/library.ts.md#interface-removeStoreItem) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/library.ts:35-37` |
| [`removeStoreItem`](client/api/library.ts.md#interface-removeStoreItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeThreadTurn`](client/api/threads.ts.md#interface-removeThreadTurn) | function | ×1 | ×1 | Remove `turn` and every later turn; answers them, oldest first. Rejects with ApiError 409 while a turn runs. No event… | `src/frontend/lib/client/api/threads.ts:210-214` |
| [`removeThreadTurn`](client/api/threads.ts.md#interface-removeThreadTurn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeVaultAccess`](client/api/vaultAccess.ts.md#interface-removeVaultAccess) | function | ×1 | ×2 | Take the entry from agents on every host; the password manager keeps its item. | `src/frontend/lib/client/api/vaultAccess.ts:20-22` |
| [`removeVaultAccess`](client/api/vaultAccess.ts.md#interface-removeVaultAccess) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/vaultAccess.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeWorktree`](client/api/git.ts.md#interface-removeWorktree) | function | ×1 | ×2 | Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off. | `src/frontend/lib/client/api/git.ts:22-24` |
| [`removeWorktree`](client/api/git.ts.md#interface-removeWorktree) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`renameProject`](client/api/projects.ts.md#interface-renameProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:35-37` |
| [`renameProject`](client/api/projects.ts.md#interface-renameProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`renameSessionRow`](client/state/sessionRows.ts.md#interface-renameSessionRow) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`renameSessionRow`](client/state/sessionRows.ts.md#interface-renameSessionRow) | function | ×1 | ×1 | Names the session, also in Pi's terminal. | `src/frontend/lib/client/state/sessionRows.ts:323-326` |
| [`renameThreadWorkspace`](client/api/threadWorkspace.ts.md#interface-renameThreadWorkspace) | function | ×1 | ×1 | Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or… | `src/frontend/lib/client/api/threadWorkspace.ts:60-62` |
| [`renameThreadWorkspace`](client/api/threadWorkspace.ts.md#interface-renameThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`renameZettelkastenFolder`](client/api/zettelkasten.ts.md#interface-renameZettelkastenFolder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:51-53` |
| [`renameZettelkastenFolder`](client/api/zettelkasten.ts.md#interface-renameZettelkastenFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`reopenFindings`](client/api/findings.ts.md#interface-reopenFindings) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:38-40` |
| [`reopenFindings`](client/api/findings.ts.md#interface-reopenFindings) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`replaceScheduledTask`](client/api/schedules.ts.md#interface-replaceScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:15-17` |
| [`replaceScheduledTask`](client/api/schedules.ts.md#interface-replaceScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`resetProviderUsage`](client/api/system.ts.md#interface-resetProviderUsage) | function | ×1 | ×1 | Spend a banked rate-limit reset of `account`, which Pi must still use; a repeated `requestId` spends it once. | `src/frontend/lib/client/api/system.ts:22-25` |
| [`resetProviderUsage`](client/api/system.ts.md#interface-resetProviderUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`resetResources`](client/state/resource.ts.md#interface-resetResources) | function | ×1 | ×1 | Forget every value and read in progress without notifying, so one test's values never reach the next. | `src/frontend/lib/client/state/resource.ts:233-236` |
| [`retryWhenStale`](client/state/resource.ts.md#interface-retryWhenStale) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`retryWhenStale`](client/state/resource.ts.md#interface-retryWhenStale) | function | ×1 | ×1 | Run `read` once at the next `revalidateStale`, unless `signal` aborted by then. | `src/frontend/lib/client/state/resource.ts:220-225` |
| [`revalidateCheckout`](client/state/resources.ts.md#interface-revalidateCheckout) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`revalidateCheckout`](client/state/resources.ts.md#interface-revalidateCheckout) | function | ×1 | ×1 | Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs… | `src/frontend/lib/client/state/resources.ts:209-212` |
| [`revalidateOnActivation`](client/state/resources.ts.md#interface-revalidateOnActivation) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`revalidateOnActivation`](client/state/resources.ts.md#interface-revalidateOnActivation) | function | ×1 | ×1 | Read again what can change without a change event, for a tab that comes to the front: project lists and architectures… | `src/frontend/lib/client/state/resources.ts:200-206` |
| [`reviewThreadWorkspace`](client/api/threadWorkspace.ts.md#interface-reviewThreadWorkspace) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threadWorkspace.ts:45-47` |
| [`reviewThreadWorkspace`](client/api/threadWorkspace.ts.md#interface-reviewThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`revokeShare`](client/api/shareLinks.ts.md#interface-revokeShare) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:31-33` |
| [`revokeShare`](client/api/shareLinks.ts.md#interface-revokeShare) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`runScheduledTask`](client/api/schedules.ts.md#interface-runScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:23-25` |
| [`runScheduledTask`](client/api/schedules.ts.md#interface-runScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`runThreadShell`](client/api/threads.ts.md#interface-runThreadShell) | function | ×1 | ×1 | Run a shell command in the thread's folder; with `context` its output goes to the agent with the next message. | `src/frontend/lib/client/api/threads.ts:154-156` |
| [`runThreadShell`](client/api/threads.ts.md#interface-runThreadShell) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`sandboxAssetUrl`](client/urls.ts.md#interface-sandboxAssetUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`sandboxAssetUrl`](client/urls.ts.md#interface-sandboxAssetUrl) | function | ×1 | ×1 |  | `src/frontend/lib/client/urls.ts:63-65` |
| [`saveAllowedSecret`](client/api/vaultAccess.ts.md#interface-saveAllowedSecret) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/vaultAccess.ts:11-13` |
| [`saveAllowedSecret`](client/api/vaultAccess.ts.md#interface-saveAllowedSecret) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/vaultAccess.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveClaudeApiKey`](client/api/system.ts.md#interface-saveClaudeApiKey) | function | ×1 | ×1 | Store or replace the API key of `account`; its credit of `monthlyUsd` renews on `renewalDay` of each month. | `src/frontend/lib/client/api/system.ts:45-47` |
| [`saveClaudeApiKey`](client/api/system.ts.md#interface-saveClaudeApiKey) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveMachines`](client/api/system.ts.md#interface-saveMachines) | function | ×1 | ×1 | Replace the whole list. | `src/frontend/lib/client/api/system.ts:131-133` |
| [`saveMachines`](client/api/system.ts.md#interface-saveMachines) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveModelDefaults`](client/api/models.ts.md#interface-saveModelDefaults) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:28-30` |
| [`saveModelDefaults`](client/api/models.ts.md#interface-saveModelDefaults) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveModelProviders`](client/api/models.ts.md#interface-saveModelProviders) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:13-18` |
| [`saveModelProviders`](client/api/models.ts.md#interface-saveModelProviders) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveModelTabOrder`](client/api/models.ts.md#interface-saveModelTabOrder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:20-22` |
| [`saveModelTabOrder`](client/api/models.ts.md#interface-saveModelTabOrder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`savePasskeyAccess`](client/api/vaultAccess.ts.md#interface-savePasskeyAccess) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/vaultAccess.ts:15-17` |
| [`savePasskeyAccess`](client/api/vaultAccess.ts.md#interface-savePasskeyAccess) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/vaultAccess.ts | `src/frontend/lib/client/index.ts:9` |
| [`savePrompt`](client/api/models.ts.md#interface-savePrompt) | function | ×1 | ×1 | Save the prompt `slug`, over the stored one when it exists. | `src/frontend/lib/client/api/models.ts:55-57` |
| [`savePrompt`](client/api/models.ts.md#interface-savePrompt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`savePromptOrder`](client/api/models.ts.md#interface-savePromptOrder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:63-65` |
| [`savePromptOrder`](client/api/models.ts.md#interface-savePromptOrder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`searchRootFiles`](client/api/fileroots.ts.md#interface-searchRootFiles) | function | ×1 | ×2 | The files that match `query` best, ranked on the host; only those in `folder` when given. A blank query prepares the… | `src/frontend/lib/client/api/fileroots.ts:15-18` |
| [`searchRootFiles`](client/api/fileroots.ts.md#interface-searchRootFiles) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`selectThreadPreview`](client/api/threadWorkspace.ts.md#interface-selectThreadPreview) | function | ×1 | ×1 | Start the preview of the thread's workspace because the user opens it. | `src/frontend/lib/client/api/threadWorkspace.ts:65-67` |
| [`selectThreadPreview`](client/api/threadWorkspace.ts.md#interface-selectThreadPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`sendPageRecords`](client/api/perf.ts.md#interface-sendPageRecords) | function | ×1 | ×1 | Store 1 to 200 `records`, all refused when one is invalid. `isAgent`: an agent's browser measured them. `keepalive`… | `src/frontend/lib/client/api/perf.ts:21-23` |
| [`sendPageRecords`](client/api/perf.ts.md#interface-sendPageRecords) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/perf.ts | `src/frontend/lib/client/index.ts:9` |
| [`sessionForest`](client/state/sessionRows.ts.md#interface-sessionForest) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`sessionForest`](client/state/sessionRows.ts.md#interface-sessionForest) | function | ×1 | ×1 | Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root. | `src/frontend/lib/client/state/sessionRows.ts:95-106` |
| [`setProjectArchived`](client/api/projects.ts.md#interface-setProjectArchived) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:31-33` |
| [`setProjectArchived`](client/api/projects.ts.md#interface-setProjectArchived) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`settleRunningToolCalls`](client/http/streaming.ts.md#interface-settleRunningToolCalls) | function | ×1 | ×1 | Ends the tool calls of `msg` that still run as failed with `reason`, in place. | `src/frontend/lib/client/http/streaming.ts:62-80` |
| [`settleRunningToolCalls`](client/http/streaming.ts.md#interface-settleRunningToolCalls) | re-export | ×1 | ×1 | from src/frontend/lib/client/http/streaming.ts | `src/frontend/lib/client/index.ts:8` |
| [`shareLinkUrl`](client/api/shareLinks.ts.md#interface-shareLinkUrl) | function | ×1 | ×1 | The page opening a link. The secret rides in the fragment, which browsers never send to the page's host. | `src/frontend/lib/client/api/shareLinks.ts:48-50` |
| [`shareLinkUrl`](client/api/shareLinks.ts.md#interface-shareLinkUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`sharedCanvasEndpoint`](client/api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:43-45` |
| [`sharedCanvasEndpoint`](client/api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`sharedContentUrl`](client/api/shareLinks.ts.md#interface-sharedContentUrl) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:39-41` |
| [`sharedContentUrl`](client/api/shareLinks.ts.md#interface-sharedContentUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`shutdownKernel`](client/api/jupyter.ts.md#interface-shutdownKernel) | function | ×1 | ×1 | Shut the kernel of the notebook at `path` down, whether or not one runs. | `src/frontend/lib/client/api/jupyter.ts:16-18` |
| [`shutdownKernel`](client/api/jupyter.ts.md#interface-shutdownKernel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/jupyter.ts | `src/frontend/lib/client/index.ts:9` |
| [`signOut`](client/api/logins.ts.md#interface-signOut) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/logins.ts:36-38` |
| [`signOut`](client/api/logins.ts.md#interface-signOut) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`startFactoryPreview`](client/api/factory.ts.md#interface-startFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/factory.ts:45-47` |
| [`startFactoryPreview`](client/api/factory.ts.md#interface-startFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`startFindingsCleanUp`](client/api/findings.ts.md#interface-startFindingsCleanUp) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:42-44` |
| [`startFindingsCleanUp`](client/api/findings.ts.md#interface-startFindingsCleanUp) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`startKernel`](client/api/jupyter.ts.md#interface-startKernel) | function | ×1 | ×2 | Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one. | `src/frontend/lib/client/api/jupyter.ts:11-13` |
| [`startKernel`](client/api/jupyter.ts.md#interface-startKernel) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/jupyter.ts | `src/frontend/lib/client/index.ts:9` |
| [`startRedeploy`](client/api/system.ts.md#interface-startRedeploy) | function | ×1 | ×1 | Start the production redeploy, the backend restarts shortly after. Host-access logins only. | `src/frontend/lib/client/api/system.ts:109-111` |
| [`startRedeploy`](client/api/system.ts.md#interface-startRedeploy) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`startSignIn`](client/api/logins.ts.md#interface-startSignIn) | function | ×1 | ×1 | Start a sign-in, which cancels a running one of the same login. It asks nothing yet: read it again for its questions. | `src/frontend/lib/client/api/logins.ts:17-19` |
| [`startSignIn`](client/api/logins.ts.md#interface-startSignIn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`steerThreadMessage`](client/api/threads.ts.md#interface-steerThreadMessage) | function | ×1 | ×1 | Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`. | `src/frontend/lib/client/api/threads.ts:228-231` |
| [`steerThreadMessage`](client/api/threads.ts.md#interface-steerThreadMessage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`stopFactoryPreview`](client/api/factory.ts.md#interface-stopFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/factory.ts:49-51` |
| [`stopFactoryPreview`](client/api/factory.ts.md#interface-stopFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`stopThreadPreview`](client/api/threadWorkspace.ts.md#interface-stopThreadPreview) | function | ×1 | ×1 | Stop the preview until the user or the agent opens it again. | `src/frontend/lib/client/api/threadWorkspace.ts:75-77` |
| [`stopThreadPreview`](client/api/threadWorkspace.ts.md#interface-stopThreadPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`storeWorkbenchDiagram`](client/api/workbench.ts.md#interface-storeWorkbenchDiagram) | function | ×1 | ×1 | Store a diagram's drawing as PDF next to the LaTeX file at *path*, its file named after *name*. | `src/frontend/lib/client/api/workbench.ts:38-40` |
| [`storeWorkbenchDiagram`](client/api/workbench.ts.md#interface-storeWorkbenchDiagram) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`storeWorkbenchImage`](client/api/workbench.ts.md#interface-storeWorkbenchImage) | function | ×1 | ×1 | Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder… | `src/frontend/lib/client/api/workbench.ts:28-30` |
| [`storeWorkbenchImage`](client/api/workbench.ts.md#interface-storeWorkbenchImage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`storeWorkbenchPlot`](client/api/workbench.ts.md#interface-storeWorkbenchPlot) | function | ×1 | ×1 | Store the saved plot *plot* as a still image next to the workbench file at *path*: a PDF for LaTeX, a PNG for Markdown. | `src/frontend/lib/client/api/workbench.ts:33-35` |
| [`storeWorkbenchPlot`](client/api/workbench.ts.md#interface-storeWorkbenchPlot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`storeZettelkastenPlot`](client/api/zettelkasten.ts.md#interface-storeZettelkastenPlot) | function | ×1 | ×1 | Store the saved plot *plot* as a still image for the notes, resolving to the Markdown that shows it in any of them. | `src/frontend/lib/client/api/zettelkasten.ts:33-35` |
| [`storeZettelkastenPlot`](client/api/zettelkasten.ts.md#interface-storeZettelkastenPlot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`subagentReportResource`](client/state/threadWorkspace.ts.md#interface-subagentReportResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`subagentReportResource`](client/state/threadWorkspace.ts.md#interface-subagentReportResource) | constant | ×1 | ×1 | The whole report of a completed subagent, by `&lt;thread id>/&lt;subagent id>`. | `src/frontend/lib/client/state/threadWorkspace.ts:91-94` |
| [`submitCanvasMutations`](client/api/canvases.ts.md#interface-submitCanvasMutations) | function | ×1 | ×1 | Resolves with the revision holding these mutations; the stream delivers their content. | `src/frontend/lib/client/api/canvases.ts:49-51` |
| [`submitCanvasMutations`](client/api/canvases.ts.md#interface-submitCanvasMutations) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:9` |
| [`subscribeConnectionState`](client/streams/connection.ts.md#interface-subscribeConnectionState) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/connection.ts | `src/frontend/lib/client/index.ts:13` |
| [`subscribeConnectionState`](client/streams/connection.ts.md#interface-subscribeConnectionState) | function | ×1 | ×1 | Call `listener` whenever `connectionState()` changes. Returns the unsubscribe. | `src/frontend/lib/client/streams/connection.ts:85-90` |
| [`subscribeReadMarks`](client/state/sessionRows.ts.md#interface-subscribeReadMarks) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`subscribeReadMarks`](client/state/sessionRows.ts.md#interface-subscribeReadMarks) | function | ×1 | ×1 | Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe. | `src/frontend/lib/client/state/sessionRows.ts:184-193` |
| [`subscribeToChanges`](client/streams/changes.ts.md#interface-subscribeToChanges) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/changes.ts | `src/frontend/lib/client/index.ts:12` |
| [`subscribeToChanges`](client/streams/changes.ts.md#interface-subscribeToChanges) | function | ×1 | ×1 | Hear of the changes other devices make, with `ownDevice` also of this device's own. Returns the unsubscribe. | `src/frontend/lib/client/streams/changes.ts:106-115` |
| [`switchClaudeAccount`](client/api/system.ts.md#interface-switchClaudeAccount) | function | ×1 | ×1 | Have Pi use another subscription, on every host and in running threads too. | `src/frontend/lib/client/api/system.ts:28-30` |
| [`switchClaudeAccount`](client/api/system.ts.md#interface-switchClaudeAccount) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`takeBackThreadMessage`](client/api/threads.ts.md#interface-takeBackThreadMessage) | function | ×1 | ×2 | Take a waiting message off the queue and answer its content; rejects with ApiError 409 once the agent is taking it, 404… | `src/frontend/lib/client/api/threads.ts:222-225` |
| [`takeBackThreadMessage`](client/api/threads.ts.md#interface-takeBackThreadMessage) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`templateSetsResource`](client/state/resources.ts.md#interface-templateSetsResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`templateSetsResource`](client/state/resources.ts.md#interface-templateSetsResource) | constant | ×1 | ×1 | The LaTeX template sets a new file can start from. | `src/frontend/lib/client/state/resources.ts:158` |
| [`terminalSessionUrl`](client/urls.ts.md#interface-terminalSessionUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`terminalSessionUrl`](client/urls.ts.md#interface-terminalSessionUrl) | function | ×1 | ×1 |  | `src/frontend/lib/client/urls.ts:85-87` |
| [`threadOfSession`](client/state/sessionRows.ts.md#interface-threadOfSession) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`threadOfSession`](client/state/sessionRows.ts.md#interface-threadOfSession) | function | ×1 | ×2 | The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is… | `src/frontend/lib/client/state/sessionRows.ts:296-300` |
| [`threadSubagentsResource`](client/state/threadWorkspace.ts.md#interface-threadSubagentsResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`threadSubagentsResource`](client/state/threadWorkspace.ts.md#interface-threadSubagentsResource) | constant | ×1 | ×1 | The subagents each thread started, by its id. | `src/frontend/lib/client/state/threadWorkspace.ts:85-88` |
| [`threadUsageResource`](client/state/threadUsage.ts.md#interface-threadUsageResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadUsage.ts | `src/frontend/lib/client/index.ts:31` |
| [`threadUsageResource`](client/state/threadUsage.ts.md#interface-threadUsageResource) | function | ×1 | ×1 |  | `src/frontend/lib/client/state/threadUsage.ts:19-21` |
| [`topicTree`](client/api/memory.ts.md#interface-topicTree) | function | ×1 | ×1 | The topics below `path` with all levels under them, the whole tree without it. | `src/frontend/lib/client/api/memory.ts:6-8` |
| [`topicTree`](client/api/memory.ts.md#interface-topicTree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/memory.ts | `src/frontend/lib/client/index.ts:9` |
| [`transcribeDictation`](client/api/system.ts.md#interface-transcribeDictation) | function | ×1 | ×2 | Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence. | `src/frontend/lib/client/api/system.ts:103-106` |
| [`transcribeDictation`](client/api/system.ts.md#interface-transcribeDictation) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`updateUserSettings`](client/api/system.ts.md#interface-updateUserSettings) | function | ×1 | ×2 | Change the named settings, `null` resets one to its default, and answer the stored ones. The request outlives the page. | `src/frontend/lib/client/api/system.ts:91-93` |
| [`updateUserSettings`](client/api/system.ts.md#interface-updateUserSettings) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`watchBriefings`](client/state/threadChanges.ts.md#interface-watchBriefings) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadChanges.ts | `src/frontend/lib/client/index.ts:28` |
| [`watchBriefings`](client/state/threadChanges.ts.md#interface-watchBriefings) | function | ×1 | ×1 | Read the briefings now and keep them current while anything watches; the watcher subscribes to `briefingsResource`.… | `src/frontend/lib/client/state/threadChanges.ts:66-76` |
| [`watchFiles`](client/streams/fileWatch.ts.md#interface-watchFiles) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/fileWatch.ts | `src/frontend/lib/client/index.ts:15` |
| [`watchFiles`](client/streams/fileWatch.ts.md#interface-watchFiles) | function | ×1 | ×1 | Announce disk changes of files and folders to the `onFileChange` listeners until the returned function is called. A… | `src/frontend/lib/client/streams/fileWatch.ts:139-153` |
| [`watchPlugin`](client/streams/pluginLive.ts.md#interface-watchPlugin) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/pluginLive.ts | `src/frontend/lib/client/index.ts:17` |
| [`watchPlugin`](client/streams/pluginLive.ts.md#interface-watchPlugin) | function | ×1 | ×1 | Report the plugin's events to `onEvent` until the returned function is called, after a reconnect a `changed`. | `src/frontend/lib/client/streams/pluginLive.ts:14-20` |
| [`watchSessionRows`](client/state/sessionRows.ts.md#interface-watchSessionRows) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`watchSessionRows`](client/state/sessionRows.ts.md#interface-watchSessionRows) | function | ×1 | ×1 | Keep the session rows live while anything watches; returns the stop. | `src/frontend/lib/client/state/sessionRows.ts:268-278` |
| [`watchThreadWorkspace`](client/state/threadWorkspace.ts.md#interface-watchThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`watchThreadWorkspace`](client/state/threadWorkspace.ts.md#interface-watchThreadWorkspace) | function | ×1 | ×1 | Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this… | `src/frontend/lib/client/state/threadWorkspace.ts:164-178` |
| [`worktreesKey`](client/state/resources.ts.md#interface-worktreesKey) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`worktreesKey`](client/state/resources.ts.md#interface-worktreesKey) | constant | ×1 | ×2 | The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too. | `src/frontend/lib/client/state/resources.ts:149` |
| [`worktreesResource`](client/state/resources.ts.md#interface-worktreesResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`worktreesResource`](client/state/resources.ts.md#interface-worktreesResource) | constant | ×1 | ×2 | Worktrees of each mount, by `worktreesKey`. | `src/frontend/lib/client/state/resources.ts:152-155` |
| [`writeDocument`](client/api/documents.ts.md#interface-writeDocument) | function | ×1 | ×1 | Save the document `name`, over the stored one when it exists. | `src/frontend/lib/client/api/documents.ts:68-72` |
| [`writeDocument`](client/api/documents.ts.md#interface-writeDocument) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:9` |
| [`writeReference`](client/api/references.ts.md#interface-writeReference) | function | ×1 | ×1 | Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`) and tell every open view of it. | `src/frontend/lib/client/api/references.ts:36-42` |
| [`writeReference`](client/api/references.ts.md#interface-writeReference) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/references.ts | `src/frontend/lib/client/index.ts:10` |
| [`zettelkastenFolders`](client/api/zettelkasten.ts.md#interface-zettelkastenFolders) | function | ×1 | ×1 | The names of all folders, the empty ones too. | `src/frontend/lib/client/api/zettelkasten.ts:43-45` |
| [`zettelkastenFolders`](client/api/zettelkasten.ts.md#interface-zettelkastenFolders) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`zettelkastenNotes`](client/api/zettelkasten.ts.md#interface-zettelkastenNotes) | function | ×1 | ×2 | The notes that hold every word of `query`, the last changed first; all of them for an empty one. | `src/frontend/lib/client/api/zettelkasten.ts:11-13` |
| [`zettelkastenNotes`](client/api/zettelkasten.ts.md#interface-zettelkastenNotes) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |

**`ApiError`** · `src/frontend/lib/client/http/request.ts:13-18` · class · ×22 files · ×30 uses

```ts
export class ApiError extends Error
```

A non-2xx answer: its status, and the `code` and `detail` where the backend's refusal names them.

**`ApiError`** · `src/frontend/lib/client/index.ts:9` · re-export · ×22 files · ×30 uses

Defined in [`src/frontend/lib/client/http/request.ts`](client/http/request.ts.md#interface-ApiError)

**`callFactory`** · `src/frontend/lib/client/api/factory.ts:16-26` · function · ×22 files · ×34 uses

```ts
export function callFactory<T>(
  action: FactoryActionName,
  params: Record<string, unknown> = {},
  options: { origin?: string } = {},
): Promise<T>
```

Run a factory action and answer its result unchecked as `T`.
- A refusal rejects with an `ApiError` that carries the factory's message, `code` (`invalid`, `not_found`, `busy`, `refused`,
  `failed`) and `detail` (`{force: true}` on a removal `force` would allow)
- `options.origin` names the Pi session the call is made for

**`callFactory`** · `src/frontend/lib/client/index.ts:9` · re-export · ×22 files · ×34 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](client/api/factory.ts.md#interface-callFactory)

**`LiveThreadState`** · `src/frontend/lib/client/index.ts:24` · re-export · ×20 files · ×68 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](client/state/liveThread.ts.md#interface-LiveThreadState)

**`LiveThreadState`** · `src/frontend/lib/client/state/liveThread.ts:26-41` · interface · ×20 files · ×68 uses

```ts
export interface LiveThreadState
```

**`liveThread`** · `src/frontend/lib/client/index.ts:24` · re-export · ×17 files · ×22 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](client/state/liveThread.ts.md#interface-liveThread)

**`liveThread`** · `src/frontend/lib/client/state/liveThread.ts:85-92` · function · ×17 files · ×22 uses

```ts
export function liveThread(threadId: string): LiveThread
```

**`ThreadItem`** · `src/frontend/lib/client/index.ts:30` · re-export · ×13 files · ×49 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-ThreadItem)

**`SessionRow`** · `src/frontend/lib/client/index.ts:27` · re-export · ×12 files · ×54 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-SessionRow)

**`SessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:24-32` · interface · ×12 files · ×54 uses

```ts
export interface SessionRow
```

One row of a session list: a thread.

**`fileViewerRawUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×12 files · ×15 uses

Defined in [`src/frontend/lib/client/urls.ts`](client/urls.ts.md#interface-fileViewerRawUrl)

**`fileViewerRawUrl`** · `src/frontend/lib/client/urls.ts:48-51` · function · ×12 files · ×15 uses

```ts
export function fileViewerRawUrl(path: string, version = 0): string
```

Direct URL to a file's raw bytes (images, PDFs), usable as an `<img>`/PDF src; a new `version` makes the browser read a changed file again.

**`loadFileViewerText`** · `src/frontend/lib/client/api/fileroots.ts:80-83` · function · ×11 files · ×19 uses

```ts
export async function loadFileViewerText(path: string): Promise<string>
```

**`loadFileViewerText`** · `src/frontend/lib/client/index.ts:9` · re-export · ×11 files · ×19 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](client/api/fileroots.ts.md#interface-loadFileViewerText)

**`FACTORY_VIEWS`** · `src/frontend/lib/client/index.ts:22` · re-export · ×7 files · ×12 uses

Defined in [`src/frontend/lib/client/state/factoryViews.ts`](client/state/factoryViews.ts.md#interface-FACTORY_VIEWS)

**`FACTORY_VIEWS`** · `src/frontend/lib/client/state/factoryViews.ts:38-67` · constant · ×7 files · ×12 uses

```ts
export const FACTORY_VIEWS
```

**`ModelRef`** · `src/frontend/lib/client/index.ts:30` · re-export · ×7 files · ×17 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-ModelRef)

**`TakenBackMessage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×7 files · ×8 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-TakenBackMessage)

**`ThreadSummary`** · `src/frontend/lib/client/index.ts:30` · re-export · ×7 files · ×12 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-ThreadSummary)

**`Transcript`** · `src/frontend/lib/client/index.ts:30` · re-export · ×7 files · ×10 uses

Defined in [`src/frontend/lib/client/state/threadTypes.ts`](client/state/threadTypes.ts.md#interface-Transcript)

**`Transcript`** · `src/frontend/lib/client/state/threadTypes.ts:16-23` · interface · ×7 files · ×10 uses

```ts
export interface Transcript
```

**`projectDocumentsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×7 files · ×7 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-projectDocumentsResource)

**`projectDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:128-136` · constant · ×7 files · ×7 uses

```ts
export const projectDocumentsResource
```

The files each project lists, by project slug, none for a project that no longer exists.

**`refresh`** · `src/frontend/lib/client/index.ts:25` · re-export · ×7 files · ×7 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](client/state/resource.ts.md#interface-refresh)

**`refresh`** · `src/frontend/lib/client/state/resource.ts:208-212` · function · ×7 files · ×7 uses

```ts
export async function refresh<T>(resource: Resource<T>): Promise<void>
```

Invalidate `resource` and wait for the re-read of a subscribed value. A failed read keeps the value and rejects nothing.

**`sendToThread`** · `src/frontend/lib/client/api/threads.ts:145-148` · function · ×7 files · ×9 uses

```ts
export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode, messageKey?: string): Promise<void>
```

Send a message; one with a `messageKey` can be sent again with it, in mode `prompt` only, without arriving twice.

**`sendToThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×7 files · ×9 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-sendToThread)

**`writeRootFile`** · `src/frontend/lib/client/api/fileroots.ts:75-78` · function · ×7 files · ×7 uses

```ts
export async function writeRootFile(path: string, content: string, base: string | undefined): Promise<string | undefined>
```

Write a mounted file.
- With `base`, the text `content` was made from, changes the file got since are merged in and the stored text is answered;
  rejects with ApiError 409, without writing, when they touch the same lines or the file is a `.canvas` or `.ipynb`
- Without `base` the file is overwritten whatever it holds

**`writeRootFile`** · `src/frontend/lib/client/index.ts:9` · re-export · ×7 files · ×7 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](client/api/fileroots.ts.md#interface-writeRootFile)

**`OutgoingImage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×6 files · ×10 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-OutgoingImage)

**`PiRepository`** · `src/frontend/lib/client/api/pi.ts:8` · type · ×6 files · ×21 uses

```ts
export type PiRepository
```

**`PiRepository`** · `src/frontend/lib/client/index.ts:9` · re-export · ×6 files · ×21 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](client/api/pi.ts.md#interface-PiRepository)

**`SessionStatus`** · `src/frontend/lib/client/index.ts:27` · re-export · ×6 files · ×17 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-SessionStatus)

**`SessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:49-66` · interface · ×6 files · ×17 uses

```ts
export interface SessionStatus
```

What a row's dot shows.

**`factoryRead`** · `src/frontend/lib/client/index.ts:21` · re-export · ×6 files · ×6 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](client/state/factoryReads.ts.md#interface-factoryRead)

**`factoryRead`** · `src/frontend/lib/client/state/factoryReads.ts:178-185` · function · ×6 files · ×6 uses

```ts
export function factoryRead<A extends FactoryReadAction>({ action, params, topics }: FactoryViewRead<A>): FactoryRead<FactoryReadAnswers[A]>
```

The shared read of a view's declaration: equal action and params give the same one.

**`fetchBytes`** · `src/frontend/lib/client/http/bytes.ts:6-8` · function · ×6 files · ×6 uses

```ts
export async function fetchBytes(url: string, init: ApiInit = {}): Promise<Blob>
```

The bytes behind `url`, absolute (also `blob:` and `data:`) or a backend path from `/api` on. Rejects with `ApiError` on a non-2xx.

**`fetchBytes`** · `src/frontend/lib/client/index.ts:5` · re-export · ×6 files · ×6 uses

Defined in [`src/frontend/lib/client/http/bytes.ts`](client/http/bytes.ts.md#interface-fetchBytes)

**`onFileMove`** · `src/frontend/lib/client/index.ts:23` · re-export · ×6 files · ×7 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](client/state/fileEvents.ts.md#interface-onFileMove)

**`onFileMove`** · `src/frontend/lib/client/state/fileEvents.ts:23-32` · function · ×6 files · ×7 uses

```ts
export function onFileMove(listener: FileMoveListener): () => void
```

Call `listener` for every file moved on any device. Returns the unsubscribe.

**`projectsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×6 files · ×9 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-projectsResource)

**`projectsResource`** · `src/frontend/lib/client/state/resources.ts:122` · constant · ×6 files · ×9 uses

```ts
export const projectsResource
```

**`ChatListing`** · `src/frontend/lib/client/api/chat.ts:93` · type · ×5 files · ×16 uses

```ts
export type ChatListing
```

A chat of the user, project chats included.

**`ChatListing`** · `src/frontend/lib/client/index.ts:9` · re-export · ×5 files · ×16 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](client/api/chat.ts.md#interface-ChatListing)

**`ZettelkastenEntry`** · `src/frontend/lib/client/api/zettelkasten.ts:6` · type · ×5 files · ×11 uses

```ts
export type ZettelkastenEntry
```

A note as the list shows it; `name` identifies it and is what `[[name]]` links to.

**`ZettelkastenEntry`** · `src/frontend/lib/client/index.ts:9` · re-export · ×5 files · ×11 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](client/api/zettelkasten.ts.md#interface-ZettelkastenEntry)

**`briefingsResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×5 files · ×5 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](client/state/threadWorkspace.ts.md#interface-briefingsResource)

**`briefingsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:97-100` · constant · ×5 files · ×5 uses

```ts
export const briefingsResource
```

The last report of each thread that has one, by its id.

**`canvasEndpoint`** · `src/frontend/lib/client/api/canvases.ts:15-17` · function · ×5 files · ×5 uses

```ts
export function canvasEndpoint(canvasKey: string): CanvasEndpoint
```

**`canvasEndpoint`** · `src/frontend/lib/client/index.ts:9` · re-export · ×5 files · ×5 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](client/api/canvases.ts.md#interface-canvasEndpoint)

**`configureClient`** · `src/frontend/lib/client/setup.ts:41-43` · function · ×5 files · ×6 uses

```ts
export function configureClient(platform: ClientPlatform): void
```

**`threadWorkspaceResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×5 files · ×10 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](client/state/threadWorkspace.ts.md#interface-threadWorkspaceResource)

**`threadWorkspaceResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:9-14` · constant · ×5 files · ×10 uses

```ts
export const threadWorkspaceResource: ResourceFamily<ThreadWorkspaceState>
```

The workspace and preview of each thread, by its id. A thread without a value is read by itself, held ones share a request.

**`ConnectionState`** · `src/frontend/lib/client/index.ts:13` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/streams/connection.ts`](client/streams/connection.ts.md#interface-ConnectionState)

**`ConnectionState`** · `src/frontend/lib/client/streams/connection.ts:5` · type · ×4 files · ×6 uses

```ts
export type ConnectionState
```

**`Json`** · `src/frontend/lib/client/index.ts:30` · re-export · ×4 files · ×7 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-Json)

**`ThreadImage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×4 files · ×10 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-ThreadImage)

**`attachReference`** · `src/frontend/lib/client/api/references.ts:20-26` · function · ×4 files · ×5 uses

```ts
export async function attachReference(path: string): Promise<Attachment>
```

Attach any document as a live reference, which is read again on every send. `path` is an absolute path or a stored document's key.

**`attachReference`** · `src/frontend/lib/client/index.ts:10` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/api/references.ts`](client/api/references.ts.md#interface-attachReference)

**`configureClient`** · `src/frontend/lib/client/index.ts:3` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/client/setup.ts`](client/setup.ts.md#interface-configureClient)

**`fetchThreadBranches`** · `src/frontend/lib/client/api/threads.ts:51-53` · function · ×4 files · ×5 uses

```ts
export function fetchThreadBranches(cwd: string): Promise<ThreadBranches | null>
```

The branches a new thread in `cwd` can start from; null when it gets no workspace of its own.

**`fetchThreadBranches`** · `src/frontend/lib/client/index.ts:9` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-fetchThreadBranches)

**`loadChatHistory`** · `src/frontend/lib/client/api/chat.ts:47-51` · function · ×4 files · ×6 uses

```ts
export async function loadChatHistory(filename: string): Promise<ChatHistory>
```

**`loadChatHistory`** · `src/frontend/lib/client/index.ts:9` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](client/api/chat.ts.md#interface-loadChatHistory)

**`mediaSource`** · `src/frontend/lib/client/api/uploads.ts:56-59` · function · ×4 files · ×7 uses

```ts
export function mediaSource(url: string): string
```

The source to show an attachment from: the uploaded file while this page has it, else `url`.

**`mediaSource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×4 files · ×7 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](client/api/uploads.ts.md#interface-mediaSource)

**`modelsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-modelsResource)

**`modelsResource`** · `src/frontend/lib/client/state/resources.ts:71` · constant · ×4 files · ×5 uses

```ts
export const modelsResource
```

**`notesResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-notesResource)

**`notesResource`** · `src/frontend/lib/client/state/resources.ts:125` · constant · ×4 files · ×5 uses

```ts
export const notesResource
```

Canvases and notes outside any project.

**`rootTreeKey`** · `src/frontend/lib/client/index.ts:26` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-rootTreeKey)

**`rootTreeKey`** · `src/frontend/lib/client/state/resources.ts:142-143` · constant · ×4 files · ×6 uses

```ts
export const rootTreeKey
```

The key of `rootTreeResource`; the same folders in another order are the same key.

**`rootTreeResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-rootTreeResource)

**`rootTreeResource`** · `src/frontend/lib/client/state/resources.ts:146` · constant · ×4 files · ×6 uses

```ts
export const rootTreeResource
```

The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is shown.

**`syncCursorReady`** · `src/frontend/lib/client/index.ts:12` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/client/streams/changes.ts`](client/streams/changes.ts.md#interface-syncCursorReady)

**`syncCursorReady`** · `src/frontend/lib/client/streams/changes.ts:97-103` · function · ×4 files · ×4 uses

```ts
export function syncCursorReady(): Promise<void>
```

Resolves once the change feed delivers every later change. Await it before reading state that change events refresh, or
a change made during the read is missed. It never rejects, and resolves after a few seconds also without a connection.

**`uploadFile`** · `src/frontend/lib/client/api/uploads.ts:72-78` · function · ×4 files · ×5 uses

```ts
export async function uploadFile(chatId: string, file: File, slug: string | null = null, overwrite = false): Promise<Attachment>
```

**`uploadFile`** · `src/frontend/lib/client/index.ts:9` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](client/api/uploads.ts.md#interface-uploadFile)

**`watchCheckouts`** · `src/frontend/lib/client/index.ts:15` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/client/streams/fileWatch.ts`](client/streams/fileWatch.ts.md#interface-watchCheckouts)

**`watchCheckouts`** · `src/frontend/lib/client/streams/fileWatch.ts:160-175` · function · ×4 files · ×4 uses

```ts
export function watchCheckouts(checkouts: readonly string[], onChange: (path: string) => void, listeners: CheckoutListeners = {}): () => void
```

Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its changed
files, commit or branches. Also once per checkout when its watch starts and after a reconnect. A folder outside a git
repository is never reported. Returns the unwatch.

**`FindingRef`** · `src/frontend/lib/client/api/findings.ts:8` · type · ×3 files · ×21 uses

```ts
export type FindingRef
```

**`FindingRef`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×21 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](client/api/findings.ts.md#interface-FindingRef)

**`FindingsPanel`** · `src/frontend/lib/client/api/findings.ts:6` · type · ×3 files · ×11 uses

```ts
export type FindingsPanel
```

**`FindingsPanel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×11 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](client/api/findings.ts.md#interface-FindingsPanel)

**`Harness`** · `src/frontend/lib/client/index.ts:30` · re-export · ×3 files · ×5 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-Harness)

**`Login`** · `src/frontend/lib/client/api/logins.ts:6` · type · ×3 files · ×7 uses

```ts
export type Login
```

**`Login`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×7 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](client/api/logins.ts.md#interface-Login)

**`UserSettingsData`** · `src/frontend/lib/client/api/system.ts:83` · type · ×3 files · ×24 uses

```ts
export type UserSettingsData
```

**`UserSettingsData`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×24 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-UserSettingsData)

**`agentsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-agentsResource)

**`agentsResource`** · `src/frontend/lib/client/state/resources.ts:77` · constant · ×3 files · ×3 uses

```ts
export const agentsResource
```

The agents a new thread can start with, whose files the owner edits outside the app.

**`archiveSessionRow`** · `src/frontend/lib/client/index.ts:27` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-archiveSessionRow)

**`archiveSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:335-341` · function · ×3 files · ×3 uses

```ts
export async function archiveSessionRow(row: SessionRow, archived: boolean): Promise<ThreadSummary>
```

**`claudeApiKeysResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×3 files · ×5 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-claudeApiKeysResource)

**`claudeApiKeysResource`** · `src/frontend/lib/client/state/resources.ts:112` · constant · ×3 files · ×5 uses

```ts
export const claudeApiKeysResource: Resource<ApiCredit[]>
```

The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only.

**`createDocument`** · `src/frontend/lib/client/api/documents.ts:59-61` · function · ×3 files · ×3 uses

```ts
export async function createDocument(slug: string, name: string, content: string = ""): Promise<ProjectDocument>
```

Store the new document `name`, rejected with 409 when the name is taken.

**`createDocument`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](client/api/documents.ts.md#interface-createDocument)

**`interruptThread`** · `src/frontend/lib/client/api/threads.ts:158-160` · function · ×3 files · ×3 uses

```ts
export function interruptThread(threadId: ThreadId): Promise<void>
```

**`interruptThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-interruptThread)

**`markThreadRead`** · `src/frontend/lib/client/index.ts:27` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-markThreadRead)

**`markThreadRead`** · `src/frontend/lib/client/state/sessionRows.ts:169-174` · function · ×3 files · ×3 uses

```ts
export function markThreadRead(threadId: string): void
```

Clear the unread mark of `threadId`, e.g. while it is in view.

**`onFileRemoval`** · `src/frontend/lib/client/index.ts:23` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](client/state/fileEvents.ts.md#interface-onFileRemoval)

**`onFileRemoval`** · `src/frontend/lib/client/state/fileEvents.ts:61-70` · function · ×3 files · ×3 uses

```ts
export function onFileRemoval(listener: (path: string) => void): () => void
```

Call `listener` with every path (a file or a folder) deleted on any device. Returns the unsubscribe.

**`pinSessionRow`** · `src/frontend/lib/client/index.ts:27` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-pinSessionRow)

**`pinSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:305-320` · function · ×3 files · ×3 uses

```ts
export async function pinSessionRow(row: SessionRow, pinned: boolean): Promise<void>
```

**`prepareWorkbench`** · `src/frontend/lib/client/api/workbench.ts:13-15` · function · ×3 files · ×3 uses

```ts
export function prepareWorkbench(path: string): Promise<PreparedWorkbench>
```

Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back.

**`prepareWorkbench`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](client/api/workbench.ts.md#interface-prepareWorkbench)

**`promptsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-promptsResource)

**`promptsResource`** · `src/frontend/lib/client/state/resources.ts:80` · constant · ×3 files · ×3 uses

```ts
export const promptsResource
```

Resolved system prompt per prompt slug.

**`resourceFamily`** · `src/frontend/lib/client/index.ts:25` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](client/state/resource.ts.md#interface-resourceFamily)

**`resourceFamily`** · `src/frontend/lib/client/state/resource.ts:191-205` · function · ×3 files · ×3 uses

```ts
export function resourceFamily<T>(
  read: (key: string, signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): ResourceFamily<T>
```

Share `read`'s result per key, e.g. the reasoning levels of each model.

**`rewriteImages`** · `src/frontend/lib/client/index.ts:4` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/urls.ts`](client/urls.ts.md#interface-rewriteImages)

**`rewriteImages`** · `src/frontend/lib/client/urls.ts:38-41` · function · ×3 files · ×3 uses

```ts
export function rewriteImages(content: string, pdfName: string): string
```

Point MinerU's relative `images/<name>` markdown refs at the per-user library cache, keyed by the PDF's stem.

**`saveChat`** · `src/frontend/lib/client/api/projects.ts:64-72` · function · ×3 files · ×3 uses

```ts
export async function saveChat(
  historyFile: string, projectSlug: string | null, messages: Message[],
  options: SaveChatOptions & { chatId: string; title: string },
): Promise<string>
```

Save a chat to `historyFile`, as a tab of project `projectSlug` when it belongs to that one.
Resolves to the chat's new revision. With an `expectedRevision` the file no longer has, rejects with an `ApiError` of status 412.

**`saveChat`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](client/api/projects.ts.md#interface-saveChat)

**`watchDocumentLists`** · `src/frontend/lib/client/index.ts:26` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-watchDocumentLists)

**`watchDocumentLists`** · `src/frontend/lib/client/state/resources.ts:244-310` · function · ×3 files · ×3 uses

```ts
export function watchDocumentLists(): () => void
```

Keep the projects, the document lists, the file mounts and the chat histories current with changes made on any device, this one included. Returns the stop.

**`writeBinaryDocument`** · `src/frontend/lib/client/api/documents.ts:74-77` · function · ×3 files · ×3 uses

```ts
export async function writeBinaryDocument(slug: string, filename: string, blob: Blob): Promise<ProjectDocument>
```

**`writeBinaryDocument`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](client/api/documents.ts.md#interface-writeBinaryDocument)

**`ApiCredit`** · `src/frontend/lib/client/api/system.ts:37` · type · ×2 files · ×5 uses

```ts
export type ApiCredit
```

**`ApiCredit`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-ApiCredit)

**`BrowserPage`** · `src/frontend/lib/client/index.ts:18` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](client/streams/threadBrowser.ts.md#interface-BrowserPage)

**`BrowserPage`** · `src/frontend/lib/client/streams/threadBrowser.ts:32-37` · interface · ×2 files · ×3 uses

```ts
export interface BrowserPage
```

A page the agent has open in its browser; the stream shows the active one.

**`BrowserStatus`** · `src/frontend/lib/client/index.ts:18` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](client/streams/threadBrowser.ts.md#interface-BrowserStatus)

**`BrowserStatus`** · `src/frontend/lib/client/streams/threadBrowser.ts:11-21` · interface · ×2 files · ×4 uses

```ts
export interface BrowserStatus
```

Whether a browser runs and who controls it.

**`CanvasEndpoint`** · `src/frontend/lib/client/api/canvases.ts:13` · type · ×2 files · ×5 uses

```ts
export type CanvasEndpoint
```

The encoded API path of one canvas, as its owner or a share link reaches it.

**`CanvasEndpoint`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](client/api/canvases.ts.md#interface-CanvasEndpoint)

**`FactoryTopic`** · `src/frontend/lib/client/index.ts:14` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/streams/factoryChanges.ts`](client/streams/factoryChanges.ts.md#interface-FactoryTopic)

**`FactoryTopic`** · `src/frontend/lib/client/streams/factoryChanges.ts:12-20` · type · ×2 files · ×3 uses

```ts
export type FactoryTopic
```

What a notice says changed; a wave goes by the first 8 characters of its id, a task and a session by the whole id.

**`FindingHead`** · `src/frontend/lib/client/api/findings.ts:9` · type · ×2 files · ×17 uses

```ts
export type FindingHead
```

**`FindingHead`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×17 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](client/api/findings.ts.md#interface-FindingHead)

**`HostChoice`** · `src/frontend/lib/client/api/system.ts:115` · type · ×2 files · ×3 uses

```ts
export type HostChoice
```

**`HostChoice`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-HostChoice)

**`IDLE_SESSION_STATUS`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-IDLE_SESSION_STATUS)

**`IDLE_SESSION_STATUS`** · `src/frontend/lib/client/state/sessionRows.ts:68` · constant · ×2 files · ×2 uses

```ts
export const IDLE_SESSION_STATUS: SessionStatus
```

**`LoginMethod`** · `src/frontend/lib/client/api/logins.ts:7` · type · ×2 files · ×4 uses

```ts
export type LoginMethod
```

**`LoginMethod`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](client/api/logins.ts.md#interface-LoginMethod)

**`MachineStatus`** · `src/frontend/lib/client/api/system.ts:114` · type · ×2 files · ×4 uses

```ts
export type MachineStatus
```

**`MachineStatus`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-MachineStatus)

**`NOTICE_REST_MS`** · `src/frontend/lib/client/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/pacedRuns.ts`](client/streams/pacedRuns.ts.md#interface-NOTICE_REST_MS)

**`NOTICE_REST_MS`** · `src/frontend/lib/client/streams/pacedRuns.ts:4` · constant · ×2 files · ×2 uses

```ts
export const NOTICE_REST_MS
```

The rest between two reads of factory state: each takes seconds and starts a process on the host.

**`OpenedWorkbenchChat`** · `src/frontend/lib/client/api/workbench.ts:59-66` · interface · ×2 files · ×9 uses

```ts
export interface OpenedWorkbenchChat
```

An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute folder of the template sets.

**`OpenedWorkbenchChat`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×9 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](client/api/workbench.ts.md#interface-OpenedWorkbenchChat)

**`PacedRuns`** · `src/frontend/lib/client/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/pacedRuns.ts`](client/streams/pacedRuns.ts.md#interface-PacedRuns)

**`PacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:6-13` · interface · ×2 files · ×2 uses

```ts
export interface PacedRuns
```

**`PageRecord`** · `src/frontend/lib/client/api/perf.ts:8-18` · interface · ×2 files · ×4 uses

```ts
export interface PageRecord
```

One measurement: numbers are finite and not negative, `bytes` and `count` whole, `count` at least 1; what is unknown is left out.

**`PageRecord`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/api/perf.ts`](client/api/perf.ts.md#interface-PageRecord)

**`PendingMessage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-PendingMessage)

**`PiFileScope`** · `src/frontend/lib/client/api/pi.ts:11` · type · ×2 files · ×4 uses

```ts
export type PiFileScope
```

Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder.

**`PiFileScope`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](client/api/pi.ts.md#interface-PiFileScope)

**`Resource`** · `src/frontend/lib/client/index.ts:25` · re-export · ×2 files · ×8 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](client/state/resource.ts.md#interface-Resource)

**`Resource`** · `src/frontend/lib/client/state/resource.ts:4-19` · interface · ×2 files · ×8 uses

```ts
export interface Resource<T>
```

One backend value shared by every subscriber.

**`SendMode`** · `src/frontend/lib/client/index.ts:30` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-SendMode)

**`SignInFlow`** · `src/frontend/lib/client/api/logins.ts:8` · type · ×2 files · ×6 uses

```ts
export type SignInFlow
```

**`SignInFlow`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×6 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](client/api/logins.ts.md#interface-SignInFlow)

**`StoreItem`** · `src/frontend/lib/client/api/library.ts:6` · type · ×2 files · ×7 uses

```ts
export type StoreItem
```

**`StoreItem`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/client/api/library.ts`](client/api/library.ts.md#interface-StoreItem)

**`StoreItemDetail`** · `src/frontend/lib/client/api/library.ts:7` · type · ×2 files · ×2 uses

```ts
export type StoreItemDetail
```

**`StoreItemDetail`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/library.ts`](client/api/library.ts.md#interface-StoreItemDetail)

**`WorkspaceJob`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-WorkspaceJob)

**`WorkspaceJob`** · `src/frontend/lib/client/state/sessionRows.ts:40` · type · ×2 files · ×2 uses

```ts
export type WorkspaceJob
```

The review or merge of a session's work that runs, or is due, without its agent.

**`addFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:46-48` · function · ×2 files · ×2 uses

```ts
export async function addFileRoot(path: string): Promise<void>
```

**`addFileRoot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](client/api/fileroots.ts.md#interface-addFileRoot)

**`allDocumentsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-allDocumentsResource)

**`allDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:139` · constant · ×2 files · ×2 uses

```ts
export const allDocumentsResource
```

Every document any project references, the document picker's global list.

**`announceFileChange`** · `src/frontend/lib/client/index.ts:23` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](client/state/fileEvents.ts.md#interface-announceFileChange)

**`announceFileChange`** · `src/frontend/lib/client/state/fileEvents.ts:35-37` · function · ×2 files · ×2 uses

```ts
export function announceFileChange(path: string): void
```

Tell every `onFileChange` listener that the file at `path` changed on disk or by this device, whose own change events never come back.

**`apiRoot`** · `src/frontend/lib/client/index.ts:4` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/urls.ts`](client/urls.ts.md#interface-apiRoot)

**`apiRoot`** · `src/frontend/lib/client/urls.ts:25-27` · function · ×2 files · ×2 uses

```ts
export function apiRoot(): string
```

What the backend's root-relative paths (`/api/assets/...`) resolve against: its origin, plus the prefix a proxy serves it under.

**`applyArchitectureOperations`** · `src/frontend/lib/client/api/architecture.ts:22-24` · function · ×2 files · ×3 uses

```ts
export function applyArchitectureOperations(slug: string, ops: ArchitectureOperation[], file: string | null): Promise<ArchitectureWorkspace>
```

Apply `ops` to the current model; rejects with ApiError 400 and a reason when one no longer fits it.
`file` is where new top-level elements are written, null for operations that name their own file.

**`applyArchitectureOperations`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](client/api/architecture.ts.md#interface-applyArchitectureOperations)

**`architectureResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-architectureResource)

**`architectureResource`** · `src/frontend/lib/client/state/resources.ts:161-164` · constant · ×2 files · ×7 uses

```ts
export const architectureResource
```

A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives.

**`cascadeDelete`** · `src/frontend/lib/client/api/chat.ts:87-90` · function · ×2 files · ×2 uses

```ts
export async function cascadeDelete(filename: string): Promise<Schemas["CascadeDeleted"]>
```

**`cascadeDelete`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](client/api/chat.ts.md#interface-cascadeDelete)

**`claudeAccountsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-claudeAccountsResource)

**`claudeAccountsResource`** · `src/frontend/lib/client/state/resources.ts:109` · constant · ×2 files · ×4 uses

```ts
export const claudeAccountsResource: Resource<ClaudeAccounts>
```

The Claude subscriptions Pi can use; a switch on another host shows with the next read.

**`createThread`** · `src/frontend/lib/client/index.ts:29` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/threadLists.ts`](client/state/threadLists.ts.md#interface-createThread)

**`createThread`** · `src/frontend/lib/client/state/threadLists.ts:11-15` · function · ×2 files · ×2 uses

```ts
export async function createThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

**`currentConnectionPool`** · `src/frontend/lib/client/http/request.ts:45-47` · function · ×2 files · ×2 uses

```ts
export function currentConnectionPool(): number
```

**`currentConnectionPool`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/http/request.ts`](client/http/request.ts.md#interface-currentConnectionPool)

**`currentReadMarks`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-currentReadMarks)

**`currentReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:146-149` · function · ×2 files · ×3 uses

```ts
export function currentReadMarks(): Record<string, string>
```

Per thread id the `updatedAt` the user last read; the same object until the marks change.

**`deleteDocument`** · `src/frontend/lib/client/index.ts:20` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](client/state/documentChanges.ts.md#interface-deleteDocument)

**`deleteDocument`** · `src/frontend/lib/client/state/documentChanges.ts:9-12` · function · ×2 files · ×2 uses

```ts
export async function deleteDocument(scope: string, path: string): Promise<void>
```

Delete `path` from project `scope` (the loose notes for "").

**`deleteSessionRow`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-deleteSessionRow)

**`deleteSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:343-347` · function · ×2 files · ×2 uses

```ts
export async function deleteSessionRow(row: SessionRow): Promise<ThreadSummary>
```

**`deleteThread`** · `src/frontend/lib/client/api/threads.ts:178-180` · function · ×2 files · ×3 uses

```ts
export function deleteThread(threadId: ThreadId): Promise<void>
```

**`deleteThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-deleteThread)

**`fetchLegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:126-135` · function · ×2 files · ×3 uses

```ts
export async function fetchLegacySessionItems(sessionId: string, held: ThreadItem[] = []): Promise<LegacySessionItems>
```

The whole transcript of a Pi or OMP session file that is not a thread.
`held`, the items of an earlier read, saves sending those that can no longer change.

**`fetchLegacySessionItems`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-fetchLegacySessionItems)

**`fetchPiRepositories`** · `src/frontend/lib/client/api/pi.ts:14-16` · function · ×2 files · ×2 uses

```ts
export async function fetchPiRepositories(): Promise<PiRepository[]>
```

Git checkouts directly under `~/git` a Pi session may start in.

**`fetchPiRepositories`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](client/api/pi.ts.md#interface-fetchPiRepositories)

**`fetchRootDiffFiles`** · `src/frontend/lib/client/api/git.ts:33-35` · function · ×2 files · ×2 uses

```ts
export async function fetchRootDiffFiles(root: string, counts = true): Promise<RootDiffFiles>
```

Files of the git working tree at a mounted root that differ from HEAD.

**`fetchRootDiffFiles`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/git.ts`](client/api/git.ts.md#interface-fetchRootDiffFiles)

**`fetchThreadCommands`** · `src/frontend/lib/client/api/threads.ts:182-185` · function · ×2 files · ×2 uses

```ts
export async function fetchThreadCommands(threadId: ThreadId): Promise<ThreadCommand[]>
```

**`fetchThreadCommands`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-fetchThreadCommands)

**`fetchThreadDefaults`** · `src/frontend/lib/client/api/threads.ts:41-43` · function · ×2 files · ×2 uses

```ts
export function fetchThreadDefaults(cwd: string, agent?: string | null): Promise<ThreadDefaults>
```

The harness, model and thinking a new coding thread in `cwd`, with `agent` if given, starts on when created without a model.

**`fetchThreadDefaults`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-fetchThreadDefaults)

**`fileRootsEnabledResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-fileRootsEnabledResource)

**`fileRootsEnabledResource`** · `src/frontend/lib/client/state/resources.ts:89` · constant · ×2 files · ×3 uses

```ts
export const fileRootsEnabledResource
```

Whether any file root is mounted.

**`findSynctexSource`** · `src/frontend/lib/client/api/latex.ts:20-23` · function · ×2 files · ×2 uses

```ts
export function findSynctexSource(root: string, page: number, x: number, y: number, word = "", offset = 0, occurrence = 0): Promise<SynctexClickedSource>
```

The source spot of a double-click in the PDF built from *root*. Rejects with ApiError 404 when there is none, 503 without `synctex`.
- *page* is 1-based, *x* and *y* are PDF points from its top-left corner
- *word* is the clicked word, *offset* the 0-based clicked character in it, *occurrence* its 0-based place among equal words of its line

**`findSynctexSource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](client/api/latex.ts.md#interface-findSynctexSource)

**`getApiBase`** · `src/frontend/lib/client/index.ts:3` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/setup.ts`](client/setup.ts.md#interface-getApiBase)

**`getApiBase`** · `src/frontend/lib/client/setup.ts:51-53` · function · ×2 files · ×2 uses

```ts
export function getApiBase(): string
```

**`harnessesResource`** · `src/frontend/lib/client/index.ts:29` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/threadLists.ts`](client/state/threadLists.ts.md#interface-harnessesResource)

**`harnessesResource`** · `src/frontend/lib/client/state/threadLists.ts:8` · constant · ×2 files · ×3 uses

```ts
export const harnessesResource
```

Every harness and its models: feeds the model picker, `capabilities` gate optional controls.

**`hostKey`** · `src/frontend/lib/client/api/system.ts:118` · constant · ×2 files · ×5 uses

```ts
export const hostKey
```

Tells hosts of one name apart.

**`hostKey`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-hostKey)

**`hostsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-hostsResource)

**`hostsResource`** · `src/frontend/lib/client/state/resources.ts:120` · constant · ×2 files · ×2 uses

```ts
export const hostsResource
```

The hosts of the network; each read asks them again whether they answer.

**`leaveConnectionPool`** · `src/frontend/lib/client/http/request.ts:50-52` · function · ×2 files · ×2 uses

```ts
export function leaveConnectionPool(pool: number): void
```

Send later requests over a fresh connection. Does nothing when `pool` was left already.

**`leaveConnectionPool`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/http/request.ts`](client/http/request.ts.md#interface-leaveConnectionPool)

**`listAllChats`** · `src/frontend/lib/client/api/chat.ts:102-105` · function · ×2 files · ×2 uses

```ts
export async function listAllChats(signal?: AbortSignal): Promise<ChatListing[]>
```

Every chat of the user, newest first.

**`listAllChats`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](client/api/chat.ts.md#interface-listAllChats)

**`listRootFiles`** · `src/frontend/lib/client/api/fileroots.ts:10-12` · function · ×2 files · ×2 uses

```ts
export async function listRootFiles(): Promise<{ enabled: boolean; files: RootFile[] }>
```

**`listRootFiles`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](client/api/fileroots.ts.md#interface-listRootFiles)

**`loadCanvasSnapshot`** · `src/frontend/lib/client/api/canvases.ts:41-46` · function · ×2 files · ×2 uses

```ts
export async function loadCanvasSnapshot(endpoint: CanvasEndpoint): Promise<CanvasSnapshot>
```

The canvas and its `revision`, from which the change stream can go on without a gap.

**`loadCanvasSnapshot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](client/api/canvases.ts.md#interface-loadCanvasSnapshot)

**`loadTexProject`** · `src/frontend/lib/client/api/latex.ts:11-13` · function · ×2 files · ×2 uses

```ts
export function loadTexProject(path: string): Promise<TexProject>
```

The LaTeX project the file at absolute *path* belongs to.

**`loadTexProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](client/api/latex.ts.md#interface-loadTexProject)

**`markWorkbenchChatInformed`** · `src/frontend/lib/client/api/workbench.ts:96-99` · function · ×2 files · ×2 uses

```ts
export async function markWorkbenchChatInformed(path: string, threadId: string): Promise<WorkbenchChatLink>
```

Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link.

**`markWorkbenchChatInformed`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](client/api/workbench.ts.md#interface-markWorkbenchChatInformed)

**`markZettelkastenNoteRead`** · `src/frontend/lib/client/api/zettelkasten.ts:19-21` · function · ×2 files · ×2 uses

```ts
export async function markZettelkastenNoteRead(name: string): Promise<void>
```

**`markZettelkastenNoteRead`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](client/api/zettelkasten.ts.md#interface-markZettelkastenNoteRead)

**`observeFactoryChanges`** · `src/frontend/lib/client/index.ts:14` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/factoryChanges.ts`](client/streams/factoryChanges.ts.md#interface-observeFactoryChanges)

**`observeFactoryChanges`** · `src/frontend/lib/client/streams/factoryChanges.ts:49-62` · function · ×2 files · ×2 uses

```ts
export function observeFactoryChanges(listener: () => unknown, topics?: readonly FactoryTopic[]): () => void
```

Run `listener` after each change notice, with `topics` only after those that may concern one of them, and after a
reconnect. Returns the unobserve.

A listener that reads must return its promise: runs never overlap and rest in between, so notices meanwhile become one
run. One that returns undefined read nothing, and the next notice runs it at once.

**`observeThreadSocket`** · `src/frontend/lib/client/index.ts:19` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/threadSocket.ts`](client/streams/threadSocket.ts.md#interface-observeThreadSocket)

**`observeThreadSocket`** · `src/frontend/lib/client/streams/threadSocket.ts:214-224` · function · ×2 files · ×2 uses

```ts
export function observeThreadSocket(observer: SocketObserver, { hold = false }: { hold?: boolean } = {}): () => void
```

Hear of changes in any thread while a thread is watched, with `hold` also otherwise. Returns the unobserve.

**`onResourcesReset`** · `src/frontend/lib/client/index.ts:25` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](client/state/resource.ts.md#interface-onResourcesReset)

**`onResourcesReset`** · `src/frontend/lib/client/state/resource.ts:228-230` · function · ×2 files · ×2 uses

```ts
export function onResourcesReset(forget: () => void): void
```

Run `forget` with every `resetResources`, for state kept beside a resource.

**`pacedRuns`** · `src/frontend/lib/client/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/pacedRuns.ts`](client/streams/pacedRuns.ts.md#interface-pacedRuns)

**`pacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:16-58` · function · ×2 files · ×2 uses

```ts
export function pacedRuns(run: () => unknown, restMs: () => number): PacedRuns
```

`run` with at least `restMs` between the end of a run and the next one. A run that answers undefined did nothing and takes no rest.

**`parseFiles`** · `src/frontend/lib/client/api/uploads.ts:87-91` · function · ×2 files · ×2 uses

```ts
export async function parseFiles(chatId: string, filenames: string[], slug: string | null = null): Promise<ParsedAttachment[]>
```

**`parseFiles`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](client/api/uploads.ts.md#interface-parseFiles)

**`piCatalogResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-piCatalogResource)

**`piCatalogResource`** · `src/frontend/lib/client/state/resources.ts:74` · constant · ×2 files · ×2 uses

```ts
export const piCatalogResource
```

Models the Pi gateway serves, with each one's context window and thinking ladder.

**`postSideQuestion`** · `src/frontend/lib/client/api/threads.ts:245-247` · function · ×2 files · ×2 uses

```ts
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary>
```

A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it.

**`postSideQuestion`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-postSideQuestion)

**`readThreadWorkspaceDiff`** · `src/frontend/lib/client/api/threadWorkspace.ts:80-82` · function · ×2 files · ×2 uses

```ts
export function readThreadWorkspaceDiff(threadId: ThreadId, since: DiffStart = "target"): Promise<BranchChanges>
```

The workspace's code changes, uncommitted ones included, against where its branch left the target or the thread started.

**`readThreadWorkspaceDiff`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](client/api/threadWorkspace.ts.md#interface-readThreadWorkspaceDiff)

**`refreshProviderUsage`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-refreshProviderUsage)

**`refreshProviderUsage`** · `src/frontend/lib/client/state/resources.ts:115-117` · function · ×2 files · ×3 uses

```ts
export async function refreshProviderUsage(): Promise<void>
```

Read usage past the server's cache into `providerUsageResource`.

**`refreshRootTree`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-refreshRootTree)

**`refreshRootTree`** · `src/frontend/lib/client/state/resources.ts:192-194` · function · ×2 files · ×3 uses

```ts
export async function refreshRootTree(): Promise<void>
```

Read the file mount tree again, after this device mounted, unmounted or changed files on disk.

**`renameDocument`** · `src/frontend/lib/client/index.ts:20` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](client/state/documentChanges.ts.md#interface-renameDocument)

**`renameDocument`** · `src/frontend/lib/client/state/documentChanges.ts:15-25` · function · ×2 files · ×2 uses

```ts
export async function renameDocument(scope: string, path: string, name: string): Promise<requests.RenamedDocument>
```

Rename `path` of project `scope` (a note when empty) and resolve with the renamed document.

**`reportWidgetError`** · `src/frontend/lib/client/api/threads.ts:326-329` · function · ×2 files · ×2 uses

```ts
export async function reportWidgetError(threadId: string, widget: string, message: string): Promise<void>
```

Hand a script error of a shown widget to the thread's agent with the next message.

**`reportWidgetError`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-reportWidgetError)

**`retryThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:55-57` · function · ×2 files · ×2 uses

```ts
export function retryThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Merge the workspace again after a failed merge, checks included.

**`retryThreadWorkspace`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](client/api/threadWorkspace.ts.md#interface-retryThreadWorkspace)

**`revalidateMounts`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-revalidateMounts)

**`revalidateMounts`** · `src/frontend/lib/client/state/resources.ts:215-217` · function · ×2 files · ×4 uses

```ts
export function revalidateMounts(): void
```

Read every loaded mount tree and every mount's loaded worktrees again.

**`runThreadCommand`** · `src/frontend/lib/client/api/threads.ts:192-194` · function · ×2 files · ×2 uses

```ts
export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void>
```

**`runThreadCommand`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-runThreadCommand)

**`searchChats`** · `src/frontend/lib/client/api/chat.ts:108-111` · function · ×2 files · ×2 uses

```ts
export async function searchChats(query: string, limit = 20, signal?: AbortSignal): Promise<ChatSearchHit[]>
```

Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats.

**`searchChats`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](client/api/chat.ts.md#interface-searchChats)

**`searchSessionThreads`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-searchSessionThreads)

**`searchSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:363-366` · function · ×2 files · ×2 uses

```ts
export async function searchSessionThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it.

**`sessionRowsResource`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-sessionRowsResource)

**`sessionRowsResource`** · `src/frontend/lib/client/state/sessionRows.ts:233` · constant · ×2 files · ×3 uses

```ts
export const sessionRowsResource
```

The rows of every session, newest first. A change re-reads the changed threads only.

**`sessionStatus`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-sessionStatus)

**`sessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:115-126` · function · ×2 files · ×3 uses

```ts
export function sessionStatus(row: SessionRow, readMark: string | undefined): SessionStatus
```

The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change.

**`subagentThreadsResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](client/state/threadWorkspace.ts.md#interface-subagentThreadsResource)

**`subagentThreadsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:79-82` · constant · ×2 files · ×3 uses

```ts
export const subagentThreadsResource
```

The ids of the threads whose subagents still work.

**`subscribeFactoryReads`** · `src/frontend/lib/client/index.ts:21` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](client/state/factoryReads.ts.md#interface-subscribeFactoryReads)

**`subscribeFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:199-202` · function · ×2 files · ×3 uses

```ts
export function subscribeFactoryReads(listener: () => void): () => void
```

Run `listener` when the value or failure of any factory read changed.

**`subscribeToCanvasMutationBatches`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/canvas.ts`](client/streams/canvas.ts.md#interface-subscribeToCanvasMutationBatches)

**`subscribeToCanvasMutationBatches`** · `src/frontend/lib/client/streams/canvas.ts:113-142` · function · ×2 files · ×2 uses

```ts
export function subscribeToCanvasMutationBatches(
  endpoint: CanvasEndpoint,
  sinceRevision: number,
  onBatch: (batch: CanvasAcceptedBatch) => void,
  onConnectionState: (state: ConnectionState) => void,
  onResync: () => void,
): () => void
```

Receive every batch of a canvas after `sinceRevision` (the snapshot's revision) once and in order. Returns the unsubscribe.
`onResync` says that the server no longer holds those batches and that this subscription ended: load the snapshot again
and subscribe from its revision.

**`threadWidgetPageUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/urls.ts`](client/urls.ts.md#interface-threadWidgetPageUrl)

**`threadWidgetPageUrl`** · `src/frontend/lib/client/urls.ts:54-56` · function · ×2 files · ×2 uses

```ts
export function threadWidgetPageUrl(threadId: string, widget: string): string
```

A widget of a thread as a page of its own, in a sandbox without access to the app.

**`unmergedThreadsResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](client/state/threadWorkspace.ts.md#interface-unmergedThreadsResource)

**`unmergedThreadsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:73-76` · constant · ×2 files · ×4 uses

```ts
export const unmergedThreadsResource
```

The ids of the threads whose workspace holds work not merged yet, also once its worktree was released.

**`uploadFactoryImage`** · `src/frontend/lib/client/api/factory.ts:54-57` · function · ×2 files · ×2 uses

```ts
export async function uploadFactoryImage(image: File): Promise<string>
```

Store an image for a task's request or message on the host, resolves to its absolute path.

**`uploadFactoryImage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](client/api/factory.ts.md#interface-uploadFactoryImage)

**`writeArchitectureSource`** · `src/frontend/lib/client/api/architecture.ts:32-35` · function · ×2 files · ×2 uses

```ts
export function writeArchitectureSource(slug: string, path: string, content: string, base?: string): Promise<ArchitectureWorkspace>
```

Replaces `path` with `content`; rejected unless the model then parses without errors.
- With `base`, the text `content` was made from, changes the file got since are merged in; rejects with ApiError 409,
  without writing, when they touch the same lines
- Without `base` the file is overwritten whatever it holds

**`writeArchitectureSource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](client/api/architecture.ts.md#interface-writeArchitectureSource)

**`zettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:15-17` · function · ×2 files · ×3 uses

```ts
export async function zettelkastenNote(name: string, signal?: AbortSignal): Promise<ZettelkastenNote>
```

**`zettelkastenNote`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](client/api/zettelkasten.ts.md#interface-zettelkastenNote)

**`BrowserConnection`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](client/streams/threadBrowser.ts.md#interface-BrowserConnection)

**`BrowserConnection`** · `src/frontend/lib/client/streams/threadBrowser.ts:58-62` · interface · ×1 files · ×3 uses

```ts
export interface BrowserConnection
```

**`BrowserFrame`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](client/streams/threadBrowser.ts.md#interface-BrowserFrame)

**`BrowserFrame`** · `src/frontend/lib/client/streams/threadBrowser.ts:24-29` · interface · ×1 files · ×1 uses

```ts
export interface BrowserFrame
```

One screencast frame: a base64 JPEG of the page at its device size in CSS pixels.

**`BrowserInput`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](client/streams/threadBrowser.ts.md#interface-BrowserInput)

**`BrowserInput`** · `src/frontend/lib/client/streams/threadBrowser.ts:48-53` · type · ×1 files · ×2 uses

```ts
export type BrowserInput
```

Owner input in page coordinates.

**`BrowserPageCopy`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](client/streams/threadBrowser.ts.md#interface-BrowserPageCopy)

**`BrowserPageCopy`** · `src/frontend/lib/client/streams/threadBrowser.ts:40-43` · interface · ×1 files · ×1 uses

```ts
export interface BrowserPageCopy
```

The shown page's address and `sessionStorage`: what a copy of it in another browser starts from.

**`Capability`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-Capability)

**`ChatSearchHit`** · `src/frontend/lib/client/api/chat.ts:99` · type · ×1 files · ×1 uses

```ts
export type ChatSearchHit
```

A chat holding the query, with its first matches.

**`ChatSearchHit`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](client/api/chat.ts.md#interface-ChatSearchHit)

**`ChatSearchMatch`** · `src/frontend/lib/client/api/chat.ts:96` · type · ×1 files · ×1 uses

```ts
export type ChatSearchMatch
```

One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text.

**`ChatSearchMatch`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](client/api/chat.ts.md#interface-ChatSearchMatch)

**`ClientPlatform`** · `src/frontend/lib/client/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/setup.ts`](client/setup.ts.md#interface-ClientPlatform)

**`ClientPlatform`** · `src/frontend/lib/client/setup.ts:11-33` · interface · ×1 files · ×1 uses

```ts
export interface ClientPlatform
```

**`ContextBreakdown`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×5 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-ContextBreakdown)

**`ContextUsage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-ContextUsage)

**`Dialog`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadTypes.ts`](client/state/threadTypes.ts.md#interface-Dialog)

**`Dialog`** · `src/frontend/lib/client/state/threadTypes.ts:14` · type · ×1 files · ×1 uses

```ts
export type Dialog
```

An open request for the user's answer: an extension dialog (select, confirm, input).

**`Explanation`** · `src/frontend/lib/client/api/findings.ts:11` · type · ×1 files · ×1 uses

```ts
export type Explanation
```

**`Explanation`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](client/api/findings.ts.md#interface-Explanation)

**`FactoryReadAction`** · `src/frontend/lib/client/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](client/state/factoryReads.ts.md#interface-FactoryReadAction)

**`FactoryReadAction`** · `src/frontend/lib/client/state/factoryReads.ts:16` · type · ×1 files · ×1 uses

```ts
export type FactoryReadAction
```

**`FactoryReadAnswers`** · `src/frontend/lib/client/index.ts:21` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](client/state/factoryReads.ts.md#interface-FactoryReadAnswers)

**`FactoryReadAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:14` · type · ×1 files · ×2 uses

```ts
export type FactoryReadAnswers
```

The factory reads views share, by action, with the answer each gives.

**`FactoryViewRead`** · `src/frontend/lib/client/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryViews.ts`](client/state/factoryViews.ts.md#interface-FactoryViewRead)

**`FactoryViewRead`** · `src/frontend/lib/client/state/factoryViews.ts:20-27` · interface · ×1 files · ×1 uses

```ts
export interface FactoryViewRead<A extends FactoryReadAction = FactoryReadAction>
```

One read a view declares in `FACTORY_VIEWS`.

**`FactoryWork`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×7 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-FactoryWork)

**`FactoryWork`** · `src/frontend/lib/client/state/sessionRows.ts:43-46` · interface · ×1 files · ×7 uses

```ts
export interface FactoryWork
```

What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one.

**`FileMove`** · `src/frontend/lib/client/index.ts:23` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](client/state/fileEvents.ts.md#interface-FileMove)

**`FileMove`** · `src/frontend/lib/client/state/fileEvents.ts:5-8` · interface · ×1 files · ×1 uses

```ts
export interface FileMove
```

A file that changed its path: `from` and `to` are absolute paths.

**`FindingDetails`** · `src/frontend/lib/client/api/findings.ts:10` · type · ×1 files · ×3 uses

```ts
export type FindingDetails
```

**`FindingDetails`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](client/api/findings.ts.md#interface-FindingDetails)

**`LegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:99-103` · interface · ×1 files · ×2 uses

```ts
export interface LegacySessionItems
```

**`LegacySessionItems`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-LegacySessionItems)

**`LiveNotice`** · `src/frontend/lib/client/index.ts:24` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](client/state/liveThread.ts.md#interface-LiveNotice)

**`LiveNotice`** · `src/frontend/lib/client/state/liveThread.ts:19-24` · interface · ×1 files · ×1 uses

```ts
export interface LiveNotice
```

A notice shown live, as a toast: from the harness or a tool server.

**`LiveThread`** · `src/frontend/lib/client/index.ts:24` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](client/state/liveThread.ts.md#interface-LiveThread)

**`LiveThread`** · `src/frontend/lib/client/state/liveThread.ts:43-53` · interface · ×1 files · ×1 uses

```ts
export interface LiveThread
```

**`Machine`** · `src/frontend/lib/client/api/system.ts:113` · type · ×1 files · ×12 uses

```ts
export type Machine
```

**`Machine`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×12 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-Machine)

**`MouseButton`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](client/streams/threadBrowser.ts.md#interface-MouseButton)

**`MouseButton`** · `src/frontend/lib/client/streams/threadBrowser.ts:45` · type · ×1 files · ×1 uses

```ts
export type MouseButton
```

**`NestedToolCall`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-NestedToolCall)

**`NoticeAction`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-NoticeAction)

**`PanelSection`** · `src/frontend/lib/client/api/findings.ts:15` · type · ×1 files · ×1 uses

```ts
export type PanelSection
```

A collapsed section, filled only when asked for.

**`PanelSection`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](client/api/findings.ts.md#interface-PanelSection)

**`PluginEntry`** · `src/frontend/lib/client/api/plugins.ts:5` · type · ×1 files · ×1 uses

```ts
export type PluginEntry
```

**`PluginEntry`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/plugins.ts`](client/api/plugins.ts.md#interface-PluginEntry)

**`PreparedWorkbench`** · `src/frontend/lib/client/api/workbench.ts:7-10` · interface · ×1 files · ×2 uses

```ts
export interface PreparedWorkbench
```

**`PreparedWorkbench`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](client/api/workbench.ts.md#interface-PreparedWorkbench)

**`RemoveTurnOptions`** · `src/frontend/lib/client/api/threads.ts:201-204` · interface · ×1 files · ×1 uses

```ts
export interface RemoveTurnOptions
```

**`RemoveTurnOptions`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-RemoveTurnOptions)

**`ResourceFamily`** · `src/frontend/lib/client/index.ts:25` · re-export · ×1 files · ×5 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](client/state/resource.ts.md#interface-ResourceFamily)

**`ResourceFamily`** · `src/frontend/lib/client/state/resource.ts:184-188` · interface · ×1 files · ×5 uses

```ts
export interface ResourceFamily<T>
```

One resource per key, created on first use.

**`SESSION_WAVE_PARTS`** · `src/frontend/lib/client/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryViews.ts`](client/state/factoryViews.ts.md#interface-SESSION_WAVE_PARTS)

**`SESSION_WAVE_PARTS`** · `src/frontend/lib/client/state/factoryViews.ts:15` · constant · ×1 files · ×1 uses

```ts
export const SESSION_WAVE_PARTS
```

The parts of `waves.list` a session's readers show.

**`SessionNode`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-SessionNode)

**`SessionNode`** · `src/frontend/lib/client/state/sessionRows.ts:34-37` · interface · ×1 files · ×1 uses

```ts
export interface SessionNode
```

**`ShareAccess`** · `src/frontend/lib/client/api/shareLinks.ts:9` · type · ×1 files · ×1 uses

```ts
export type ShareAccess
```

**`ShareAccess`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](client/api/shareLinks.ts.md#interface-ShareAccess)

**`ShareTarget`** · `src/frontend/lib/client/api/shareLinks.ts:12` · type · ×1 files · ×2 uses

```ts
export type ShareTarget
```

One shareable resource of the owner: a document key or an asset path.

**`ShareTarget`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](client/api/shareLinks.ts.md#interface-ShareTarget)

**`SharedResource`** · `src/frontend/lib/client/api/shareLinks.ts:15` · type · ×1 files · ×1 uses

```ts
export type SharedResource
```

What a link opens and how. Only the resource's name is shown, never the owner's key.

**`SharedResource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](client/api/shareLinks.ts.md#interface-SharedResource)

**`SignInQuestion`** · `src/frontend/lib/client/api/logins.ts:9` · type · ×1 files · ×1 uses

```ts
export type SignInQuestion
```

**`SignInQuestion`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](client/api/logins.ts.md#interface-SignInQuestion)

**`StoreItemIdentity`** · `src/frontend/lib/client/api/library.ts:11` · type · ×1 files · ×2 uses

```ts
export type StoreItemIdentity
```

What tells an item from every other, installed or not.

**`StoreItemIdentity`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/library.ts`](client/api/library.ts.md#interface-StoreItemIdentity)

**`StoreItemKind`** · `src/frontend/lib/client/api/library.ts:9` · type · ×1 files · ×2 uses

```ts
export type StoreItemKind
```

**`StoreItemKind`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/library.ts`](client/api/library.ts.md#interface-StoreItemKind)

**`ThreadBrowserSession`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](client/streams/threadBrowser.ts.md#interface-ThreadBrowserSession)

**`ThreadBrowserSession`** · `src/frontend/lib/client/streams/threadBrowser.ts:74-86` · interface · ×1 files · ×1 uses

```ts
export interface ThreadBrowserSession
```

**`ThreadCommand`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-ThreadCommand)

**`ThreadContextFold`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-ThreadContextFold)

**`ThreadId`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-ThreadId)

**`ThreadStatus`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-ThreadStatus)

**`ThreadUsage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-ThreadUsage)

**`TurnId`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](domain/threads.ts.md#interface-TurnId)

**`UnansweredRequestError`** · `src/frontend/lib/client/http/sse.ts:15` · class · ×1 files · ×1 uses

```ts
export class UnansweredRequestError extends TypeError
```

No answer came to the request that opens a stream: a stream that breaks once answered throws a plain `TypeError`.

**`UnansweredRequestError`** · `src/frontend/lib/client/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/http/sse.ts`](client/http/sse.ts.md#interface-UnansweredRequestError)

**`UsageReset`** · `src/frontend/lib/client/api/system.ts:19` · type · ×1 files · ×4 uses

```ts
export type UsageReset
```

**`UsageReset`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-UsageReset)

**`VaultAccessEntry`** · `src/frontend/lib/client/api/vaultAccess.ts:5` · type · ×1 files · ×2 uses

```ts
export type VaultAccessEntry
```

**`VaultAccessEntry`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/vaultAccess.ts`](client/api/vaultAccess.ts.md#interface-VaultAccessEntry)

**`ZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:8` · type · ×1 files · ×1 uses

```ts
export type ZettelkastenNote
```

A note with its Markdown text.

**`ZettelkastenNote`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](client/api/zettelkasten.ts.md#interface-ZettelkastenNote)

**`addDocument`** · `src/frontend/lib/client/api/documents.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function addDocument(slug: string, path: string): Promise<ProjectDocument>
```

**`addDocument`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](client/api/documents.ts.md#interface-addDocument)

**`addProjectCard`** · `src/frontend/lib/client/api/projects.ts:39-42` · function · ×1 files · ×1 uses

```ts
export async function addProjectCard(name: string, title: string, description: string = "", state: string = "backlog"): Promise<KanbanCard>
```

**`addProjectCard`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](client/api/projects.ts.md#interface-addProjectCard)

**`addRootFilesToProject`** · `src/frontend/lib/client/api/documents.ts:14-16` · function · ×1 files · ×1 uses

```ts
export async function addRootFilesToProject(slug: string, paths: string[]): Promise<ProjectDocument[]>
```

Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders expand to their valid files.

**`addRootFilesToProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](client/api/documents.ts.md#interface-addRootFilesToProject)

**`announceFileClosed`** · `src/frontend/lib/client/index.ts:23` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](client/state/fileEvents.ts.md#interface-announceFileClosed)

**`announceFileClosed`** · `src/frontend/lib/client/state/fileEvents.ts:73-75` · function · ×1 files · ×1 uses

```ts
export function announceFileClosed(path: string): void
```

Tell every `onFileClosed` listener that no tab shows the file at `path` any more.

**`answerSignIn`** · `src/frontend/lib/client/api/logins.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function answerSignIn(flow: string, question: string, value: string): Promise<void>
```

Answer an open question; rejects with ApiError 409 when it is no longer open.

**`answerSignIn`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](client/api/logins.ts.md#interface-answerSignIn)

**`answerThreadDialog`** · `src/frontend/lib/client/api/threads.ts:196-199` · function · ×1 files · ×1 uses

```ts
export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void>
```

**`answerThreadDialog`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-answerThreadDialog)

**`answerThreadSecret`** · `src/frontend/lib/client/api/threads.ts:277-282` · function · ×1 files · ×1 uses

```ts
export function answerThreadSecret(threadId: ThreadId, requestId: string, answer: string): Promise<void>
```

Answer with a `bw://` or `op://` reference, which the backend resolves, or the literal value; rejects with ApiError 422 and the reason when refused.

**`answerThreadSecret`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-answerThreadSecret)

**`apiWsUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](client/urls.ts.md#interface-apiWsUrl)

**`apiWsUrl`** · `src/frontend/lib/client/urls.ts:73-75` · function · ×1 files · ×1 uses

```ts
export function apiWsUrl(path: string): string
```

WebSocket URL of the backend route at `path`, which starts with a slash below `/api`.

**`applyToolCallEvent`** · `src/frontend/lib/client/http/streaming.ts:40-59` · function · ×1 files · ×1 uses

```ts
export function applyToolCallEvent(msg: Message, event: ToolCallEvent): void
```

Changes the tool calls of `msg` in place; progress or a result of a call it does not hold is dropped.

**`applyToolCallEvent`** · `src/frontend/lib/client/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/http/streaming.ts`](client/http/streaming.ts.md#interface-applyToolCallEvent)

**`approveThreadPasskey`** · `src/frontend/lib/client/api/threads.ts:285-288` · function · ×1 files · ×1 uses

```ts
export function approveThreadPasskey(threadId: ThreadId, requestId: string, approval: PasskeyApprovalAnswer): Promise<void>
```

Approve a passkey request; rejects with ApiError 422 and the reason when the vault cannot be used now.

**`approveThreadPasskey`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-approveThreadPasskey)

**`archiveThread`** · `src/frontend/lib/client/api/threads.ts:174-176` · function · ×1 files · ×1 uses

```ts
export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void>
```

**`archiveThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-archiveThread)

**`backendConfigResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-backendConfigResource)

**`backendConfigResource`** · `src/frontend/lib/client/state/resources.ts:26` · constant · ×1 files · ×1 uses

```ts
export const backendConfigResource
```

The backend's config for this login: default models, host access, Neovim, the animated background.

**`browseDirectories`** · `src/frontend/lib/client/api/fileroots.ts:60-62` · function · ×1 files · ×1 uses

```ts
export async function browseDirectories(path: string): Promise<DirectoryListing>
```

List a backend directory for picking a workspace; `~` is the backend user's home.

**`browseDirectories`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](client/api/fileroots.ts.md#interface-browseDirectories)

**`buildLatex`** · `src/frontend/lib/client/api/latex.ts:6-8` · function · ×1 files · ×1 uses

```ts
export function buildLatex(path: string): Promise<LatexBuild>
```

Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError 503.

**`buildLatex`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](client/api/latex.ts.md#interface-buildLatex)

**`cacheHitRateOf`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadUsage.ts`](client/state/threadUsage.ts.md#interface-cacheHitRateOf)

**`cacheHitRateOf`** · `src/frontend/lib/client/state/threadUsage.ts:53-56` · function · ×1 files · ×1 uses

```ts
export function cacheHitRateOf(usage: ThreadUsage): number | null
```

Share of the prompt tokens served from cache, null while there are none.

**`callPluginAction`** · `src/frontend/lib/client/api/plugins.ts:18-21` · function · ×1 files · ×1 uses

```ts
export async function callPluginAction(slug: string, name: string, action: string, input: Record<string, unknown> = {}): Promise<unknown>
```

The JSON result of `action`; a failure rejects with an `ApiError` that carries the plugin's message.

**`callPluginAction`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/plugins.ts`](client/api/plugins.ts.md#interface-callPluginAction)

**`cancelSignIn`** · `src/frontend/lib/client/api/logins.ts:32-34` · function · ×1 files · ×1 uses

```ts
export async function cancelSignIn(flow: string): Promise<void>
```

Resolves once the sign-in has ended; one cancelled at the last moment can still be `done`.

**`cancelSignIn`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](client/api/logins.ts.md#interface-cancelSignIn)

**`chatFileUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](client/urls.ts.md#interface-chatFileUrl)

**`chatFileUrl`** · `src/frontend/lib/client/urls.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function chatFileUrl(chatId: string, filename: string, slug: string | null = null): string
```

**`chatToolsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-chatToolsResource)

**`chatToolsResource`** · `src/frontend/lib/client/state/resources.ts:69` · constant · ×1 files · ×1 uses

```ts
export const chatToolsResource
```

The names of the tools a chat may enable.

**`chooseTexRoot`** · `src/frontend/lib/client/api/latex.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function chooseTexRoot(path: string, root: string): Promise<TexProject>
```

Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project.

**`chooseTexRoot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](client/api/latex.ts.md#interface-chooseTexRoot)

**`cloneFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function cloneFileRoot(url: string): Promise<void>
```

Clone an https or ssh git link into `~/git/<repository>` on the backend host and mount it.

**`cloneFileRoot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](client/api/fileroots.ts.md#interface-cloneFileRoot)

**`connectionState`** · `src/frontend/lib/client/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/connection.ts`](client/streams/connection.ts.md#interface-connectionState)

**`connectionState`** · `src/frontend/lib/client/streams/connection.ts:78-82` · function · ×1 files · ×1 uses

```ts
export function connectionState(): ConnectionState
```

The worst state among streams with subscribers, `open` when none has any.

**`createArchitectureSource`** · `src/frontend/lib/client/api/architecture.ts:38-41` · function · ×1 files · ×1 uses

```ts
export function createArchitectureSource(slug: string, path: string): Promise<ArchitectureWorkspace>
```

Adds a source file exactly as named, empty: for writing `.c4` by hand.

**`createArchitectureSource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](client/api/architecture.ts.md#interface-createArchitectureSource)

**`createBranch`** · `src/frontend/lib/client/api/chat.ts:79-81` · function · ×1 files · ×1 uses

```ts
export async function createBranch(parentFile: string, branchMessageIdx: number): Promise<Schemas["CreatedBranch"]>
```

**`createBranch`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](client/api/chat.ts.md#interface-createBranch)

**`createChatStream`** · `src/frontend/lib/client/api/chat.ts:12-22` · function · ×1 files · ×1 uses

```ts
export function createChatStream({ tools, tool_options, reasoning_effort, ...fields }: ChatRequest): SSEStreamResult
```

Stream the model's answer. Tool options are sent only when a tool is offered.

**`createChatStream`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](client/api/chat.ts.md#interface-createChatStream)

**`createOCRStream`** · `src/frontend/lib/client/api/system.ts:95-100` · function · ×1 files · ×1 uses

```ts
export function createOCRStream(
  imgBase64: string,
  model?: string
): SSEStreamResult
```

**`createOCRStream`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-createOCRStream)

**`createProject`** · `src/frontend/lib/client/api/projects.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function createProject(name: string): Promise<ProjectData>
```

**`createProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](client/api/projects.ts.md#interface-createProject)

**`createPrompt`** · `src/frontend/lib/client/api/models.ts:50-52` · function · ×1 files · ×1 uses

```ts
export async function createPrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

Store the new prompt `slug`, rejected with 409 when the slug is taken.

**`createPrompt`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](client/api/models.ts.md#interface-createPrompt)

**`createResource`** · `src/frontend/lib/client/index.ts:25` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](client/state/resource.ts.md#interface-createResource)

**`createResource`** · `src/frontend/lib/client/state/resource.ts:50-181` · function · ×1 files · ×1 uses

```ts
export function createResource<T>(
  read: (signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): Resource<T>
```

Share `read`'s result between every caller and subscriber.

**`createScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function createScheduledTask(task: TaskDefinition): Promise<ScheduledTask>
```

**`createScheduledTask`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](client/api/schedules.ts.md#interface-createScheduledTask)

**`createShare`** · `src/frontend/lib/client/api/shareLinks.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function createShare(target: ShareTarget): Promise<{ secret: string; access: ShareAccess }>
```

Issue the target's link secret, replacing any previous link. The backend never shows it again.

**`createShare`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](client/api/shareLinks.ts.md#interface-createShare)

**`createTexProjectFile`** · `src/frontend/lib/client/api/latex.ts:41-44` · function · ×1 files · ×1 uses

```ts
export async function createTexProjectFile(folder: string, name: string): Promise<string>
```

Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path.

**`createTexProjectFile`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](client/api/latex.ts.md#interface-createTexProjectFile)

**`createWorkbenchDocument`** · `src/frontend/lib/client/api/workbench.ts:22-25` · function · ×1 files · ×1 uses

```ts
export async function createWorkbenchDocument(slug: string, name: string, template?: string): Promise<string>
```

Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path.

- *template* names a LaTeX template set: the document becomes a presentation folder `<stem>/main.tex` with the theme beside it

**`createWorkbenchDocument`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](client/api/workbench.ts.md#interface-createWorkbenchDocument)

**`createWorktree`** · `src/frontend/lib/client/api/git.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function createWorktree(root: string, name: string, base: string): Promise<RootFile>
```

Pull `base`, then branch worktree `name` off it, returns the new worktree's path.

**`createWorktree`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](client/api/git.ts.md#interface-createWorktree)

**`createZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:47-49` · function · ×1 files · ×1 uses

```ts
export async function createZettelkastenFolder(folder: string): Promise<void>
```

**`createZettelkastenFolder`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](client/api/zettelkasten.ts.md#interface-createZettelkastenFolder)

**`declineThreadSecret`** · `src/frontend/lib/client/api/threads.ts:290-293` · function · ×1 files · ×1 uses

```ts
export function declineThreadSecret(threadId: ThreadId, requestId: string): Promise<void>
```

**`declineThreadSecret`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-declineThreadSecret)

**`decodeChatStreamEvent`** · `src/frontend/lib/client/http/streaming.ts:18-37` · function · ×1 files · ×1 uses

```ts
export function decodeChatStreamEvent(event: SSEEvent): ChatStreamEvent | null
```

Null for an event name this app does not know, as a newer backend may send. Throws on malformed JSON.

**`decodeChatStreamEvent`** · `src/frontend/lib/client/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/http/streaming.ts`](client/http/streaming.ts.md#interface-decodeChatStreamEvent)

**`deleteArchitectureSources`** · `src/frontend/lib/client/api/architecture.ts:44-47` · function · ×1 files · ×1 uses

```ts
export function deleteArchitectureSources(slug: string, paths: string[]): Promise<ArchitectureWorkspace>
```

Deletes the files together, rejected while the remaining files still use what they declare.

**`deleteArchitectureSources`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](client/api/architecture.ts.md#interface-deleteArchitectureSources)

**`deleteAttachment`** · `src/frontend/lib/client/api/uploads.ts:93-96` · function · ×1 files · ×3 uses

```ts
export async function deleteAttachment(chatId: string, filename: string, slug: string | null = null): Promise<void>
```

**`deleteAttachment`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](client/api/uploads.ts.md#interface-deleteAttachment)

**`deleteProject`** · `src/frontend/lib/client/api/projects.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function deleteProject(name: string): Promise<void>
```

**`deleteProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](client/api/projects.ts.md#interface-deleteProject)

**`deleteProjectCard`** · `src/frontend/lib/client/api/projects.ts:49-52` · function · ×1 files · ×1 uses

```ts
export async function deleteProjectCard(name: string, cardId: string): Promise<void>
```

**`deleteProjectCard`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](client/api/projects.ts.md#interface-deleteProjectCard)

**`deletePrompt`** · `src/frontend/lib/client/api/models.ts:59-61` · function · ×1 files · ×1 uses

```ts
export async function deletePrompt(slug: string): Promise<void>
```

**`deletePrompt`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](client/api/models.ts.md#interface-deletePrompt)

**`deleteScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function deleteScheduledTask(taskId: string): Promise<void>
```

**`deleteScheduledTask`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](client/api/schedules.ts.md#interface-deleteScheduledTask)

**`deleteWorktreeBranch`** · `src/frontend/lib/client/api/git.ts:27-30` · function · ×1 files · ×1 uses

```ts
export async function deleteWorktreeBranch(root: string, branch: string, force = false): Promise<void>
```

Throws ApiError 409 when the branch is not fully merged and `force` is off.

**`deleteWorktreeBranch`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](client/api/git.ts.md#interface-deleteWorktreeBranch)

**`deleteZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:56-58` · function · ×1 files · ×1 uses

```ts
export async function deleteZettelkastenFolder(folder: string): Promise<void>
```

Delete an empty folder; one that holds anything is refused.

**`deleteZettelkastenFolder`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](client/api/zettelkasten.ts.md#interface-deleteZettelkastenFolder)

**`deleteZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function deleteZettelkastenNote(name: string): Promise<void>
```

**`deleteZettelkastenNote`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](client/api/zettelkasten.ts.md#interface-deleteZettelkastenNote)

**`deviceHeaders`** · `src/frontend/lib/client/http/deviceId.ts:15-18` · function · ×1 files · ×1 uses

```ts
export function deviceHeaders(): Record<string, string>
```

**`deviceHeaders`** · `src/frontend/lib/client/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/http/deviceId.ts`](client/http/deviceId.ts.md#interface-deviceHeaders)

**`dismissFindings`** · `src/frontend/lib/client/api/findings.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function dismissFindings(repo: string, findings: readonly FindingRef[], reason: string): Promise<void>
```

**`dismissFindings`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](client/api/findings.ts.md#interface-dismissFindings)

**`editTopics`** · `src/frontend/lib/client/api/memory.ts:16-19` · function · ×1 files · ×1 uses

```ts
export async function editTopics(edits: TopicEdit[]): Promise<EditResult[]>
```

Apply `edits` as the user; edits on one topic are all-or-nothing, each reports its result in order.

**`editTopics`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/memory.ts`](client/api/memory.ts.md#interface-editTopics)

**`editZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function editZettelkastenNote(name: string, source: string, replaced: string): Promise<void>
```

Replace a note's whole file, header included; refused when it no longer is `replaced`, the `source` it was read with.

**`editZettelkastenNote`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](client/api/zettelkasten.ts.md#interface-editZettelkastenNote)

**`enableScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:19-21` · function · ×1 files · ×2 uses

```ts
export function enableScheduledTask(taskId: string, enabled: boolean): Promise<ScheduledTask>
```

**`enableScheduledTask`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](client/api/schedules.ts.md#interface-enableScheduledTask)

**`fetchChatSkills`** · `src/frontend/lib/client/api/chat.ts:25-27` · function · ×1 files · ×1 uses

```ts
export function fetchChatSkills(): Promise<Schemas["ChatSkillEntry"][]>
```

The skills a plain chat calls by opening a message with `$<name>`.

**`fetchChatSkills`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](client/api/chat.ts.md#interface-fetchChatSkills)

**`fetchHosts`** · `src/frontend/lib/client/api/system.ts:121-123` · function · ×1 files · ×1 uses

```ts
export async function fetchHosts(signal?: AbortSignal): Promise<HostChoice[]>
```

The hosts of the network, each asked now whether its gigachad answers.

**`fetchHosts`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-fetchHosts)

**`fetchKernelSpecs`** · `src/frontend/lib/client/api/jupyter.ts:6-8` · function · ×1 files · ×1 uses

```ts
export function fetchKernelSpecs(path: string, signal?: AbortSignal): Promise<KernelSpecs>
```

The kernel environments for the notebook at absolute `path`, and the one it opens with.

**`fetchKernelSpecs`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/jupyter.ts`](client/api/jupyter.ts.md#interface-fetchKernelSpecs)

**`fetchLogins`** · `src/frontend/lib/client/api/logins.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function fetchLogins(kind: string, signal?: AbortSignal): Promise<Login[]>
```

What can be signed in to, of one `kind` such as `provider`.

**`fetchLogins`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](client/api/logins.ts.md#interface-fetchLogins)

**`fetchMachineStatuses`** · `src/frontend/lib/client/api/system.ts:136-138` · function · ×1 files · ×1 uses

```ts
export async function fetchMachineStatuses(): Promise<MachineStatus[]>
```

Asks every machine now; takes seconds when one does not answer.

**`fetchMachineStatuses`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-fetchMachineStatuses)

**`fetchMachines`** · `src/frontend/lib/client/api/system.ts:126-128` · function · ×1 files · ×1 uses

```ts
export async function fetchMachines(): Promise<Machine[]>
```

The machines whose compute agents may use.

**`fetchMachines`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-fetchMachines)

**`fetchModels`** · `src/frontend/lib/client/api/models.ts:5-7` · function · ×1 files · ×1 uses

```ts
export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse>
```

**`fetchModels`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](client/api/models.ts.md#interface-fetchModels)

**`fetchPiCatalog`** · `src/frontend/lib/client/api/models.ts:24-26` · function · ×1 files · ×2 uses

```ts
export async function fetchPiCatalog(refresh = false): Promise<PiCatalog>
```

**`fetchPiCatalog`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/models.ts`](client/api/models.ts.md#interface-fetchPiCatalog)

**`fetchPiFiles`** · `src/frontend/lib/client/api/pi.ts:24-27` · function · ×1 files · ×1 uses

```ts
export async function fetchPiFiles(scope: PiFileScope): Promise<string[]>
```

Up to 500 files of `scope`, unranked.

**`fetchPiFiles`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](client/api/pi.ts.md#interface-fetchPiFiles)

**`fetchPiPackages`** · `src/frontend/lib/client/api/pi.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function fetchPiPackages(signal?: AbortSignal): Promise<PiInstalledPackage[]>
```

**`fetchPiPackages`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](client/api/pi.ts.md#interface-fetchPiPackages)

**`fetchPlotFigure`** · `src/frontend/lib/client/api/chat.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function fetchPlotFigure(assetPath: string): Promise<PlotFigure>
```

The figure of a plot stored as the sandbox file `assetPath`, which never changes.

**`fetchPlotFigure`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](client/api/chat.ts.md#interface-fetchPlotFigure)

**`fetchPromptBlocks`** · `src/frontend/lib/client/api/models.ts:41-43` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptBlocks(): Promise<Record<string, string>>
```

**`fetchPromptBlocks`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](client/api/models.ts.md#interface-fetchPromptBlocks)

**`fetchPromptList`** · `src/frontend/lib/client/api/models.ts:37-39` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptList(): Promise<PromptMeta[]>
```

**`fetchPromptList`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](client/api/models.ts.md#interface-fetchPromptList)

**`fetchPromptRaw`** · `src/frontend/lib/client/api/models.ts:45-47` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptRaw(slug: string): Promise<{ slug: string; content: string }>
```

**`fetchPromptRaw`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](client/api/models.ts.md#interface-fetchPromptRaw)

**`fetchPrompts`** · `src/frontend/lib/client/api/models.ts:32-35` · function · ×1 files · ×1 uses

```ts
export async function fetchPrompts(signal?: AbortSignal): Promise<Record<string, string>>
```

**`fetchPrompts`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](client/api/models.ts.md#interface-fetchPrompts)

**`fetchRootDiffContent`** · `src/frontend/lib/client/api/git.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function fetchRootDiffContent(root: string, path: string): Promise<{ base_content: string; content: string }>
```

**`fetchRootDiffContent`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](client/api/git.ts.md#interface-fetchRootDiffContent)

**`fetchRootFileDiff`** · `src/frontend/lib/client/api/git.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function fetchRootFileDiff(root: string, path: string): Promise<components["schemas"]["FileDiffResponse"]>
```

Unified patch of one changed file, `supported` is false for binary or oversized files.

**`fetchRootFileDiff`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](client/api/git.ts.md#interface-fetchRootFileDiff)

**`fetchScheduledTasks`** · `src/frontend/lib/client/api/schedules.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function fetchScheduledTasks(signal?: AbortSignal): Promise<ScheduledTask[]>
```

**`fetchScheduledTasks`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](client/api/schedules.ts.md#interface-fetchScheduledTasks)

**`fetchSessionLog`** · `src/frontend/lib/client/api/threads.ts:307-309` · function · ×1 files · ×1 uses

```ts
export function fetchSessionLog(threadId: ThreadId, signal?: AbortSignal): Promise<SessionLog>
```

**`fetchSessionLog`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-fetchSessionLog)

**`fetchSideQuestions`** · `src/frontend/lib/client/api/threads.ts:250-252` · function · ×1 files · ×1 uses

```ts
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]>
```

The thread's side-question forks, oldest first.

**`fetchSideQuestions`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-fetchSideQuestions)

**`fetchSignIn`** · `src/frontend/lib/client/api/logins.ts:22-24` · function · ×1 files · ×2 uses

```ts
export async function fetchSignIn(flow: string, signal?: AbortSignal): Promise<SignInFlow>
```

The state of a running sign-in; no event announces a change, so ask again.

**`fetchSignIn`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](client/api/logins.ts.md#interface-fetchSignIn)

**`fetchSkills`** · `src/frontend/lib/client/api/threads.ts:188-190` · function · ×1 files · ×1 uses

```ts
export function fetchSkills(): Promise<SkillSummary[]>
```

The user's skill library; it belongs to no thread.

**`fetchSkills`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-fetchSkills)

**`fetchStoreItem`** · `src/frontend/lib/client/api/library.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function fetchStoreItem({ kind, catalogue, entry }: StoreItemIdentity, signal?: AbortSignal): Promise<StoreItemDetail>
```

An item that is not installed is downloaded first, which can take over a minute; ApiError 503 when it takes too long.

**`fetchStoreItem`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](client/api/library.ts.md#interface-fetchStoreItem)

**`fetchStoreItems`** · `src/frontend/lib/client/api/library.ts:14-18` · function · ×1 files · ×1 uses

```ts
export async function fetchStoreItems(
  request: { kind: StoreItemKind; source?: string; query?: string; cursor?: string }, signal?: AbortSignal,
): Promise<StoreItemPage>
```

`source`: a catalogue's id, `installed` or `own`; absent: everything but the catalogues that only their own search reaches.

**`fetchStoreItems`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](client/api/library.ts.md#interface-fetchStoreItems)

**`fetchTaskRuns`** · `src/frontend/lib/client/api/schedules.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function fetchTaskRuns(taskId: string, signal?: AbortSignal): Promise<TaskRun[]>
```

The task's last runs, newest first.

**`fetchTaskRuns`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](client/api/schedules.ts.md#interface-fetchTaskRuns)

**`fetchThread`** · `src/frontend/lib/client/api/threads.ts:68-70` · function · ×1 files · ×1 uses

```ts
export function fetchThread(threadId: ThreadId): Promise<ThreadSummary>
```

**`fetchThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-fetchThread)

**`fetchThreadConfiguration`** · `src/frontend/lib/client/api/threads.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function fetchThreadConfiguration(threadId: ThreadId): Promise<ThreadConfiguration>
```

What the thread runs on now; rejects with ApiError 404 or 400 once its agent was deleted or became invalid.

**`fetchThreadConfiguration`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-fetchThreadConfiguration)

**`fetchThreadContextBreakdown`** · `src/frontend/lib/client/api/threads.ts:234-236` · function · ×1 files · ×1 uses

```ts
export function fetchThreadContextBreakdown(threadId: ThreadId, signal?: AbortSignal): Promise<ContextBreakdown>
```

Where the thread's context tokens go; rejects with ApiError 409 when the harness cannot tell.

**`fetchThreadContextBreakdown`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-fetchThreadContextBreakdown)

**`fetchThreadPlot`** · `src/frontend/lib/client/api/threads.ts:332-335` · function · ×1 files · ×1 uses

```ts
export function fetchThreadPlot(threadId: ThreadId, callId: string): Promise<PlotFigure>
```

The figure of a plot the thread's agent showed, by the id of its part.

**`fetchThreadPlot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-fetchThreadPlot)

**`fetchThreadSecrets`** · `src/frontend/lib/client/api/threads.ts:269-272` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadSecrets(threadId: ThreadId): Promise<OpenSecretRequest[]>
```

The thread's open secret requests, oldest first.

**`fetchThreadSecrets`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-fetchThreadSecrets)

**`fetchThreadUsage`** · `src/frontend/lib/client/api/threads.ts:321-323` · function · ×1 files · ×1 uses

```ts
export function fetchThreadUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadUsage>
```

**`fetchThreadUsage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-fetchThreadUsage)

**`fetchToolOutput`** · `src/frontend/lib/client/api/threads.ts:94-97` · function · ×1 files · ×1 uses

```ts
export async function fetchToolOutput(threadId: ThreadId, callId: string): Promise<string>
```

The whole text of a tool output that the items carry shortened.

**`fetchToolOutput`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-fetchToolOutput)

**`fetchUsageReport`** · `src/frontend/lib/client/api/threads.ts:255-262` · function · ×1 files · ×1 uses

```ts
export async function fetchUsageReport(
  range: UsageTimeRange,
  granularity: UsageGranularity,
  { refresh = false, signal }: { refresh?: boolean, signal?: AbortSignal } = {},
): Promise<UsageReport>
```

The usage dashboard's report; `refresh` counts sessions that changed since the last refresh too.

**`fetchUsageReport`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-fetchUsageReport)

**`fetchUserSettings`** · `src/frontend/lib/client/api/system.ts:86-88` · function · ×1 files · ×1 uses

```ts
export async function fetchUserSettings(): Promise<UserSettingsData>
```

The signed-in user's settings; unset ones are absent.

**`fetchUserSettings`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-fetchUserSettings)

**`fetchVaultAccess`** · `src/frontend/lib/client/api/vaultAccess.ts:7-9` · function · ×1 files · ×2 uses

```ts
export function fetchVaultAccess(): Promise<VaultAccessEntry[]>
```

**`fetchVaultAccess`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/vaultAccess.ts`](client/api/vaultAccess.ts.md#interface-fetchVaultAccess)

**`fetchWorkbenchChats`** · `src/frontend/lib/client/api/workbench.ts:90-93` · function · ×1 files · ×1 uses

```ts
export async function fetchWorkbenchChats(path: string): Promise<{ link: WorkbenchChatLink; threads: ThreadSummary[] }>
```

The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order.

**`fetchWorkbenchChats`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](client/api/workbench.ts.md#interface-fetchWorkbenchChats)

**`fileRootPaths`** · `src/frontend/lib/client/api/fileroots.ts:26-29` · function · ×1 files · ×1 uses

```ts
export async function fileRootPaths(): Promise<string[]>
```

The absolute paths of the mounts that exist, without listing their files.

**`fileRootPaths`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](client/api/fileroots.ts.md#interface-fileRootPaths)

**`fileRootTree`** · `src/frontend/lib/client/api/fileroots.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function fileRootTree({ worktrees = [], expanded = [], whole = [] }: ShownFolders = {}, signal?: AbortSignal): Promise<RootTree>
```

Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead.

**`fileRootTree`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](client/api/fileroots.ts.md#interface-fileRootTree)

**`findSlideEnd`** · `src/frontend/lib/client/api/latex.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function findSlideEnd(root: string, page: number): Promise<SynctexSource>
```

The source line where a new slide after the one on 1-based *page* goes. Rejects with ApiError 404 when there is none, 403 for a file outside the file roots.

**`findSlideEnd`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](client/api/latex.ts.md#interface-findSlideEnd)

**`findSynctexView`** · `src/frontend/lib/client/api/latex.ts:26-28` · function · ×1 files · ×1 uses

```ts
export function findSynctexView(root: string, file: string, line: number): Promise<SynctexView>
```

The spot of 1-based *line* of *file* in the PDF built from *root*. Rejects with ApiError 404 when there is none, 403 for a file outside the file roots, 503 without `synctex`.

**`findSynctexView`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](client/api/latex.ts.md#interface-findSynctexView)

**`forgetProjectDocuments`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-forgetProjectDocuments)

**`forgetProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:186-189` · function · ×1 files · ×2 uses

```ts
export function forgetProjectDocuments(slug: string): void
```

Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away.

**`getFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:41-43` · function · ×1 files · ×1 uses

```ts
export function getFactoryPreview(id: string): Promise<FactoryPreview | null>
```

The task's preview, null when none was started.

**`getFactoryPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](client/api/factory.ts.md#interface-getFactoryPreview)

**`getFactoryTaskDiff`** · `src/frontend/lib/client/api/factory.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function getFactoryTaskDiff(id: string, since: DiffStart): Promise<BranchChanges>
```

The task's code changes against its target branch or the commit it started on.

**`getFactoryTaskDiff`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](client/api/factory.ts.md#interface-getFactoryTaskDiff)

**`heldFactoryAnswers`** · `src/frontend/lib/client/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](client/state/factoryReads.ts.md#interface-heldFactoryAnswers)

**`heldFactoryAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:193-196` · function · ×1 files · ×1 uses

```ts
export function heldFactoryAnswers<A extends FactoryReadAction>(action: A): FactoryReadAnswers[A][]
```

The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there.

**`historiesResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-historiesResource)

**`historiesResource`** · `src/frontend/lib/client/state/resources.ts:167-170` · constant · ×1 files · ×2 uses

```ts
export const historiesResource
```

Every chat history file and the branch metadata of each, read together.

**`holdsUnmergedWork`** · `src/frontend/lib/client/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](client/state/threadWorkspace.ts.md#interface-holdsUnmergedWork)

**`holdsUnmergedWork`** · `src/frontend/lib/client/state/threadWorkspace.ts:106-109` · function · ×1 files · ×1 uses

```ts
export async function holdsUnmergedWork(threadId: string): Promise<boolean>
```

Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer counts, false without one.

**`installConnectorAt`** · `src/frontend/lib/client/api/library.ts:31-33` · function · ×1 files · ×1 uses

```ts
export async function installConnectorAt(url: string, name?: string): Promise<StoreItemDetail>
```

Install the MCP server that answers at `url`.

**`installConnectorAt`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](client/api/library.ts.md#interface-installConnectorAt)

**`installStoreItem`** · `src/frontend/lib/client/api/library.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function installStoreItem({ kind, catalogue, entry }: StoreItemIdentity): Promise<StoreItemDetail>
```

Install the item, or update it to its present version; as slow as `fetchStoreItem`.

**`installStoreItem`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](client/api/library.ts.md#interface-installStoreItem)

**`isBackendReachable`** · `src/frontend/lib/client/api/system.ts:72-81` · function · ×1 files · ×1 uses

```ts
export async function isBackendReachable(): Promise<boolean>
```

Whether the backend and its database answer requests right now; never rejects.

**`isBackendReachable`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-isBackendReachable)

**`isThreadSocketOpen`** · `src/frontend/lib/client/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadSocket.ts`](client/streams/threadSocket.ts.md#interface-isThreadSocketOpen)

**`isThreadSocketOpen`** · `src/frontend/lib/client/streams/threadSocket.ts:190-192` · function · ×1 files · ×1 uses

```ts
export function isThreadSocketOpen(): boolean
```

Whether changes are heard now: one made while the socket is not open is announced to nobody here.

**`keepLocalFile`** · `src/frontend/lib/client/api/uploads.ts:39-48` · function · ×1 files · ×1 uses

```ts
export function keepLocalFile(url: string, file: File): void
```

Show and read the attachment at `url` from `file` from now on.

**`keepLocalFile`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](client/api/uploads.ts.md#interface-keepLocalFile)

**`keepThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:70-72` · function · ×1 files · ×1 uses

```ts
export function keepThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Count the running preview as used, so the backend does not stop it as idle; starts nothing.

**`keepThreadPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](client/api/threadWorkspace.ts.md#interface-keepThreadPreview)

**`landThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:50-52` · function · ×1 files · ×1 uses

```ts
export function landThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Land the thread's workspace on its target branch.

**`landThreadWorkspace`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](client/api/threadWorkspace.ts.md#interface-landThreadWorkspace)

**`latexPreviewUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](client/urls.ts.md#interface-latexPreviewUrl)

**`latexPreviewUrl`** · `src/frontend/lib/client/urls.ts:59-61` · function · ×1 files · ×1 uses

```ts
export function latexPreviewUrl(theme: string, id: string, version: number): string
```

The preview image of slide primitive `id` (`<group>/<name>`) of template set `theme`; `version` changes whenever it is re-rendered.

**`listDecided`** · `src/frontend/lib/client/api/decisions.ts:6-9` · function · ×1 files · ×1 uses

```ts
export async function listDecided(origin: string): Promise<DecidedEntry[]>
```

The factory's decisions of the session `origin`, newest first.

**`listDecided`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/decisions.ts`](client/api/decisions.ts.md#interface-listDecided)

**`loadBackendConfigAtStart`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-loadBackendConfigAtStart)

**`loadBackendConfigAtStart`** · `src/frontend/lib/client/state/resources.ts:37-66` · function · ×1 files · ×1 uses

```ts
export function loadBackendConfigAtStart(): () => void
```

Load the config for a page without a `SettingsProvider`, again until it is read; a refused login (401, 403) is not
repeated. Returns the stop.

**`loadLatexTemplates`** · `src/frontend/lib/client/api/latex.ts:53-55` · function · ×1 files · ×1 uses

```ts
export function loadLatexTemplates(root: string): Promise<LatexTemplates>
```

The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation.

**`loadLatexTemplates`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](client/api/latex.ts.md#interface-loadLatexTemplates)

**`loadPluginPage`** · `src/frontend/lib/client/api/plugins.ts:13-15` · function · ×1 files · ×1 uses

```ts
export function loadPluginPage(slug: string, name: string, signal?: AbortSignal): Promise<PluginPage>
```

**`loadPluginPage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/plugins.ts`](client/api/plugins.ts.md#interface-loadPluginPage)

**`loadProject`** · `src/frontend/lib/client/api/projects.ts:19-21` · function · ×1 files · ×1 uses

```ts
export async function loadProject(name: string): Promise<ProjectData>
```

**`loadProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](client/api/projects.ts.md#interface-loadProject)

**`localFile`** · `src/frontend/lib/client/api/uploads.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function localFile(url: string): File | undefined
```

The file this page uploaded as the attachment at `url`, undefined once it is no longer kept.

**`localFile`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](client/api/uploads.ts.md#interface-localFile)

**`markReportsSeen`** · `src/frontend/lib/client/api/threads.ts:312-314` · function · ×1 files · ×1 uses

```ts
export async function markReportsSeen(threadId: ThreadId, until: string): Promise<void>
```

The user has read the reports up to the one made at `until`.

**`markReportsSeen`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-markReportsSeen)

**`mergeBranch`** · `src/frontend/lib/client/api/chat.ts:83-85` · function · ×1 files · ×1 uses

```ts
export async function mergeBranch(childFile: string): Promise<void>
```

**`mergeBranch`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](client/api/chat.ts.md#interface-mergeBranch)

**`moveDocument`** · `src/frontend/lib/client/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](client/state/documentChanges.ts.md#interface-moveDocument)

**`moveDocument`** · `src/frontend/lib/client/state/documentChanges.ts:28-32` · function · ×1 files · ×1 uses

```ts
export async function moveDocument(path: string, fromScope: string, toScope: string): Promise<void>
```

Move `path` from project `fromScope` into project `toScope`, "" being the loose notes.

**`moveDocumentToFolder`** · `src/frontend/lib/client/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](client/state/documentChanges.ts.md#interface-moveDocumentToFolder)

**`moveDocumentToFolder`** · `src/frontend/lib/client/state/documentChanges.ts:35-40` · function · ×1 files · ×1 uses

```ts
export async function moveDocumentToFolder(path: string, folder: string): Promise<void>
```

Move the stored project file `path` into the mounted `folder`, where it behaves as a mounted file.

**`moveHistoryItem`** · `src/frontend/lib/client/api/chat.ts:75-77` · function · ×1 files · ×1 uses

```ts
export async function moveHistoryItem(filename: string, targetDir: string): Promise<Schemas["MovedChat"]>
```

**`moveHistoryItem`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](client/api/chat.ts.md#interface-moveHistoryItem)

**`moveProjectCard`** · `src/frontend/lib/client/api/projects.ts:44-47` · function · ×1 files · ×1 uses

```ts
export async function moveProjectCard(name: string, cardId: string, state: string): Promise<KanbanCard>
```

**`moveProjectCard`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](client/api/projects.ts.md#interface-moveProjectCard)

**`moveZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function moveZettelkastenNote(name: string, folder: string): Promise<void>
```

Move a note into `folder`, "" for unsorted.

**`moveZettelkastenNote`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](client/api/zettelkasten.ts.md#interface-moveZettelkastenNote)

**`neovimSessionUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](client/urls.ts.md#interface-neovimSessionUrl)

**`neovimSessionUrl`** · `src/frontend/lib/client/urls.ts:81-83` · function · ×1 files · ×1 uses

```ts
export function neovimSessionUrl(): string
```

**`objectUrlOf`** · `src/frontend/lib/client/api/uploads.ts:22-28` · function · ×1 files · ×1 uses

```ts
export function objectUrlOf(file: File): string
```

The `blob:` URL of `file`, the same one until `releaseObjectUrl`.

**`objectUrlOf`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](client/api/uploads.ts.md#interface-objectUrlOf)

**`observeSessionThreads`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-observeSessionThreads)

**`observeSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:281-293` · function · ×1 files · ×1 uses

```ts
export function observeSessionThreads(listener: (threads: ThreadSummary[]) => void): () => void
```

Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the stop.

**`onFileChange`** · `src/frontend/lib/client/index.ts:23` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](client/state/fileEvents.ts.md#interface-onFileChange)

**`onFileChange`** · `src/frontend/lib/client/state/fileEvents.ts:40-53` · function · ×1 files · ×1 uses

```ts
export function onFileChange(match: string | ((path: string) => boolean), listener: (path: string) => void): () => void
```

Call `listener` with every accepted path whose content changed, on any device or on disk. Returns the unsubscribe.

**`onFileClosed`** · `src/frontend/lib/client/index.ts:23` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](client/state/fileEvents.ts.md#interface-onFileClosed)

**`onFileClosed`** · `src/frontend/lib/client/state/fileEvents.ts:78-81` · function · ×1 files · ×1 uses

```ts
export function onFileClosed(listener: (path: string) => void): () => void
```

Call `listener` with every file that no tab holds any more; one only hidden in its tab is not closed. Returns the unsubscribe.

**`onForeground`** · `src/frontend/lib/client/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/setup.ts`](client/setup.ts.md#interface-onForeground)

**`onForeground`** · `src/frontend/lib/client/setup.ts:80-82` · function · ×1 files · ×1 uses

```ts
export function onForeground(listener: () => void): () => void
```

`listener` on every return to the foreground; a no-op stop when the platform reports none.

**`onOnline`** · `src/frontend/lib/client/index.ts:3` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/setup.ts`](client/setup.ts.md#interface-onOnline)

**`onOnline`** · `src/frontend/lib/client/setup.ts:70-72` · function · ×1 files · ×2 uses

```ts
export function onOnline(listener: () => void): () => void
```

`listener` on every network return; a no-op stop when the platform reports none.

**`openDefaultWorktree`** · `src/frontend/lib/client/api/git.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function openDefaultWorktree(root: string): Promise<RootFile>
```

Open the inferred default branch without pulling or switching the main checkout.

**`openDefaultWorktree`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](client/api/git.ts.md#interface-openDefaultWorktree)

**`openPdfAnnotations`** · `src/frontend/lib/client/api/canvases.ts:7-10` · function · ×1 files · ×1 uses

```ts
export async function openPdfAnnotations(path: string): Promise<string>
```

Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use.

**`openPdfAnnotations`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](client/api/canvases.ts.md#interface-openPdfAnnotations)

**`openThreadBrowser`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](client/streams/threadBrowser.ts.md#interface-openThreadBrowser)

**`openThreadBrowser`** · `src/frontend/lib/client/streams/threadBrowser.ts:132-300` · function · ×1 files · ×1 uses

```ts
export function openThreadBrowser(threadId: string, listener: ThreadBrowserListener): ThreadBrowserSession
```

Follow the browser of `threadId`, reconnecting until `close()` or a refusal.

**`openWorkbenchChat`** · `src/frontend/lib/client/api/workbench.ts:80-87` · function · ×1 files · ×4 uses

```ts
export async function openWorkbenchChat({ path, threadId, new: fresh = false, model }: { path: string; threadId?: string; new?: boolean; model?: ModelRef | null }): Promise<OpenedWorkbenchChat>
```

Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the file's active one.

- *threadId* resumes that thread, *new* starts one, otherwise the active thread resumes (a new one without)
- *model* applies to a new thread only (none: the role's defaults), a resumed one keeps its own

**`openWorkbenchChat`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](client/api/workbench.ts.md#interface-openWorkbenchChat)

**`overruleDecided`** · `src/frontend/lib/client/api/decisions.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function overruleDecided(overrule: OverruleRequest): Promise<DecidedEntry>
```

Overrule a decision and tell its decider. Rejects with ApiError 409 once overruled.

**`overruleDecided`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/decisions.ts`](client/api/decisions.ts.md#interface-overruleDecided)

**`pastePiVideo`** · `src/frontend/lib/client/api/pi.ts:30-33` · function · ×1 files · ×1 uses

```ts
export async function pastePiVideo(video: File, scope: PiFileScope): Promise<string>
```

Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`).

**`pastePiVideo`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](client/api/pi.ts.md#interface-pastePiVideo)

**`pickPreviewModel`** · `src/frontend/lib/client/api/system.ts:61-63` · function · ×1 files · ×1 uses

```ts
export async function pickPreviewModel(model: string): Promise<PreviewModels>
```

Let this preview run `model`, a stored selector. Only for a pick in a model menu.

**`pickPreviewModel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-pickPreviewModel)

**`pluginsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-pluginsResource)

**`pluginsResource`** · `src/frontend/lib/client/state/resources.ts:86` · constant · ×1 files · ×2 uses

```ts
export const pluginsResource
```

The plugins of every project that has one, by project slug; their folders change without an event.

**`postTaskQuestion`** · `src/frontend/lib/client/api/factory.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function postTaskQuestion(id: string): Promise<ThreadSummary>
```

A hidden thread that reads the task's folder, for a question about its changes; the caller deletes it.

**`postTaskQuestion`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](client/api/factory.ts.md#interface-postTaskQuestion)

**`previewModelsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-previewModelsResource)

**`previewModelsResource`** · `src/frontend/lib/client/state/resources.ts:29` · constant · ×1 files · ×2 uses

```ts
export const previewModelsResource
```

What a preview's model calls run on, null outside a preview.

**`promoteToTexProject`** · `src/frontend/lib/client/api/latex.ts:47-50` · function · ×1 files · ×1 uses

```ts
export async function promoteToTexProject(slug: string, path: string): Promise<string>
```

Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder.

**`promoteToTexProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](client/api/latex.ts.md#interface-promoteToTexProject)

**`providerUsageResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-providerUsageResource)

**`providerUsageResource`** · `src/frontend/lib/client/state/resources.ts:106` · constant · ×1 files · ×2 uses

```ts
export const providerUsageResource: Resource<ProviderUsageState>
```

**`putThreadModel`** · `src/frontend/lib/client/api/threads.ts:162-164` · function · ×1 files · ×1 uses

```ts
export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void>
```

**`putThreadModel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-putThreadModel)

**`readArchitecture`** · `src/frontend/lib/client/api/architecture.ts:14-16` · function · ×1 files · ×1 uses

```ts
export function readArchitecture(slug: string): Promise<ArchitectureWorkspace>
```

The whole model: every view, with saved positions applied; empty for a project without an architecture.

**`readArchitecture`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](client/api/architecture.ts.md#interface-readArchitecture)

**`readFileRootRendered`** · `src/frontend/lib/client/api/fileroots.ts:64-67` · function · ×1 files · ×1 uses

```ts
export async function readFileRootRendered(path: string): Promise<string>
```

**`readFileRootRendered`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](client/api/fileroots.ts.md#interface-readFileRootRendered)

**`readFindingDetails`** · `src/frontend/lib/client/api/findings.ts:28-32` · function · ×1 files · ×1 uses

```ts
export async function readFindingDetails(repo: string, findings: readonly FindingRef[]): Promise<FindingDetails[]>
```

The details of `findings` in the order asked.

**`readFindingDetails`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](client/api/findings.ts.md#interface-readFindingDetails)

**`readFindingsPanel`** · `src/frontend/lib/client/api/findings.ts:18-25` · function · ×1 files · ×1 uses

```ts
export async function readFindingsPanel(
  repo: string,
  request: { sessions?: readonly string[]; exploration?: string; open?: readonly PanelSection[] },
): Promise<FindingsPanel>
```

With `sessions` narrowed to the findings these agent sessions saw; `open` names the collapsed sections to fill.

**`readFindingsPanel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](client/api/findings.ts.md#interface-readFindingsPanel)

**`readOnThreadChanges`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadChanges.ts`](client/state/threadChanges.ts.md#interface-readOnThreadChanges)

**`readOnThreadChanges`** · `src/frontend/lib/client/state/threadChanges.ts:44-52` · function · ×1 files · ×1 uses

```ts
export function readOnThreadChanges(read: () => Promise<unknown>, { restMs, isConcerned = () => true }: ThreadReadOptions): PacedRuns
```

Run `read` now, after changes of threads, when some may have gone unheard, and again after a rejection; never twice at a time.

**`readRepoMapGraph`** · `src/frontend/lib/client/api/repoMap.ts:22-23` · constant · ×1 files · ×1 uses

```ts
export const readRepoMapGraph
```

**`readRepoMapGraph`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/repoMap.ts`](client/api/repoMap.ts.md#interface-readRepoMapGraph)

**`readRepoMapPage`** · `src/frontend/lib/client/api/repoMap.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function readRepoMapPage(repository: string, nodeId: string): Promise<NodePage>
```

**`readRepoMapPage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/repoMap.ts`](client/api/repoMap.ts.md#interface-readRepoMapPage)

**`readRepoMapSearchIndex`** · `src/frontend/lib/client/api/repoMap.ts:29-31` · function · ×1 files · ×1 uses

```ts
export async function readRepoMapSearchIndex(repository: string): Promise<SearchIndex>
```

**`readRepoMapSearchIndex`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/repoMap.ts`](client/api/repoMap.ts.md#interface-readRepoMapSearchIndex)

**`readSessionTranscript`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-readSessionTranscript)

**`readSessionTranscript`** · `src/frontend/lib/client/state/sessionRows.ts:350-360` · function · ×1 files · ×1 uses

```ts
export async function readSessionTranscript(row: SessionRow, signal?: AbortSignal): Promise<Transcript>
```

The newest page of `row`'s thread, or all that is loaded while it is held live. An imported thread's history leads it once the page reaches the thread's start.

**`readShareAccess`** · `src/frontend/lib/client/api/shareLinks.ts:21-24` · function · ×1 files · ×1 uses

```ts
export async function readShareAccess(target: ShareTarget): Promise<ShareAccess | null>
```

What the target's live link allows, null without one.

**`readShareAccess`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](client/api/shareLinks.ts.md#interface-readShareAccess)

**`readSharedResource`** · `src/frontend/lib/client/api/shareLinks.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function readSharedResource(secret: string): Promise<SharedResource>
```

**`readSharedResource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](client/api/shareLinks.ts.md#interface-readSharedResource)

**`readTopic`** · `src/frontend/lib/client/api/memory.ts:11-13` · function · ×1 files · ×1 uses

```ts
export async function readTopic(path: string): Promise<Topic>
```

A topic with its facts.

**`readTopic`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/memory.ts`](client/api/memory.ts.md#interface-readTopic)

**`reasoningLevelsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-reasoningLevelsResource)

**`reasoningLevelsResource`** · `src/frontend/lib/client/state/resources.ts:83` · constant · ×1 files · ×1 uses

```ts
export const reasoningLevelsResource
```

Reasoning levels a model accepts, `[]` when it cannot reason.

**`refreshDocumentLists`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-refreshDocumentLists)

**`refreshDocumentLists`** · `src/frontend/lib/client/state/resources.ts:181-183` · function · ×1 files · ×1 uses

```ts
export async function refreshDocumentLists(): Promise<void>
```

Read every document list again, after a change that can reach any project's list.

**`refreshProjectDocuments`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×6 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-refreshProjectDocuments)

**`refreshProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:173-175` · function · ×1 files · ×6 uses

```ts
export async function refreshProjectDocuments(scope: string): Promise<void>
```

Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it.

**`refreshShownFactoryReads`** · `src/frontend/lib/client/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](client/state/factoryReads.ts.md#interface-refreshShownFactoryReads)

**`refreshShownFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:188-190` · function · ×1 files · ×1 uses

```ts
export function refreshShownFactoryReads(action: FactoryReadAction): void
```

Read `action` again for every view showing it, without the rest after a notice: for a change the user just made.

**`rejectDecision`** · `src/frontend/lib/client/api/threads.ts:317-319` · function · ×1 files · ×1 uses

```ts
export async function rejectDecision(threadId: ThreadId, { code, askedAt }: Pick<SessionDecision, "code" | "askedAt">): Promise<void>
```

Close an open decision without an answer; another question asked under its code meanwhile stays open.

**`rejectDecision`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-rejectDecision)

**`releaseObjectUrl`** · `src/frontend/lib/client/api/uploads.ts:31-36` · function · ×1 files · ×1 uses

```ts
export function releaseObjectUrl(file: File): void
```

Drop the `blob:` URL of `file`, unless the file is kept for its attachment (`keepLocalFile`).

**`releaseObjectUrl`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](client/api/uploads.ts.md#interface-releaseObjectUrl)

**`removeClaudeAccount`** · `src/frontend/lib/client/api/system.ts:33-35` · function · ×1 files · ×1 uses

```ts
export async function removeClaudeAccount(account: string): Promise<void>
```

Forget a subscription Pi does not use now.

**`removeClaudeAccount`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-removeClaudeAccount)

**`removeClaudeApiKey`** · `src/frontend/lib/client/api/system.ts:49-51` · function · ×1 files · ×1 uses

```ts
export async function removeClaudeApiKey(account: string): Promise<void>
```

**`removeClaudeApiKey`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-removeClaudeApiKey)

**`removeFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:55-57` · function · ×1 files · ×1 uses

```ts
export async function removeFileRoot(path: string): Promise<void>
```

**`removeFileRoot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](client/api/fileroots.ts.md#interface-removeFileRoot)

**`removeStoreItem`** · `src/frontend/lib/client/api/library.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function removeStoreItem(installedId: string): Promise<void>
```

**`removeStoreItem`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](client/api/library.ts.md#interface-removeStoreItem)

**`removeThreadTurn`** · `src/frontend/lib/client/api/threads.ts:210-214` · function · ×1 files · ×1 uses

```ts
export async function removeThreadTurn(threadId: ThreadId, turn: TurnId, { restoreFiles = true }: RemoveTurnOptions = {}): Promise<TurnId[]>
```

Remove `turn` and every later turn; answers them, oldest first. Rejects with ApiError 409 while a turn runs.
No event announces the removed items: read the items again afterwards.

**`removeThreadTurn`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-removeThreadTurn)

**`removeVaultAccess`** · `src/frontend/lib/client/api/vaultAccess.ts:20-22` · function · ×1 files · ×2 uses

```ts
export function removeVaultAccess({ kind, name }: VaultAccessEntry): Promise<void>
```

Take the entry from agents on every host; the password manager keeps its item.

**`removeVaultAccess`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/vaultAccess.ts`](client/api/vaultAccess.ts.md#interface-removeVaultAccess)

**`removeWorktree`** · `src/frontend/lib/client/api/git.ts:22-24` · function · ×1 files · ×2 uses

```ts
export async function removeWorktree(root: string, path: string, force = false): Promise<void>
```

Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off.

**`removeWorktree`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/git.ts`](client/api/git.ts.md#interface-removeWorktree)

**`renameProject`** · `src/frontend/lib/client/api/projects.ts:35-37` · function · ×1 files · ×1 uses

```ts
export function renameProject(slug: string, name: string): Promise<{ name: string; slug: string; archived: boolean }>
```

**`renameProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](client/api/projects.ts.md#interface-renameProject)

**`renameSessionRow`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-renameSessionRow)

**`renameSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:323-326` · function · ×1 files · ×1 uses

```ts
export async function renameSessionRow(row: SessionRow, title: string): Promise<void>
```

Names the session, also in Pi's terminal.

**`renameThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:60-62` · function · ×1 files · ×1 uses

```ts
export function renameThreadWorkspace(threadId: ThreadId, branch: string): Promise<ThreadWorkspaceState>
```

Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or is reviewed.

**`renameThreadWorkspace`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](client/api/threadWorkspace.ts.md#interface-renameThreadWorkspace)

**`renameZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function renameZettelkastenFolder(folder: string, to: string): Promise<void>
```

**`renameZettelkastenFolder`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](client/api/zettelkasten.ts.md#interface-renameZettelkastenFolder)

**`reopenFindings`** · `src/frontend/lib/client/api/findings.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function reopenFindings(repo: string, findings: readonly FindingRef[]): Promise<void>
```

**`reopenFindings`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](client/api/findings.ts.md#interface-reopenFindings)

**`replaceScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function replaceScheduledTask(taskId: string, task: TaskDefinition): Promise<ScheduledTask>
```

**`replaceScheduledTask`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](client/api/schedules.ts.md#interface-replaceScheduledTask)

**`resetProviderUsage`** · `src/frontend/lib/client/api/system.ts:22-25` · function · ×1 files · ×1 uses

```ts
export async function resetProviderUsage(account: string, grantId: string, requestId: string): Promise<string>
```

Spend a banked rate-limit reset of `account`, which Pi must still use; a repeated `requestId` spends it once.

**`resetProviderUsage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-resetProviderUsage)

**`resetResources`** · `src/frontend/lib/client/state/resource.ts:233-236` · function · ×1 files · ×1 uses

```ts
export function resetResources(): void
```

Forget every value and read in progress without notifying, so one test's values never reach the next.

**`retryWhenStale`** · `src/frontend/lib/client/index.ts:25` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](client/state/resource.ts.md#interface-retryWhenStale)

**`retryWhenStale`** · `src/frontend/lib/client/state/resource.ts:220-225` · function · ×1 files · ×1 uses

```ts
export function retryWhenStale(read: () => void, signal: AbortSignal): void
```

Run `read` once at the next `revalidateStale`, unless `signal` aborted by then.

**`revalidateCheckout`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-revalidateCheckout)

**`revalidateCheckout`** · `src/frontend/lib/client/state/resources.ts:209-212` · function · ×1 files · ×1 uses

```ts
export function revalidateCheckout(mount: string, checkout: string): void
```

Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs a git status.

**`revalidateOnActivation`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-revalidateOnActivation)

**`revalidateOnActivation`** · `src/frontend/lib/client/state/resources.ts:200-206` · function · ×1 files · ×1 uses

```ts
export function revalidateOnActivation(): void
```

Read again what can change without a change event, for a tab that comes to the front: project lists and architectures
that show files on disk, plugins, and every value whose latest re-read failed.

**`reviewThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function reviewThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

**`reviewThreadWorkspace`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](client/api/threadWorkspace.ts.md#interface-reviewThreadWorkspace)

**`revokeShare`** · `src/frontend/lib/client/api/shareLinks.ts:31-33` · function · ×1 files · ×1 uses

```ts
export async function revokeShare(target: ShareTarget): Promise<void>
```

**`revokeShare`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](client/api/shareLinks.ts.md#interface-revokeShare)

**`runScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:23-25` · function · ×1 files · ×1 uses

```ts
export function runScheduledTask(taskId: string): Promise<ScheduledTask>
```

**`runScheduledTask`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](client/api/schedules.ts.md#interface-runScheduledTask)

**`runThreadShell`** · `src/frontend/lib/client/api/threads.ts:154-156` · function · ×1 files · ×1 uses

```ts
export function runThreadShell(threadId: ThreadId, command: string, context: boolean): Promise<ThreadShellRun>
```

Run a shell command in the thread's folder; with `context` its output goes to the agent with the next message.

**`runThreadShell`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-runThreadShell)

**`sandboxAssetUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](client/urls.ts.md#interface-sandboxAssetUrl)

**`sandboxAssetUrl`** · `src/frontend/lib/client/urls.ts:63-65` · function · ×1 files · ×1 uses

```ts
export function sandboxAssetUrl(assetPath: string): string
```

**`saveAllowedSecret`** · `src/frontend/lib/client/api/vaultAccess.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function saveAllowedSecret(name: string, reference: string): Promise<void>
```

**`saveAllowedSecret`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/vaultAccess.ts`](client/api/vaultAccess.ts.md#interface-saveAllowedSecret)

**`saveClaudeApiKey`** · `src/frontend/lib/client/api/system.ts:45-47` · function · ×1 files · ×1 uses

```ts
export async function saveClaudeApiKey(account: string, key: string, monthlyUsd: number, renewalDay: number): Promise<void>
```

Store or replace the API key of `account`; its credit of `monthlyUsd` renews on `renewalDay` of each month.

**`saveClaudeApiKey`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-saveClaudeApiKey)

**`saveMachines`** · `src/frontend/lib/client/api/system.ts:131-133` · function · ×1 files · ×1 uses

```ts
export async function saveMachines(machines: Machine[]): Promise<Machine[]>
```

Replace the whole list.

**`saveMachines`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-saveMachines)

**`saveModelDefaults`** · `src/frontend/lib/client/api/models.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function saveModelDefaults(defaults: ModelDefaults): Promise<ModelsResponse>
```

**`saveModelDefaults`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](client/api/models.ts.md#interface-saveModelDefaults)

**`saveModelProviders`** · `src/frontend/lib/client/api/models.ts:13-18` · function · ×1 files · ×1 uses

```ts
export async function saveModelProviders(providers: ModelProvider[]): Promise<ModelsResponse>
```

**`saveModelProviders`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](client/api/models.ts.md#interface-saveModelProviders)

**`saveModelTabOrder`** · `src/frontend/lib/client/api/models.ts:20-22` · function · ×1 files · ×1 uses

```ts
export async function saveModelTabOrder(order: string[]): Promise<ModelsResponse>
```

**`saveModelTabOrder`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](client/api/models.ts.md#interface-saveModelTabOrder)

**`savePasskeyAccess`** · `src/frontend/lib/client/api/vaultAccess.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function savePasskeyAccess(site: string, isAlwaysAllowed: boolean): Promise<void>
```

**`savePasskeyAccess`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/vaultAccess.ts`](client/api/vaultAccess.ts.md#interface-savePasskeyAccess)

**`savePrompt`** · `src/frontend/lib/client/api/models.ts:55-57` · function · ×1 files · ×1 uses

```ts
export async function savePrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

Save the prompt `slug`, over the stored one when it exists.

**`savePrompt`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](client/api/models.ts.md#interface-savePrompt)

**`savePromptOrder`** · `src/frontend/lib/client/api/models.ts:63-65` · function · ×1 files · ×1 uses

```ts
export async function savePromptOrder(order: string[]): Promise<void>
```

**`savePromptOrder`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](client/api/models.ts.md#interface-savePromptOrder)

**`searchRootFiles`** · `src/frontend/lib/client/api/fileroots.ts:15-18` · function · ×1 files · ×2 uses

```ts
export async function searchRootFiles(query: string, folder: string | null, signal?: AbortSignal): Promise<RootFile[]>
```

The files that match `query` best, ranked on the host; only those in `folder` when given. A blank query prepares the next search.

**`searchRootFiles`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](client/api/fileroots.ts.md#interface-searchRootFiles)

**`selectThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:65-67` · function · ×1 files · ×1 uses

```ts
export function selectThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Start the preview of the thread's workspace because the user opens it.

**`selectThreadPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](client/api/threadWorkspace.ts.md#interface-selectThreadPreview)

**`sendPageRecords`** · `src/frontend/lib/client/api/perf.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function sendPageRecords(records: PageRecord[], isAgent: boolean, { keepalive = false } = {}): Promise<void>
```

Store 1 to 200 `records`, all refused when one is invalid. `isAgent`: an agent's browser measured them. `keepalive` outlives the page, up to 64 KiB.

**`sendPageRecords`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/perf.ts`](client/api/perf.ts.md#interface-sendPageRecords)

**`sessionForest`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-sessionForest)

**`sessionForest`** · `src/frontend/lib/client/state/sessionRows.ts:95-106` · function · ×1 files · ×1 uses

```ts
export function sessionForest(rows: readonly SessionRow[]): SessionNode[]
```

Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root.

**`setProjectArchived`** · `src/frontend/lib/client/api/projects.ts:31-33` · function · ×1 files · ×1 uses

```ts
export async function setProjectArchived(slug: string, archived: boolean): Promise<void>
```

**`setProjectArchived`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](client/api/projects.ts.md#interface-setProjectArchived)

**`settleRunningToolCalls`** · `src/frontend/lib/client/http/streaming.ts:62-80` · function · ×1 files · ×1 uses

```ts
export function settleRunningToolCalls(msg: Message, reason: string): void
```

Ends the tool calls of `msg` that still run as failed with `reason`, in place.

**`settleRunningToolCalls`** · `src/frontend/lib/client/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/http/streaming.ts`](client/http/streaming.ts.md#interface-settleRunningToolCalls)

**`shareLinkUrl`** · `src/frontend/lib/client/api/shareLinks.ts:48-50` · function · ×1 files · ×1 uses

```ts
export function shareLinkUrl(secret: string): string
```

The page opening a link. The secret rides in the fragment, which browsers never send to the page's host.

**`shareLinkUrl`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](client/api/shareLinks.ts.md#interface-shareLinkUrl)

**`sharedCanvasEndpoint`** · `src/frontend/lib/client/api/shareLinks.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function sharedCanvasEndpoint(secret: string): CanvasEndpoint
```

**`sharedCanvasEndpoint`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](client/api/shareLinks.ts.md#interface-sharedCanvasEndpoint)

**`sharedContentUrl`** · `src/frontend/lib/client/api/shareLinks.ts:39-41` · function · ×1 files · ×1 uses

```ts
export function sharedContentUrl(secret: string): string
```

**`sharedContentUrl`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](client/api/shareLinks.ts.md#interface-sharedContentUrl)

**`shutdownKernel`** · `src/frontend/lib/client/api/jupyter.ts:16-18` · function · ×1 files · ×1 uses

```ts
export function shutdownKernel(path: string): Promise<void>
```

Shut the kernel of the notebook at `path` down, whether or not one runs.

**`shutdownKernel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/jupyter.ts`](client/api/jupyter.ts.md#interface-shutdownKernel)

**`signOut`** · `src/frontend/lib/client/api/logins.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function signOut(login: string): Promise<void>
```

**`signOut`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](client/api/logins.ts.md#interface-signOut)

**`startFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function startFactoryPreview(id: string): Promise<FactoryPreview>
```

**`startFactoryPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](client/api/factory.ts.md#interface-startFactoryPreview)

**`startFindingsCleanUp`** · `src/frontend/lib/client/api/findings.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function startFindingsCleanUp(repo: string): Promise<void>
```

**`startFindingsCleanUp`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](client/api/findings.ts.md#interface-startFindingsCleanUp)

**`startKernel`** · `src/frontend/lib/client/api/jupyter.ts:11-13` · function · ×1 files · ×2 uses

```ts
export function startKernel(path: string, name: string): Promise<RunningKernel>
```

Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one.

**`startKernel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/jupyter.ts`](client/api/jupyter.ts.md#interface-startKernel)

**`startRedeploy`** · `src/frontend/lib/client/api/system.ts:109-111` · function · ×1 files · ×1 uses

```ts
export async function startRedeploy(): Promise<void>
```

Start the production redeploy, the backend restarts shortly after. Host-access logins only.

**`startRedeploy`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-startRedeploy)

**`startSignIn`** · `src/frontend/lib/client/api/logins.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function startSignIn(login: string, method: LoginMethod): Promise<SignInFlow>
```

Start a sign-in, which cancels a running one of the same login. It asks nothing yet: read it again for its questions.

**`startSignIn`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](client/api/logins.ts.md#interface-startSignIn)

**`steerThreadMessage`** · `src/frontend/lib/client/api/threads.ts:228-231` · function · ×1 files · ×1 uses

```ts
export function steerThreadMessage(threadId: ThreadId, messageId: string): Promise<void>
```

Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`.

**`steerThreadMessage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-steerThreadMessage)

**`stopFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function stopFactoryPreview(id: string): Promise<FactoryPreview>
```

**`stopFactoryPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](client/api/factory.ts.md#interface-stopFactoryPreview)

**`stopThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:75-77` · function · ×1 files · ×1 uses

```ts
export function stopThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Stop the preview until the user or the agent opens it again.

**`stopThreadPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](client/api/threadWorkspace.ts.md#interface-stopThreadPreview)

**`storeWorkbenchDiagram`** · `src/frontend/lib/client/api/workbench.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchDiagram(path: string, name: string, drawing: { svg: string; width: number; height: number }): Promise<StoredImage>
```

Store a diagram's drawing as PDF next to the LaTeX file at *path*, its file named after *name*.

**`storeWorkbenchDiagram`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](client/api/workbench.ts.md#interface-storeWorkbenchDiagram)

**`storeWorkbenchImage`** · `src/frontend/lib/client/api/workbench.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchImage(path: string, image: Blob): Promise<StoredImage>
```

Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder path and the line to insert.

**`storeWorkbenchImage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](client/api/workbench.ts.md#interface-storeWorkbenchImage)

**`storeWorkbenchPlot`** · `src/frontend/lib/client/api/workbench.ts:33-35` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchPlot(path: string, plot: string): Promise<StoredImage>
```

Store the saved plot *plot* as a still image next to the workbench file at *path*: a PDF for LaTeX, a PNG for Markdown.

**`storeWorkbenchPlot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](client/api/workbench.ts.md#interface-storeWorkbenchPlot)

**`storeZettelkastenPlot`** · `src/frontend/lib/client/api/zettelkasten.ts:33-35` · function · ×1 files · ×1 uses

```ts
export async function storeZettelkastenPlot(plot: string): Promise<string>
```

Store the saved plot *plot* as a still image for the notes, resolving to the Markdown that shows it in any of them.

**`storeZettelkastenPlot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](client/api/zettelkasten.ts.md#interface-storeZettelkastenPlot)

**`subagentReportResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](client/state/threadWorkspace.ts.md#interface-subagentReportResource)

**`subagentReportResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:91-94` · constant · ×1 files · ×1 uses

```ts
export const subagentReportResource
```

The whole report of a completed subagent, by `<thread id>/<subagent id>`.

**`submitCanvasMutations`** · `src/frontend/lib/client/api/canvases.ts:49-51` · function · ×1 files · ×1 uses

```ts
export async function submitCanvasMutations(endpoint: CanvasEndpoint, mutations: CanvasMutation[]): Promise<{ revision: number }>
```

Resolves with the revision holding these mutations; the stream delivers their content.

**`submitCanvasMutations`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](client/api/canvases.ts.md#interface-submitCanvasMutations)

**`subscribeConnectionState`** · `src/frontend/lib/client/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/connection.ts`](client/streams/connection.ts.md#interface-subscribeConnectionState)

**`subscribeConnectionState`** · `src/frontend/lib/client/streams/connection.ts:85-90` · function · ×1 files · ×1 uses

```ts
export function subscribeConnectionState(listener: (state: ConnectionState) => void): () => void
```

Call `listener` whenever `connectionState()` changes. Returns the unsubscribe.

**`subscribeReadMarks`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-subscribeReadMarks)

**`subscribeReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:184-193` · function · ×1 files · ×1 uses

```ts
export function subscribeReadMarks(listener: () => void): () => void
```

Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe.

**`subscribeToChanges`** · `src/frontend/lib/client/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/changes.ts`](client/streams/changes.ts.md#interface-subscribeToChanges)

**`subscribeToChanges`** · `src/frontend/lib/client/streams/changes.ts:106-115` · function · ×1 files · ×1 uses

```ts
export function subscribeToChanges(listener: Listener, { ownDevice = false }: { ownDevice?: boolean } = {}): () => void
```

Hear of the changes other devices make, with `ownDevice` also of this device's own. Returns the unsubscribe.

**`switchClaudeAccount`** · `src/frontend/lib/client/api/system.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function switchClaudeAccount(account: string): Promise<void>
```

Have Pi use another subscription, on every host and in running threads too.

**`switchClaudeAccount`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-switchClaudeAccount)

**`takeBackThreadMessage`** · `src/frontend/lib/client/api/threads.ts:222-225` · function · ×1 files · ×2 uses

```ts
export function takeBackThreadMessage(threadId: ThreadId, messageId: string): Promise<TakenBackMessage>
```

Take a waiting message off the queue and answer its content; rejects with ApiError 409 once the agent is taking it, 404 once it is gone.

**`takeBackThreadMessage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](client/api/threads.ts.md#interface-takeBackThreadMessage)

**`templateSetsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-templateSetsResource)

**`templateSetsResource`** · `src/frontend/lib/client/state/resources.ts:158` · constant · ×1 files · ×1 uses

```ts
export const templateSetsResource
```

The LaTeX template sets a new file can start from.

**`terminalSessionUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](client/urls.ts.md#interface-terminalSessionUrl)

**`terminalSessionUrl`** · `src/frontend/lib/client/urls.ts:85-87` · function · ×1 files · ×1 uses

```ts
export function terminalSessionUrl(): string
```

**`threadOfSession`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-threadOfSession)

**`threadOfSession`** · `src/frontend/lib/client/state/sessionRows.ts:296-300` · function · ×1 files · ×2 uses

```ts
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null>
```

The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is listed, e.g. for a factory agent's session.

**`threadSubagentsResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](client/state/threadWorkspace.ts.md#interface-threadSubagentsResource)

**`threadSubagentsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:85-88` · constant · ×1 files · ×1 uses

```ts
export const threadSubagentsResource
```

The subagents each thread started, by its id.

**`threadUsageResource`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadUsage.ts`](client/state/threadUsage.ts.md#interface-threadUsageResource)

**`threadUsageResource`** · `src/frontend/lib/client/state/threadUsage.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function threadUsageResource(threadId: string): Resource<ThreadUsage>
```

**`topicTree`** · `src/frontend/lib/client/api/memory.ts:6-8` · function · ×1 files · ×1 uses

```ts
export async function topicTree(path?: string): Promise<TopicNode[]>
```

The topics below `path` with all levels under them, the whole tree without it.

**`topicTree`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/memory.ts`](client/api/memory.ts.md#interface-topicTree)

**`transcribeDictation`** · `src/frontend/lib/client/api/system.ts:103-106` · function · ×1 files · ×2 uses

```ts
export async function transcribeDictation(wav: Blob): Promise<string>
```

Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence.

**`transcribeDictation`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-transcribeDictation)

**`updateUserSettings`** · `src/frontend/lib/client/api/system.ts:91-93` · function · ×1 files · ×2 uses

```ts
export async function updateUserSettings(changes: UserSettingsData): Promise<UserSettingsData>
```

Change the named settings, `null` resets one to its default, and answer the stored ones. The request outlives the page.

**`updateUserSettings`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/system.ts`](client/api/system.ts.md#interface-updateUserSettings)

**`watchBriefings`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadChanges.ts`](client/state/threadChanges.ts.md#interface-watchBriefings)

**`watchBriefings`** · `src/frontend/lib/client/state/threadChanges.ts:66-76` · function · ×1 files · ×1 uses

```ts
export function watchBriefings(): () => void
```

Read the briefings now and keep them current while anything watches; the watcher subscribes to `briefingsResource`. Returns the stop.

**`watchFiles`** · `src/frontend/lib/client/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/fileWatch.ts`](client/streams/fileWatch.ts.md#interface-watchFiles)

**`watchFiles`** · `src/frontend/lib/client/streams/fileWatch.ts:139-153` · function · ×1 files · ×1 uses

```ts
export function watchFiles({ files, folders }: WatchTargets): () => void
```

Announce disk changes of files and folders to the `onFileChange` listeners until the returned function is called. A
change in a folder names the changed file. After a reconnect every watched path is announced once, a folder by its own.

**`watchPlugin`** · `src/frontend/lib/client/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/pluginLive.ts`](client/streams/pluginLive.ts.md#interface-watchPlugin)

**`watchPlugin`** · `src/frontend/lib/client/streams/pluginLive.ts:14-20` · function · ×1 files · ×1 uses

```ts
export function watchPlugin(slug: string, name: string, onEvent: (event: PluginEvent) => void): () => void
```

Report the plugin's events to `onEvent` until the returned function is called, after a reconnect a `changed`.

**`watchSessionRows`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](client/state/sessionRows.ts.md#interface-watchSessionRows)

**`watchSessionRows`** · `src/frontend/lib/client/state/sessionRows.ts:268-278` · function · ×1 files · ×1 uses

```ts
export function watchSessionRows(): () => void
```

Keep the session rows live while anything watches; returns the stop.

**`watchThreadWorkspace`** · `src/frontend/lib/client/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](client/state/threadWorkspace.ts.md#interface-watchThreadWorkspace)

**`watchThreadWorkspace`** · `src/frontend/lib/client/state/threadWorkspace.ts:164-178` · function · ×1 files · ×1 uses

```ts
export function watchThreadWorkspace(threadId: string): () => void
```

Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this caller's watch.

**`worktreesKey`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-worktreesKey)

**`worktreesKey`** · `src/frontend/lib/client/state/resources.ts:149` · constant · ×1 files · ×2 uses

```ts
export const worktreesKey
```

The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too.

**`worktreesResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](client/state/resources.ts.md#interface-worktreesResource)

**`worktreesResource`** · `src/frontend/lib/client/state/resources.ts:152-155` · constant · ×1 files · ×2 uses

```ts
export const worktreesResource
```

Worktrees of each mount, by `worktreesKey`.

**`writeDocument`** · `src/frontend/lib/client/api/documents.ts:68-72` · function · ×1 files · ×1 uses

```ts
export async function writeDocument(slug: string, name: string, content: string, base: string | undefined): Promise<ProjectDocument & { content?: string }>
```

Save the document `name`, over the stored one when it exists.
- With `base`, the text `content` was made from, changes the document got since are merged in and the stored text is
  answered; an `ApiError` of status 409 when they cannot be, nothing is written then

**`writeDocument`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](client/api/documents.ts.md#interface-writeDocument)

**`writeReference`** · `src/frontend/lib/client/api/references.ts:36-42` · function · ×1 files · ×1 uses

```ts
export async function writeReference(path: string, content: string, base: string | undefined): Promise<string>
```

Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`) and tell every open view of it.

- Answers the text the source holds afterwards
- `base` is the text `content` was made from: changes the source got since are merged in; rejects with ApiError 409, without
  writing, when they cannot be
- Throws for a source that is no text document

**`writeReference`** · `src/frontend/lib/client/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/references.ts`](client/api/references.ts.md#interface-writeReference)

**`zettelkastenFolders`** · `src/frontend/lib/client/api/zettelkasten.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function zettelkastenFolders(signal?: AbortSignal): Promise<string[]>
```

The names of all folders, the empty ones too.

**`zettelkastenFolders`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](client/api/zettelkasten.ts.md#interface-zettelkastenFolders)

**`zettelkastenNotes`** · `src/frontend/lib/client/api/zettelkasten.ts:11-13` · function · ×1 files · ×2 uses

```ts
export async function zettelkastenNotes(query: string, signal?: AbortSignal): Promise<ZettelkastenEntry[]>
```

The notes that hold every word of `query`, the last changed first; all of them for an empty one.

**`zettelkastenNotes`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](client/api/zettelkasten.ts.md#interface-zettelkastenNotes)
