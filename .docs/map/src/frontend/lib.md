# `src/frontend/lib`

?

## Parent

- [`src/frontend/`](../frontend.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`backend/`](lib/backend.md)                      | ? |
| [`domain/`](lib/domain.md)                        | ? |
| [`factory-answers/`](lib/factory-answers.md)      | ? |
| [`platform/`](lib/platform.md)                    | ? |
| [`ambientCanvas.ts`](lib/ambientCanvas.ts.md)     | The canvas the app background draws on, for windows that show the same picture (`AmbientCopy`). |
| [`canvasExport.ts`](lib/canvasExport.ts.md)       | ? |
| [`diff.ts`](lib/diff.ts.md)                       | ? |
| [`download.ts`](lib/download.ts.md)               | Saves a generated file (PDF, Markdown) to the user's device, in the browser and in the desktop app alike. |
| [`drawing.ts`](lib/drawing.ts.md)                 | ? |
| [`fileLinks.ts`](lib/fileLinks.ts.md)             | Local file links in agent answers, after kahme247/ompweb `lib/file-links.ts` (MIT, Copyright (c) 2026 agegr). |
| [`fuzzy.ts`](lib/fuzzy.ts.md)                     | ? |
| [`models.ts`](lib/models.ts.md)                   | ? |
| [`palette.ts`](lib/palette.ts.md)                 | Fallback colors for `readToken` where no CSS custom property resolves (canvas fills, exports). |
| [`pathTree.ts`](lib/pathTree.ts.md)               | Compressed path-prefix tree over path segments, for browsing flat filepaths as directories. Chains of directories with… |
| [`paths.ts`](lib/paths.ts.md)                     | Return the last segment of a slash-separated path. |
| [`pointer.ts`](lib/pointer.ts.md)                 | Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the… |
| [`resource.ts`](lib/resource.ts.md)               | Shared store for backend values every mounted tab reads, e.g. the model catalog. Consumes one read function per value.… |
| [`retryImport.ts`](lib/retryImport.ts.md)         | Lazy chunk loading that survives a rebuild: while the dev server recompiles (or a deploy swaps chunks) a chunk request… |
| [`storage.ts`](lib/storage.ts.md)                 | Best-effort `localStorage` access: reads, writes and removals never throw (server render, blocked or full storage). |
| [`store.ts`](lib/store.ts.md)                     | One value with listeners: `set` replaces it and calls every subscriber before it returns. |
| [`themeTransition.ts`](lib/themeTransition.ts.md) | Color switches share one document, even when several workspace tabs are mounted. |
| [`utils.ts`](lib/utils.ts.md)                     | ? |

## Imported by

- [`src/frontend/`](../frontend.md)
- [`src/frontend/app/`](app.md)
- [`src/frontend/app/_components/`](app/_components.md)
- [`src/frontend/app/share/`](app/share.md)
- [`src/frontend/components/content/`](components/content.md)
- [`src/frontend/components/content/pdf/`](components/content/pdf.md)
- [`src/frontend/components/ui/`](components/ui.md)
- [`src/frontend/components/ui/file-tree/`](components/ui/file-tree.md)
- [`src/frontend/contexts/`](contexts.md)
- [`src/frontend/features/ambient/`](features/ambient.md)
- [`src/frontend/features/chat/`](features/chat.md)
- [`src/frontend/features/chat/composer/`](features/chat/composer.md)
- [`src/frontend/features/chat/messages/`](features/chat/messages.md)
- [`src/frontend/features/chat/preview/`](features/chat/preview.md)
- [`src/frontend/features/conversation/`](features/conversation.md)
- [`src/frontend/features/conversation/tools/`](features/conversation/tools.md)
- [`src/frontend/features/editor/`](features/editor.md)
- [`src/frontend/features/editor/architecture/`](features/editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](features/editor/canvas.md)
- [`src/frontend/features/editor/canvas/attachments/`](features/editor/canvas/attachments.md)
- [`src/frontend/features/editor/canvas/camera/`](features/editor/canvas/camera.md)
- [`src/frontend/features/editor/canvas/ink/`](features/editor/canvas/ink.md)
- [`src/frontend/features/editor/canvas/selection/`](features/editor/canvas/selection.md)
- [`src/frontend/features/editor/diff/`](features/editor/diff.md)
- [`src/frontend/features/editor/pdf/`](features/editor/pdf.md)
- [`src/frontend/features/factory/`](features/factory.md)
- [`src/frontend/features/latex/`](features/latex.md)
- [`src/frontend/features/latex/present/`](features/latex/present.md)
- [`src/frontend/features/learn/`](features/learn.md)
- [`src/frontend/features/memory/`](features/memory.md)
- [`src/frontend/features/navigation/`](features/navigation.md)
- [`src/frontend/features/notebook/`](features/notebook.md)
- [`src/frontend/features/pi/`](features/pi.md)
- [`src/frontend/features/projects/`](features/projects.md)
- [`src/frontend/features/settings/`](features/settings.md)
- [`src/frontend/features/sharing/`](features/sharing.md)
- [`src/frontend/features/threads/`](features/threads.md)
- [`src/frontend/features/workbench/`](features/workbench.md)
- [`src/frontend/hooks/`](hooks.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cn`](lib/utils.ts.md#interface-cn) | function | ×95 | ×261 |  | `src/frontend/lib/utils.ts:4-6` |
| [`errorMessage`](lib/utils.ts.md#interface-errorMessage) | function | ×48 | ×71 | Message of `cause` when it is an `Error` with a non-empty message, else `fallback`. | `src/frontend/lib/utils.ts:14-16` |
| [`baseName`](lib/paths.ts.md#interface-baseName) | function | ×25 | ×40 | Return the last segment of a slash-separated path. | `src/frontend/lib/paths.ts:2-5` |
| [`Attachment`](lib/domain/types.ts.md#interface-Attachment) | interface | ×20 | ×70 |  | `src/frontend/lib/domain/types.ts:13-28` |
| [`callFactory`](lib/backend/api/factory.ts.md#interface-callFactory) | function | ×18 | ×33 | Run the core's action `action` with `params` and answer its result as is. A refusal throws `ApiError` with the core's… | `src/frontend/lib/backend/api/factory.ts:12-19` |
| [`callFactory`](lib/backend/api/factory.ts.md#interface-callFactory) | re-export | ×18 | ×33 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`isRecord`](lib/utils.ts.md#interface-isRecord) | function | ×17 | ×64 | True for a plain object (not null, not an array), its values typed `V`: the shape check before reading parsed JSON. | `src/frontend/lib/utils.ts:52-54` |
| [`isModKey`](lib/utils.ts.md#interface-isModKey) | function | ×15 | ×15 | True when Ctrl or Cmd is held, the platform-neutral shortcut modifier. | `src/frontend/lib/utils.ts:26-28` |
| [`CanvasDocument`](lib/domain/canvasDocument.ts.md#interface-CanvasDocument) | interface | ×14 | ×42 |  | `src/frontend/lib/domain/canvasDocument.ts:74-81` |
| [`ApiError`](lib/backend/api/http.ts.md#interface-ApiError) | class | ×13 | ×13 | Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and `detail`… | `src/frontend/lib/backend/api/http.ts:11-16` |
| [`ApiError`](lib/backend/api/http.ts.md#interface-ApiError) | re-export | ×13 | ×13 | from src/frontend/lib/backend/api/http.ts | `src/frontend/lib/backend/api/index.ts:2` |
| [`ThreadSummary`](lib/domain/threads.ts.md#interface-ThreadSummary) | interface | ×13 | ×34 |  | `src/frontend/lib/domain/threads.ts:223-239` |
| [`Point`](lib/domain/edgeRouting.ts.md#interface-Point) | interface | ×12 | ×28 |  | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`ThreadItem`](lib/domain/threads.ts.md#interface-ThreadItem) | type | ×12 | ×62 | The engine-neutral transcript item every agent view renders (contract thread-view). | `src/frontend/lib/domain/threads.ts:196-210` |
| [`readStorage`](lib/storage.ts.md#interface-readStorage) | function | ×11 | ×14 | `localStorage.getItem(key)`, null when storage is unavailable. | `src/frontend/lib/storage.ts:7-13` |
| [`StrokeData`](lib/drawing.ts.md#interface-StrokeData) | interface | ×10 | ×28 |  | `src/frontend/lib/drawing.ts:3-13` |
| [`writeStorage`](lib/storage.ts.md#interface-writeStorage) | function | ×10 | ×14 | `localStorage.setItem(key, value)`, silently skipped when storage is unavailable or full. | `src/frontend/lib/storage.ts:16-22` |
| [`FactoryTask`](lib/domain/factory.ts.md#interface-FactoryTask) | interface | ×9 | ×29 | A task as every client sees it (the core's `TaskView`). | `src/frontend/lib/domain/factory.ts:171-208` |
| [`LearnView`](lib/domain/types.ts.md#interface-LearnView) | type | ×9 | ×24 | What a learn tab shows in LearnHarness's shared frame. | `src/frontend/lib/domain/types.ts:269-273` |
| [`AgentType`](lib/factory-answers/answers.ts.md#interface-AgentType) | type | ×8 | ×17 |  | `src/frontend/lib/factory-answers/answers.ts:353` |
| [`isInside`](lib/paths.ts.md#interface-isInside) | function | ×8 | ×15 | Whether `path` is `root` or below it, `/a/foobar` is not inside `/a/foo`. | `src/frontend/lib/paths.ts:72-75` |
| [`parseFactoryAnswer`](lib/domain/factoryAnswers.ts.md#interface-parseFactoryAnswer) | function | ×8 | ×10 | Checks a factory answer against the types this frontend knows; never throws. | `src/frontend/lib/domain/factoryAnswers.ts:709-713` |
| [`platform`](lib/platform/index.ts.md#interface-platform) | constant | ×8 | ×11 |  | `src/frontend/lib/platform/index.ts:34` |
| [`fileViewerRawUrl`](lib/backend/urls.ts.md#interface-fileViewerRawUrl) | function | ×7 | ×11 | Direct URL to a file's raw bytes (images, PDFs), usable as an `&lt;img>`/PDF src. | `src/frontend/lib/backend/urls.ts:52-54` |
| [`loadFileViewerText`](lib/backend/api/fileroots.ts.md#interface-loadFileViewerText) | function | ×7 | ×12 | Read a file's text content (markdown / unknown-treated-as-text). | `src/frontend/lib/backend/api/fileroots.ts:51-54` |
| [`loadFileViewerText`](lib/backend/api/fileroots.ts.md#interface-loadFileViewerText) | re-export | ×7 | ×12 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`relativeIn`](lib/paths.ts.md#interface-relativeIn) | function | ×7 | ×13 | `path` relative to the directory `base` when below it, else unchanged. | `src/frontend/lib/paths.ts:78-81` |
| [`FactoryWave`](lib/domain/factory.ts.md#interface-FactoryWave) | type | ×6 | ×12 | A wave as every client sees it: tasks on one branch, reviewed and merged as a whole. | `src/frontend/lib/domain/factory.ts:343` |
| [`Message`](lib/domain/types.ts.md#interface-Message) | interface | ×6 | ×48 |  | `src/frontend/lib/domain/types.ts:140-147` |
| [`ModelsResponse`](lib/domain/types.ts.md#interface-ModelsResponse) | interface | ×6 | ×11 |  | `src/frontend/lib/domain/types.ts:177-185` |
| [`dirName`](lib/paths.ts.md#interface-dirName) | function | ×6 | ×9 | Return everything before the last slash, or "" when there is none. | `src/frontend/lib/paths.ts:8-11` |
| [`isEditableTarget`](lib/utils.ts.md#interface-isEditableTarget) | function | ×6 | ×6 | True when `target` takes typed text: an input, a textarea, a contenteditable element, and a select with `includeSelect`. | `src/frontend/lib/utils.ts:19-23` |
| [`kindOf`](lib/paths.ts.md#interface-kindOf) | function | ×6 | ×8 | How a file is shown: image and PDF from the raw URL, markdown rendered, anything else as text. | `src/frontend/lib/paths.ts:47-53` |
| [`BrainstormSpecification`](lib/domain/brainstorm.ts.md#interface-BrainstormSpecification) | type | ×5 | ×9 |  | `src/frontend/lib/domain/brainstorm.ts:54` |
| [`CheckpointId`](lib/domain/threads.ts.md#interface-CheckpointId) | type | ×5 | ×7 |  | `src/frontend/lib/domain/threads.ts:13` |
| [`EdgeStyle`](lib/domain/edgeRouting.ts.md#interface-EdgeStyle) | type | ×5 | ×10 | How connections are drawn: a preference of the window or canvas hosting the graph. | `src/frontend/lib/domain/edgeRouting.ts:10` |
| [`FactoryTimelineEntry`](lib/domain/factory.ts.md#interface-FactoryTimelineEntry) | type | ×5 | ×12 | One entry of a task's timeline (the core's `TimelineEntry`), discriminated on `kind`. | `src/frontend/lib/domain/factory.ts:322-324` |
| [`LearnSession`](lib/domain/types.ts.md#interface-LearnSession) | interface | ×5 | ×17 | A LearnHarness learn session and the project it is grouped under (`GET /api/learn/sessions`). | `src/frontend/lib/domain/types.ts:276-291` |
| [`ModelRef`](lib/domain/threads.ts.md#interface-ModelRef) | interface | ×5 | ×11 | The model a thread runs: harness, model id and thinking level. | `src/frontend/lib/domain/threads.ts:168-172` |
| [`OutgoingImage`](lib/domain/threads.ts.md#interface-OutgoingImage) | interface | ×5 | ×7 | An image the user attaches to a message, its bytes base64-encoded. | `src/frontend/lib/domain/threads.ts:277-280` |
| [`PlotFigure`](lib/domain/types.ts.md#interface-PlotFigure) | interface | ×5 | ×6 | Plotly figure JSON exactly as `fig.to_json()` writes it; Plotly validates the interior. | `src/frontend/lib/domain/types.ts:46-50` |
| [`ProjectDocument`](lib/domain/projects.ts.md#interface-ProjectDocument) | interface | ×5 | ×13 |  | `src/frontend/lib/domain/projects.ts:3-10` |
| [`ProjectListItem`](lib/domain/projects.ts.md#interface-ProjectListItem) | interface | ×5 | ×12 |  | `src/frontend/lib/domain/projects.ts:34-42` |
| [`emptyCanvasDoc`](lib/domain/canvasDocument.ts.md#interface-emptyCanvasDoc) | function | ×5 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:127-129` |
| [`isArchitecturePath`](lib/domain/architecturePaths.ts.md#interface-isArchitecturePath) | constant | ×5 | ×6 | Any `.c4` source in a project's workspace, nested folders included: `graph/&lt;slug>/backend/api.c4`. | `src/frontend/lib/domain/architecturePaths.ts:2` |
| [`isTerminalKeyEvent`](lib/utils.ts.md#interface-isTerminalKeyEvent) | function | ×5 | ×5 | True for key events typed into a terminal (`data-terminal`: Neovim, the shell), which owns every key while focused. | `src/frontend/lib/utils.ts:9-11` |
| [`sendToThread`](lib/backend/api/threads.ts.md#interface-sendToThread) | re-export | ×5 | ×5 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`sendToThread`](lib/backend/api/threads.ts.md#interface-sendToThread) | function | ×5 | ×5 |  | `src/frontend/lib/backend/api/threads.ts:116-118` |
| [`writeRootFile`](lib/backend/api/fileroots.ts.md#interface-writeRootFile) | function | ×5 | ×5 |  | `src/frontend/lib/backend/api/fileroots.ts:46-48` |
| [`writeRootFile`](lib/backend/api/fileroots.ts.md#interface-writeRootFile) | re-export | ×5 | ×5 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`ArchitectureOperation`](lib/domain/architecture.ts.md#interface-ArchitectureOperation) | type | ×4 | ×6 |  | `src/frontend/lib/domain/architecture.ts:90-111` |
| [`BrainstormItem`](lib/domain/brainstorm.ts.md#interface-BrainstormItem) | type | ×4 | ×7 | An item of record `R`: meta always, record fields only when the factory wrote them (an old item lacks newer ones). | `src/frontend/lib/domain/brainstorm.ts:49` |
| [`ChatRequest`](lib/domain/types.ts.md#interface-ChatRequest) | interface | ×4 | ×10 |  | `src/frontend/lib/domain/types.ts:149-162` |
| [`DiffStatus`](lib/domain/files.ts.md#interface-DiffStatus) | type | ×4 | ×5 |  | `src/frontend/lib/domain/files.ts:67` |
| [`FactoryAgentRow`](lib/domain/factory.ts.md#interface-FactoryAgentRow) | type | ×4 | ×10 | One agent of the agents table; its tier is its launch's (`agent`), null before one is recorded. | `src/frontend/lib/domain/factory.ts:374` |
| [`FactoryUsage`](lib/domain/factory.ts.md#interface-FactoryUsage) | type | ×4 | ×8 | Tokens and dollars (rounded to cents) of model calls; `input` is uncached input tokens. | `src/frontend/lib/domain/factory.ts:165` |
| [`FileTreeNode`](lib/domain/files.ts.md#interface-FileTreeNode) | interface | ×4 | ×11 |  | `src/frontend/lib/domain/files.ts:8-15` |
| [`Harness`](lib/domain/threads.ts.md#interface-Harness) | interface | ×4 | ×11 | An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI. | `src/frontend/lib/domain/threads.ts:49-57` |
| [`Json`](lib/domain/threads.ts.md#interface-Json) | type | ×4 | ×9 |  | `src/frontend/lib/domain/threads.ts:18` |
| [`PiRepository`](lib/backend/api/pi.ts.md#interface-PiRepository) | re-export | ×4 | ×13 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiRepository`](lib/backend/api/pi.ts.md#interface-PiRepository) | interface | ×4 | ×13 |  | `src/frontend/lib/backend/api/pi.ts:5-8` |
| [`RootDiffFiles`](lib/domain/files.ts.md#interface-RootDiffFiles) | interface | ×4 | ×5 |  | `src/frontend/lib/domain/files.ts:69-72` |
| [`Store`](lib/store.ts.md#interface-Store) | interface | ×4 | ×4 | One value with listeners: `set` replaces it and calls every subscriber before it returns. | `src/frontend/lib/store.ts:2-6` |
| [`ThreadId`](lib/domain/threads.ts.md#interface-ThreadId) | type | ×4 | ×14 |  | `src/frontend/lib/domain/threads.ts:11` |
| [`ThreadImage`](lib/domain/threads.ts.md#interface-ThreadImage) | interface | ×4 | ×4 | An image a transcript item shows, `url` under `/api/threads`. | `src/frontend/lib/domain/threads.ts:178-181` |
| [`ThreadStatus`](lib/domain/threads.ts.md#interface-ThreadStatus) | type | ×4 | ×9 | `waiting`: a dialog or secret request is open. | `src/frontend/lib/domain/threads.ts:175` |
| [`ToolCallRecord`](lib/domain/types.ts.md#interface-ToolCallRecord) | interface | ×4 | ×8 | A tool invocation the model made on its own, rendered as its own chat element. Unlike a QA pair it has no user turn: it… | `src/frontend/lib/domain/types.ts:106-117` |
| [`attachReference`](lib/backend/references.ts.md#interface-attachReference) | function | ×4 | ×5 | Attach any document as a live reference, re-read on every send. | `src/frontend/lib/backend/references.ts:21-26` |
| [`attachmentTraits`](lib/domain/canvasAttachments.ts.md#interface-attachmentTraits) | constant | ×4 | ×4 | Everything that differs between attachment kinds, in one place. | `src/frontend/lib/domain/canvasAttachments.ts:20-26` |
| [`canvasEntityId`](lib/domain/canvasDocument.ts.md#interface-canvasEntityId) | function | ×4 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:131-133` |
| [`compactElapsed`](lib/utils.ts.md#interface-compactElapsed) | function | ×4 | ×5 | Compact time from `thenMs` to `nowMs`: "now", "5m", "3h", "2d". | `src/frontend/lib/utils.ts:36-42` |
| [`createResource`](lib/resource.ts.md#interface-createResource) | function | ×4 | ×4 | Share `read`'s result between every caller and subscriber. An answer `same` as the value keeps the value and notifies… | `src/frontend/lib/resource.ts:50-178` |
| [`displayName`](lib/models.ts.md#interface-displayName) | function | ×4 | ×8 |  | `src/frontend/lib/models.ts:42-48` |
| [`extOf`](lib/paths.ts.md#interface-extOf) | function | ×4 | ×5 | Lowercase extension of the file name without the dot, "" for none (dotfiles like ".env" have none). | `src/frontend/lib/paths.ts:40-44` |
| [`formatCost`](lib/domain/factory.ts.md#interface-formatCost) | function | ×4 | ×5 | Dollars, to the tenth of a cent below ten cents: a review on a small model costs less than one cent. | `src/frontend/lib/domain/factory.ts:471-473` |
| [`gatewayModelId`](lib/models.ts.md#interface-gatewayModelId) | function | ×4 | ×4 | The gateway's `&lt;provider>/&lt;id>` of a stored selector, mirror of backend `pi_models.gateway_model_id`: `litellm_proxy/x`… | `src/frontend/lib/models.ts:13-19` |
| [`inkPoint`](lib/drawing.ts.md#interface-inkPoint) | function | ×4 | ×4 | Stored stroke point: x/y to 0.01 units, pressure to 0.001. | `src/frontend/lib/drawing.ts:95-97` |
| [`mountOf`](lib/domain/files.ts.md#interface-mountOf) | constant | ×4 | ×8 | Registered path of a file-root node: its mount when set, else its own path. | `src/frontend/lib/domain/files.ts:18` |
| [`observeFactoryChanges`](lib/backend/factoryChanges.ts.md#interface-observeFactoryChanges) | function | ×4 | ×4 | Run `listener` on every factory change notice and every (re)open of the socket. Returns the unobserve. | `src/frontend/lib/backend/factoryChanges.ts:77-89` |
| [`rankByScore`](lib/fuzzy.ts.md#interface-rankByScore) | function | ×4 | ×4 | The `items` `score` matches, best first. | `src/frontend/lib/fuzzy.ts:39-45` |
| [`strokePath`](lib/drawing.ts.md#interface-strokePath) | function | ×4 | ×5 | Outline path of a committed stroke, cached per stroke object. | `src/frontend/lib/drawing.ts:73-80` |
| [`syncCursorReady`](lib/backend/syncStream.ts.md#interface-syncCursorReady) | function | ×4 | ×4 | Resolve once the change feed knows the head it starts from, opening the feed if needed. | `src/frontend/lib/backend/syncStream.ts:108-115` |
| [`trimSlash`](lib/paths.ts.md#interface-trimSlash) | function | ×4 | ×12 | `path` without trailing slashes, the root `/` stays. | `src/frontend/lib/paths.ts:67-69` |
| [`writeDocument`](lib/backend/api/documents.ts.md#interface-writeDocument) | function | ×4 | ×4 |  | `src/frontend/lib/backend/api/documents.ts:51-53` |
| [`writeDocument`](lib/backend/api/documents.ts.md#interface-writeDocument) | re-export | ×4 | ×4 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`ArchitectureWorkspace`](lib/domain/architecture.ts.md#interface-ArchitectureWorkspace) | interface | ×3 | ×5 |  | `src/frontend/lib/domain/architecture.ts:85-88` |
| [`Ask`](lib/domain/decisions.ts.md#interface-Ask) | interface | ×3 | ×8 | A structured ask; `answer` and `delivery` are null while it is open. | `src/frontend/lib/domain/decisions.ts:27-44` |
| [`BrainstormDecision`](lib/domain/brainstorm.ts.md#interface-BrainstormDecision) | type | ×3 | ×12 |  | `src/frontend/lib/domain/brainstorm.ts:52` |
| [`BrainstormPoint`](lib/domain/brainstorm.ts.md#interface-BrainstormPoint) | type | ×3 | ×9 |  | `src/frontend/lib/domain/brainstorm.ts:55` |
| [`BrainstormRef`](lib/domain/brainstorm.ts.md#interface-BrainstormRef) | type | ×3 | ×3 | The repository and store of a session's brainstorm. | `src/frontend/lib/domain/brainstorm.ts:73` |
| [`BranchMeta`](lib/domain/histories.ts.md#interface-BranchMeta) | interface | ×3 | ×8 |  | `src/frontend/lib/domain/histories.ts:7-13` |
| [`CanvasAttachment`](lib/domain/canvasDocument.ts.md#interface-CanvasAttachment) | type | ×3 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:57` |
| [`ChatListing`](lib/backend/api/chat.ts.md#interface-ChatListing) | interface | ×3 | ×10 | A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take. | `src/frontend/lib/backend/api/chat.ts:71-76` |
| [`ChatListing`](lib/backend/api/chat.ts.md#interface-ChatListing) | re-export | ×3 | ×10 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`Checkpoint`](lib/domain/threads.ts.md#interface-Checkpoint) | interface | ×3 | ×7 | The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one. | `src/frontend/lib/domain/threads.ts:109-113` |
| [`EngineEvent`](lib/domain/threads.ts.md#interface-EngineEvent) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:156-165` |
| [`Fact`](lib/domain/memory.ts.md#interface-Fact) | interface | ×3 | ×5 | An active fact of a memory. | `src/frontend/lib/domain/memory.ts:28-33` |
| [`ModelDefaults`](lib/domain/types.ts.md#interface-ModelDefaults) | interface | ×3 | ×9 |  | `src/frontend/lib/domain/types.ts:190` |
| [`ModelProvider`](lib/domain/types.ts.md#interface-ModelProvider) | interface | ×3 | ×10 |  | `src/frontend/lib/domain/types.ts:192-199` |
| [`PATH_COLLATOR`](lib/paths.ts.md#interface-PATH_COLLATOR) | constant | ×3 | ×5 | Natural, case-insensitive order for paths and file names ("file2" before "file10"). | `src/frontend/lib/paths.ts:64` |
| [`PatchLine`](lib/diff.ts.md#interface-PatchLine) | interface | ×3 | ×9 |  | `src/frontend/lib/diff.ts:1-6` |
| [`Resource`](lib/resource.ts.md#interface-Resource) | interface | ×3 | ×5 | One backend value shared by every subscriber. | `src/frontend/lib/resource.ts:7-20` |
| [`RouteCard`](lib/domain/edgeRouting.ts.md#interface-RouteCard) | interface | ×3 | ×5 |  | `src/frontend/lib/domain/edgeRouting.ts:21-26` |
| [`SendMode`](lib/domain/threads.ts.md#interface-SendMode) | type | ×3 | ×2 | `prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end. | `src/frontend/lib/domain/threads.ts:274` |
| [`Tier`](lib/factory-answers/answers.ts.md#interface-Tier) | type | ×3 | ×4 |  | `src/frontend/lib/factory-answers/answers.ts:83` |
| [`UiPart`](lib/domain/threads.ts.md#interface-UiPart) | interface | ×3 | ×7 | Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread"). | `src/frontend/lib/domain/threads.ts:213-221` |
| [`Usage`](lib/domain/types.ts.md#interface-Usage) | interface | ×3 | ×11 |  | `src/frontend/lib/domain/types.ts:7-11` |
| [`appPath`](lib/paths.ts.md#interface-appPath) | function | ×3 | ×3 | `path` (with its leading slash) of this app under the base path it is served at. | `src/frontend/lib/paths.ts:31-33` |
| [`architectureSlug`](lib/domain/architecturePaths.ts.md#interface-architectureSlug) | constant | ×3 | ×3 | `graph/&lt;slug>/backend/api.c4` -> `&lt;slug>`. | `src/frontend/lib/domain/architecturePaths.ts:4` |
| [`architectureSource`](lib/domain/architecturePaths.ts.md#interface-architectureSource) | constant | ×3 | ×3 | `graph/&lt;slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace. | `src/frontend/lib/domain/architecturePaths.ts:6` |
| [`archiveThread`](lib/backend/api/threads.ts.md#interface-archiveThread) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`archiveThread`](lib/backend/api/threads.ts.md#interface-archiveThread) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/threads.ts:144-146` |
| [`blobToDataUrl`](lib/utils.ts.md#interface-blobToDataUrl) | function | ×3 | ×3 | Read `blob` as a `data:` URL. | `src/frontend/lib/utils.ts:57-64` |
| [`canvasEndpoint`](lib/backend/api/canvases.ts.md#interface-canvasEndpoint) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/canvases.ts:15-17` |
| [`canvasEndpoint`](lib/backend/api/canvases.ts.md#interface-canvasEndpoint) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`createStore`](lib/store.ts.md#interface-createStore) | function | ×3 | ×3 |  | `src/frontend/lib/store.ts:8-22` |
| [`fetchLegacySessionItems`](lib/backend/api/threads.ts.md#interface-fetchLegacySessionItems) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchLegacySessionItems`](lib/backend/api/threads.ts.md#interface-fetchLegacySessionItems) | function | ×3 | ×3 | The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript). | `src/frontend/lib/backend/api/threads.ts:93-97` |
| [`fetchThreadItems`](lib/backend/api/threads.ts.md#interface-fetchThreadItems) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadItems`](lib/backend/api/threads.ts.md#interface-fetchThreadItems) | function | ×3 | ×3 | The whole persisted transcript, oldest first. | `src/frontend/lib/backend/api/threads.ts:64-67` |
| [`fuzzyPathScore`](lib/fuzzy.ts.md#interface-fuzzyPathScore) | function | ×3 | ×3 | Score of `path` for `query`: a match in `name`, its last segment by default, outranks the same match spread over the… | `src/frontend/lib/fuzzy.ts:32-36` |
| [`imageFrameEmbeds`](lib/domain/canvasRender.ts.md#interface-imageFrameEmbeds) | function | ×3 | ×3 | Embed rects of a canvas's image frames. | `src/frontend/lib/domain/canvasRender.ts:7-11` |
| [`isAltOnly`](lib/utils.ts.md#interface-isAltOnly) | function | ×3 | ×4 | True when Alt is the only modifier held, the modifier of the shell's shortcuts (Alt+T, Alt+A). | `src/frontend/lib/utils.ts:31-33` |
| [`isNotebookPath`](lib/paths.ts.md#interface-isNotebookPath) | function | ×3 | ×3 | Whether `path` is a notebook the notebook editor opens: an absolute `.ipynb` (kernels and saves need the host path). | `src/frontend/lib/paths.ts:56-58` |
| [`onFileMove`](lib/backend/fileEvents.ts.md#interface-onFileMove) | function | ×3 | ×3 | Call `listener` for every file moved by this device (`announceFileMove`) or by another one (a `moved_to` change event).… | `src/frontend/lib/backend/fileEvents.ts:24-33` |
| [`parseHistoryFile`](lib/domain/historyFile.ts.md#interface-parseHistoryFile) | function | ×3 | ×4 | Split `slug/filename` (project chat) into parts. A bare filename has no slug. | `src/frontend/lib/domain/historyFile.ts:2-8` |
| [`pointsBounds`](lib/drawing.ts.md#interface-pointsBounds) | function | ×3 | ×3 | Bounding box of `[x, y, ...]` points, or null when there are none. | `src/frontend/lib/drawing.ts:102-111` |
| [`projectDocumentsResource`](lib/backend/resources.ts.md#interface-projectDocumentsResource) | constant | ×3 | ×3 | The files each project lists, by project slug, none for a project that no longer exists. | `src/frontend/lib/backend/resources.ts:76-84` |
| [`promptsResource`](lib/backend/resources.ts.md#interface-promptsResource) | constant | ×3 | ×3 | Resolved system prompt per prompt slug. | `src/frontend/lib/backend/resources.ts:34` |
| [`qualifiedModelIds`](lib/models.ts.md#interface-qualifiedModelIds) | function | ×3 | ×4 | A provider's models as `provider_id/model` ids. | `src/frontend/lib/models.ts:22-24` |
| [`readToken`](lib/palette.ts.md#interface-readToken) | function | ×3 | ×6 | Read a role-token value live from the active CSS custom property, falling back to the matching entry in the palette… | `src/frontend/lib/palette.ts:43-50` |
| [`refresh`](lib/resource.ts.md#interface-refresh) | function | ×3 | ×3 | `invalidate` `resource`, resolving once a value subscribers see is read again. A failed read keeps that value. | `src/frontend/lib/resource.ts:202-206` |
| [`removeStorage`](lib/storage.ts.md#interface-removeStorage) | function | ×3 | ×3 | `localStorage.removeItem(key)`, silently skipped when storage is unavailable. | `src/frontend/lib/storage.ts:25-31` |
| [`rewriteImages`](lib/backend/urls.ts.md#interface-rewriteImages) | function | ×3 | ×3 | Point MinerU's relative `images/&lt;name>` markdown refs at the per-user library cache, keyed by the PDF's stem. | `src/frontend/lib/backend/urls.ts:42-45` |
| [`saveBlob`](lib/download.ts.md#interface-saveBlob) | function | ×3 | ×3 | Save `blob` as `fileName` through an object URL: the `download` attribute of a cross-origin link is ignored. | `src/frontend/lib/download.ts:8-15` |
| [`uploadFile`](lib/backend/api/uploads.ts.md#interface-uploadFile) | re-export | ×3 | ×4 | from src/frontend/lib/backend/api/uploads.ts | `src/frontend/lib/backend/api/index.ts:6` |
| [`uploadFile`](lib/backend/api/uploads.ts.md#interface-uploadFile) | function | ×3 | ×4 |  | `src/frontend/lib/backend/api/uploads.ts:12-15` |
| [`writeBinaryDocument`](lib/backend/api/documents.ts.md#interface-writeBinaryDocument) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/documents.ts:55-60` |
| [`writeBinaryDocument`](lib/backend/api/documents.ts.md#interface-writeBinaryDocument) | re-export | ×3 | ×3 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`A4_ASPECT`](lib/domain/canvasDocument.ts.md#interface-A4_ASPECT) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:5` |
| [`A4_WIDTH`](lib/domain/canvasDocument.ts.md#interface-A4_WIDTH) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:4` |
| [`ArchitectureElement`](lib/domain/architecture.ts.md#interface-ArchitectureElement) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/architecture.ts:6-15` |
| [`ArchitectureView`](lib/domain/architecture.ts.md#interface-ArchitectureView) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/architecture.ts:41-54` |
| [`AttachmentPatch`](lib/domain/canvasDocument.ts.md#interface-AttachmentPatch) | type | ×2 | ×3 | Fields a placed attachment window may change. | `src/frontend/lib/domain/canvasDocument.ts:61` |
| [`Brainstorm`](lib/domain/brainstorm.ts.md#interface-Brainstorm) | type | ×2 | ×6 | The factory's `brainstorm.get` answer with each log's items narrowed to their record's fields and its graph's tokens… | `src/frontend/lib/domain/brainstorm.ts:68-71` |
| [`BrainstormFields`](lib/domain/brainstorm.ts.md#interface-BrainstormFields) | interface | ×2 | ×3 | The fields per record, the factory's items narrowed to what the frontend reads. Refs are item ids; `from` (parent ids)… | `src/frontend/lib/domain/brainstorm.ts:31-47` |
| [`BrainstormGraphNode`](lib/domain/brainstorm.ts.md#interface-BrainstormGraphNode) | type | ×2 | ×44 |  | `src/frontend/lib/domain/brainstorm.ts:65` |
| [`BrainstormGraphTokens`](lib/domain/brainstorm.ts.md#interface-BrainstormGraphTokens) | type | ×2 | ×2 | A graph node's tokens; `cacheRead` and `cacheWrite` absent from an older factory (unknown). | `src/frontend/lib/domain/brainstorm.ts:64` |
| [`BrainstormIdea`](lib/domain/brainstorm.ts.md#interface-BrainstormIdea) | type | ×2 | ×5 |  | `src/frontend/lib/domain/brainstorm.ts:50` |
| [`BrainstormRecordName`](lib/factory-answers/answers.ts.md#interface-BrainstormRecordName) | type | ×2 | ×7 |  | `src/frontend/lib/factory-answers/answers.ts:325` |
| [`CanvasEndpoint`](lib/backend/api/canvases.ts.md#interface-CanvasEndpoint) | type | ×2 | ×5 | API path of one canvas's snapshot, `/mutations` and `/stream` routes: the owner's by key, or a share link's. | `src/frontend/lib/backend/api/canvases.ts:13` |
| [`CanvasEndpoint`](lib/backend/api/canvases.ts.md#interface-CanvasEndpoint) | re-export | ×2 | ×5 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`CanvasFrame`](lib/domain/canvasDocument.ts.md#interface-CanvasFrame) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:16-23` |
| [`ContextUsage`](lib/domain/threads.ts.md#interface-ContextUsage) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:103-106` |
| [`Cursor`](lib/domain/threads.ts.md#interface-Cursor) | type | ×2 | ×1 | Opaque resume point of an event stream: subscribing with it replays every event after it. | `src/frontend/lib/domain/threads.ts:16` |
| [`EditableRecordKind`](lib/domain/brainstorm.ts.md#interface-EditableRecordKind) | type | ×2 | ×4 | The records a card edits; plan notes are only shown. | `src/frontend/lib/domain/brainstorm.ts:21` |
| [`FALLBACK_ASPECT`](lib/domain/canvasDocument.ts.md#interface-FALLBACK_ASPECT) | constant | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:6` |
| [`FactoryListedTask`](lib/domain/factory.ts.md#interface-FactoryListedTask) | type | ×2 | ×10 | The part of a `tasks.list` task the Plans tab reads (parsed by `parseFactoryAnswer("tasks.list")`). | `src/frontend/lib/domain/factory.ts:211-218` |
| [`FactoryPlan`](lib/domain/factory.ts.md#interface-FactoryPlan) | type | ×2 | ×3 | `plans.get {plan: &lt;store>}`. | `src/frontend/lib/domain/factory.ts:404` |
| [`FactoryRoundTrigger`](lib/domain/factory.ts.md#interface-FactoryRoundTrigger) | type | ×2 | ×2 |  | `src/frontend/lib/domain/factory.ts:260` |
| [`FactoryTier`](lib/domain/factory.ts.md#interface-FactoryTier) | type | ×2 | ×11 |  | `src/frontend/lib/domain/factory.ts:118` |
| [`FactoryTimelineData`](lib/domain/factory.ts.md#interface-FactoryTimelineData) | interface | ×2 | ×5 | `data` of each timeline entry kind: the `factory-*` entry's data unchanged, the coder's and the user's text. | `src/frontend/lib/domain/factory.ts:282-317` |
| [`FactoryWaveDetail`](lib/domain/factory.ts.md#interface-FactoryWaveDetail) | interface | ×2 | ×2 | `waves.get` answers `{ wave: FactoryWaveDetail }`. | `src/frontend/lib/domain/factory.ts:396-401` |
| [`FactoryWaveList`](lib/domain/factory.ts.md#interface-FactoryWaveList) | type | ×2 | ×7 | `waves.list`; `brainstorm` is null outside a factory session. | `src/frontend/lib/domain/factory.ts:390` |
| [`FactoryWaveReview`](lib/domain/factory.ts.md#interface-FactoryWaveReview) | type | ×2 | ×5 | One review of a wave's whole diff; its model is `agent.model`. | `src/frontend/lib/domain/factory.ts:339` |
| [`GraphCommit`](lib/factory-answers/answers.ts.md#interface-GraphCommit) | type | ×2 | ×3 | A merged task's commit: git's short hash and its subject line. | `src/frontend/lib/factory-answers/answers.ts:335` |
| [`HarnessUsage`](lib/domain/threads.ts.md#interface-HarnessUsage) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:131-134` |
| [`KernelSpecInfo`](lib/domain/jupyter.ts.md#interface-KernelSpecInfo) | interface | ×2 | ×2 | One kernel environment the backend offers for a notebook, see `GET /api/jupyter/kernelspecs`. | `src/frontend/lib/domain/jupyter.ts:2-8` |
| [`KernelSpecs`](lib/domain/jupyter.ts.md#interface-KernelSpecs) | interface | ×2 | ×5 |  | `src/frontend/lib/domain/jupyter.ts:10-14` |
| [`MEMORY_TOOL_NAMES`](lib/domain/memoryTool.ts.md#interface-MEMORY_TOOL_NAMES) | constant | ×2 | ×2 | The memory tools' names; the backend expands the chat's `memory` toggle into these. | `src/frontend/lib/domain/memoryTool.ts:7` |
| [`MapAgentView`](lib/factory-answers/answers.ts.md#interface-MapAgentView) | interface | ×2 | ×2 | `note` only when the map cannot be read: then `parts` is empty. | `src/frontend/lib/factory-answers/answers.ts:768-776` |
| [`MapViewPart`](lib/factory-answers/answers.ts.md#interface-MapViewPart) | type | ×2 | ×5 | One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always… | `src/frontend/lib/factory-answers/answers.ts:766` |
| [`MapViewRole`](lib/factory-answers/answers.ts.md#interface-MapViewRole) | type | ×2 | ×4 |  | `src/frontend/lib/factory-answers/answers.ts:762` |
| [`MaybeKnown`](lib/domain/factory.ts.md#interface-MaybeKnown) | type | ×2 | ×4 | A cost, time or token count as the factory answers it: null or absent while unknown. | `src/frontend/lib/domain/factory.ts:461` |
| [`Model`](lib/domain/threads.ts.md#interface-Model) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:41-46` |
| [`NestedCanvasAttachment`](lib/domain/canvasDocument.ts.md#interface-NestedCanvasAttachment) | type | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:40-44` |
| [`OpenSecretRequest`](lib/domain/threads.ts.md#interface-OpenSecretRequest) | interface | ×2 | ×3 | A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the… | `src/frontend/lib/domain/threads.ts:300-306` |
| [`PI_MODEL_SOURCE`](lib/models.ts.md#interface-PI_MODEL_SOURCE) | constant | ×2 | ×2 | `source` of the catalog row holding every Pi gateway pick (backend `pi_models.SOURCE`). | `src/frontend/lib/models.ts:6` |
| [`PI_PROVIDER_LABEL`](lib/models.ts.md#interface-PI_PROVIDER_LABEL) | constant | ×2 | ×6 | Label of that row, one selector tab listing `&lt;pi-provider>/&lt;model>` (backend `pi_models.PROVIDER_LABEL`). | `src/frontend/lib/models.ts:8` |
| [`Pair`](lib/domain/pairs.ts.md#interface-Pair) | interface | ×2 | ×5 | One question and its answer. Messages alternate user, assistant, so a pair starts at an even message index. | `src/frontend/lib/domain/pairs.ts:4-11` |
| [`PiCatalog`](lib/domain/types.ts.md#interface-PiCatalog) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/types.ts:217-227` |
| [`PiFileScope`](lib/backend/api/pi.ts.md#interface-PiFileScope) | re-export | ×2 | ×4 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`PiFileScope`](lib/backend/api/pi.ts.md#interface-PiFileScope) | type | ×2 | ×4 | Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd). | `src/frontend/lib/backend/api/pi.ts:11` |
| [`PiView`](lib/domain/types.ts.md#interface-PiView) | type | ×2 | ×3 | What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null… | `src/frontend/lib/domain/types.ts:264-266` |
| [`Rect`](lib/domain/edgeRouting.ts.md#interface-Rect) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/edgeRouting.ts:16-19` |
| [`RoleSum`](lib/factory-answers/answers.ts.md#interface-RoleSum) | interface | ×2 | ×3 | Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and… | `src/frontend/lib/factory-answers/answers.ts:439-444` |
| [`TIERS`](lib/factory-answers/answers.ts.md#interface-TIERS) | constant | ×2 | ×2 | The model tiers a project names; `roles` say which role runs on which. | `src/frontend/lib/factory-answers/answers.ts:82` |
| [`TexProject`](lib/domain/latex.ts.md#interface-TexProject) | interface | ×2 | ×2 | The LaTeX project a file belongs to. | `src/frontend/lib/domain/latex.ts:27-31` |
| [`ThemeName`](lib/palette.ts.md#interface-ThemeName) | type | ×2 | ×2 |  | `src/frontend/lib/palette.ts:23` |
| [`ThreadCommand`](lib/domain/threads.ts.md#interface-ThreadCommand) | interface | ×2 | ×1 | A harness command (Pi `/compact`, extension commands). | `src/frontend/lib/domain/threads.ts:267-271` |
| [`ThreadListFilter`](lib/backend/api/threads.ts.md#interface-ThreadListFilter) | re-export | ×2 | ×7 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`ThreadListFilter`](lib/backend/api/threads.ts.md#interface-ThreadListFilter) | interface | ×2 | ×7 |  | `src/frontend/lib/backend/api/threads.ts:11-14` |
| [`ThreadSearchResult`](lib/domain/threads.ts.md#interface-ThreadSearchResult) | interface | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:261-264` |
| [`ThreadUsage`](lib/domain/threads.ts.md#interface-ThreadUsage) | interface | ×2 | ×3 | The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null when the harness reports none. | `src/frontend/lib/domain/threads.ts:116-122` |
| [`ToolName`](lib/domain/types.ts.md#interface-ToolName) | type | ×2 | ×11 | The tools this build can actually offer the model. | `src/frontend/lib/domain/types.ts:31` |
| [`TurnId`](lib/domain/threads.ts.md#interface-TurnId) | type | ×2 | ×6 |  | `src/frontend/lib/domain/threads.ts:12` |
| [`activeThemeName`](lib/palette.ts.md#interface-activeThemeName) | function | ×2 | ×2 |  | `src/frontend/lib/palette.ts:32-35` |
| [`addFileRoot`](lib/backend/api/fileroots.ts.md#interface-addFileRoot) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/fileroots.ts:23-25` |
| [`addFileRoot`](lib/backend/api/fileroots.ts.md#interface-addFileRoot) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`announceFileChange`](lib/backend/fileEvents.ts.md#interface-announceFileChange) | function | ×2 | ×2 | Tell every `onFileChange` listener that the file at `path` changed. The file watcher announces what it sees on disk,… | `src/frontend/lib/backend/fileEvents.ts:36-38` |
| [`announceFileRemoval`](lib/backend/fileEvents.ts.md#interface-announceFileRemoval) | function | ×2 | ×2 | Tell every `onFileRemoval` listener that this device deleted `path` (a file or a folder). Its own change events never… | `src/frontend/lib/backend/fileEvents.ts:57-59` |
| [`apiRoot`](lib/backend/urls.ts.md#interface-apiRoot) | function | ×2 | ×2 | What the backend's root-relative paths (`/api/assets/...`) resolve against: its origin, plus the prefix a proxy serves… | `src/frontend/lib/backend/urls.ts:27-29` |
| [`applyArchitectureOperations`](lib/backend/api/architecture.ts.md#interface-applyArchitectureOperations) | function | ×2 | ×3 | `file` is the editing window's source, where top-level elements drawn there are written; null for ops that name their… | `src/frontend/lib/backend/api/architecture.ts:18-20` |
| [`applyArchitectureOperations`](lib/backend/api/architecture.ts.md#interface-applyArchitectureOperations) | re-export | ×2 | ×3 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`architectureResource`](lib/backend/resources.ts.md#interface-architectureResource) | constant | ×2 | ×6 | A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives. | `src/frontend/lib/backend/resources.ts:99` |
| [`catalogOffering`](lib/models.ts.md#interface-catalogOffering) | function | ×2 | ×2 | `models` with only the entries whose gateway id is in `gatewayIds`, for a pick list of what a runtime offers. | `src/frontend/lib/models.ts:33-40` |
| [`createChatStream`](lib/backend/api/chat.ts.md#interface-createChatStream) | function | ×2 | ×2 | Tools and tool options are sent only when at least one tool is offered. | `src/frontend/lib/backend/api/chat.ts:9-28` |
| [`createChatStream`](lib/backend/api/chat.ts.md#interface-createChatStream) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`currentConnectionPool`](lib/backend/api/http.ts.md#interface-currentConnectionPool) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/http.ts:52-54` |
| [`currentConnectionPool`](lib/backend/api/http.ts.md#interface-currentConnectionPool) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/http.ts | `src/frontend/lib/backend/api/index.ts:2` |
| [`deleteThread`](lib/backend/api/threads.ts.md#interface-deleteThread) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`deleteThread`](lib/backend/api/threads.ts.md#interface-deleteThread) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:148-150` |
| [`fetchRootDiffFiles`](lib/backend/api/git.ts.md#interface-fetchRootDiffFiles) | function | ×2 | ×2 | Files of the git working tree at a mounted root that differ from HEAD. | `src/frontend/lib/backend/api/git.ts:31-33` |
| [`fetchRootDiffFiles`](lib/backend/api/git.ts.md#interface-fetchRootDiffFiles) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fetchThreadHistory`](lib/backend/api/threads.ts.md#interface-fetchThreadHistory) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadHistory`](lib/backend/api/threads.ts.md#interface-fetchThreadHistory) | function | ×2 | ×2 | An imported thread's history before the import, read from its original file (contract imported-threads). | `src/frontend/lib/backend/api/threads.ts:100-103` |
| [`fetchThreads`](lib/backend/api/threads.ts.md#interface-fetchThreads) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreads`](lib/backend/api/threads.ts.md#interface-fetchThreads) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:46-48` |
| [`fileRootsEnabledResource`](lib/backend/resources.ts.md#interface-fileRootsEnabledResource) | constant | ×2 | ×3 | Whether any file root is mounted. | `src/frontend/lib/backend/resources.ts:40` |
| [`formatKnown`](lib/domain/factory.ts.md#interface-formatKnown) | function | ×2 | ×4 | `format(value)`, or `UNKNOWN_MARK` for an unknown value. | `src/frontend/lib/domain/factory.ts:464-466` |
| [`fuzzyScore`](lib/fuzzy.ts.md#interface-fuzzyScore) | function | ×2 | ×2 | Subsequence fuzzy scorer shared by the file pickers. Returns `null` when the query is not a subsequence of the text;… | `src/frontend/lib/fuzzy.ts:9-29` |
| [`inkOutlinePath`](lib/drawing.ts.md#interface-inkOutlinePath) | function | ×2 | ×2 | SVG outline of a pen or highlighter stroke. | `src/frontend/lib/drawing.ts:64-66` |
| [`interruptThread`](lib/backend/api/threads.ts.md#interface-interruptThread) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`interruptThread`](lib/backend/api/threads.ts.md#interface-interruptThread) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:132-134` |
| [`isDiskPath`](lib/paths.ts.md#interface-isDiskPath) | constant | ×2 | ×4 | Disk paths are absolute, a stored key like `project/notes.md` is not and gets its change events from the sync feed. | `src/frontend/lib/paths.ts:61` |
| [`leaveConnectionPool`](lib/backend/api/http.ts.md#interface-leaveConnectionPool) | function | ×2 | ×2 | Send later requests over a fresh connection, once per stuck pool however many callers report it. | `src/frontend/lib/backend/api/http.ts:57-59` |
| [`leaveConnectionPool`](lib/backend/api/http.ts.md#interface-leaveConnectionPool) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/http.ts | `src/frontend/lib/backend/api/index.ts:2` |
| [`loadChatHistory`](lib/backend/api/chat.ts.md#interface-loadChatHistory) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/chat.ts:38-40` |
| [`loadChatHistory`](lib/backend/api/chat.ts.md#interface-loadChatHistory) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`modelsResource`](lib/backend/resources.ts.md#interface-modelsResource) | constant | ×2 | ×3 |  | `src/frontend/lib/backend/resources.ts:28` |
| [`notesResource`](lib/backend/resources.ts.md#interface-notesResource) | constant | ×2 | ×2 | Canvases and notes outside any project. | `src/frontend/lib/backend/resources.ts:73` |
| [`offsetToCamera`](lib/domain/viewport.ts.md#interface-offsetToCamera) | function | ×2 | ×4 | Inverse of `cameraToOffset` at a given scale. | `src/frontend/lib/domain/viewport.ts:25-31` |
| [`pairMessages`](lib/domain/pairs.ts.md#interface-pairMessages) | function | ×2 | ×2 | Pair user/assistant messages, padding a missing assistant reply with an empty one. | `src/frontend/lib/domain/pairs.ts:14-21` |
| [`parseCanvasDoc`](lib/domain/canvasDocument.ts.md#interface-parseCanvasDoc) | function | ×2 | ×2 | Parse and migrate a saved canvas, returning an empty document for invalid JSON or unknown versions. | `src/frontend/lib/domain/canvasDocument.ts:194-200` |
| [`parsePatch`](lib/diff.ts.md#interface-parsePatch) | function | ×2 | ×2 | Display lines of a unified patch with line numbers, every file's lines in order, file headers dropped. | `src/frontend/lib/diff.ts:70-72` |
| [`penPressure`](lib/drawing.ts.md#interface-penPressure) | function | ×2 | ×2 | Pen pressure of a pointer event, with a mid value for mice and pens that report none. | `src/frontend/lib/drawing.ts:83-85` |
| [`pinThread`](lib/backend/api/threads.ts.md#interface-pinThread) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`pinThread`](lib/backend/api/threads.ts.md#interface-pinThread) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:140-142` |
| [`pointInPolygon`](lib/drawing.ts.md#interface-pointInPolygon) | function | ×2 | ×2 | Ray-casting point-in-polygon test, used by the lasso selection tools. | `src/frontend/lib/drawing.ts:16-24` |
| [`prepareWorkbench`](lib/backend/api/workbench.ts.md#interface-prepareWorkbench) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`prepareWorkbench`](lib/backend/api/workbench.ts.md#interface-prepareWorkbench) | function | ×2 | ×2 | Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back. | `src/frontend/lib/backend/api/workbench.ts:16-18` |
| [`readMemory`](lib/backend/api/memory.ts.md#interface-readMemory) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/memory.ts | `src/frontend/lib/backend/api/index.ts:14` |
| [`readMemory`](lib/backend/api/memory.ts.md#interface-readMemory) | function | ×2 | ×2 | A memory's description and active facts, or a document's text when `path` ends in `.md`. | `src/frontend/lib/backend/api/memory.ts:12-14` |
| [`readStorageOrMemory`](lib/storage.ts.md#interface-readStorageOrMemory) | function | ×2 | ×2 | The value under `key`: the one this tab could not store, else the stored one. | `src/frontend/lib/storage.ts:47-49` |
| [`refreshProjectDocuments`](lib/backend/resources.ts.md#interface-refreshProjectDocuments) | function | ×2 | ×11 | Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it. | `src/frontend/lib/backend/resources.ts:108-110` |
| [`refreshRootTree`](lib/backend/resources.ts.md#interface-refreshRootTree) | function | ×2 | ×3 | Read the file mount tree again, after this device mounted, unmounted or changed files on disk. | `src/frontend/lib/backend/resources.ts:127-129` |
| [`removeDocument`](lib/backend/api/documents.ts.md#interface-removeDocument) | function | ×2 | ×2 | Delete `path` from project `slug`; resolves with the keys and absolute paths that are gone (a mounted file only… | `src/frontend/lib/backend/api/documents.ts:31-33` |
| [`removeDocument`](lib/backend/api/documents.ts.md#interface-removeDocument) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`renderPageToPng`](lib/canvasExport.ts.md#interface-renderPageToPng) | function | ×2 | ×2 | Page region as PNG bytes on white. Embeds are fetched images plus already-decoded canvas images. | `src/frontend/lib/canvasExport.ts:179-193` |
| [`resolveLocalFileHref`](lib/fileLinks.ts.md#interface-resolveLocalFileHref) | function | ×2 | ×2 | Absolute path a markdown link or inline code names, null for anything else (URLs, anchors, API paths). | `src/frontend/lib/fileLinks.ts:12-25` |
| [`resourceFamily`](lib/resource.ts.md#interface-resourceFamily) | function | ×2 | ×2 | One resource per key, created on first use, e.g. the reasoning levels of each model. | `src/frontend/lib/resource.ts:188-199` |
| [`rootTreeResource`](lib/backend/resources.ts.md#interface-rootTreeResource) | constant | ×2 | ×2 | The file mounts' tree, keyed by the worktree paths shown instead of their clones joined with newlines. | `src/frontend/lib/backend/resources.ts:90` |
| [`selectorIdOf`](lib/models.ts.md#interface-selectorIdOf) | function | ×2 | ×2 | The catalog's selector id for the gateway's `&lt;provider>/&lt;id>`, that id itself when no catalog entry names it. | `src/frontend/lib/models.ts:27-30` |
| [`serializeCanvasDoc`](lib/domain/canvasDocument.ts.md#interface-serializeCanvasDoc) | function | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:202-204` |
| [`shortPath`](lib/paths.ts.md#interface-shortPath) | function | ×2 | ×3 | `path` with a home directory shown as `~`. | `src/frontend/lib/paths.ts:14-16` |
| [`subscribeToChanges`](lib/backend/syncStream.ts.md#interface-subscribeToChanges) | function | ×2 | ×2 | Subscribe to this user's change feed, to other devices' changes only unless `ownDevice`. Returns an unsubscribe… | `src/frontend/lib/backend/syncStream.ts:118-126` |
| [`switchColors`](lib/themeTransition.ts.md#interface-switchColors) | function | ×2 | ×2 | Apply a color change through the theme bloom: the new palette reveals from the viewport center. | `src/frontend/lib/themeTransition.ts:29-35` |
| [`trackPointer`](lib/pointer.ts.md#interface-trackPointer) | function | ×2 | ×2 | Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the… | `src/frontend/lib/pointer.ts:2-18` |
| [`waveStageLabel`](lib/domain/factory.ts.md#interface-waveStageLabel) | function | ×2 | ×2 | A wave's stage as the board and a Pi tab show it: interrupted over the stage, a blocked wave's reason after it. | `src/frontend/lib/domain/factory.ts:428-431` |
| [`workbenchKindOf`](lib/domain/workbench.ts.md#interface-workbenchKindOf) | function | ×2 | ×6 | The workbench kind of the file at `path` by its extension: `.tex .bib .sty .cls` LaTeX, `.md` Markdown, else null. | `src/frontend/lib/domain/workbench.ts:11-16` |
| [`writeArchitectureSource`](lib/backend/api/architecture.ts.md#interface-writeArchitectureSource) | function | ×2 | ×2 | Replaces `path` with `content`; rejected unless the model then parses without errors. | `src/frontend/lib/backend/api/architecture.ts:23-25` |
| [`writeArchitectureSource`](lib/backend/api/architecture.ts.md#interface-writeArchitectureSource) | re-export | ×2 | ×2 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`writeStorageOrMemory`](lib/storage.ts.md#interface-writeStorageOrMemory) | function | ×2 | ×2 | Store `value` under `key` (null removes it); kept in memory for this tab when `localStorage` refuses it. | `src/frontend/lib/storage.ts:52-59` |
| [`AgentRow`](lib/factory-answers/answers.ts.md#interface-AgentRow) | interface | ×1 | ×4 | One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it. | `src/frontend/lib/factory-answers/answers.ts:630-646` |
| [`ArchitectureTreeEntry`](lib/domain/architecture.ts.md#interface-ArchitectureTreeEntry) | interface | ×1 | ×3 | How a source file is listed, from what it declares: a system declares one top-level element (`backend/backend.c4`), a… | `src/frontend/lib/domain/architecture.ts:70-76` |
| [`ArchitectureViewNode`](lib/domain/architecture.ts.md#interface-ArchitectureViewNode) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/architecture.ts:17-28` |
| [`AskAnswerChoice`](lib/domain/decisions.ts.md#interface-AskAnswerChoice) | type | ×1 | ×2 | Exactly one: an option's index, or the owner's own non-empty text. | `src/frontend/lib/domain/decisions.ts:56` |
| [`BRAINSTORM_DIFF_TYPE`](lib/domain/brainstorm.ts.md#interface-BRAINSTORM_DIFF_TYPE) | constant | ×1 | ×1 | The Pi custom message type of the diff the supervisor received at a turn. | `src/frontend/lib/domain/brainstorm.ts:79` |
| [`Bounds`](lib/drawing.ts.md#interface-Bounds) | interface | ×1 | ×2 |  | `src/frontend/lib/drawing.ts:99` |
| [`BrainstormPlan`](lib/domain/brainstorm.ts.md#interface-BrainstormPlan) | type | ×1 | ×4 |  | `src/frontend/lib/domain/brainstorm.ts:53` |
| [`BrainstormQuestion`](lib/domain/brainstorm.ts.md#interface-BrainstormQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:51` |
| [`BranchChild`](lib/domain/histories.ts.md#interface-BranchChild) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/histories.ts:15-18` |
| [`CANVAS_ASPECT`](lib/domain/canvasDocument.ts.md#interface-CANVAS_ASPECT) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:7` |
| [`CANVAS_COLLECTIONS`](lib/domain/canvasDocument.ts.md#interface-CANVAS_COLLECTIONS) | constant | ×1 | ×1 | The document's id-keyed entity arrays. Order is the order mutations are derived in. | `src/frontend/lib/domain/canvasDocument.ts:86` |
| [`COLLECTION_KIND`](lib/domain/canvasDocument.ts.md#interface-COLLECTION_KIND) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:99-104` |
| [`CONTEXT_PART_KINDS`](lib/factory-answers/answers.ts.md#interface-CONTEXT_PART_KINDS) | constant | ×1 | ×1 | Every kind of part in an agent's first context. | `src/frontend/lib/factory-answers/answers.ts:512` |
| [`CORNER_RADIUS`](lib/domain/edgeRouting.ts.md#interface-CORNER_RADIUS) | constant | ×1 | ×1 | Orthogonal connector, like a flowchart: leave each card perpendicular to its side. Facing sides give a Z whose middle… | `src/frontend/lib/domain/edgeRouting.ts:309` |
| [`CanvasAcceptedBatch`](lib/domain/canvasDocument.ts.md#interface-CanvasAcceptedBatch) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:115-119` |
| [`CanvasCollection`](lib/domain/canvasDocument.ts.md#interface-CanvasCollection) | type | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:87` |
| [`CanvasEmbedRect`](lib/canvasExport.ts.md#interface-CanvasEmbedRect) | interface | ×1 | ×1 | A rendered PDF page already lives in a same-origin canvas. Reuse that decoded bitmap for whiteboard screenshots instead… | `src/frontend/lib/canvasExport.ts:88-94` |
| [`CanvasMutation`](lib/domain/canvasDocument.ts.md#interface-CanvasMutation) | interface | ×1 | ×7 | One canvas change: upsert sets `value` on entity `id`, delete omits it. | `src/frontend/lib/domain/canvasDocument.ts:107-113` |
| [`CanvasText`](lib/domain/canvasDocument.ts.md#interface-CanvasText) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:63-72` |
| [`Capability`](lib/domain/threads.ts.md#interface-Capability) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:20-37` |
| [`ChangeEvent`](lib/backend/syncStream.ts.md#interface-ChangeEvent) | interface | ×1 | ×1 |  | `src/frontend/lib/backend/syncStream.ts:6-16` |
| [`ChatSearchHit`](lib/backend/api/chat.ts.md#interface-ChatSearchHit) | interface | ×1 | ×1 | A chat holding the query, with its matches (capped per chat by the backend). | `src/frontend/lib/backend/api/chat.ts:87-89` |
| [`ChatSearchHit`](lib/backend/api/chat.ts.md#interface-ChatSearchHit) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`ChatSearchMatch`](lib/backend/api/chat.ts.md#interface-ChatSearchMatch) | interface | ×1 | ×1 | One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text. | `src/frontend/lib/backend/api/chat.ts:79-84` |
| [`ChatSearchMatch`](lib/backend/api/chat.ts.md#interface-ChatSearchMatch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`ContextPartKind`](lib/factory-answers/answers.ts.md#interface-ContextPartKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:513` |
| [`DIFF_RECORDS`](lib/domain/brainstorm.ts.md#interface-DIFF_RECORDS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:84` |
| [`DecidedEntry`](lib/domain/decisions.ts.md#interface-DecidedEntry) | interface | ×1 | ×6 | A decision taken without the owner; `id` is `recorded:&lt;uuid>` or `factory:&lt;key>`. | `src/frontend/lib/domain/decisions.ts:66-76` |
| [`DialogRequest`](lib/domain/threads.ts.md#interface-DialogRequest) | type | ×1 | ×1 | `kind` input covers Pi's editor dialog too (`multiline`). | `src/frontend/lib/domain/threads.ts:144-154` |
| [`DirectoryListing`](lib/domain/files.ts.md#interface-DirectoryListing) | interface | ×1 | ×1 | Subdirectories of `path` on the backend host; `parent` is null at the filesystem root. | `src/frontend/lib/domain/files.ts:43-47` |
| [`EDITABLE_FIELDS`](lib/domain/brainstorm.ts.md#interface-EDITABLE_FIELDS) | constant | ×1 | ×3 | The one table of what a card edits: its title field and its text fields. | `src/frontend/lib/domain/brainstorm.ts:101-114` |
| [`EdgeAttachment`](lib/domain/edgeRouting.ts.md#interface-EdgeAttachment) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/edgeRouting.ts:201-204` |
| [`ErrorLog`](lib/factory-answers/answers.ts.md#interface-ErrorLog) | type | ×1 | ×3 | Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider`… | `src/frontend/lib/factory-answers/answers.ts:573-578` |
| [`FACTORY_REPO`](lib/domain/factory.ts.md#interface-FACTORY_REPO) | constant | ×1 | ×2 | The factory's own repository: `release.status` and `release.promote` compare and promote its master. | `src/frontend/lib/domain/factory.ts:68` |
| [`FACTORY_TIERS`](lib/domain/factory.ts.md#interface-FACTORY_TIERS) | constant | ×1 | ×5 |  | `src/frontend/lib/domain/factory.ts:122` |
| [`FactoryActions`](lib/domain/factory.ts.md#interface-FactoryActions) | interface | ×1 | ×4 | `GET /api/factory/actions`: the core's `ACTIONS`. | `src/frontend/lib/domain/factory.ts:63-65` |
| [`FactoryConfig`](lib/domain/factory.ts.md#interface-FactoryConfig) | interface | ×1 | ×2 | `config.get`: the repo's `factory.yaml`, or a draft of one with the files it was drawn from. | `src/frontend/lib/domain/factory.ts:155-160` |
| [`FactoryModelList`](lib/domain/factory.ts.md#interface-FactoryModelList) | interface | ×1 | ×2 | `models.get` and `models.set`: the user's factory models (`provider/model` ids), the only ones a task may use. | `src/frontend/lib/domain/factory.ts:109-111` |
| [`FactoryOrchestrator`](lib/domain/factory.ts.md#interface-FactoryOrchestrator) | type | ×1 | ×1 | A wave's orchestrator; `wave` (its wave's id) is its key. | `src/frontend/lib/domain/factory.ts:380` |
| [`FactoryParamSchema`](lib/domain/factory.ts.md#interface-FactoryParamSchema) | interface | ×1 | ×1 | A JSON schema of one parameter of an action, the keys the core uses. | `src/frontend/lib/domain/factory.ts:45-52` |
| [`FactoryPlanSpecification`](lib/domain/factory.ts.md#interface-FactoryPlanSpecification) | type | ×1 | ×1 | A specification of a plan with what it cost (dollars) and its waves' tags, oldest first. | `src/frontend/lib/domain/factory.ts:406` |
| [`FactoryPlanWave`](lib/domain/factory.ts.md#interface-FactoryPlanWave) | type | ×1 | ×3 | A declared wave of a plan; `cost` in dollars. | `src/frontend/lib/domain/factory.ts:408` |
| [`FactoryPreview`](lib/domain/factory.ts.md#interface-FactoryPreview) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:254-258` |
| [`FactoryReleaseStatus`](lib/domain/factory.ts.md#interface-FactoryReleaseStatus) | interface | ×1 | ×3 | `release.status`: the release the factory runs against its master, what runs, the last promotion. | `src/frontend/lib/domain/factory.ts:86-100` |
| [`FactoryRepoAdd`](lib/domain/factory.ts.md#interface-FactoryRepoAdd) | interface | ×1 | ×1 | `repos.add`: the repo it registered (the primary checkout of the path given) and every registered one. | `src/frontend/lib/domain/factory.ts:103-106` |
| [`FactoryRepoSettings`](lib/domain/factory.ts.md#interface-FactoryRepoSettings) | interface | ×1 | ×5 | `settings.get` and `settings.set`. | `src/frontend/lib/domain/factory.ts:148-152` |
| [`FactoryResolvedSettings`](lib/domain/factory.ts.md#interface-FactoryResolvedSettings) | interface | ×1 | ×2 | A repo's settings over the defaults, with `preview`, which only gigachad reads (the core's `ResolvedSettings`). | `src/frontend/lib/domain/factory.ts:133-137` |
| [`FactoryRoles`](lib/domain/factory.ts.md#interface-FactoryRoles) | type | ×1 | ×2 | The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default. | `src/frontend/lib/domain/factory.ts:130` |
| [`FactoryStoredSettings`](lib/domain/factory.ts.md#interface-FactoryStoredSettings) | type | ×1 | ×1 | What a repo's settings file holds: only the keys set (the core's `StoredSettings`). | `src/frontend/lib/domain/factory.ts:140-145` |
| [`FactoryTaskAction`](lib/domain/factory.ts.md#interface-FactoryTaskAction) | type | ×1 | ×1 | The task actions the core would accept for a task now, as `FactoryTask.actions` lists them. | `src/frontend/lib/domain/factory.ts:42` |
| [`FactoryTaskCommand`](lib/domain/factory.ts.md#interface-FactoryTaskCommand) | type | ×1 | ×3 | Transitions the core takes with the task id alone (`tasks.&lt;command>`). | `src/frontend/lib/domain/factory.ts:239` |
| [`FactoryTaskDiff`](lib/domain/factory.ts.md#interface-FactoryTaskDiff) | interface | ×1 | ×2 | The backend's diff of the task's code (its branch, or its worktree while that still holds the branch) against where it… | `src/frontend/lib/domain/factory.ts:242-246` |
| [`FactoryTaskOverrides`](lib/domain/factory.ts.md#interface-FactoryTaskOverrides) | type | ×1 | ×2 | Settings over the repo's stored ones for one new task. | `src/frontend/lib/domain/factory.ts:226` |
| [`FactoryTaskRemoval`](lib/domain/factory.ts.md#interface-FactoryTaskRemoval) | interface | ×1 | ×1 | `tasks.remove`: the removed id and, under `force`, what work it dropped. | `src/frontend/lib/domain/factory.ts:249-252` |
| [`FactoryTaskStart`](lib/domain/factory.ts.md#interface-FactoryTaskStart) | interface | ×1 | ×2 | The params of `tasks.start`. | `src/frontend/lib/domain/factory.ts:229-236` |
| [`FactoryTaskState`](lib/domain/factory.ts.md#interface-FactoryTaskState) | type | ×1 | ×2 |  | `src/frontend/lib/domain/factory.ts:162` |
| [`FactoryTierModels`](lib/domain/factory.ts.md#interface-FactoryTierModels) | type | ×1 | ×2 | The model (`provider/model`) of each tier. | `src/frontend/lib/domain/factory.ts:125` |
| [`FactoryTimeline`](lib/domain/factory.ts.md#interface-FactoryTimeline) | interface | ×1 | ×1 | `tasks.timeline`: the entries after `since`, `next` the cursor for the following read. | `src/frontend/lib/domain/factory.ts:327-330` |
| [`FactoryTree`](lib/domain/factory.ts.md#interface-FactoryTree) | type | ×1 | ×1 | The factory tree, grouped by the factory. | `src/frontend/lib/domain/factory.ts:365` |
| [`FactoryWaveMessage`](lib/domain/factory.ts.md#interface-FactoryWaveMessage) | interface | ×1 | ×1 | `waves.message {id: &lt;wave id>, text}`: `question` is the orchestrator's open question it answers, null when none was… | `src/frontend/lib/domain/factory.ts:411-414` |
| [`FactoryWaveStage`](lib/domain/factory.ts.md#interface-FactoryWaveStage) | type | ×1 | ×1 | Where a wave is: a rejected wave is `blocked` with reason `rejected`. | `src/frontend/lib/domain/factory.ts:333` |
| [`FileKind`](lib/paths.ts.md#interface-FileKind) | type | ×1 | ×1 |  | `src/frontend/lib/paths.ts:37` |
| [`FileMove`](lib/backend/fileEvents.ts.md#interface-FileMove) | interface | ×1 | ×1 | A file that changed its path: `from` and `to` are absolute paths. | `src/frontend/lib/backend/fileEvents.ts:6-9` |
| [`FiveNumbers`](lib/factory-answers/answers.ts.md#interface-FiveNumbers) | type | ×1 | ×1 | Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default). | `src/frontend/lib/factory-answers/answers.ts:493` |
| [`GateKind`](lib/factory-answers/answers.ts.md#interface-GateKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:515` |
| [`GateTime`](lib/factory-answers/answers.ts.md#interface-GateTime) | type | ×1 | ×1 | Summed over gate facts; parallel gates overlap, so not part of the partition. | `src/frontend/lib/factory-answers/answers.ts:538` |
| [`GraphNodeKind`](lib/factory-answers/answers.ts.md#interface-GraphNodeKind) | type | ×1 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:328` |
| [`GraphSpan`](lib/factory-answers/answers.ts.md#interface-GraphSpan) | type | ×1 | ×2 | ISO times; `end` null while it runs or does not rest, never earlier than `start`. | `src/frontend/lib/factory-answers/answers.ts:333` |
| [`ImageRef`](lib/domain/threads.ts.md#interface-ImageRef) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:88-91` |
| [`ImportableSession`](lib/domain/threads.ts.md#interface-ImportableSession) | interface | ×1 | ×3 | An interactive Pi or OMP session file not imported yet (contract pi-tab-threads); `importSession` makes it a thread. | `src/frontend/lib/domain/threads.ts:250-259` |
| [`ImportedFrom`](lib/domain/threads.ts.md#interface-ImportedFrom) | interface | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:241-247` |
| [`InsightLane`](lib/factory-answers/answers.ts.md#interface-InsightLane) | type | ×1 | ×6 | One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown. | `src/frontend/lib/factory-answers/answers.ts:589` |
| [`InsightOutlier`](lib/factory-answers/answers.ts.md#interface-InsightOutlier) | type | ×1 | ×4 | An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `&lt;type>:&lt;id>`… | `src/frontend/lib/factory-answers/answers.ts:497` |
| [`Insights`](lib/factory-answers/answers.ts.md#interface-Insights) | interface | ×1 | ×4 | The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave,… | `src/frontend/lib/factory-answers/answers.ts:593-622` |
| [`KIND_COLLECTION`](lib/domain/canvasDocument.ts.md#interface-KIND_COLLECTION) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:92-97` |
| [`KanbanColumnId`](lib/domain/projects.ts.md#interface-KanbanColumnId) | type | ×1 | ×11 |  | `src/frontend/lib/domain/projects.ts:12` |
| [`LOCAL_BACKEND_API_BASE`](lib/backend/config.ts.md#interface-LOCAL_BACKEND_API_BASE) | constant | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:12` |
| [`LOOPBACK_HOSTNAMES`](lib/backend/config.ts.md#interface-LOOPBACK_HOSTNAMES) | constant | ×1 | ×1 | Page hostnames on which the browser talks to the local dev backend directly. | `src/frontend/lib/backend/config.ts:11` |
| [`LatexBuild`](lib/domain/latex.ts.md#interface-LatexBuild) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/latex.ts:11-18` |
| [`LatexIssue`](lib/domain/latex.ts.md#interface-LatexIssue) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/latex.ts:3-9` |
| [`LatexPrimitive`](lib/domain/latex.ts.md#interface-LatexPrimitive) | interface | ×1 | ×4 | One slide primitive of a template set: `id` is `&lt;group>/&lt;name>`, `group_label` the group's heading, `summary` a… | `src/frontend/lib/domain/latex.ts:67-76` |
| [`LatexTemplates`](lib/domain/latex.ts.md#interface-LatexTemplates) | interface | ×1 | ×2 | The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty. | `src/frontend/lib/domain/latex.ts:79-82` |
| [`LearnDeleteMode`](lib/backend/api/learn.ts.md#interface-LearnDeleteMode) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`LearnDeleteMode`](lib/backend/api/learn.ts.md#interface-LearnDeleteMode) | type | ×1 | ×2 | How a learn session is deleted: its Knowledge stays in the graph, or (LearnHarness's "Also remove its graph traces")… | `src/frontend/lib/backend/api/learn.ts:22` |
| [`LegacySessionItems`](lib/backend/api/threads.ts.md#interface-LegacySessionItems) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`LegacySessionItems`](lib/backend/api/threads.ts.md#interface-LegacySessionItems) | interface | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:69-73` |
| [`MEMORY_MCP_PREFIX`](lib/domain/memoryTool.ts.md#interface-MEMORY_MCP_PREFIX) | constant | ×1 | ×1 | How Pi names the memory MCP server's tools: `mcp__&lt;server>__&lt;tool>`. | `src/frontend/lib/domain/memoryTool.ts:10` |
| [`MemoryListing`](lib/domain/memory.ts.md#interface-MemoryListing) | interface | ×1 | ×1 | One level of a root or memory_store: `memory_stores` are root-relative, everything else memory_store-relative. | `src/frontend/lib/domain/memory.ts:20-25` |
| [`MemoryOp`](lib/domain/memory.ts.md#interface-MemoryOp) | type | ×1 | ×1 | One write of a batch. `update` replaces a fact under a new id, `retire` hides it, `describe` sets a memory's… | `src/frontend/lib/domain/memory.ts:40-45` |
| [`MemoryOpLine`](lib/domain/memoryTool.ts.md#interface-MemoryOpLine) | interface | ×1 | ×1 | One op of an `apply_memory_ops` call: `marker` (`+`, `~`, `−`, `write_doc`, `describe`), `ref` the id or path it names. | `src/frontend/lib/domain/memoryTool.ts:15-19` |
| [`MemoryOpResult`](lib/domain/memory.ts.md#interface-MemoryOpResult) | type | ×1 | ×1 | Outcome of one op, in batch order; `id` is the new fact's id for add and update. | `src/frontend/lib/domain/memory.ts:48-50` |
| [`MemoryRead`](lib/domain/memory.ts.md#interface-MemoryRead) | type | ×1 | ×1 |  | `src/frontend/lib/domain/memory.ts:35-37` |
| [`NewThread`](lib/backend/api/threads.ts.md#interface-NewThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`NewThread`](lib/backend/api/threads.ts.md#interface-NewThread) | interface | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:16-22` |
| [`OpenedWorkbenchChat`](lib/backend/api/workbench.ts.md#interface-OpenedWorkbenchChat) | re-export | ×1 | ×4 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`OpenedWorkbenchChat`](lib/backend/api/workbench.ts.md#interface-OpenedWorkbenchChat) | interface | ×1 | ×4 | An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute… | `src/frontend/lib/backend/api/workbench.ts:52-61` |
| [`OrchestrationOverhead`](lib/factory-answers/answers.ts.md#interface-OrchestrationOverhead) | type | ×1 | ×2 | Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to… | `src/frontend/lib/factory-answers/answers.ts:556-559` |
| [`Overrule`](lib/domain/decisions.ts.md#interface-Overrule) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/decisions.ts:58-63` |
| [`PI_LITELLM_ID`](lib/models.ts.md#interface-PI_LITELLM_ID) | constant | ×1 | ×1 | Stored selector prefix of Pi gateway models, kept from before Pi: `litellm_proxy/&lt;pi-provider>/&lt;id>`. | `src/frontend/lib/models.ts:4` |
| [`ParallelismInsight`](lib/factory-answers/answers.ts.md#interface-ParallelismInsight) | type | ×1 | ×2 |  | `src/frontend/lib/factory-answers/answers.ts:563` |
| [`PathTreeNode`](lib/pathTree.ts.md#interface-PathTreeNode) | interface | ×1 | ×3 |  | `src/frontend/lib/pathTree.ts:9-16` |
| [`PreparedWorkbench`](lib/backend/api/workbench.ts.md#interface-PreparedWorkbench) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`PreparedWorkbench`](lib/backend/api/workbench.ts.md#interface-PreparedWorkbench) | interface | ×1 | ×2 | What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives… | `src/frontend/lib/backend/api/workbench.ts:11-13` |
| [`ProjectData`](lib/domain/projects.ts.md#interface-ProjectData) | interface | ×1 | ×7 |  | `src/frontend/lib/domain/projects.ts:21-26` |
| [`PromptMeta`](lib/domain/types.ts.md#interface-PromptMeta) | interface | ×1 | ×4 |  | `src/frontend/lib/domain/types.ts:257` |
| [`ProviderEventKind`](lib/factory-answers/answers.ts.md#interface-ProviderEventKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:517` |
| [`ProviderUsageReport`](lib/domain/types.ts.md#interface-ProviderUsageReport) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:248-255` |
| [`REASONING_LEVELS`](lib/backend/config.ts.md#interface-REASONING_LEVELS) | constant | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:40` |
| [`RUNTIME_PARTS`](lib/factory-answers/answers.ts.md#interface-RUNTIME_PARTS) | constant | ×1 | ×1 | A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`. | `src/frontend/lib/factory-answers/answers.ts:535` |
| [`RenamedDocument`](lib/backend/api/documents.ts.md#interface-RenamedDocument) | type | ×1 | ×1 | The renamed document, and the absolute paths of other files the rename rewrote to follow it (references to it). | `src/frontend/lib/backend/api/documents.ts:45` |
| [`RenamedDocument`](lib/backend/api/documents.ts.md#interface-RenamedDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`ResourceFamily`](lib/resource.ts.md#interface-ResourceFamily) | interface | ×1 | ×2 | One resource per key, created on first use, and the members created so far. | `src/frontend/lib/resource.ts:181-185` |
| [`RoleContext`](lib/factory-answers/answers.ts.md#interface-RoleContext) | type | ×1 | ×3 | Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no… | `src/frontend/lib/factory-answers/answers.ts:527-532` |
| [`RoleInsight`](lib/factory-answers/answers.ts.md#interface-RoleInsight) | interface | ×1 | ×2 | One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a… | `src/frontend/lib/factory-answers/answers.ts:499-510` |
| [`RoleWaiting`](lib/factory-answers/answers.ts.md#interface-RoleWaiting) | type | ×1 | ×3 | waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first. | `src/frontend/lib/factory-answers/answers.ts:569` |
| [`RootFile`](lib/domain/files.ts.md#interface-RootFile) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/files.ts:3-6` |
| [`RuntimeBreakdown`](lib/factory-answers/answers.ts.md#interface-RuntimeBreakdown) | type | ×1 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:539-545` |
| [`SERVER_ORIGIN_STORAGE_KEY`](lib/platform/desktop.ts.md#interface-SERVER_ORIGIN_STORAGE_KEY) | constant | ×1 | ×1 |  | `src/frontend/lib/platform/desktop.ts:20` |
| [`STORAGE_KEY_GLASS`](lib/backend/config.ts.md#interface-STORAGE_KEY_GLASS) | constant | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:43` |
| [`STORAGE_KEY_NEOVIM`](lib/backend/config.ts.md#interface-STORAGE_KEY_NEOVIM) | constant | ×1 | ×2 |  | `src/frontend/lib/backend/config.ts:44` |
| [`STORAGE_KEY_THEME`](lib/backend/config.ts.md#interface-STORAGE_KEY_THEME) | constant | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:42` |
| [`STROKE_OPTIONS`](lib/drawing.ts.md#interface-STROKE_OPTIONS) | constant | ×1 | ×1 |  | `src/frontend/lib/drawing.ts:26-31` |
| [`SandboxOutputRecord`](lib/domain/types.ts.md#interface-SandboxOutputRecord) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:126-131` |
| [`SandboxToolResultRecord`](lib/domain/types.ts.md#interface-SandboxToolResultRecord) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:133-138` |
| [`SecretRequest`](lib/domain/threads.ts.md#interface-SecretRequest) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:136-141` |
| [`SessionFigures`](lib/factory-answers/answers.ts.md#interface-SessionFigures) | interface | ×1 | ×1 | What an agent's session files give, summed over its sessions. | `src/frontend/lib/factory-answers/answers.ts:366-382` |
| [`ShareAccess`](lib/backend/api/shareLinks.ts.md#interface-ShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`ShareAccess`](lib/backend/api/shareLinks.ts.md#interface-ShareAccess) | type | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:7` |
| [`ShareTarget`](lib/backend/api/shareLinks.ts.md#interface-ShareTarget) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`ShareTarget`](lib/backend/api/shareLinks.ts.md#interface-ShareTarget) | interface | ×1 | ×2 | One shareable resource of the owner: a document key or an asset path. | `src/frontend/lib/backend/api/shareLinks.ts:10-13` |
| [`SharedResource`](lib/backend/api/shareLinks.ts.md#interface-SharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`SharedResource`](lib/backend/api/shareLinks.ts.md#interface-SharedResource) | interface | ×1 | ×1 | What a link opens and how. Only the resource's name is shown, never the owner's key. | `src/frontend/lib/backend/api/shareLinks.ts:16-19` |
| [`SpecificationOutcome`](lib/factory-answers/answers.ts.md#interface-SpecificationOutcome) | type | ×1 | ×7 | A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null… | `src/frontend/lib/factory-answers/answers.ts:581-587` |
| [`StoredImage`](lib/domain/latex.ts.md#interface-StoredImage) | interface | ×1 | ×1 | A pasted image stored on disk: its absolute `path`, its `placeholder_path` (image folder and file name) relative to the… | `src/frontend/lib/domain/latex.ts:53-58` |
| [`TEXT_DEFAULT_HEIGHT`](lib/domain/canvasDocument.ts.md#interface-TEXT_DEFAULT_HEIGHT) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:9` |
| [`TEXT_DEFAULT_WIDTH`](lib/domain/canvasDocument.ts.md#interface-TEXT_DEFAULT_WIDTH) | constant | ×1 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:8` |
| [`ThinkingLevel`](lib/domain/threads.ts.md#interface-ThinkingLevel) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:39` |
| [`ThreadClientFrame`](lib/domain/threads.ts.md#interface-ThreadClientFrame) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:282-284` |
| [`ThreadServerFrame`](lib/domain/threads.ts.md#interface-ThreadServerFrame) | type | ×1 | ×2 |  | `src/frontend/lib/domain/threads.ts:286-297` |
| [`ToolFailures`](lib/factory-answers/answers.ts.md#interface-ToolFailures) | type | ×1 | ×2 | Failed calls of a tool, from the tool-failure logs. | `src/frontend/lib/factory-answers/answers.ts:566` |
| [`ToolInputShare`](lib/factory-answers/answers.ts.md#interface-ToolInputShare) | type | ×1 | ×2 | Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first. | `src/frontend/lib/factory-answers/answers.ts:553` |
| [`ToolResult`](lib/domain/threads.ts.md#interface-ToolResult) | interface | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:183-187` |
| [`ToolSource`](lib/domain/types.ts.md#interface-ToolSource) | interface | ×1 | ×1 | A cited source as it reaches the browser: the backend strips the model-only evidence `content` from every source before… | `src/frontend/lib/domain/types.ts:39-43` |
| [`TranscriptItem`](lib/domain/threads.ts.md#interface-TranscriptItem) | type | ×1 | ×3 |  | `src/frontend/lib/domain/threads.ts:93-101` |
| [`TrendPoint`](lib/factory-answers/answers.ts.md#interface-TrendPoint) | type | ×1 | ×2 | One landed plan's waves in scope, per done task; every per-task figure is null at 0 done tasks. | `src/frontend/lib/factory-answers/answers.ts:591` |
| [`UsageMeter`](lib/domain/threads.ts.md#interface-UsageMeter) | interface | ×1 | ×0 | One quota meter of a harness; `resetsAt` is an ISO time. | `src/frontend/lib/domain/threads.ts:125-129` |
| [`ViewportSize`](lib/domain/viewport.ts.md#interface-ViewportSize) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/viewport.ts:3-6` |
| [`WaveTable`](lib/factory-answers/answers.ts.md#interface-WaveTable) | interface | ×1 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:454-466` |
| [`WaveTableRow`](lib/factory-answers/answers.ts.md#interface-WaveTableRow) | interface | ×1 | ×5 | One agent of a wave. | `src/frontend/lib/factory-answers/answers.ts:417-437` |
| [`Worktree`](lib/domain/files.ts.md#interface-Worktree) | interface | ×1 | ×4 |  | `src/frontend/lib/domain/files.ts:49-56` |
| [`ZoomAnchor`](lib/domain/viewport.ts.md#interface-ZoomAnchor) | type | ×1 | ×1 |  | `src/frontend/lib/domain/viewport.ts:14` |
| [`abbreviatePath`](lib/paths.ts.md#interface-abbreviatePath) | function | ×1 | ×2 | `path` cut to `&lt;root>&lt;first dir>/.../&lt;last dir>`, e.g. `~/git/.../feat`; paths with fewer than three dirs stay whole. | `src/frontend/lib/paths.ts:19-23` |
| [`addDocument`](lib/backend/api/documents.ts.md#interface-addDocument) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:26-28` |
| [`addDocument`](lib/backend/api/documents.ts.md#interface-addDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`addProjectCard`](lib/backend/api/projects.ts.md#interface-addProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`addProjectCard`](lib/backend/api/projects.ts.md#interface-addProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:35-37` |
| [`addRootFilesToProject`](lib/backend/api/documents.ts.md#interface-addRootFilesToProject) | function | ×1 | ×1 | Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders… | `src/frontend/lib/backend/api/documents.ts:10-12` |
| [`addRootFilesToProject`](lib/backend/api/documents.ts.md#interface-addRootFilesToProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`afterColorReveal`](lib/themeTransition.ts.md#interface-afterColorReveal) | function | ×1 | ×1 | Run `callback` once the running color switch shows its reveal, at once without one. Returns the cancel. | `src/frontend/lib/themeTransition.ts:10-21` |
| [`allDocumentsResource`](lib/backend/resources.ts.md#interface-allDocumentsResource) | constant | ×1 | ×1 | Every document any project references, the document picker's global list. | `src/frontend/lib/backend/resources.ts:87` |
| [`announceFileClosed`](lib/backend/fileEvents.ts.md#interface-announceFileClosed) | function | ×1 | ×1 | Tell every `onFileClosed` listener that no tab shows the file at `path` any more. | `src/frontend/lib/backend/fileEvents.ts:74-76` |
| [`announceFileMove`](lib/backend/fileEvents.ts.md#interface-announceFileMove) | function | ×1 | ×1 | Tell every `onFileMove` listener that this device renamed a file, before any tab follows the new path. | `src/frontend/lib/backend/fileEvents.ts:19-21` |
| [`answerAsk`](lib/backend/api/decisions.ts.md#interface-answerAsk) | function | ×1 | ×1 | Stores the answer, then delivers it; the returned ask's `delivery` says whether it reached the asker. 409 once answered. | `src/frontend/lib/backend/api/decisions.ts:23-25` |
| [`answerAsk`](lib/backend/api/decisions.ts.md#interface-answerAsk) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`answerThreadDialog`](lib/backend/api/threads.ts.md#interface-answerThreadDialog) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`answerThreadDialog`](lib/backend/api/threads.ts.md#interface-answerThreadDialog) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:160-162` |
| [`answerThreadSecret`](lib/backend/api/threads.ts.md#interface-answerThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`answerThreadSecret`](lib/backend/api/threads.ts.md#interface-answerThreadSecret) | function | ×1 | ×1 | Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer… | `src/frontend/lib/backend/api/threads.ts:210-214` |
| [`apiWsUrl`](lib/backend/urls.ts.md#interface-apiWsUrl) | function | ×1 | ×1 | WebSocket URL of the backend route at `path` (with its leading slash): the backend base URL with its scheme switched to… | `src/frontend/lib/backend/urls.ts:70-72` |
| [`applyChatStreamEvent`](lib/backend/streaming.ts.md#interface-applyChatStreamEvent) | function | ×1 | ×2 | Mutates `msg` in place; the chat store publishes the copy. | `src/frontend/lib/backend/streaming.ts:69-87` |
| [`applyMemoryOps`](lib/backend/api/memory.ts.md#interface-applyMemoryOps) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/memory.ts | `src/frontend/lib/backend/api/index.ts:14` |
| [`applyMemoryOps`](lib/backend/api/memory.ts.md#interface-applyMemoryOps) | function | ×1 | ×1 | Apply `ops` in order; a failing op is reported in its result and the others still apply. | `src/frontend/lib/backend/api/memory.ts:17-20` |
| [`arrowHeadPath`](lib/domain/edgeRouting.ts.md#interface-arrowHeadPath) | function | ×1 | ×3 | Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side. | `src/frontend/lib/domain/edgeRouting.ts:297-304` |
| [`assignLearnSession`](lib/backend/api/learn.ts.md#interface-assignLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`assignLearnSession`](lib/backend/api/learn.ts.md#interface-assignLearnSession) | function | ×1 | ×1 | Group a learn session under `projectSlug` (out of any other project), or under none. | `src/frontend/lib/backend/api/learn.ts:12-14` |
| [`attachmentName`](lib/domain/canvasAttachments.ts.md#interface-attachmentName) | function | ×1 | ×1 | Title shown on an attachment window; `shownName` is the display name its project gives the file, if any. | `src/frontend/lib/domain/canvasAttachments.ts:29-32` |
| [`backendConfigResource`](lib/backend/resources.ts.md#interface-backendConfigResource) | constant | ×1 | ×1 | The backend's config for this login: default models, host access, Neovim, LearnHarness, the animated background. | `src/frontend/lib/backend/resources.ts:26` |
| [`bendPoint`](lib/domain/edgeRouting.ts.md#interface-bendPoint) | constant | ×1 | ×1 | Where a connection with this bend passes: off the midpoint between the card centres, along the normal of the line… | `src/frontend/lib/domain/edgeRouting.ts:187` |
| [`bendThrough`](lib/domain/edgeRouting.ts.md#interface-bendThrough) | constant | ×1 | ×1 | The bend that makes a connection pass `point`'s projection onto the normal: the inverse of `bendPoint`. | `src/frontend/lib/domain/edgeRouting.ts:190` |
| [`browseDirectories`](lib/backend/api/fileroots.ts.md#interface-browseDirectories) | function | ×1 | ×1 | List a backend directory for picking a workspace; `~` is the backend user's home. | `src/frontend/lib/backend/api/fileroots.ts:37-39` |
| [`browseDirectories`](lib/backend/api/fileroots.ts.md#interface-browseDirectories) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`buildHistoryFile`](lib/domain/historyFile.ts.md#interface-buildHistoryFile) | function | ×1 | ×1 | Inverse of `parseHistoryFile`. | `src/frontend/lib/domain/historyFile.ts:11-13` |
| [`buildLatex`](lib/backend/api/latex.ts.md#interface-buildLatex) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`buildLatex`](lib/backend/api/latex.ts.md#interface-buildLatex) | function | ×1 | ×1 | Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError… | `src/frontend/lib/backend/api/latex.ts:7-9` |
| [`buildPathTree`](lib/pathTree.ts.md#interface-buildPathTree) | function | ×1 | ×1 | `paths` are file paths split on "/". Each file lands in its parent directory node. Returns the collapsed root. | `src/frontend/lib/pathTree.ts:39-59` |
| [`cameraToOffset`](lib/domain/viewport.ts.md#interface-cameraToOffset) | function | ×1 | ×3 | Screen offset of the world origin for a camera centered on `centerX/centerY`. | `src/frontend/lib/domain/viewport.ts:17-22` |
| [`cascadeDelete`](lib/backend/api/chat.ts.md#interface-cascadeDelete) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:66-68` |
| [`cascadeDelete`](lib/backend/api/chat.ts.md#interface-cascadeDelete) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`centre`](lib/domain/edgeRouting.ts.md#interface-centre) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/edgeRouting.ts:172` |
| [`chatFileUrl`](lib/backend/urls.ts.md#interface-chatFileUrl) | function | ×1 | ×1 |  | `src/frontend/lib/backend/urls.ts:47-49` |
| [`chooseTexRoot`](lib/backend/api/latex.ts.md#interface-chooseTexRoot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`chooseTexRoot`](lib/backend/api/latex.ts.md#interface-chooseTexRoot) | function | ×1 | ×1 | Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project. | `src/frontend/lib/backend/api/latex.ts:32-34` |
| [`cloneFileRoot`](lib/backend/api/fileroots.ts.md#interface-cloneFileRoot) | function | ×1 | ×1 | Clone an https or ssh git link into `~/git/&lt;repository>` on the backend host and mount it. | `src/frontend/lib/backend/api/fileroots.ts:28-30` |
| [`cloneFileRoot`](lib/backend/api/fileroots.ts.md#interface-cloneFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`createArchitectureSource`](lib/backend/api/architecture.ts.md#interface-createArchitectureSource) | function | ×1 | ×1 | Adds a source file exactly as named, empty: for writing `.c4` by hand. | `src/frontend/lib/backend/api/architecture.ts:28-30` |
| [`createArchitectureSource`](lib/backend/api/architecture.ts.md#interface-createArchitectureSource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`createBranch`](lib/backend/api/chat.ts.md#interface-createBranch) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:58-60` |
| [`createBranch`](lib/backend/api/chat.ts.md#interface-createBranch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`createOCRStream`](lib/backend/api/system.ts.md#interface-createOCRStream) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`createOCRStream`](lib/backend/api/system.ts.md#interface-createOCRStream) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/system.ts:21-26` |
| [`createProject`](lib/backend/api/projects.ts.md#interface-createProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`createProject`](lib/backend/api/projects.ts.md#interface-createProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:19-21` |
| [`createShare`](lib/backend/api/shareLinks.ts.md#interface-createShare) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`createShare`](lib/backend/api/shareLinks.ts.md#interface-createShare) | function | ×1 | ×1 | Issue the target's link secret, replacing any previous link. The backend never shows it again. | `src/frontend/lib/backend/api/shareLinks.ts:30-32` |
| [`createTexProjectFile`](lib/backend/api/latex.ts.md#interface-createTexProjectFile) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`createTexProjectFile`](lib/backend/api/latex.ts.md#interface-createTexProjectFile) | function | ×1 | ×1 | Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path. | `src/frontend/lib/backend/api/latex.ts:37-39` |
| [`createTokenPacer`](lib/backend/tokenPacer.ts.md#interface-createTokenPacer) | function | ×1 | ×1 |  | `src/frontend/lib/backend/tokenPacer.ts:56-138` |
| [`createWorkbenchDocument`](lib/backend/api/workbench.ts.md#interface-createWorkbenchDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`createWorkbenchDocument`](lib/backend/api/workbench.ts.md#interface-createWorkbenchDocument) | function | ×1 | ×1 | Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path. | `src/frontend/lib/backend/api/workbench.ts:25-27` |
| [`createWorktree`](lib/backend/api/git.ts.md#interface-createWorktree) | function | ×1 | ×1 | Pull `base`, then branch worktree `name` off it, returns the new worktree's path. | `src/frontend/lib/backend/api/git.ts:11-13` |
| [`createWorktree`](lib/backend/api/git.ts.md#interface-createWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`declineThreadSecret`](lib/backend/api/threads.ts.md#interface-declineThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`declineThreadSecret`](lib/backend/api/threads.ts.md#interface-declineThreadSecret) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:216-218` |
| [`decodeChatStreamEvent`](lib/backend/streaming.ts.md#interface-decodeChatStreamEvent) | function | ×1 | ×1 | Malformed JSON throws: the stream loop's catch treats it as a failed turn, not a skipped event. | `src/frontend/lib/backend/streaming.ts:16-35` |
| [`deleteArchitectureSources`](lib/backend/api/architecture.ts.md#interface-deleteArchitectureSources) | function | ×1 | ×1 | Deletes the files together, rejected while the remaining files still use what they declare. | `src/frontend/lib/backend/api/architecture.ts:33-35` |
| [`deleteArchitectureSources`](lib/backend/api/architecture.ts.md#interface-deleteArchitectureSources) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/architecture.ts | `src/frontend/lib/backend/api/index.ts:12` |
| [`deleteAttachment`](lib/backend/api/uploads.ts.md#interface-deleteAttachment) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/uploads.ts | `src/frontend/lib/backend/api/index.ts:6` |
| [`deleteAttachment`](lib/backend/api/uploads.ts.md#interface-deleteAttachment) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/uploads.ts:27-29` |
| [`deleteLearnSession`](lib/backend/api/learn.ts.md#interface-deleteLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`deleteLearnSession`](lib/backend/api/learn.ts.md#interface-deleteLearnSession) | function | ×1 | ×1 | Delete a learn session in LearnHarness and drop it from its project. | `src/frontend/lib/backend/api/learn.ts:25-27` |
| [`deleteProject`](lib/backend/api/projects.ts.md#interface-deleteProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`deleteProject`](lib/backend/api/projects.ts.md#interface-deleteProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:23-25` |
| [`deleteProjectCard`](lib/backend/api/projects.ts.md#interface-deleteProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`deleteProjectCard`](lib/backend/api/projects.ts.md#interface-deleteProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:43-45` |
| [`deletePrompt`](lib/backend/api/models.ts.md#interface-deletePrompt) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`deletePrompt`](lib/backend/api/models.ts.md#interface-deletePrompt) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:55-57` |
| [`deleteWorktreeBranch`](lib/backend/api/git.ts.md#interface-deleteWorktreeBranch) | function | ×1 | ×1 | Throws ApiError 409 when the branch is not fully merged and `force` is off. | `src/frontend/lib/backend/api/git.ts:26-28` |
| [`deleteWorktreeBranch`](lib/backend/api/git.ts.md#interface-deleteWorktreeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`deviceHeaders`](lib/backend/deviceId.ts.md#interface-deviceHeaders) | function | ×1 | ×1 |  | `src/frontend/lib/backend/deviceId.ts:17-20` |
| [`diffEntities`](lib/domain/canvasDocument.ts.md#interface-diffEntities) | function | ×1 | ×1 | Per-entity delta between two id-keyed lists. Unchanged references and entities `same` calls equal are ignored. Upserts… | `src/frontend/lib/domain/canvasDocument.ts:222-239` |
| [`displayName`](lib/domain/projects.ts.md#interface-displayName) | function | ×1 | ×1 | The display name project `slug` gives its file `path`, undefined when it has none. | `src/frontend/lib/domain/projects.ts:45-47` |
| [`edgeAttachments`](lib/domain/edgeRouting.ts.md#interface-edgeAttachments) | function | ×1 | ×1 | Slot points for every edge, keyed by edge id. An edge with an endpoint missing from `cards` is omitted. | `src/frontend/lib/domain/edgeRouting.ts:228-261` |
| [`exportLearnSession`](lib/backend/api/learn.ts.md#interface-exportLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`exportLearnSession`](lib/backend/api/learn.ts.md#interface-exportLearnSession) | function | ×1 | ×1 | A learn session as LearnHarness exports it: one Markdown document and the file name it suggests. | `src/frontend/lib/backend/api/learn.ts:30-32` |
| [`fetchHarnessUsage`](lib/backend/api/threads.ts.md#interface-fetchHarnessUsage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchHarnessUsage`](lib/backend/api/threads.ts.md#interface-fetchHarnessUsage) | function | ×1 | ×1 | Quota meters per harness that reports them. | `src/frontend/lib/backend/api/threads.ts:233-235` |
| [`fetchHarnesses`](lib/backend/api/threads.ts.md#interface-fetchHarnesses) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchHarnesses`](lib/backend/api/threads.ts.md#interface-fetchHarnesses) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:42-44` |
| [`fetchImportableSessions`](lib/backend/api/threads.ts.md#interface-fetchImportableSessions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchImportableSessions`](lib/backend/api/threads.ts.md#interface-fetchImportableSessions) | function | ×1 | ×1 | Interactive Pi and OMP session files not imported yet, newest first. | `src/frontend/lib/backend/api/threads.ts:106-109` |
| [`fetchKernelSpecs`](lib/backend/api/jupyter.ts.md#interface-fetchKernelSpecs) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/jupyter.ts | `src/frontend/lib/backend/api/index.ts:22` |
| [`fetchKernelSpecs`](lib/backend/api/jupyter.ts.md#interface-fetchKernelSpecs) | function | ×1 | ×1 | The kernel environments for the notebook at absolute `path`, and the one it opens with. | `src/frontend/lib/backend/api/jupyter.ts:7-9` |
| [`fetchLearnSessions`](lib/backend/api/learn.ts.md#interface-fetchLearnSessions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`fetchLearnSessions`](lib/backend/api/learn.ts.md#interface-fetchLearnSessions) | function | ×1 | ×1 | Every learn session with the project it is grouped under. Host-access logins only. | `src/frontend/lib/backend/api/learn.ts:7-9` |
| [`fetchModels`](lib/backend/api/models.ts.md#interface-fetchModels) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchModels`](lib/backend/api/models.ts.md#interface-fetchModels) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:6-8` |
| [`fetchPiCatalog`](lib/backend/api/models.ts.md#interface-fetchPiCatalog) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPiCatalog`](lib/backend/api/models.ts.md#interface-fetchPiCatalog) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:26-28` |
| [`fetchPiFiles`](lib/backend/api/pi.ts.md#interface-fetchPiFiles) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiFiles`](lib/backend/api/pi.ts.md#interface-fetchPiFiles) | function | ×1 | ×1 | Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion. | `src/frontend/lib/backend/api/pi.ts:19-23` |
| [`fetchPiPackages`](lib/backend/api/pi.ts.md#interface-fetchPiPackages) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiPackages`](lib/backend/api/pi.ts.md#interface-fetchPiPackages) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/pi.ts:37-39` |
| [`fetchPiRepositories`](lib/backend/api/pi.ts.md#interface-fetchPiRepositories) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`fetchPiRepositories`](lib/backend/api/pi.ts.md#interface-fetchPiRepositories) | function | ×1 | ×1 | Git checkouts directly under `~/git` a Pi session may start in. | `src/frontend/lib/backend/api/pi.ts:14-16` |
| [`fetchPromptBlocks`](lib/backend/api/models.ts.md#interface-fetchPromptBlocks) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPromptBlocks`](lib/backend/api/models.ts.md#interface-fetchPromptBlocks) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:43-45` |
| [`fetchPromptList`](lib/backend/api/models.ts.md#interface-fetchPromptList) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPromptList`](lib/backend/api/models.ts.md#interface-fetchPromptList) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:39-41` |
| [`fetchPromptRaw`](lib/backend/api/models.ts.md#interface-fetchPromptRaw) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPromptRaw`](lib/backend/api/models.ts.md#interface-fetchPromptRaw) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:47-49` |
| [`fetchPrompts`](lib/backend/api/models.ts.md#interface-fetchPrompts) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`fetchPrompts`](lib/backend/api/models.ts.md#interface-fetchPrompts) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:34-37` |
| [`fetchRootDiffContent`](lib/backend/api/git.ts.md#interface-fetchRootDiffContent) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/git.ts:40-42` |
| [`fetchRootDiffContent`](lib/backend/api/git.ts.md#interface-fetchRootDiffContent) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fetchRootFileDiff`](lib/backend/api/git.ts.md#interface-fetchRootFileDiff) | function | ×1 | ×1 | Unified patch of one changed file, `supported` is false for binary or oversized files. | `src/frontend/lib/backend/api/git.ts:36-38` |
| [`fetchRootFileDiff`](lib/backend/api/git.ts.md#interface-fetchRootFileDiff) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`fetchSideQuestions`](lib/backend/api/threads.ts.md#interface-fetchSideQuestions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchSideQuestions`](lib/backend/api/threads.ts.md#interface-fetchSideQuestions) | function | ×1 | ×1 | The thread's side-question forks, oldest first. | `src/frontend/lib/backend/api/threads.ts:193-195` |
| [`fetchThread`](lib/backend/api/threads.ts.md#interface-fetchThread) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThread`](lib/backend/api/threads.ts.md#interface-fetchThread) | function | ×1 | ×2 |  | `src/frontend/lib/backend/api/threads.ts:59-61` |
| [`fetchThreadCheckpoints`](lib/backend/api/threads.ts.md#interface-fetchThreadCheckpoints) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadCheckpoints`](lib/backend/api/threads.ts.md#interface-fetchThreadCheckpoints) | function | ×1 | ×1 | The turns the thread can return to, one checkpoint per completed turn, oldest first. | `src/frontend/lib/backend/api/threads.ts:170-172` |
| [`fetchThreadCommands`](lib/backend/api/threads.ts.md#interface-fetchThreadCommands) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadCommands`](lib/backend/api/threads.ts.md#interface-fetchThreadCommands) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:152-154` |
| [`fetchThreadSecrets`](lib/backend/api/threads.ts.md#interface-fetchThreadSecrets) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadSecrets`](lib/backend/api/threads.ts.md#interface-fetchThreadSecrets) | function | ×1 | ×1 | The thread's open secret requests, oldest first. | `src/frontend/lib/backend/api/threads.ts:202-205` |
| [`fetchThreadUiParts`](lib/backend/api/threads.ts.md#interface-fetchThreadUiParts) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadUiParts`](lib/backend/api/threads.ts.md#interface-fetchThreadUiParts) | function | ×1 | ×1 | The thread's UI-only tool output, oldest first. | `src/frontend/lib/backend/api/threads.ts:221-226` |
| [`fetchThreadUsage`](lib/backend/api/threads.ts.md#interface-fetchThreadUsage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`fetchThreadUsage`](lib/backend/api/threads.ts.md#interface-fetchThreadUsage) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:228-230` |
| [`fetchWorkbenchChats`](lib/backend/api/workbench.ts.md#interface-fetchWorkbenchChats) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`fetchWorkbenchChats`](lib/backend/api/workbench.ts.md#interface-fetchWorkbenchChats) | function | ×1 | ×1 | The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order. | `src/frontend/lib/backend/api/workbench.ts:100-103` |
| [`fileRootTree`](lib/backend/api/fileroots.ts.md#interface-fileRootTree) | function | ×1 | ×1 | Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead. | `src/frontend/lib/backend/api/fileroots.ts:19-21` |
| [`fileRootTree`](lib/backend/api/fileroots.ts.md#interface-fileRootTree) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`findSlideEnd`](lib/backend/api/latex.ts.md#interface-findSlideEnd) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`findSlideEnd`](lib/backend/api/latex.ts.md#interface-findSlideEnd) | function | ×1 | ×1 | The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor… | `src/frontend/lib/backend/api/latex.ts:27-29` |
| [`findSynctexSource`](lib/backend/api/latex.ts.md#interface-findSynctexSource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`findSynctexSource`](lib/backend/api/latex.ts.md#interface-findSynctexSource) | function | ×1 | ×1 | The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page*… | `src/frontend/lib/backend/api/latex.ts:17-19` |
| [`findSynctexView`](lib/backend/api/latex.ts.md#interface-findSynctexView) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`findSynctexView`](lib/backend/api/latex.ts.md#interface-findSynctexView) | function | ×1 | ×1 | The PDF spot SyncTeX finds for 1-based *line* of the source *file* (absolute) in the PDF the root at absolute *root*… | `src/frontend/lib/backend/api/latex.ts:22-24` |
| [`forgetProjectDocuments`](lib/backend/resources.ts.md#interface-forgetProjectDocuments) | function | ×1 | ×2 | Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away. | `src/frontend/lib/backend/resources.ts:121-124` |
| [`forkThread`](lib/backend/api/threads.ts.md#interface-forkThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`forkThread`](lib/backend/api/threads.ts.md#interface-forkThread) | function | ×1 | ×1 | A new thread holding the transcript up to the checkpoint, registered to the current user. | `src/frontend/lib/backend/api/threads.ts:183-185` |
| [`formatDuration`](lib/domain/factory.ts.md#interface-formatDuration) | function | ×1 | ×1 | `42s`, `2m57s`, `1h05m`; whole seconds floored, negative as `0s`. | `src/frontend/lib/domain/factory.ts:476-487` |
| [`getAmbientCanvas`](lib/ambientCanvas.ts.md#interface-getAmbientCanvas) | function | ×1 | ×1 |  | `src/frontend/lib/ambientCanvas.ts:15-17` |
| [`getApiBase`](lib/backend/config.ts.md#interface-getApiBase) | function | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:33-38` |
| [`getFactoryActions`](lib/backend/api/factory.ts.md#interface-getFactoryActions) | function | ×1 | ×1 | The core's actions with their parameter schemas. | `src/frontend/lib/backend/api/factory.ts:22-24` |
| [`getFactoryActions`](lib/backend/api/factory.ts.md#interface-getFactoryActions) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`getFactoryPreview`](lib/backend/api/factory.ts.md#interface-getFactoryPreview) | function | ×1 | ×2 | The task's preview, null when none was started. | `src/frontend/lib/backend/api/factory.ts:36-38` |
| [`getFactoryPreview`](lib/backend/api/factory.ts.md#interface-getFactoryPreview) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`getFactoryTaskDiff`](lib/backend/api/factory.ts.md#interface-getFactoryTaskDiff) | function | ×1 | ×1 | The backend's diff of the task's code against where it branched off its target. | `src/frontend/lib/backend/api/factory.ts:27-29` |
| [`getFactoryTaskDiff`](lib/backend/api/factory.ts.md#interface-getFactoryTaskDiff) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`historiesResource`](lib/backend/resources.ts.md#interface-historiesResource) | constant | ×1 | ×3 | Every chat history file and the branch metadata of each, read together. | `src/frontend/lib/backend/resources.ts:102-105` |
| [`historyChanges`](lib/domain/canvasDocument.ts.md#interface-historyChanges) | function | ×1 | ×1 | Per-entity delta between two docs, matched by id. | `src/frontend/lib/domain/canvasDocument.ts:258-265` |
| [`importSession`](lib/backend/api/threads.ts.md#interface-importSession) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`importSession`](lib/backend/api/threads.ts.md#interface-importSession) | function | ×1 | ×2 | The session file's thread, imported now when it was not yet; registered to the current user. | `src/frontend/lib/backend/api/threads.ts:112-114` |
| [`injectThreadContext`](lib/backend/api/threads.ts.md#interface-injectThreadContext) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`injectThreadContext`](lib/backend/api/threads.ts.md#interface-injectThreadContext) | function | ×1 | ×1 | Context the next turn sees, not a user message. | `src/frontend/lib/backend/api/threads.ts:165-167` |
| [`isPlotFigure`](lib/domain/types.ts.md#interface-isPlotFigure) | function | ×1 | ×1 | Any JSON object passes: Plotly validates the interior, so the guard only rejects non-objects. | `src/frontend/lib/domain/types.ts:53-55` |
| [`keyPairs`](lib/domain/pairs.ts.md#interface-keyPairs) | function | ×1 | ×2 | A key per pair that survives the delete of an earlier pair and the replacement of one of its messages (a streamed… | `src/frontend/lib/domain/pairs.ts:34-47` |
| [`latexPreviewUrl`](lib/backend/urls.ts.md#interface-latexPreviewUrl) | function | ×1 | ×1 | URL of the preview image of slide primitive `id` (`&lt;group>/&lt;name>`) of template set `theme`, `version` changes whenever… | `src/frontend/lib/backend/urls.ts:57-59` |
| [`listAllChats`](lib/backend/api/chat.ts.md#interface-listAllChats) | function | ×1 | ×1 | Every chat of the login, newest first. | `src/frontend/lib/backend/api/chat.ts:92-95` |
| [`listAllChats`](lib/backend/api/chat.ts.md#interface-listAllChats) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`listDecided`](lib/backend/api/decisions.ts.md#interface-listDecided) | function | ×1 | ×1 | Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first. | `src/frontend/lib/backend/api/decisions.ts:28-31` |
| [`listDecided`](lib/backend/api/decisions.ts.md#interface-listDecided) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`listMemories`](lib/backend/api/memory.ts.md#interface-listMemories) | re-export | ×1 | ×3 | from src/frontend/lib/backend/api/memory.ts | `src/frontend/lib/backend/api/index.ts:14` |
| [`listMemories`](lib/backend/api/memory.ts.md#interface-listMemories) | function | ×1 | ×3 | Top-level memory_stores of the root when `memoryStore` is empty, else one level of that memory_store. | `src/frontend/lib/backend/api/memory.ts:7-9` |
| [`listOpenAsks`](lib/backend/api/decisions.ts.md#interface-listOpenAsks) | function | ×1 | ×1 | The open asks, oldest first. | `src/frontend/lib/backend/api/decisions.ts:13-16` |
| [`listOpenAsks`](lib/backend/api/decisions.ts.md#interface-listOpenAsks) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`listRootFiles`](lib/backend/api/fileroots.ts.md#interface-listRootFiles) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/fileroots.ts:7-9` |
| [`listRootFiles`](lib/backend/api/fileroots.ts.md#interface-listRootFiles) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`loadCanvasSnapshot`](lib/backend/api/canvases.ts.md#interface-loadCanvasSnapshot) | function | ×1 | ×1 | Canvas snapshots carry their durable mutation revision for gapless stream resume. | `src/frontend/lib/backend/api/canvases.ts:20-22` |
| [`loadCanvasSnapshot`](lib/backend/api/canvases.ts.md#interface-loadCanvasSnapshot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`loadLatexTemplates`](lib/backend/api/latex.ts.md#interface-loadLatexTemplates) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`loadLatexTemplates`](lib/backend/api/latex.ts.md#interface-loadLatexTemplates) | function | ×1 | ×1 | The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation. | `src/frontend/lib/backend/api/latex.ts:47-49` |
| [`loadProject`](lib/backend/api/projects.ts.md#interface-loadProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`loadProject`](lib/backend/api/projects.ts.md#interface-loadProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:15-17` |
| [`loadRouter`](lib/domain/edgeRouting.ts.md#interface-loadRouter) | function | ×1 | ×1 | Loads libavoid once; resolves false (and logs why) if it cannot load, leaving connections unrouted. | `src/frontend/lib/domain/edgeRouting.ts:80-89` |
| [`loadTexProject`](lib/backend/api/latex.ts.md#interface-loadTexProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`loadTexProject`](lib/backend/api/latex.ts.md#interface-loadTexProject) | function | ×1 | ×1 | The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates. | `src/frontend/lib/backend/api/latex.ts:12-14` |
| [`markWorkbenchChatInformed`](lib/backend/api/workbench.ts.md#interface-markWorkbenchChatInformed) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`markWorkbenchChatInformed`](lib/backend/api/workbench.ts.md#interface-markWorkbenchChatInformed) | function | ×1 | ×1 | Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link. | `src/frontend/lib/backend/api/workbench.ts:106-108` |
| [`memoryToolView`](lib/domain/memoryTool.ts.md#interface-memoryToolView) | function | ×1 | ×1 | The summary and op lines of a memory tool call; null for another tool or arguments that cannot be read. | `src/frontend/lib/domain/memoryTool.ts:51-70` |
| [`mergeBranch`](lib/backend/api/chat.ts.md#interface-mergeBranch) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:62-64` |
| [`mergeBranch`](lib/backend/api/chat.ts.md#interface-mergeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`moveDocument`](lib/backend/api/documents.ts.md#interface-moveDocument) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:35-37` |
| [`moveDocument`](lib/backend/api/documents.ts.md#interface-moveDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`moveDocumentToFolder`](lib/backend/api/documents.ts.md#interface-moveDocumentToFolder) | function | ×1 | ×1 | Move the stored project file `path` into the file-root `folder`, every project then references the file on disk. | `src/frontend/lib/backend/api/documents.ts:40-42` |
| [`moveDocumentToFolder`](lib/backend/api/documents.ts.md#interface-moveDocumentToFolder) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`moveHistoryItem`](lib/backend/api/chat.ts.md#interface-moveHistoryItem) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/chat.ts:54-56` |
| [`moveHistoryItem`](lib/backend/api/chat.ts.md#interface-moveHistoryItem) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`moveProjectCard`](lib/backend/api/projects.ts.md#interface-moveProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`moveProjectCard`](lib/backend/api/projects.ts.md#interface-moveProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:39-41` |
| [`neovimSessionUrl`](lib/backend/urls.ts.md#interface-neovimSessionUrl) | function | ×1 | ×1 | WebSocket for one Neovim terminal session, see `backend/routes/neovim.py`. | `src/frontend/lib/backend/urls.ts:75-77` |
| [`normalOffset`](lib/domain/edgeRouting.ts.md#interface-normalOffset) | function | ×1 | ×1 | The offset that puts `normalPoint(a, b, offset)` level with `point`: its inverse. | `src/frontend/lib/domain/edgeRouting.ts:181-184` |
| [`normalPoint`](lib/domain/edgeRouting.ts.md#interface-normalPoint) | function | ×1 | ×2 | The point `offset` off the midpoint of `a` and `b`, along the normal of the line joining them. | `src/frontend/lib/domain/edgeRouting.ts:175-178` |
| [`omitKey`](lib/domain/canvasDocument.ts.md#interface-omitKey) | function | ×1 | ×1 | Copy of `value` without `key`; the type stays that of `value` since the key may be a legacy field. | `src/frontend/lib/domain/canvasDocument.ts:159-161` |
| [`onFileChange`](lib/backend/fileEvents.ts.md#interface-onFileChange) | function | ×1 | ×1 | Call `listener` with the path of every file the predicate (or the exact path) accepts whose content changed: on another… | `src/frontend/lib/backend/fileEvents.ts:41-54` |
| [`onFileClosed`](lib/backend/fileEvents.ts.md#interface-onFileClosed) | function | ×1 | ×1 | Call `listener` with the path of every file the last tab showing it left: that tab closed, was deleted, or opened… | `src/frontend/lib/backend/fileEvents.ts:79-82` |
| [`onFileRemoval`](lib/backend/fileEvents.ts.md#interface-onFileRemoval) | function | ×1 | ×1 | Call `listener` with the path (a file or a folder) of everything deleted by this device (`announceFileRemoval`) or by… | `src/frontend/lib/backend/fileEvents.ts:62-71` |
| [`openDefaultWorktree`](lib/backend/api/git.ts.md#interface-openDefaultWorktree) | function | ×1 | ×1 | Open the inferred default branch without pulling or switching the main checkout. | `src/frontend/lib/backend/api/git.ts:16-18` |
| [`openDefaultWorktree`](lib/backend/api/git.ts.md#interface-openDefaultWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`openPdfAnnotations`](lib/backend/api/canvases.ts.md#interface-openPdfAnnotations) | function | ×1 | ×1 | Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use. | `src/frontend/lib/backend/api/canvases.ts:7-10` |
| [`openPdfAnnotations`](lib/backend/api/canvases.ts.md#interface-openPdfAnnotations) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`openWorkbenchChat`](lib/backend/api/workbench.ts.md#interface-openWorkbenchChat) | re-export | ×1 | ×4 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`openWorkbenchChat`](lib/backend/api/workbench.ts.md#interface-openWorkbenchChat) | function | ×1 | ×4 | Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the… | `src/frontend/lib/backend/api/workbench.ts:79-88` |
| [`opensInWorkbench`](lib/domain/workbench.ts.md#interface-opensInWorkbench) | function | ×1 | ×1 | Whether storage key or disk path `path` opens in the workbench: a `.tex .bib .sty .cls` or `.md` file, except notes… | `src/frontend/lib/domain/workbench.ts:19-21` |
| [`orderProviders`](lib/models.ts.md#interface-orderProviders) | function | ×1 | ×1 | `providers` in the saved tab order. Unlisted providers (never dragged, or new since the order was saved) fall to the… | `src/frontend/lib/models.ts:53-62` |
| [`orthogonalRoute`](lib/domain/edgeRouting.ts.md#interface-orthogonalRoute) | function | ×1 | ×1 | The unrouted elbow between two attach points; `axis` is the way a Z's middle lane slides, null for an L. | `src/frontend/lib/domain/edgeRouting.ts:312-332` |
| [`overruleDecided`](lib/backend/api/decisions.ts.md#interface-overruleDecided) | function | ×1 | ×1 | Stores the overrule, then delivers it to the decider. 409 once overruled. | `src/frontend/lib/backend/api/decisions.ts:38-40` |
| [`overruleDecided`](lib/backend/api/decisions.ts.md#interface-overruleDecided) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/decisions.ts | `src/frontend/lib/backend/api/index.ts:21` |
| [`parseFiles`](lib/backend/api/uploads.ts.md#interface-parseFiles) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/uploads.ts | `src/frontend/lib/backend/api/index.ts:6` |
| [`parseFiles`](lib/backend/api/uploads.ts.md#interface-parseFiles) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/uploads.ts:22-25` |
| [`parsePatchFiles`](lib/diff.ts.md#interface-parsePatchFiles) | function | ×1 | ×1 | The files of a unified patch with numbered display lines, the one parser for every diff view (K5). | `src/frontend/lib/diff.ts:29-67` |
| [`pastePiVideo`](lib/backend/api/pi.ts.md#interface-pastePiVideo) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/lib/backend/api/index.ts:15` |
| [`pastePiVideo`](lib/backend/api/pi.ts.md#interface-pastePiVideo) | function | ×1 | ×1 | Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`). | `src/frontend/lib/backend/api/pi.ts:26-29` |
| [`pdfFileNameOf`](lib/domain/latex.ts.md#interface-pdfFileNameOf) | function | ×1 | ×1 | The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`. | `src/frontend/lib/domain/latex.ts:85-87` |
| [`piCatalogResource`](lib/backend/resources.ts.md#interface-piCatalogResource) | constant | ×1 | ×1 | Models the Pi gateway serves, with each one's context window and thinking ladder. | `src/frontend/lib/backend/resources.ts:31` |
| [`polylineMidpoint`](lib/domain/edgeRouting.ts.md#interface-polylineMidpoint) | function | ×1 | ×1 | The point halfway along a polyline. | `src/frontend/lib/domain/edgeRouting.ts:282-294` |
| [`postSideQuestion`](lib/backend/api/threads.ts.md#interface-postSideQuestion) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`postSideQuestion`](lib/backend/api/threads.ts.md#interface-postSideQuestion) | function | ×1 | ×1 | A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. | `src/frontend/lib/backend/api/threads.ts:188-190` |
| [`postThread`](lib/backend/api/threads.ts.md#interface-postThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`postThread`](lib/backend/api/threads.ts.md#interface-postThread) | function | ×1 | ×1 | Start a thread, registered to the current user. | `src/frontend/lib/backend/api/threads.ts:51-53` |
| [`projectsResource`](lib/backend/resources.ts.md#interface-projectsResource) | constant | ×1 | ×2 | The projects, kept current by `watchDocumentLists`. | `src/frontend/lib/backend/resources.ts:70` |
| [`promoteToTexProject`](lib/backend/api/latex.ts.md#interface-promoteToTexProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/latex.ts | `src/frontend/lib/backend/api/index.ts:18` |
| [`promoteToTexProject`](lib/backend/api/latex.ts.md#interface-promoteToTexProject) | function | ×1 | ×1 | Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder. | `src/frontend/lib/backend/api/latex.ts:42-44` |
| [`providerUsageResource`](lib/backend/resources.ts.md#interface-providerUsageResource) | constant | ×1 | ×2 |  | `src/frontend/lib/backend/resources.ts:57` |
| [`putThreadModel`](lib/backend/api/threads.ts.md#interface-putThreadModel) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`putThreadModel`](lib/backend/api/threads.ts.md#interface-putThreadModel) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:136-138` |
| [`readFileRootRendered`](lib/backend/api/fileroots.ts.md#interface-readFileRootRendered) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/fileroots.ts:41-44` |
| [`readFileRootRendered`](lib/backend/api/fileroots.ts.md#interface-readFileRootRendered) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`readShareAccess`](lib/backend/api/shareLinks.ts.md#interface-readShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`readShareAccess`](lib/backend/api/shareLinks.ts.md#interface-readShareAccess) | function | ×1 | ×1 | What the target's live link allows, null without one. | `src/frontend/lib/backend/api/shareLinks.ts:25-27` |
| [`readSharedResource`](lib/backend/api/shareLinks.ts.md#interface-readSharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`readSharedResource`](lib/backend/api/shareLinks.ts.md#interface-readSharedResource) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:38-40` |
| [`reasoningLevelsResource`](lib/backend/resources.ts.md#interface-reasoningLevelsResource) | constant | ×1 | ×1 | Reasoning levels a model accepts, `[]` when it cannot reason. | `src/frontend/lib/backend/resources.ts:37` |
| [`reframeCamera`](lib/domain/viewport.ts.md#interface-reframeCamera) | function | ×1 | ×1 | Carry a view across a frame resize and an optional host zoom `factor`. The world point at the frame center stays… | `src/frontend/lib/domain/viewport.ts:63-67` |
| [`refreshDocumentLists`](lib/backend/resources.ts.md#interface-refreshDocumentLists) | function | ×1 | ×1 | Read every document list again, after a change that can reach any project's list. | `src/frontend/lib/backend/resources.ts:116-118` |
| [`refreshProviderUsage`](lib/backend/resources.ts.md#interface-refreshProviderUsage) | function | ×1 | ×1 | Read usage past the server's cache into `providerUsageResource`. | `src/frontend/lib/backend/resources.ts:60-62` |
| [`relativeName`](lib/pathTree.ts.md#interface-relativeName) | function | ×1 | ×2 | Display label of *childPath* relative to its parent directory *parentPath*. | `src/frontend/lib/pathTree.ts:62-67` |
| [`relativeTo`](lib/paths.ts.md#interface-relativeTo) | function | ×1 | ×1 | `path` relative to the directory `folder`: `chapters/intro.tex`, or `../main.tex` when it lies above or beside the… | `src/frontend/lib/paths.ts:84-91` |
| [`relocatedWorkbenchPath`](lib/domain/workbench.ts.md#interface-relocatedWorkbenchPath) | function | ×1 | ×1 | Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself. | `src/frontend/lib/domain/workbench.ts:29-40` |
| [`remarkInlineCodeFileLinks`](lib/fileLinks.ts.md#interface-remarkInlineCodeFileLinks) | function | ×1 | ×1 | Remark plugin: inline code holding one local path becomes a link to it, code already inside a link stays. | `src/frontend/lib/fileLinks.ts:43-54` |
| [`removeFileRoot`](lib/backend/api/fileroots.ts.md#interface-removeFileRoot) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/fileroots.ts:32-34` |
| [`removeFileRoot`](lib/backend/api/fileroots.ts.md#interface-removeFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/fileroots.ts | `src/frontend/lib/backend/api/index.ts:7` |
| [`removeStorageUnder`](lib/storage.ts.md#interface-removeStorageUnder) | function | ×1 | ×1 | Remove every `localStorage` key starting with `prefix` except `keptKeys`. | `src/frontend/lib/storage.ts:34-41` |
| [`removeWorktree`](lib/backend/api/git.ts.md#interface-removeWorktree) | function | ×1 | ×2 | Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off. | `src/frontend/lib/backend/api/git.ts:21-23` |
| [`removeWorktree`](lib/backend/api/git.ts.md#interface-removeWorktree) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/git.ts | `src/frontend/lib/backend/api/index.ts:8` |
| [`renameDocument`](lib/backend/api/documents.ts.md#interface-renameDocument) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:47-49` |
| [`renameDocument`](lib/backend/api/documents.ts.md#interface-renameDocument) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`renameLearnSession`](lib/backend/api/learn.ts.md#interface-renameLearnSession) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/learn.ts | `src/frontend/lib/backend/api/index.ts:19` |
| [`renameLearnSession`](lib/backend/api/learn.ts.md#interface-renameLearnSession) | function | ×1 | ×1 | Rename a learn session in LearnHarness, resolving to the title it stored. | `src/frontend/lib/backend/api/learn.ts:17-19` |
| [`renameProject`](lib/backend/api/projects.ts.md#interface-renameProject) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`renameProject`](lib/backend/api/projects.ts.md#interface-renameProject) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:31-33` |
| [`renderCanvasTextToJpeg`](lib/domain/canvasRender.ts.md#interface-renderCanvasTextToJpeg) | function | ×1 | ×1 | Rasterize saved canvas text into a JPEG, or null when it holds no ink, text or images. | `src/frontend/lib/domain/canvasRender.ts:23-29` |
| [`renderCanvasToJpeg`](lib/canvasExport.ts.md#interface-renderCanvasToJpeg) | function | ×1 | ×1 | Crops to the bounding box of all content plus `padding`. Rejects when there is nothing to render. | `src/frontend/lib/canvasExport.ts:209-217` |
| [`renderStrokesToJpeg`](lib/canvasExport.ts.md#interface-renderStrokesToJpeg) | function | ×1 | ×1 |  | `src/frontend/lib/canvasExport.ts:219-226` |
| [`resetResources`](lib/resource.ts.md#interface-resetResources) | function | ×1 | ×1 | Forget every resource's value and read in progress without notifying, so one test's values never reach the next. | `src/frontend/lib/resource.ts:222-225` |
| [`restoreHistory`](lib/domain/canvasDocument.ts.md#interface-restoreHistory) | function | ×1 | ×1 | Replay a recorded delta onto the live doc. A change is skipped when its entity was edited since (no longer equals the… | `src/frontend/lib/domain/canvasDocument.ts:271-305` |
| [`retryImport`](lib/retryImport.ts.md#interface-retryImport) | function | ×1 | ×1 | `load()`, called again with backoff when it rejects, up to `ATTEMPTS` times. Rejects with the last error. | `src/frontend/lib/retryImport.ts:8-17` |
| [`retryWhenStale`](lib/resource.ts.md#interface-retryWhenStale) | function | ×1 | ×1 | Run `read` once at the next `revalidateStale`, unless `signal` aborted by then. | `src/frontend/lib/resource.ts:214-219` |
| [`revalidateMounts`](lib/backend/resources.ts.md#interface-revalidateMounts) | function | ×1 | ×1 | Read every loaded mount tree and every mount's loaded worktrees again, which change without a change event. | `src/frontend/lib/backend/resources.ts:144-146` |
| [`revalidateOnActivation`](lib/backend/resources.ts.md#interface-revalidateOnActivation) | function | ×1 | ×1 | Read again what changes without a change event, once a tab comes to the front. Tabs calling it in one task share one… | `src/frontend/lib/backend/resources.ts:137-141` |
| [`revokeShare`](lib/backend/api/shareLinks.ts.md#interface-revokeShare) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`revokeShare`](lib/backend/api/shareLinks.ts.md#interface-revokeShare) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:34-36` |
| [`rewindThread`](lib/backend/api/threads.ts.md#interface-rewindThread) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`rewindThread`](lib/backend/api/threads.ts.md#interface-rewindThread) | function | ×1 | ×1 | Drop every turn after the checkpoint's turn, with `restoreFiles` the workspace changes too. Answers once done; the… | `src/frontend/lib/backend/api/threads.ts:178-180` |
| [`roundedPath`](lib/domain/edgeRouting.ts.md#interface-roundedPath) | function | ×1 | ×1 | A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment. | `src/frontend/lib/domain/edgeRouting.ts:264-279` |
| [`routeEdges`](lib/domain/edgeRouting.ts.md#interface-routeEdges) | function | ×1 | ×1 | Routes every connection; null when libavoid has not loaded. A connection is missing from the result when it cannot be… | `src/frontend/lib/domain/edgeRouting.ts:97-170` |
| [`runThreadCommand`](lib/backend/api/threads.ts.md#interface-runThreadCommand) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`runThreadCommand`](lib/backend/api/threads.ts.md#interface-runThreadCommand) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:156-158` |
| [`runThreadShell`](lib/backend/api/threads.ts.md#interface-runThreadShell) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`runThreadShell`](lib/backend/api/threads.ts.md#interface-runThreadShell) | function | ×1 | ×1 | Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next… | `src/frontend/lib/backend/api/threads.ts:128-130` |
| [`sandboxAssetUrl`](lib/backend/urls.ts.md#interface-sandboxAssetUrl) | function | ×1 | ×2 |  | `src/frontend/lib/backend/urls.ts:61-63` |
| [`saveAnimatedBackground`](lib/backend/api/system.ts.md#interface-saveAnimatedBackground) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`saveAnimatedBackground`](lib/backend/api/system.ts.md#interface-saveAnimatedBackground) | function | ×1 | ×1 | Store whether the animated app background shows, for this user. | `src/frontend/lib/backend/api/system.ts:17-19` |
| [`saveChat`](lib/backend/api/projects.ts.md#interface-saveChat) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`saveChat`](lib/backend/api/projects.ts.md#interface-saveChat) | function | ×1 | ×2 | Save a chat to `historyFile`: through its project's tab when it belongs to `projectSlug`, as a plain history otherwise. | `src/frontend/lib/backend/api/projects.ts:60-64` |
| [`saveModelDefaults`](lib/backend/api/models.ts.md#interface-saveModelDefaults) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`saveModelDefaults`](lib/backend/api/models.ts.md#interface-saveModelDefaults) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:30-32` |
| [`saveModelProviders`](lib/backend/api/models.ts.md#interface-saveModelProviders) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`saveModelProviders`](lib/backend/api/models.ts.md#interface-saveModelProviders) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:14-20` |
| [`saveModelTabOrder`](lib/backend/api/models.ts.md#interface-saveModelTabOrder) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`saveModelTabOrder`](lib/backend/api/models.ts.md#interface-saveModelTabOrder) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:22-24` |
| [`savePrompt`](lib/backend/api/models.ts.md#interface-savePrompt) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`savePrompt`](lib/backend/api/models.ts.md#interface-savePrompt) | function | ×1 | ×2 |  | `src/frontend/lib/backend/api/models.ts:51-53` |
| [`savePromptOrder`](lib/backend/api/models.ts.md#interface-savePromptOrder) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/models.ts | `src/frontend/lib/backend/api/index.ts:3` |
| [`savePromptOrder`](lib/backend/api/models.ts.md#interface-savePromptOrder) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/models.ts:59-61` |
| [`searchChats`](lib/backend/api/chat.ts.md#interface-searchChats) | function | ×1 | ×1 | Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats. | `src/frontend/lib/backend/api/chat.ts:98-101` |
| [`searchChats`](lib/backend/api/chat.ts.md#interface-searchChats) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/chat.ts | `src/frontend/lib/backend/api/index.ts:5` |
| [`searchThreads`](lib/backend/api/threads.ts.md#interface-searchThreads) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`searchThreads`](lib/backend/api/threads.ts.md#interface-searchThreads) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/threads.ts:55-57` |
| [`setAmbientCanvas`](lib/ambientCanvas.ts.md#interface-setAmbientCanvas) | function | ×1 | ×2 |  | `src/frontend/lib/ambientCanvas.ts:10-13` |
| [`setProjectArchived`](lib/backend/api/projects.ts.md#interface-setProjectArchived) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/projects.ts | `src/frontend/lib/backend/api/index.ts:13` |
| [`setProjectArchived`](lib/backend/api/projects.ts.md#interface-setProjectArchived) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/projects.ts:27-29` |
| [`settleRunningToolCalls`](lib/backend/streaming.ts.md#interface-settleRunningToolCalls) | function | ×1 | ×1 | Terminal sweep for tool records the turn never resolved (abort, transport failure, SSE error or stream end). Marked… | `src/frontend/lib/backend/streaming.ts:92-110` |
| [`shareLinkUrl`](lib/backend/api/shareLinks.ts.md#interface-shareLinkUrl) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`shareLinkUrl`](lib/backend/api/shareLinks.ts.md#interface-shareLinkUrl) | function | ×1 | ×1 | The page opening a link. The secret rides in the fragment, which browsers never send to the page's host. | `src/frontend/lib/backend/api/shareLinks.ts:51-53` |
| [`sharedCanvasEndpoint`](lib/backend/api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`sharedCanvasEndpoint`](lib/backend/api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:46-48` |
| [`sharedContentUrl`](lib/backend/api/shareLinks.ts.md#interface-sharedContentUrl) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/shareLinks.ts | `src/frontend/lib/backend/api/index.ts:11` |
| [`sharedContentUrl`](lib/backend/api/shareLinks.ts.md#interface-sharedContentUrl) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/shareLinks.ts:42-44` |
| [`shutdownKernel`](lib/backend/api/jupyter.ts.md#interface-shutdownKernel) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/jupyter.ts | `src/frontend/lib/backend/api/index.ts:22` |
| [`shutdownKernel`](lib/backend/api/jupyter.ts.md#interface-shutdownKernel) | function | ×1 | ×1 | Shut the kernel of the notebook at `path` down, whether or not one runs. | `src/frontend/lib/backend/api/jupyter.ts:17-19` |
| [`startFactoryPreview`](lib/backend/api/factory.ts.md#interface-startFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/factory.ts:40-42` |
| [`startFactoryPreview`](lib/backend/api/factory.ts.md#interface-startFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`startKernel`](lib/backend/api/jupyter.ts.md#interface-startKernel) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/jupyter.ts | `src/frontend/lib/backend/api/index.ts:22` |
| [`startKernel`](lib/backend/api/jupyter.ts.md#interface-startKernel) | function | ×1 | ×2 | Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one. | `src/frontend/lib/backend/api/jupyter.ts:12-14` |
| [`startRedeploy`](lib/backend/api/system.ts.md#interface-startRedeploy) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`startRedeploy`](lib/backend/api/system.ts.md#interface-startRedeploy) | function | ×1 | ×1 | Start the production redeploy, the backend restarts shortly after. Host-access logins only. | `src/frontend/lib/backend/api/system.ts:34-36` |
| [`stopFactoryPreview`](lib/backend/api/factory.ts.md#interface-stopFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/factory.ts:44-46` |
| [`stopFactoryPreview`](lib/backend/api/factory.ts.md#interface-stopFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`storeDrawing`](lib/backend/api/documents.ts.md#interface-storeDrawing) | function | ×1 | ×1 | Store a rendered canvas (.jpg) as a database asset. | `src/frontend/lib/backend/api/documents.ts:63-65` |
| [`storeDrawing`](lib/backend/api/documents.ts.md#interface-storeDrawing) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/documents.ts | `src/frontend/lib/backend/api/index.ts:9` |
| [`storeWorkbenchImage`](lib/backend/api/workbench.ts.md#interface-storeWorkbenchImage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/workbench.ts | `src/frontend/lib/backend/api/index.ts:17` |
| [`storeWorkbenchImage`](lib/backend/api/workbench.ts.md#interface-storeWorkbenchImage) | function | ×1 | ×1 | Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder… | `src/frontend/lib/backend/api/workbench.ts:30-32` |
| [`strokeOutlinePath`](lib/drawing.ts.md#interface-strokeOutlinePath) | function | ×1 | ×2 | SVG path of a freehand stroke's outline. Returns "" when the stroke is too short to outline. | `src/frontend/lib/drawing.ts:59-61` |
| [`submitCanvasMutations`](lib/backend/api/canvases.ts.md#interface-submitCanvasMutations) | function | ×1 | ×1 | Resolves with the revision holding these mutations; the stream delivers their content. | `src/frontend/lib/backend/api/canvases.ts:25-27` |
| [`submitCanvasMutations`](lib/backend/api/canvases.ts.md#interface-submitCanvasMutations) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/canvases.ts | `src/frontend/lib/backend/api/index.ts:10` |
| [`subscribeAmbientCanvas`](lib/ambientCanvas.ts.md#interface-subscribeAmbientCanvas) | function | ×1 | ×1 |  | `src/frontend/lib/ambientCanvas.ts:19-22` |
| [`subscribeToCanvasMutationBatches`](lib/backend/canvasStream.ts.md#interface-subscribeToCanvasMutationBatches) | function | ×1 | ×1 | Subscribe to one canvas's gapless batch feed. Every (re)connect resumes after `sinceRevision()`, so a dropped… | `src/frontend/lib/backend/canvasStream.ts:14-44` |
| [`templateSetsResource`](lib/backend/resources.ts.md#interface-templateSetsResource) | constant | ×1 | ×1 | The LaTeX template sets a new file can start from. | `src/frontend/lib/backend/resources.ts:96` |
| [`terminalSessionUrl`](lib/backend/urls.ts.md#interface-terminalSessionUrl) | function | ×1 | ×1 | WebSocket for one shell terminal session, see `backend/routes/terminal.py`. | `src/frontend/lib/backend/urls.ts:80-82` |
| [`threadImageUrl`](lib/backend/api/threads.ts.md#interface-threadImageUrl) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/threads.ts | `src/frontend/lib/backend/api/index.ts:16` |
| [`threadImageUrl`](lib/backend/api/threads.ts.md#interface-threadImageUrl) | function | ×1 | ×1 | URL of an image a transcript item refers to, usable as an `&lt;img>` src; the backend serves it as the ref's type. | `src/frontend/lib/backend/api/threads.ts:37-40` |
| [`threadsSocketUrl`](lib/backend/urls.ts.md#interface-threadsSocketUrl) | function | ×1 | ×1 | The page's one WebSocket for agent threads, every watched thread multiplexed by `threadId`, see… | `src/frontend/lib/backend/urls.ts:85-87` |
| [`toSplitRows`](lib/diff.ts.md#interface-toSplitRows) | function | ×1 | ×1 | Pair each run of removed lines with the added run after it, context lines appear on both sides. | `src/frontend/lib/diff.ts:78-94` |
| [`toggled`](lib/utils.ts.md#interface-toggled) | function | ×1 | ×2 | Copy of `set` with `value` removed when present, added otherwise. | `src/frontend/lib/utils.ts:45-49` |
| [`transcribeDictation`](lib/backend/api/system.ts.md#interface-transcribeDictation) | re-export | ×1 | ×2 | from src/frontend/lib/backend/api/system.ts | `src/frontend/lib/backend/api/index.ts:4` |
| [`transcribeDictation`](lib/backend/api/system.ts.md#interface-transcribeDictation) | function | ×1 | ×2 | Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence. | `src/frontend/lib/backend/api/system.ts:29-31` |
| [`uploadFactoryImage`](lib/backend/api/factory.ts.md#interface-uploadFactoryImage) | function | ×1 | ×1 | Store an image for a task's request or message on the host, resolves to its absolute path. | `src/frontend/lib/backend/api/factory.ts:49-52` |
| [`uploadFactoryImage`](lib/backend/api/factory.ts.md#interface-uploadFactoryImage) | re-export | ×1 | ×1 | from src/frontend/lib/backend/api/factory.ts | `src/frontend/lib/backend/api/index.ts:20` |
| [`watchDocumentLists`](lib/backend/resources.ts.md#interface-watchDocumentLists) | function | ×1 | ×1 | Keep the document lists and the mount tree current for every tab with one subscription. Returns the unsubscribe. | `src/frontend/lib/backend/resources.ts:174-234` |
| [`watchFiles`](lib/backend/fileWatch.ts.md#interface-watchFiles) | function | ×1 | ×1 | Follow the disk changes of absolute files and folders until the returned function is called. | `src/frontend/lib/backend/fileWatch.ts:124-138` |
| [`worktreesResource`](lib/backend/resources.ts.md#interface-worktreesResource) | constant | ×1 | ×2 | Worktrees of each mount, by mount path. | `src/frontend/lib/backend/resources.ts:93` |
| [`writeReference`](lib/backend/references.ts.md#interface-writeReference) | function | ×1 | ×1 | Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`). | `src/frontend/lib/backend/references.ts:34-52` |
| [`zoomCamera`](lib/domain/viewport.ts.md#interface-zoomCamera) | function | ×1 | ×2 | Scale the camera by `factor`. A "cursor" anchor keeps the world point under `cursor` fixed on screen. | `src/frontend/lib/domain/viewport.ts:42-58` |

**`cn`** · `src/frontend/lib/utils.ts:4-6` · function · ×95 files · ×261 uses

```ts
export function cn(...inputs: ClassValue[])
```

**`errorMessage`** · `src/frontend/lib/utils.ts:14-16` · function · ×48 files · ×71 uses

```ts
export function errorMessage(cause: unknown, fallback: string): string
```

Message of `cause` when it is an `Error` with a non-empty message, else `fallback`.

**`baseName`** · `src/frontend/lib/paths.ts:2-5` · function · ×25 files · ×40 uses

```ts
export function baseName(path: string): string
```

Return the last segment of a slash-separated path.

**`Attachment`** · `src/frontend/lib/domain/types.ts:13-28` · interface · ×20 files · ×70 uses

```ts
export interface Attachment
```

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

Defined in [`src/frontend/lib/backend/api/factory.ts`](lib/backend/api/factory.ts.md#interface-callFactory)

**`isRecord`** · `src/frontend/lib/utils.ts:52-54` · function · ×17 files · ×64 uses

```ts
export function isRecord<V = unknown>(value: unknown): value is Record<string, V>
```

True for a plain object (not null, not an array), its values typed `V`: the shape check before reading parsed JSON.

**`isModKey`** · `src/frontend/lib/utils.ts:26-28` · function · ×15 files · ×15 uses

```ts
export function isModKey(event: { ctrlKey: boolean; metaKey: boolean }): boolean
```

True when Ctrl or Cmd is held, the platform-neutral shortcut modifier.

**`CanvasDocument`** · `src/frontend/lib/domain/canvasDocument.ts:74-81` · interface · ×14 files · ×42 uses

```ts
export interface CanvasDocument
```

**`ApiError`** · `src/frontend/lib/backend/api/http.ts:11-16` · class · ×13 files · ×13 uses

```ts
export class ApiError extends Error
```

Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and
`detail` of a `{detail: {code, message, detail?}}` body (the factory core's refusals).

**`ApiError`** · `src/frontend/lib/backend/api/index.ts:2` · re-export · ×13 files · ×13 uses

Defined in [`src/frontend/lib/backend/api/http.ts`](lib/backend/api/http.ts.md#interface-ApiError)

**`ThreadSummary`** · `src/frontend/lib/domain/threads.ts:223-239` · interface · ×13 files · ×34 uses

```ts
export interface ThreadSummary
```

**`Point`** · `src/frontend/lib/domain/edgeRouting.ts:12` · interface · ×12 files · ×28 uses

```ts
export interface Point
```

**`ThreadItem`** · `src/frontend/lib/domain/threads.ts:196-210` · type · ×12 files · ×62 uses

```ts
export type ThreadItem
```

The engine-neutral transcript item every agent view renders (contract thread-view).

**`readStorage`** · `src/frontend/lib/storage.ts:7-13` · function · ×11 files · ×14 uses

```ts
export function readStorage(key: string): string | null
```

`localStorage.getItem(key)`, null when storage is unavailable.

**`StrokeData`** · `src/frontend/lib/drawing.ts:3-13` · interface · ×10 files · ×28 uses

```ts
export interface StrokeData
```

**`writeStorage`** · `src/frontend/lib/storage.ts:16-22` · function · ×10 files · ×14 uses

```ts
export function writeStorage(key: string, value: string): void
```

`localStorage.setItem(key, value)`, silently skipped when storage is unavailable or full.

**`FactoryTask`** · `src/frontend/lib/domain/factory.ts:171-208` · interface · ×9 files · ×29 uses

```ts
export interface FactoryTask
```

A task as every client sees it (the core's `TaskView`).

**`LearnView`** · `src/frontend/lib/domain/types.ts:269-273` · type · ×9 files · ×24 uses

```ts
export type LearnView
```

What a learn tab shows in LearnHarness's shared frame.

**`AgentType`** · `src/frontend/lib/factory-answers/answers.ts:353` · type · ×8 files · ×17 uses

```ts
export type AgentType
```

**`isInside`** · `src/frontend/lib/paths.ts:72-75` · function · ×8 files · ×15 uses

```ts
export function isInside(path: string, root: string): boolean
```

Whether `path` is `root` or below it, `/a/foobar` is not inside `/a/foo`.

**`parseFactoryAnswer`** · `src/frontend/lib/domain/factoryAnswers.ts:709-713` · function · ×8 files · ×10 uses

```ts
export function parseFactoryAnswer<A extends FactoryAnswerAction>(action: A, value: unknown): ParsedAnswer<FactoryAnswers[A]>
```

Checks a factory answer against the types this frontend knows; never throws.

**`platform`** · `src/frontend/lib/platform/index.ts:34` · constant · ×8 files · ×11 uses

```ts
export const platform: Platform
```

**`fileViewerRawUrl`** · `src/frontend/lib/backend/urls.ts:52-54` · function · ×7 files · ×11 uses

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

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](lib/backend/api/fileroots.ts.md#interface-loadFileViewerText)

**`relativeIn`** · `src/frontend/lib/paths.ts:78-81` · function · ×7 files · ×13 uses

```ts
export function relativeIn(base: string, path: string): string
```

`path` relative to the directory `base` when below it, else unchanged.

**`FactoryWave`** · `src/frontend/lib/domain/factory.ts:343` · type · ×6 files · ×12 uses

```ts
export type FactoryWave
```

A wave as every client sees it: tasks on one branch, reviewed and merged as a whole.

**`Message`** · `src/frontend/lib/domain/types.ts:140-147` · interface · ×6 files · ×48 uses

```ts
export interface Message
```

**`ModelsResponse`** · `src/frontend/lib/domain/types.ts:177-185` · interface · ×6 files · ×11 uses

```ts
export interface ModelsResponse
```

**`dirName`** · `src/frontend/lib/paths.ts:8-11` · function · ×6 files · ×9 uses

```ts
export function dirName(path: string): string
```

Return everything before the last slash, or "" when there is none.

**`isEditableTarget`** · `src/frontend/lib/utils.ts:19-23` · function · ×6 files · ×6 uses

```ts
export function isEditableTarget(target: EventTarget | null, { includeSelect = false }: { includeSelect?: boolean } = {}): boolean
```

True when `target` takes typed text: an input, a textarea, a contenteditable element, and a select with `includeSelect`.

**`kindOf`** · `src/frontend/lib/paths.ts:47-53` · function · ×6 files · ×8 uses

```ts
export function kindOf(path: string): FileKind
```

How a file is shown: image and PDF from the raw URL, markdown rendered, anything else as text.

**`BrainstormSpecification`** · `src/frontend/lib/domain/brainstorm.ts:54` · type · ×5 files · ×9 uses

```ts
export type BrainstormSpecification
```

**`CheckpointId`** · `src/frontend/lib/domain/threads.ts:13` · type · ×5 files · ×7 uses

```ts
export type CheckpointId
```

**`EdgeStyle`** · `src/frontend/lib/domain/edgeRouting.ts:10` · type · ×5 files · ×10 uses

```ts
export type EdgeStyle
```

How connections are drawn: a preference of the window or canvas hosting the graph.

**`FactoryTimelineEntry`** · `src/frontend/lib/domain/factory.ts:322-324` · type · ×5 files · ×12 uses

```ts
export type FactoryTimelineEntry
```

One entry of a task's timeline (the core's `TimelineEntry`), discriminated on `kind`.

**`LearnSession`** · `src/frontend/lib/domain/types.ts:276-291` · interface · ×5 files · ×17 uses

```ts
export interface LearnSession
```

A LearnHarness learn session and the project it is grouped under (`GET /api/learn/sessions`).

**`ModelRef`** · `src/frontend/lib/domain/threads.ts:168-172` · interface · ×5 files · ×11 uses

```ts
export interface ModelRef
```

The model a thread runs: harness, model id and thinking level.

**`OutgoingImage`** · `src/frontend/lib/domain/threads.ts:277-280` · interface · ×5 files · ×7 uses

```ts
export interface OutgoingImage
```

An image the user attaches to a message, its bytes base64-encoded.

**`PlotFigure`** · `src/frontend/lib/domain/types.ts:46-50` · interface · ×5 files · ×6 uses

```ts
export interface PlotFigure
```

Plotly figure JSON exactly as `fig.to_json()` writes it; Plotly validates the interior.

**`ProjectDocument`** · `src/frontend/lib/domain/projects.ts:3-10` · interface · ×5 files · ×13 uses

```ts
export interface ProjectDocument
```

**`ProjectListItem`** · `src/frontend/lib/domain/projects.ts:34-42` · interface · ×5 files · ×12 uses

```ts
export interface ProjectListItem
```

**`emptyCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:127-129` · function · ×5 files · ×6 uses

```ts
export function emptyCanvasDoc(): CanvasDocument
```

**`isArchitecturePath`** · `src/frontend/lib/domain/architecturePaths.ts:2` · constant · ×5 files · ×6 uses

```ts
export const isArchitecturePath
```

Any `.c4` source in a project's workspace, nested folders included: `graph/<slug>/backend/api.c4`.

**`isTerminalKeyEvent`** · `src/frontend/lib/utils.ts:9-11` · function · ×5 files · ×5 uses

```ts
export function isTerminalKeyEvent(event: Event): boolean
```

True for key events typed into a terminal (`data-terminal`: Neovim, the shell), which owns every key while focused.

**`sendToThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×5 files · ×5 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-sendToThread)

**`sendToThread`** · `src/frontend/lib/backend/api/threads.ts:116-118` · function · ×5 files · ×5 uses

```ts
export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode): Promise<void>
```

**`writeRootFile`** · `src/frontend/lib/backend/api/fileroots.ts:46-48` · function · ×5 files · ×5 uses

```ts
export async function writeRootFile(path: string, content: string): Promise<void>
```

**`writeRootFile`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×5 files · ×5 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](lib/backend/api/fileroots.ts.md#interface-writeRootFile)

**`ArchitectureOperation`** · `src/frontend/lib/domain/architecture.ts:90-111` · type · ×4 files · ×6 uses

```ts
export type ArchitectureOperation
```

**`BrainstormItem`** · `src/frontend/lib/domain/brainstorm.ts:49` · type · ×4 files · ×7 uses

```ts
export type BrainstormItem<R extends BrainstormRecordName>
```

An item of record `R`: meta always, record fields only when the factory wrote them (an old item lacks newer ones).

**`ChatRequest`** · `src/frontend/lib/domain/types.ts:149-162` · interface · ×4 files · ×10 uses

```ts
export interface ChatRequest
```

**`DiffStatus`** · `src/frontend/lib/domain/files.ts:67` · type · ×4 files · ×5 uses

```ts
export type DiffStatus
```

**`FactoryAgentRow`** · `src/frontend/lib/domain/factory.ts:374` · type · ×4 files · ×10 uses

```ts
export type FactoryAgentRow
```

One agent of the agents table; its tier is its launch's (`agent`), null before one is recorded.

**`FactoryUsage`** · `src/frontend/lib/domain/factory.ts:165` · type · ×4 files · ×8 uses

```ts
export type FactoryUsage
```

Tokens and dollars (rounded to cents) of model calls; `input` is uncached input tokens.

**`FileTreeNode`** · `src/frontend/lib/domain/files.ts:8-15` · interface · ×4 files · ×11 uses

```ts
export interface FileTreeNode
```

**`Harness`** · `src/frontend/lib/domain/threads.ts:49-57` · interface · ×4 files · ×11 uses

```ts
export interface Harness
```

An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI.

**`Json`** · `src/frontend/lib/domain/threads.ts:18` · type · ×4 files · ×9 uses

```ts
export type Json
```

**`PiRepository`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×4 files · ×13 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](lib/backend/api/pi.ts.md#interface-PiRepository)

**`PiRepository`** · `src/frontend/lib/backend/api/pi.ts:5-8` · interface · ×4 files · ×13 uses

```ts
export interface PiRepository
```

**`RootDiffFiles`** · `src/frontend/lib/domain/files.ts:69-72` · interface · ×4 files · ×5 uses

```ts
export interface RootDiffFiles
```

**`Store`** · `src/frontend/lib/store.ts:2-6` · interface · ×4 files · ×4 uses

```ts
export interface Store<T>
```

One value with listeners: `set` replaces it and calls every subscriber before it returns.

**`ThreadId`** · `src/frontend/lib/domain/threads.ts:11` · type · ×4 files · ×14 uses

```ts
export type ThreadId
```

**`ThreadImage`** · `src/frontend/lib/domain/threads.ts:178-181` · interface · ×4 files · ×4 uses

```ts
export interface ThreadImage
```

An image a transcript item shows, `url` under `/api/threads`.

**`ThreadStatus`** · `src/frontend/lib/domain/threads.ts:175` · type · ×4 files · ×9 uses

```ts
export type ThreadStatus
```

`waiting`: a dialog or secret request is open.

**`ToolCallRecord`** · `src/frontend/lib/domain/types.ts:106-117` · interface · ×4 files · ×8 uses

```ts
export interface ToolCallRecord
```

A tool invocation the model made on its own, rendered as its own chat element.
 Unlike a QA pair it has no user turn: it is produced mid-answer and belongs to the
 assistant message it interrupted, so pair indexing and branching stay untouched.

**`attachReference`** · `src/frontend/lib/backend/references.ts:21-26` · function · ×4 files · ×5 uses

```ts
export async function attachReference(path: string): Promise<Attachment>
```

Attach any document as a live reference, re-read on every send.

- Mount files (absolute paths) and library PDFs (`PDFs/<name>`) go through the file roots, which follow moved files
- App documents (logical keys) are read by key, text only

**`attachmentTraits`** · `src/frontend/lib/domain/canvasAttachments.ts:20-26` · constant · ×4 files · ×4 uses

```ts
export const attachmentTraits: Record<AttachmentKind, AttachmentTraits>
```

Everything that differs between attachment kinds, in one place.

**`canvasEntityId`** · `src/frontend/lib/domain/canvasDocument.ts:131-133` · function · ×4 files · ×6 uses

```ts
export function canvasEntityId(): string
```

**`compactElapsed`** · `src/frontend/lib/utils.ts:36-42` · function · ×4 files · ×5 uses

```ts
export function compactElapsed(thenMs: number, nowMs: number): string
```

Compact time from `thenMs` to `nowMs`: "now", "5m", "3h", "2d".

**`createResource`** · `src/frontend/lib/resource.ts:50-178` · function · ×4 files · ×4 uses

```ts
export function createResource<T>(
  read: (signal: AbortSignal) => Promise<T>,
  options?: { same?: (current: T, next: T) => boolean },
): Resource<T>
```

Share `read`'s result between every caller and subscriber. An answer `same` as the value keeps the value and notifies nobody.

**`displayName`** · `src/frontend/lib/models.ts:42-48` · function · ×4 files · ×8 uses

```ts
export function displayName(m: string): string
```

**`extOf`** · `src/frontend/lib/paths.ts:40-44` · function · ×4 files · ×5 uses

```ts
export function extOf(path: string): string
```

Lowercase extension of the file name without the dot, "" for none (dotfiles like ".env" have none).

**`formatCost`** · `src/frontend/lib/domain/factory.ts:471-473` · function · ×4 files · ×5 uses

```ts
export function formatCost(dollars: MaybeKnown): string
```

Dollars, to the tenth of a cent below ten cents: a review on a small model costs less than one cent.

**`gatewayModelId`** · `src/frontend/lib/models.ts:13-19` · function · ×4 files · ×4 uses

```ts
export function gatewayModelId(selector: string): string
```

The gateway's `<provider>/<id>` of a stored selector, mirror of backend `pi_models.gateway_model_id`: `litellm_proxy/x` -> `x`, `gemini/m` -> `google/m`.

**`inkPoint`** · `src/frontend/lib/drawing.ts:95-97` · function · ×4 files · ×4 uses

```ts
export function inkPoint(x: number, y: number, pressure: number): number[]
```

Stored stroke point: x/y to 0.01 units, pressure to 0.001.

- Below 0.03 screen px at max zoom, the outline path is drawn at 0.01 anyway
- Full float64 digits made ink about 3× larger to store, send and parse

**`mountOf`** · `src/frontend/lib/domain/files.ts:18` · constant · ×4 files · ×8 uses

```ts
export const mountOf
```

Registered path of a file-root node: its mount when set, else its own path.

**`observeFactoryChanges`** · `src/frontend/lib/backend/factoryChanges.ts:77-89` · function · ×4 files · ×4 uses

```ts
export function observeFactoryChanges(listener: () => void): () => void
```

Run `listener` on every factory change notice and every (re)open of the socket. Returns the unobserve.

**`rankByScore`** · `src/frontend/lib/fuzzy.ts:39-45` · function · ×4 files · ×4 uses

```ts
export function rankByScore<T>(items: readonly T[], score: (item: T) => number | null): T[]
```

The `items` `score` matches, best first.

**`strokePath`** · `src/frontend/lib/drawing.ts:73-80` · function · ×4 files · ×5 uses

```ts
export function strokePath(stroke: StrokeData): string
```

Outline path of a committed stroke, cached per stroke object.

**`syncCursorReady`** · `src/frontend/lib/backend/syncStream.ts:108-115` · function · ×4 files · ×4 uses

```ts
export function syncCursorReady(): Promise<void>
```

Resolve once the change feed knows the head it starts from, opening the feed if needed.

- Await it before reading state that change events refresh: every change after the read then arrives as an event
- Resolves at once without EventSource (tests, server rendering), and after a failed or slow first connection

**`trimSlash`** · `src/frontend/lib/paths.ts:67-69` · function · ×4 files · ×12 uses

```ts
export function trimSlash(path: string): string
```

`path` without trailing slashes, the root `/` stays.

**`writeDocument`** · `src/frontend/lib/backend/api/documents.ts:51-53` · function · ×4 files · ×4 uses

```ts
export async function writeDocument(slug: string, name: string, content: string = ""): Promise<ProjectDocument>
```

**`writeDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](lib/backend/api/documents.ts.md#interface-writeDocument)

**`ArchitectureWorkspace`** · `src/frontend/lib/domain/architecture.ts:85-88` · interface · ×3 files · ×5 uses

```ts
export interface ArchitectureWorkspace
```

**`Ask`** · `src/frontend/lib/domain/decisions.ts:27-44` · interface · ×3 files · ×8 uses

```ts
export interface Ask
```

A structured ask; `answer` and `delivery` are null while it is open.

**`BrainstormDecision`** · `src/frontend/lib/domain/brainstorm.ts:52` · type · ×3 files · ×12 uses

```ts
export type BrainstormDecision
```

**`BrainstormPoint`** · `src/frontend/lib/domain/brainstorm.ts:55` · type · ×3 files · ×9 uses

```ts
export type BrainstormPoint
```

**`BrainstormRef`** · `src/frontend/lib/domain/brainstorm.ts:73` · type · ×3 files · ×3 uses

```ts
export type BrainstormRef
```

The repository and store of a session's brainstorm.

**`BranchMeta`** · `src/frontend/lib/domain/histories.ts:7-13` · interface · ×3 files · ×8 uses

```ts
export interface BranchMeta
```

**`CanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:57` · type · ×3 files · ×6 uses

```ts
export type CanvasAttachment
```

**`ChatListing`** · `src/frontend/lib/backend/api/chat.ts:71-76` · interface · ×3 files · ×10 uses

```ts
export interface ChatListing
```

A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take.

**`ChatListing`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×3 files · ×10 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](lib/backend/api/chat.ts.md#interface-ChatListing)

**`Checkpoint`** · `src/frontend/lib/domain/threads.ts:109-113` · interface · ×3 files · ×7 uses

```ts
export interface Checkpoint
```

The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one.

**`EngineEvent`** · `src/frontend/lib/domain/threads.ts:156-165` · type · ×3 files · ×4 uses

```ts
export type EngineEvent
```

**`Fact`** · `src/frontend/lib/domain/memory.ts:28-33` · interface · ×3 files · ×5 uses

```ts
export interface Fact
```

An active fact of a memory.

**`ModelDefaults`** · `src/frontend/lib/domain/types.ts:190` · interface · ×3 files · ×9 uses

```ts
export interface ModelDefaults
```

**`ModelProvider`** · `src/frontend/lib/domain/types.ts:192-199` · interface · ×3 files · ×10 uses

```ts
export interface ModelProvider
```

**`PATH_COLLATOR`** · `src/frontend/lib/paths.ts:64` · constant · ×3 files · ×5 uses

```ts
export const PATH_COLLATOR
```

Natural, case-insensitive order for paths and file names ("file2" before "file10").

**`PatchLine`** · `src/frontend/lib/diff.ts:1-6` · interface · ×3 files · ×9 uses

```ts
export interface PatchLine
```

**`Resource`** · `src/frontend/lib/resource.ts:7-20` · interface · ×3 files · ×5 uses

```ts
export interface Resource<T>
```

One backend value shared by every subscriber.

**`RouteCard`** · `src/frontend/lib/domain/edgeRouting.ts:21-26` · interface · ×3 files · ×5 uses

```ts
export interface RouteCard extends Rect
```

**`SendMode`** · `src/frontend/lib/domain/threads.ts:274` · type · ×3 files · ×2 uses

```ts
export type SendMode
```

`prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end.

**`Tier`** · `src/frontend/lib/factory-answers/answers.ts:83` · type · ×3 files · ×4 uses

```ts
export type Tier
```

**`UiPart`** · `src/frontend/lib/domain/threads.ts:213-221` · interface · ×3 files · ×7 uses

```ts
export interface UiPart
```

Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread").

**`Usage`** · `src/frontend/lib/domain/types.ts:7-11` · interface · ×3 files · ×11 uses

```ts
export interface Usage
```

**`appPath`** · `src/frontend/lib/paths.ts:31-33` · function · ×3 files · ×3 uses

```ts
export function appPath(path: string): string
```

`path` (with its leading slash) of this app under the base path it is served at.

- A factory preview sits under `NEXT_PUBLIC_BASE_PATH` behind the preview gate, next.config.mjs reads the same variable
- Next prefixes its own links and bundles, not `public/` files or URLs opened by hand

**`architectureSlug`** · `src/frontend/lib/domain/architecturePaths.ts:4` · constant · ×3 files · ×3 uses

```ts
export const architectureSlug
```

`graph/<slug>/backend/api.c4` -> `<slug>`.

**`architectureSource`** · `src/frontend/lib/domain/architecturePaths.ts:6` · constant · ×3 files · ×3 uses

```ts
export const architectureSource
```

`graph/<slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace.

**`archiveThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-archiveThread)

**`archiveThread`** · `src/frontend/lib/backend/api/threads.ts:144-146` · function · ×3 files · ×3 uses

```ts
export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void>
```

**`blobToDataUrl`** · `src/frontend/lib/utils.ts:57-64` · function · ×3 files · ×3 uses

```ts
export function blobToDataUrl(blob: Blob): Promise<string>
```

Read `blob` as a `data:` URL.

**`canvasEndpoint`** · `src/frontend/lib/backend/api/canvases.ts:15-17` · function · ×3 files · ×3 uses

```ts
export function canvasEndpoint(canvasKey: string): CanvasEndpoint
```

**`canvasEndpoint`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](lib/backend/api/canvases.ts.md#interface-canvasEndpoint)

**`createStore`** · `src/frontend/lib/store.ts:8-22` · function · ×3 files · ×3 uses

```ts
export function createStore<T>(initial: T): Store<T>
```

**`fetchLegacySessionItems`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-fetchLegacySessionItems)

**`fetchLegacySessionItems`** · `src/frontend/lib/backend/api/threads.ts:93-97` · function · ×3 files · ×3 uses

```ts
export async function fetchLegacySessionItems(sessionId: string, signal?: AbortSignal): Promise<LegacySessionItems>
```

The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript).

**`fetchThreadItems`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-fetchThreadItems)

**`fetchThreadItems`** · `src/frontend/lib/backend/api/threads.ts:64-67` · function · ×3 files · ×3 uses

```ts
export async function fetchThreadItems(threadId: ThreadId, signal?: AbortSignal): Promise<TranscriptItem[]>
```

The whole persisted transcript, oldest first.

**`fuzzyPathScore`** · `src/frontend/lib/fuzzy.ts:32-36` · function · ×3 files · ×3 uses

```ts
export function fuzzyPathScore(path: string, query: string, name: string = baseName(path)): number | null
```

Score of `path` for `query`: a match in `name`, its last segment by default, outranks the same match spread over the folders.

**`imageFrameEmbeds`** · `src/frontend/lib/domain/canvasRender.ts:7-11` · function · ×3 files · ×3 uses

```ts
export function imageFrameEmbeds(frames: readonly CanvasFrame[]): EmbedRect[]
```

Embed rects of a canvas's image frames.

**`isAltOnly`** · `src/frontend/lib/utils.ts:31-33` · function · ×3 files · ×4 uses

```ts
export function isAltOnly(event: { altKey: boolean; ctrlKey: boolean; metaKey: boolean; shiftKey: boolean }): boolean
```

True when Alt is the only modifier held, the modifier of the shell's shortcuts (Alt+T, Alt+A).

**`isNotebookPath`** · `src/frontend/lib/paths.ts:56-58` · function · ×3 files · ×3 uses

```ts
export function isNotebookPath(path: string): boolean
```

Whether `path` is a notebook the notebook editor opens: an absolute `.ipynb` (kernels and saves need the host path).

**`onFileMove`** · `src/frontend/lib/backend/fileEvents.ts:24-33` · function · ×3 files · ×3 uses

```ts
export function onFileMove(listener: FileMoveListener): () => void
```

Call `listener` for every file moved by this device (`announceFileMove`) or by another one (a `moved_to` change event). Returns the unsubscribe.

**`parseHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:2-8` · function · ×3 files · ×4 uses

```ts
export function parseHistoryFile(historyFile: string): { slug: string | null; filename: string }
```

Split `slug/filename` (project chat) into parts. A bare filename has no slug.

**`pointsBounds`** · `src/frontend/lib/drawing.ts:102-111` · function · ×3 files · ×3 uses

```ts
export function pointsBounds(points: Iterable<readonly number[]>): Bounds | null
```

Bounding box of `[x, y, ...]` points, or null when there are none.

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

**`qualifiedModelIds`** · `src/frontend/lib/models.ts:22-24` · function · ×3 files · ×4 uses

```ts
export function qualifiedModelIds(provider: ModelProvider): string[]
```

A provider's models as `provider_id/model` ids.

**`readToken`** · `src/frontend/lib/palette.ts:43-50` · function · ×3 files · ×6 uses

```ts
export function readToken(name: ColorToken): string
```

Read a role-token value live from the active CSS custom property,
falling back to the matching entry in the palette spec. Use this
for non-DOM consumers (canvas, SVG fills, exports) that need an
actual color string at render time.

**`refresh`** · `src/frontend/lib/resource.ts:202-206` · function · ×3 files · ×3 uses

```ts
export async function refresh<T>(resource: Resource<T>): Promise<void>
```

`invalidate` `resource`, resolving once a value subscribers see is read again. A failed read keeps that value.

**`removeStorage`** · `src/frontend/lib/storage.ts:25-31` · function · ×3 files · ×3 uses

```ts
export function removeStorage(key: string): void
```

`localStorage.removeItem(key)`, silently skipped when storage is unavailable.

**`rewriteImages`** · `src/frontend/lib/backend/urls.ts:42-45` · function · ×3 files · ×3 uses

```ts
export function rewriteImages(content: string, pdfName: string): string
```

Point MinerU's relative `images/<name>` markdown refs at the per-user library cache, keyed by the PDF's stem.

**`saveBlob`** · `src/frontend/lib/download.ts:8-15` · function · ×3 files · ×3 uses

```ts
export function saveBlob(blob: Blob, fileName: string)
```

Save `blob` as `fileName` through an object URL: the `download` attribute of a cross-origin link is ignored.

**`uploadFile`** · `src/frontend/lib/backend/api/index.ts:6` · re-export · ×3 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/uploads.ts`](lib/backend/api/uploads.ts.md#interface-uploadFile)

**`uploadFile`** · `src/frontend/lib/backend/api/uploads.ts:12-15` · function · ×3 files · ×4 uses

```ts
export async function uploadFile(chatId: string, file: File, slug: string | null = null, overwrite = false): Promise<Attachment>
```

**`writeBinaryDocument`** · `src/frontend/lib/backend/api/documents.ts:55-60` · function · ×3 files · ×3 uses

```ts
export async function writeBinaryDocument(slug: string, filename: string, blob: Blob): Promise<ProjectDocument>
```

**`writeBinaryDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](lib/backend/api/documents.ts.md#interface-writeBinaryDocument)

**`A4_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:5` · constant · ×2 files · ×2 uses

```ts
export const A4_ASPECT
```

**`A4_WIDTH`** · `src/frontend/lib/domain/canvasDocument.ts:4` · constant · ×2 files · ×2 uses

```ts
export const A4_WIDTH
```

**`ArchitectureElement`** · `src/frontend/lib/domain/architecture.ts:6-15` · interface · ×2 files · ×3 uses

```ts
export interface ArchitectureElement
```

**`ArchitectureView`** · `src/frontend/lib/domain/architecture.ts:41-54` · interface · ×2 files · ×2 uses

```ts
export interface ArchitectureView
```

**`AttachmentPatch`** · `src/frontend/lib/domain/canvasDocument.ts:61` · type · ×2 files · ×3 uses

```ts
export type AttachmentPatch
```

Fields a placed attachment window may change.

**`Brainstorm`** · `src/frontend/lib/domain/brainstorm.ts:68-71` · type · ×2 files · ×6 uses

```ts
export type Brainstorm
```

The factory's `brainstorm.get` answer with each log's items narrowed to their record's fields and its graph's tokens widened.

**`BrainstormFields`** · `src/frontend/lib/domain/brainstorm.ts:31-47` · interface · ×2 files · ×3 uses

```ts
export interface BrainstormFields extends Record<BrainstormRecordName, object>
```

The fields per record, the factory's items narrowed to what the frontend reads. Refs are item ids; `from` (parent ids) is the
only link between records. Extends the record names so a record the factory adds fails the type check until it is named here.

- decision: answers the questions its `from` names
- plan: `factory_plans` non-empty once its approval started the plan
- specification: `repo` empty = the brainstorm's repo

**`BrainstormGraphNode`** · `src/frontend/lib/domain/brainstorm.ts:65` · type · ×2 files · ×44 uses

```ts
export type BrainstormGraphNode
```

**`BrainstormGraphTokens`** · `src/frontend/lib/domain/brainstorm.ts:64` · type · ×2 files · ×2 uses

```ts
export type BrainstormGraphTokens
```

A graph node's tokens; `cacheRead` and `cacheWrite` absent from an older factory (unknown).

**`BrainstormIdea`** · `src/frontend/lib/domain/brainstorm.ts:50` · type · ×2 files · ×5 uses

```ts
export type BrainstormIdea
```

**`BrainstormRecordName`** · `src/frontend/lib/factory-answers/answers.ts:325` · type · ×2 files · ×7 uses

```ts
export type BrainstormRecordName
```

**`CanvasEndpoint`** · `src/frontend/lib/backend/api/canvases.ts:13` · type · ×2 files · ×5 uses

```ts
export type CanvasEndpoint
```

API path of one canvas's snapshot, `/mutations` and `/stream` routes: the owner's by key, or a share link's.

**`CanvasEndpoint`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](lib/backend/api/canvases.ts.md#interface-CanvasEndpoint)

**`CanvasFrame`** · `src/frontend/lib/domain/canvasDocument.ts:16-23` · interface · ×2 files · ×2 uses

```ts
export interface CanvasFrame
```

**`ContextUsage`** · `src/frontend/lib/domain/threads.ts:103-106` · interface · ×2 files · ×2 uses

```ts
export interface ContextUsage
```

**`Cursor`** · `src/frontend/lib/domain/threads.ts:16` · type · ×2 files · ×1 uses

```ts
export type Cursor
```

Opaque resume point of an event stream: subscribing with it replays every event after it.

**`EditableRecordKind`** · `src/frontend/lib/domain/brainstorm.ts:21` · type · ×2 files · ×4 uses

```ts
export type EditableRecordKind
```

The records a card edits; plan notes are only shown.

**`FALLBACK_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:6` · constant · ×2 files · ×3 uses

```ts
export const FALLBACK_ASPECT
```

**`FactoryListedTask`** · `src/frontend/lib/domain/factory.ts:211-218` · type · ×2 files · ×10 uses

```ts
export type FactoryListedTask
```

The part of a `tasks.list` task the Plans tab reads (parsed by `parseFactoryAnswer("tasks.list")`).

**`FactoryPlan`** · `src/frontend/lib/domain/factory.ts:404` · type · ×2 files · ×3 uses

```ts
export type FactoryPlan
```

`plans.get {plan: <store>}`.

**`FactoryRoundTrigger`** · `src/frontend/lib/domain/factory.ts:260` · type · ×2 files · ×2 uses

```ts
export type FactoryRoundTrigger
```

**`FactoryTier`** · `src/frontend/lib/domain/factory.ts:118` · type · ×2 files · ×11 uses

```ts
export type FactoryTier
```

**`FactoryTimelineData`** · `src/frontend/lib/domain/factory.ts:282-317` · interface · ×2 files · ×5 uses

```ts
export interface FactoryTimelineData
```

`data` of each timeline entry kind: the `factory-*` entry's data unchanged, the coder's and the user's text.

**`FactoryWaveDetail`** · `src/frontend/lib/domain/factory.ts:396-401` · interface · ×2 files · ×2 uses

```ts
export interface FactoryWaveDetail extends Omit<FactoryWave, "tasks">
```

`waves.get` answers `{ wave: FactoryWaveDetail }`.

**`FactoryWaveList`** · `src/frontend/lib/domain/factory.ts:390` · type · ×2 files · ×7 uses

```ts
export type FactoryWaveList
```

`waves.list`; `brainstorm` is null outside a factory session.

**`FactoryWaveReview`** · `src/frontend/lib/domain/factory.ts:339` · type · ×2 files · ×5 uses

```ts
export type FactoryWaveReview
```

One review of a wave's whole diff; its model is `agent.model`.

**`GraphCommit`** · `src/frontend/lib/factory-answers/answers.ts:335` · type · ×2 files · ×3 uses

```ts
export type GraphCommit
```

A merged task's commit: git's short hash and its subject line.

**`HarnessUsage`** · `src/frontend/lib/domain/threads.ts:131-134` · interface · ×2 files · ×3 uses

```ts
export interface HarnessUsage
```

**`KernelSpecInfo`** · `src/frontend/lib/domain/jupyter.ts:2-8` · interface · ×2 files · ×2 uses

```ts
export interface KernelSpecInfo
```

One kernel environment the backend offers for a notebook, see `GET /api/jupyter/kernelspecs`.

**`KernelSpecs`** · `src/frontend/lib/domain/jupyter.ts:10-14` · interface · ×2 files · ×5 uses

```ts
export interface KernelSpecs
```

**`MEMORY_TOOL_NAMES`** · `src/frontend/lib/domain/memoryTool.ts:7` · constant · ×2 files · ×2 uses

```ts
export const MEMORY_TOOL_NAMES
```

The memory tools' names; the backend expands the chat's `memory` toggle into these.

**`MapAgentView`** · `src/frontend/lib/factory-answers/answers.ts:768-776` · interface · ×2 files · ×2 uses

```ts
export interface MapAgentView
```

`note` only when the map cannot be read: then `parts` is empty.

**`MapViewPart`** · `src/frontend/lib/factory-answers/answers.ts:766` · type · ×2 files · ×5 uses

```ts
export type MapViewPart
```

One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always part.

**`MapViewRole`** · `src/frontend/lib/factory-answers/answers.ts:762` · type · ×2 files · ×4 uses

```ts
export type MapViewRole
```

**`MaybeKnown`** · `src/frontend/lib/domain/factory.ts:461` · type · ×2 files · ×4 uses

```ts
export type MaybeKnown
```

A cost, time or token count as the factory answers it: null or absent while unknown.

**`Model`** · `src/frontend/lib/domain/threads.ts:41-46` · interface · ×2 files · ×2 uses

```ts
export interface Model
```

**`NestedCanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:40-44` · type · ×2 files · ×3 uses

```ts
export type NestedCanvasAttachment
```

**`OpenSecretRequest`** · `src/frontend/lib/domain/threads.ts:300-306` · interface · ×2 files · ×3 uses

```ts
export interface OpenSecretRequest
```

A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the engine's).

**`PI_MODEL_SOURCE`** · `src/frontend/lib/models.ts:6` · constant · ×2 files · ×2 uses

```ts
export const PI_MODEL_SOURCE
```

`source` of the catalog row holding every Pi gateway pick (backend `pi_models.SOURCE`).

**`PI_PROVIDER_LABEL`** · `src/frontend/lib/models.ts:8` · constant · ×2 files · ×6 uses

```ts
export const PI_PROVIDER_LABEL
```

Label of that row, one selector tab listing `<pi-provider>/<model>` (backend `pi_models.PROVIDER_LABEL`).

**`Pair`** · `src/frontend/lib/domain/pairs.ts:4-11` · interface · ×2 files · ×5 uses

```ts
export interface Pair
```

One question and its answer. Messages alternate user, assistant, so a pair starts at an even message index.

**`PiCatalog`** · `src/frontend/lib/domain/types.ts:217-227` · interface · ×2 files · ×3 uses

```ts
export interface PiCatalog
```

**`PiFileScope`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](lib/backend/api/pi.ts.md#interface-PiFileScope)

**`PiFileScope`** · `src/frontend/lib/backend/api/pi.ts:11` · type · ×2 files · ×4 uses

```ts
export type PiFileScope
```

Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd).

**`PiView`** · `src/frontend/lib/domain/types.ts:264-266` · type · ×2 files · ×3 uses

```ts
export type PiView
```

What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null until its
first message creates one. Legacy: a tab naming a Pi session from before agent threads (`sessionId`), read only until that
session is imported as a thread.

**`Rect`** · `src/frontend/lib/domain/edgeRouting.ts:16-19` · interface · ×2 files · ×3 uses

```ts
export interface Rect extends Point
```

**`RoleSum`** · `src/frontend/lib/factory-answers/answers.ts:439-444` · interface · ×2 files · ×3 uses

```ts
export interface RoleSum
```

Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and `cost` as `sumKnown`.

**`TIERS`** · `src/frontend/lib/factory-answers/answers.ts:82` · constant · ×2 files · ×2 uses

```ts
export const TIERS
```

The model tiers a project names; `roles` say which role runs on which.

**`TexProject`** · `src/frontend/lib/domain/latex.ts:27-31` · interface · ×2 files · ×2 uses

```ts
export interface TexProject
```

The LaTeX project a file belongs to.

- `folder` is the project folder (the root's folder), the chat and the rebuild watch are keyed by it
- `root` is the `.tex` that builds, null when no rule found one
- `candidates` are the root `.tex` files a picker offers when `root` is null (empty for non-`.tex` files)

**`ThemeName`** · `src/frontend/lib/palette.ts:23` · type · ×2 files · ×2 uses

```ts
export type ThemeName
```

**`ThreadCommand`** · `src/frontend/lib/domain/threads.ts:267-271` · interface · ×2 files · ×1 uses

```ts
export interface ThreadCommand
```

A harness command (Pi `/compact`, extension commands).

**`ThreadListFilter`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-ThreadListFilter)

**`ThreadListFilter`** · `src/frontend/lib/backend/api/threads.ts:11-14` · interface · ×2 files · ×7 uses

```ts
export interface ThreadListFilter
```

**`ThreadSearchResult`** · `src/frontend/lib/domain/threads.ts:261-264` · interface · ×2 files · ×1 uses

```ts
export interface ThreadSearchResult
```

**`ThreadUsage`** · `src/frontend/lib/domain/threads.ts:116-122` · interface · ×2 files · ×3 uses

```ts
export interface ThreadUsage
```

The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null when the harness reports none.

**`ToolName`** · `src/frontend/lib/domain/types.ts:31` · type · ×2 files · ×11 uses

```ts
export type ToolName
```

The tools this build can actually offer the model.

**`TurnId`** · `src/frontend/lib/domain/threads.ts:12` · type · ×2 files · ×6 uses

```ts
export type TurnId
```

**`activeThemeName`** · `src/frontend/lib/palette.ts:32-35` · function · ×2 files · ×2 uses

```ts
export function activeThemeName(): ThemeName
```

**`addFileRoot`** · `src/frontend/lib/backend/api/fileroots.ts:23-25` · function · ×2 files · ×2 uses

```ts
export async function addFileRoot(path: string): Promise<RootTree>
```

**`addFileRoot`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](lib/backend/api/fileroots.ts.md#interface-addFileRoot)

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

Defined in [`src/frontend/lib/backend/api/architecture.ts`](lib/backend/api/architecture.ts.md#interface-applyArchitectureOperations)

**`architectureResource`** · `src/frontend/lib/backend/resources.ts:99` · constant · ×2 files · ×6 uses

```ts
export const architectureResource
```

A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives.

**`catalogOffering`** · `src/frontend/lib/models.ts:33-40` · function · ×2 files · ×2 uses

```ts
export function catalogOffering(models: ModelsResponse, gatewayIds: ReadonlySet<string>): ModelsResponse
```

`models` with only the entries whose gateway id is in `gatewayIds`, for a pick list of what a runtime offers.

**`createChatStream`** · `src/frontend/lib/backend/api/chat.ts:9-28` · function · ×2 files · ×2 uses

```ts
export function createChatStream(req: ChatRequest): SSEStreamResult
```

Tools and tool options are sent only when at least one tool is offered.

**`createChatStream`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](lib/backend/api/chat.ts.md#interface-createChatStream)

**`currentConnectionPool`** · `src/frontend/lib/backend/api/http.ts:52-54` · function · ×2 files · ×2 uses

```ts
export function currentConnectionPool(): number
```

**`currentConnectionPool`** · `src/frontend/lib/backend/api/index.ts:2` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/http.ts`](lib/backend/api/http.ts.md#interface-currentConnectionPool)

**`deleteThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-deleteThread)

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

Defined in [`src/frontend/lib/backend/api/git.ts`](lib/backend/api/git.ts.md#interface-fetchRootDiffFiles)

**`fetchThreadHistory`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-fetchThreadHistory)

**`fetchThreadHistory`** · `src/frontend/lib/backend/api/threads.ts:100-103` · function · ×2 files · ×2 uses

```ts
export async function fetchThreadHistory(threadId: ThreadId, signal?: AbortSignal): Promise<LegacySessionItems>
```

An imported thread's history before the import, read from its original file (contract imported-threads).

**`fetchThreads`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-fetchThreads)

**`fetchThreads`** · `src/frontend/lib/backend/api/threads.ts:46-48` · function · ×2 files · ×2 uses

```ts
export function fetchThreads(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ThreadSummary[]>
```

**`fileRootsEnabledResource`** · `src/frontend/lib/backend/resources.ts:40` · constant · ×2 files · ×3 uses

```ts
export const fileRootsEnabledResource
```

Whether any file root is mounted.

**`formatKnown`** · `src/frontend/lib/domain/factory.ts:464-466` · function · ×2 files · ×4 uses

```ts
export function formatKnown(value: MaybeKnown, format: (known: number) => string): string
```

`format(value)`, or `UNKNOWN_MARK` for an unknown value.

**`fuzzyScore`** · `src/frontend/lib/fuzzy.ts:9-29` · function · ×2 files · ×2 uses

```ts
export function fuzzyScore(text: string, query: string): number | null
```

Subsequence fuzzy scorer shared by the file pickers. Returns `null` when the
query is not a subsequence of the text; higher scores rank better. Adjacent
matches and word-boundary hits (after `/`, space, `-`, `_`) are rewarded, and
longer texts are mildly penalised so tighter matches float to the top.

**`inkOutlinePath`** · `src/frontend/lib/drawing.ts:64-66` · function · ×2 files · ×2 uses

```ts
export function inkOutlinePath(points: number[][], size: number, highlight: boolean): string
```

SVG outline of a pen or highlighter stroke.

**`interruptThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-interruptThread)

**`interruptThread`** · `src/frontend/lib/backend/api/threads.ts:132-134` · function · ×2 files · ×2 uses

```ts
export function interruptThread(threadId: ThreadId): Promise<void>
```

**`isDiskPath`** · `src/frontend/lib/paths.ts:61` · constant · ×2 files · ×4 uses

```ts
export const isDiskPath
```

Disk paths are absolute, a stored key like `project/notes.md` is not and gets its change events from the sync feed.

**`leaveConnectionPool`** · `src/frontend/lib/backend/api/http.ts:57-59` · function · ×2 files · ×2 uses

```ts
export function leaveConnectionPool(pool: number): void
```

Send later requests over a fresh connection, once per stuck pool however many callers report it.

**`leaveConnectionPool`** · `src/frontend/lib/backend/api/index.ts:2` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/http.ts`](lib/backend/api/http.ts.md#interface-leaveConnectionPool)

**`loadChatHistory`** · `src/frontend/lib/backend/api/chat.ts:38-40` · function · ×2 files · ×2 uses

```ts
export async function loadChatHistory(filename: string): Promise<ChatHistory>
```

**`loadChatHistory`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](lib/backend/api/chat.ts.md#interface-loadChatHistory)

**`modelsResource`** · `src/frontend/lib/backend/resources.ts:28` · constant · ×2 files · ×3 uses

```ts
export const modelsResource
```

**`notesResource`** · `src/frontend/lib/backend/resources.ts:73` · constant · ×2 files · ×2 uses

```ts
export const notesResource
```

Canvases and notes outside any project.

**`offsetToCamera`** · `src/frontend/lib/domain/viewport.ts:25-31` · function · ×2 files · ×4 uses

```ts
export function offsetToCamera(offset: Point, scale: number, viewport: ViewportSize): InfiniteViewportCamera
```

Inverse of `cameraToOffset` at a given scale.

**`pairMessages`** · `src/frontend/lib/domain/pairs.ts:14-21` · function · ×2 files · ×2 uses

```ts
export function pairMessages(messages: Message[]): Pair[]
```

Pair user/assistant messages, padding a missing assistant reply with an empty one.

**`parseCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:194-200` · function · ×2 files · ×2 uses

```ts
export function parseCanvasDoc(text: string): CanvasDocument
```

Parse and migrate a saved canvas, returning an empty document for invalid JSON or unknown versions.

**`parsePatch`** · `src/frontend/lib/diff.ts:70-72` · function · ×2 files · ×2 uses

```ts
export function parsePatch(patch: string): PatchLine[]
```

Display lines of a unified patch with line numbers, every file's lines in order, file headers dropped.

**`penPressure`** · `src/frontend/lib/drawing.ts:83-85` · function · ×2 files · ×2 uses

```ts
export function penPressure(e: { pressure: number }): number
```

Pen pressure of a pointer event, with a mid value for mice and pens that report none.

**`pinThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-pinThread)

**`pinThread`** · `src/frontend/lib/backend/api/threads.ts:140-142` · function · ×2 files · ×2 uses

```ts
export function pinThread(threadId: ThreadId, pinned: boolean): Promise<void>
```

**`pointInPolygon`** · `src/frontend/lib/drawing.ts:16-24` · function · ×2 files · ×2 uses

```ts
export function pointInPolygon(x: number, y: number, poly: [number, number][]): boolean
```

Ray-casting point-in-polygon test, used by the lasso selection tools.

**`prepareWorkbench`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](lib/backend/api/workbench.ts.md#interface-prepareWorkbench)

**`prepareWorkbench`** · `src/frontend/lib/backend/api/workbench.ts:16-18` · function · ×2 files · ×2 uses

```ts
export function prepareWorkbench(path: string): Promise<PreparedWorkbench>
```

Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back.

**`readMemory`** · `src/frontend/lib/backend/api/index.ts:14` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/memory.ts`](lib/backend/api/memory.ts.md#interface-readMemory)

**`readMemory`** · `src/frontend/lib/backend/api/memory.ts:12-14` · function · ×2 files · ×2 uses

```ts
export async function readMemory(memoryStore: string, path: string): Promise<MemoryRead>
```

A memory's description and active facts, or a document's text when `path` ends in `.md`.

**`readStorageOrMemory`** · `src/frontend/lib/storage.ts:47-49` · function · ×2 files · ×2 uses

```ts
export function readStorageOrMemory(key: string): string | null
```

The value under `key`: the one this tab could not store, else the stored one.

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

Defined in [`src/frontend/lib/backend/api/documents.ts`](lib/backend/api/documents.ts.md#interface-removeDocument)

**`renderPageToPng`** · `src/frontend/lib/canvasExport.ts:179-193` · function · ×2 files · ×2 uses

```ts
export async function renderPageToPng(
  strokes: StrokeData[],
  pageX: number,
  pageY: number,
  pageW: number,
  pageH: number,
  images: EmbedRect[] = [],
  texts: TextData[] = [],
  canvasImages: CanvasEmbedRect[] = [],
): Promise<Uint8Array>
```

Page region as PNG bytes on white. Embeds are fetched images plus already-decoded canvas images.

**`resolveLocalFileHref`** · `src/frontend/lib/fileLinks.ts:12-25` · function · ×2 files · ×2 uses

```ts
export function resolveLocalFileHref(href: string, base: string): string | null
```

Absolute path a markdown link or inline code names, null for anything else (URLs, anchors, API paths).

- Relative paths resolve against `base`, a trailing `:line[:col]` is dropped, `~/` stays for the file API to expand

**`resourceFamily`** · `src/frontend/lib/resource.ts:188-199` · function · ×2 files · ×2 uses

```ts
export function resourceFamily<T>(read: (key: string, signal: AbortSignal) => Promise<T>): ResourceFamily<T>
```

One resource per key, created on first use, e.g. the reasoning levels of each model.

**`rootTreeResource`** · `src/frontend/lib/backend/resources.ts:90` · constant · ×2 files · ×2 uses

```ts
export const rootTreeResource
```

The file mounts' tree, keyed by the worktree paths shown instead of their clones joined with newlines.

**`selectorIdOf`** · `src/frontend/lib/models.ts:27-30` · function · ×2 files · ×2 uses

```ts
export function selectorIdOf(models: ModelsResponse, gatewayId: string): string
```

The catalog's selector id for the gateway's `<provider>/<id>`, that id itself when no catalog entry names it.

**`serializeCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:202-204` · function · ×2 files · ×3 uses

```ts
export function serializeCanvasDoc(doc: CanvasDocument): string
```

**`shortPath`** · `src/frontend/lib/paths.ts:14-16` · function · ×2 files · ×3 uses

```ts
export function shortPath(path: string): string
```

`path` with a home directory shown as `~`.

**`subscribeToChanges`** · `src/frontend/lib/backend/syncStream.ts:118-126` · function · ×2 files · ×2 uses

```ts
export function subscribeToChanges(listener: Listener, { ownDevice = false }: { ownDevice?: boolean } = {}): () => void
```

Subscribe to this user's change feed, to other devices' changes only unless `ownDevice`. Returns an unsubscribe function.

**`switchColors`** · `src/frontend/lib/themeTransition.ts:29-35` · function · ×2 files · ×2 uses

```ts
export function switchColors(applyColors: () => void)
```

Apply a color change through the theme bloom: the new palette reveals from the viewport center.

- `applyColors` must update the DOM synchronously (wrap React state in `flushSync`)
- A switch during a running bloom waits for it to finish, instead of skipping it to its end state
- Falls back to an instant change without View Transitions or with reduced motion

**`trackPointer`** · `src/frontend/lib/pointer.ts:2-18` · function · ×2 files · ×2 uses

```ts
export function trackPointer(move: ((event: PointerEvent) => void) | null, end: (cancelled: boolean) => void): () => void
```

Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the tracking early, as a cancel.

**`waveStageLabel`** · `src/frontend/lib/domain/factory.ts:428-431` · function · ×2 files · ×2 uses

```ts
export function waveStageLabel(wave: Pick<FactoryWave, "stage" | "reason" | "interrupted">): string
```

A wave's stage as the board and a Pi tab show it: interrupted over the stage, a blocked wave's reason after it.

**`workbenchKindOf`** · `src/frontend/lib/domain/workbench.ts:11-16` · function · ×2 files · ×6 uses

```ts
export function workbenchKindOf(path: string): WorkbenchKind | null
```

The workbench kind of the file at `path` by its extension: `.tex .bib .sty .cls` LaTeX, `.md` Markdown, else null.

**`writeArchitectureSource`** · `src/frontend/lib/backend/api/architecture.ts:23-25` · function · ×2 files · ×2 uses

```ts
export function writeArchitectureSource(slug: string, path: string, content: string): Promise<ArchitectureWorkspace>
```

Replaces `path` with `content`; rejected unless the model then parses without errors.

**`writeArchitectureSource`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](lib/backend/api/architecture.ts.md#interface-writeArchitectureSource)

**`writeStorageOrMemory`** · `src/frontend/lib/storage.ts:52-59` · function · ×2 files · ×2 uses

```ts
export function writeStorageOrMemory(key: string, value: string | null): void
```

Store `value` under `key` (null removes it); kept in memory for this tab when `localStorage` refuses it.

**`AgentRow`** · `src/frontend/lib/factory-answers/answers.ts:630-646` · interface · ×1 files · ×4 uses

```ts
export interface AgentRow extends AgentRun
```

One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it.

**`ArchitectureTreeEntry`** · `src/frontend/lib/domain/architecture.ts:70-76` · interface · ×1 files · ×3 uses

```ts
export interface ArchitectureTreeEntry
```

How a source file is listed, from what it declares: a system declares one
top-level element (`backend/backend.c4`), a module one element extending
another file's (`backend/api.c4`), a view file only views.

**`ArchitectureViewNode`** · `src/frontend/lib/domain/architecture.ts:17-28` · interface · ×1 files · ×1 uses

```ts
export interface ArchitectureViewNode
```

**`AskAnswerChoice`** · `src/frontend/lib/domain/decisions.ts:56` · type · ×1 files · ×2 uses

```ts
export type AskAnswerChoice
```

Exactly one: an option's index, or the owner's own non-empty text.

**`BRAINSTORM_DIFF_TYPE`** · `src/frontend/lib/domain/brainstorm.ts:79` · constant · ×1 files · ×1 uses

```ts
export const BRAINSTORM_DIFF_TYPE
```

The Pi custom message type of the diff the supervisor received at a turn.

**`Bounds`** · `src/frontend/lib/drawing.ts:99` · interface · ×1 files · ×2 uses

```ts
export interface Bounds
```

**`BrainstormPlan`** · `src/frontend/lib/domain/brainstorm.ts:53` · type · ×1 files · ×4 uses

```ts
export type BrainstormPlan
```

**`BrainstormQuestion`** · `src/frontend/lib/domain/brainstorm.ts:51` · type · ×1 files · ×1 uses

```ts
export type BrainstormQuestion
```

**`BranchChild`** · `src/frontend/lib/domain/histories.ts:15-18` · interface · ×1 files · ×1 uses

```ts
export interface BranchChild
```

**`CANVAS_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:7` · constant · ×1 files · ×2 uses

```ts
export const CANVAS_ASPECT
```

**`CANVAS_COLLECTIONS`** · `src/frontend/lib/domain/canvasDocument.ts:86` · constant · ×1 files · ×1 uses

```ts
export const CANVAS_COLLECTIONS
```

The document's id-keyed entity arrays. Order is the order mutations are derived in.

**`COLLECTION_KIND`** · `src/frontend/lib/domain/canvasDocument.ts:99-104` · constant · ×1 files · ×1 uses

```ts
export const COLLECTION_KIND: Record<CanvasCollection, CanvasEntityKind>
```

**`CONTEXT_PART_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:512` · constant · ×1 files · ×1 uses

```ts
export const CONTEXT_PART_KINDS
```

Every kind of part in an agent's first context.

**`CORNER_RADIUS`** · `src/frontend/lib/domain/edgeRouting.ts:309` · constant · ×1 files · ×1 uses

```ts
export const CORNER_RADIUS
```

Orthogonal connector, like a flowchart: leave each card perpendicular to its
side. Facing sides give a Z whose middle lane `bend` shifts along the axis;
perpendicular sides give a single L. Corners are rounded.

**`CanvasAcceptedBatch`** · `src/frontend/lib/domain/canvasDocument.ts:115-119` · interface · ×1 files · ×1 uses

```ts
export interface CanvasAcceptedBatch
```

**`CanvasCollection`** · `src/frontend/lib/domain/canvasDocument.ts:87` · type · ×1 files · ×1 uses

```ts
export type CanvasCollection
```

**`CanvasEmbedRect`** · `src/frontend/lib/canvasExport.ts:88-94` · interface · ×1 files · ×1 uses

```ts
export interface CanvasEmbedRect
```

A rendered PDF page already lives in a same-origin canvas. Reuse that decoded
bitmap for whiteboard screenshots instead of fetching and rendering its source again.

**`CanvasMutation`** · `src/frontend/lib/domain/canvasDocument.ts:107-113` · interface · ×1 files · ×7 uses

```ts
export interface CanvasMutation
```

One canvas change: upsert sets `value` on entity `id`, delete omits it.

**`CanvasText`** · `src/frontend/lib/domain/canvasDocument.ts:63-72` · interface · ×1 files · ×2 uses

```ts
export interface CanvasText
```

**`Capability`** · `src/frontend/lib/domain/threads.ts:20-37` · type · ×1 files · ×0 uses

```ts
export type Capability
```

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

Defined in [`src/frontend/lib/backend/api/chat.ts`](lib/backend/api/chat.ts.md#interface-ChatSearchHit)

**`ChatSearchMatch`** · `src/frontend/lib/backend/api/chat.ts:79-84` · interface · ×1 files · ×1 uses

```ts
export interface ChatSearchMatch
```

One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text.

**`ChatSearchMatch`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](lib/backend/api/chat.ts.md#interface-ChatSearchMatch)

**`ContextPartKind`** · `src/frontend/lib/factory-answers/answers.ts:513` · type · ×1 files · ×1 uses

```ts
export type ContextPartKind
```

**`DIFF_RECORDS`** · `src/frontend/lib/domain/brainstorm.ts:84` · constant · ×1 files · ×1 uses

```ts
export const DIFF_RECORDS
```

**`DecidedEntry`** · `src/frontend/lib/domain/decisions.ts:66-76` · interface · ×1 files · ×6 uses

```ts
export interface DecidedEntry
```

A decision taken without the owner; `id` is `recorded:<uuid>` or `factory:<key>`.

**`DialogRequest`** · `src/frontend/lib/domain/threads.ts:144-154` · type · ×1 files · ×1 uses

```ts
export type DialogRequest
```

`kind` input covers Pi's editor dialog too (`multiline`).

**`DirectoryListing`** · `src/frontend/lib/domain/files.ts:43-47` · interface · ×1 files · ×1 uses

```ts
export interface DirectoryListing
```

Subdirectories of `path` on the backend host; `parent` is null at the filesystem root.

**`EDITABLE_FIELDS`** · `src/frontend/lib/domain/brainstorm.ts:101-114` · constant · ×1 files · ×3 uses

```ts
export const EDITABLE_FIELDS: EditableFields
```

The one table of what a card edits: its title field and its text fields.

**`EdgeAttachment`** · `src/frontend/lib/domain/edgeRouting.ts:201-204` · interface · ×1 files · ×2 uses

```ts
export interface EdgeAttachment
```

**`ErrorLog`** · `src/frontend/lib/factory-answers/answers.ts:573-578` · type · ×1 files · ×3 uses

```ts
export type ErrorLog
```

Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider` them per provider ("unknown" for null).

**`FACTORY_REPO`** · `src/frontend/lib/domain/factory.ts:68` · constant · ×1 files · ×2 uses

```ts
export const FACTORY_REPO
```

The factory's own repository: `release.status` and `release.promote` compare and promote its master.

**`FACTORY_TIERS`** · `src/frontend/lib/domain/factory.ts:122` · constant · ×1 files · ×5 uses

```ts
export const FACTORY_TIERS
```

**`FactoryActions`** · `src/frontend/lib/domain/factory.ts:63-65` · interface · ×1 files · ×4 uses

```ts
export interface FactoryActions
```

`GET /api/factory/actions`: the core's `ACTIONS`.

**`FactoryConfig`** · `src/frontend/lib/domain/factory.ts:155-160` · interface · ×1 files · ×2 uses

```ts
export interface FactoryConfig
```

`config.get`: the repo's `factory.yaml`, or a draft of one with the files it was drawn from.

**`FactoryModelList`** · `src/frontend/lib/domain/factory.ts:109-111` · interface · ×1 files · ×2 uses

```ts
export interface FactoryModelList
```

`models.get` and `models.set`: the user's factory models (`provider/model` ids), the only ones a task may use.

**`FactoryOrchestrator`** · `src/frontend/lib/domain/factory.ts:380` · type · ×1 files · ×1 uses

```ts
export type FactoryOrchestrator
```

A wave's orchestrator; `wave` (its wave's id) is its key.

**`FactoryParamSchema`** · `src/frontend/lib/domain/factory.ts:45-52` · interface · ×1 files · ×1 uses

```ts
export interface FactoryParamSchema
```

A JSON schema of one parameter of an action, the keys the core uses.

**`FactoryPlanSpecification`** · `src/frontend/lib/domain/factory.ts:406` · type · ×1 files · ×1 uses

```ts
export type FactoryPlanSpecification
```

A specification of a plan with what it cost (dollars) and its waves' tags, oldest first.

**`FactoryPlanWave`** · `src/frontend/lib/domain/factory.ts:408` · type · ×1 files · ×3 uses

```ts
export type FactoryPlanWave
```

A declared wave of a plan; `cost` in dollars.

**`FactoryPreview`** · `src/frontend/lib/domain/factory.ts:254-258` · interface · ×1 files · ×1 uses

```ts
export interface FactoryPreview
```

**`FactoryReleaseStatus`** · `src/frontend/lib/domain/factory.ts:86-100` · interface · ×1 files · ×3 uses

```ts
export interface FactoryReleaseStatus
```

`release.status`: the release the factory runs against its master, what runs, the last promotion.

**`FactoryRepoAdd`** · `src/frontend/lib/domain/factory.ts:103-106` · interface · ×1 files · ×1 uses

```ts
export interface FactoryRepoAdd
```

`repos.add`: the repo it registered (the primary checkout of the path given) and every registered one.

**`FactoryRepoSettings`** · `src/frontend/lib/domain/factory.ts:148-152` · interface · ×1 files · ×5 uses

```ts
export interface FactoryRepoSettings
```

`settings.get` and `settings.set`.

**`FactoryResolvedSettings`** · `src/frontend/lib/domain/factory.ts:133-137` · interface · ×1 files · ×2 uses

```ts
export interface FactoryResolvedSettings extends Pick<FactorySettings, "maxRounds">
```

A repo's settings over the defaults, with `preview`, which only gigachad reads (the core's `ResolvedSettings`).

**`FactoryRoles`** · `src/frontend/lib/domain/factory.ts:130` · type · ×1 files · ×2 uses

```ts
export type FactoryRoles
```

The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default.

**`FactoryStoredSettings`** · `src/frontend/lib/domain/factory.ts:140-145` · type · ×1 files · ×1 uses

```ts
export type FactoryStoredSettings
```

What a repo's settings file holds: only the keys set (the core's `StoredSettings`).

**`FactoryTaskAction`** · `src/frontend/lib/domain/factory.ts:42` · type · ×1 files · ×1 uses

```ts
export type FactoryTaskAction
```

The task actions the core would accept for a task now, as `FactoryTask.actions` lists them.

**`FactoryTaskCommand`** · `src/frontend/lib/domain/factory.ts:239` · type · ×1 files · ×3 uses

```ts
export type FactoryTaskCommand
```

Transitions the core takes with the task id alone (`tasks.<command>`).

**`FactoryTaskDiff`** · `src/frontend/lib/domain/factory.ts:242-246` · interface · ×1 files · ×2 uses

```ts
export interface FactoryTaskDiff
```

The backend's diff of the task's code (its branch, or its worktree while that still holds the branch) against where it branched off its target.

**`FactoryTaskOverrides`** · `src/frontend/lib/domain/factory.ts:226` · type · ×1 files · ×2 uses

```ts
export type FactoryTaskOverrides
```

Settings over the repo's stored ones for one new task.

**`FactoryTaskRemoval`** · `src/frontend/lib/domain/factory.ts:249-252` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTaskRemoval
```

`tasks.remove`: the removed id and, under `force`, what work it dropped.

**`FactoryTaskStart`** · `src/frontend/lib/domain/factory.ts:229-236` · interface · ×1 files · ×2 uses

```ts
export interface FactoryTaskStart
```

The params of `tasks.start`.

**`FactoryTaskState`** · `src/frontend/lib/domain/factory.ts:162` · type · ×1 files · ×2 uses

```ts
export type FactoryTaskState
```

**`FactoryTierModels`** · `src/frontend/lib/domain/factory.ts:125` · type · ×1 files · ×2 uses

```ts
export type FactoryTierModels
```

The model (`provider/model`) of each tier.

**`FactoryTimeline`** · `src/frontend/lib/domain/factory.ts:327-330` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTimeline
```

`tasks.timeline`: the entries after `since`, `next` the cursor for the following read.

**`FactoryTree`** · `src/frontend/lib/domain/factory.ts:365` · type · ×1 files · ×1 uses

```ts
export type FactoryTree
```

The factory tree, grouped by the factory.

- `now`: work at it or waiting for a ruling, what needs the supervisor first; empty: the factory is idle
- `plans`: the brainstorm row, then each open plan with its architect, scouts and waves
- `history`: closed rows, newest end first

**`FactoryWaveMessage`** · `src/frontend/lib/domain/factory.ts:411-414` · interface · ×1 files · ×1 uses

```ts
export interface FactoryWaveMessage
```

`waves.message {id: <wave id>, text}`: `question` is the orchestrator's open question it answers, null when none was open.

**`FactoryWaveStage`** · `src/frontend/lib/domain/factory.ts:333` · type · ×1 files · ×1 uses

```ts
export type FactoryWaveStage
```

Where a wave is: a rejected wave is `blocked` with reason `rejected`.

**`FileKind`** · `src/frontend/lib/paths.ts:37` · type · ×1 files · ×1 uses

```ts
export type FileKind
```

**`FileMove`** · `src/frontend/lib/backend/fileEvents.ts:6-9` · interface · ×1 files · ×1 uses

```ts
export interface FileMove
```

A file that changed its path: `from` and `to` are absolute paths.

**`FiveNumbers`** · `src/frontend/lib/factory-answers/answers.ts:493` · type · ×1 files · ×1 uses

```ts
export type FiveNumbers
```

Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default).

**`GateKind`** · `src/frontend/lib/factory-answers/answers.ts:515` · type · ×1 files · ×1 uses

```ts
export type GateKind
```

**`GateTime`** · `src/frontend/lib/factory-answers/answers.ts:538` · type · ×1 files · ×1 uses

```ts
export type GateTime
```

Summed over gate facts; parallel gates overlap, so not part of the partition.

**`GraphNodeKind`** · `src/frontend/lib/factory-answers/answers.ts:328` · type · ×1 files · ×3 uses

```ts
export type GraphNodeKind
```

**`GraphSpan`** · `src/frontend/lib/factory-answers/answers.ts:333` · type · ×1 files · ×2 uses

```ts
export type GraphSpan
```

ISO times; `end` null while it runs or does not rest, never earlier than `start`.

**`ImageRef`** · `src/frontend/lib/domain/threads.ts:88-91` · interface · ×1 files · ×1 uses

```ts
export interface ImageRef
```

**`ImportableSession`** · `src/frontend/lib/domain/threads.ts:250-259` · interface · ×1 files · ×3 uses

```ts
export interface ImportableSession
```

An interactive Pi or OMP session file not imported yet (contract pi-tab-threads); `importSession` makes it a thread.

**`ImportedFrom`** · `src/frontend/lib/domain/threads.ts:241-247` · interface · ×1 files · ×0 uses

```ts
export interface ImportedFrom
```

**`InsightLane`** · `src/frontend/lib/factory-answers/answers.ts:589` · type · ×1 files · ×6 uses

```ts
export type InsightLane
```

One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown.

**`InsightOutlier`** · `src/frontend/lib/factory-answers/answers.ts:497` · type · ×1 files · ×4 uses

```ts
export type InsightOutlier
```

An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `<type>:<id>` handle. Never on cost.

**`Insights`** · `src/frontend/lib/factory-answers/answers.ts:593-622` · interface · ×1 files · ×4 uses

```ts
export interface Insights
```

The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave, `trend` only for all.

**`KIND_COLLECTION`** · `src/frontend/lib/domain/canvasDocument.ts:92-97` · constant · ×1 files · ×1 uses

```ts
export const KIND_COLLECTION: Record<CanvasEntityKind, CanvasCollection>
```

**`KanbanColumnId`** · `src/frontend/lib/domain/projects.ts:12` · type · ×1 files · ×11 uses

```ts
export type KanbanColumnId
```

**`LOCAL_BACKEND_API_BASE`** · `src/frontend/lib/backend/config.ts:12` · constant · ×1 files · ×1 uses

```ts
export const LOCAL_BACKEND_API_BASE
```

**`LOOPBACK_HOSTNAMES`** · `src/frontend/lib/backend/config.ts:11` · constant · ×1 files · ×1 uses

```ts
export const LOOPBACK_HOSTNAMES
```

Page hostnames on which the browser talks to the local dev backend directly.

**`LatexBuild`** · `src/frontend/lib/domain/latex.ts:11-18` · interface · ×1 files · ×1 uses

```ts
export interface LatexBuild
```

**`LatexIssue`** · `src/frontend/lib/domain/latex.ts:3-9` · interface · ×1 files · ×1 uses

```ts
export interface LatexIssue
```

**`LatexPrimitive`** · `src/frontend/lib/domain/latex.ts:67-76` · interface · ×1 files · ×4 uses

```ts
export interface LatexPrimitive
```

One slide primitive of a template set: `id` is `<group>/<name>`, `group_label` the group's heading, `summary` a one-line plain-text description, `text` the frame to insert, `preview` the version of its preview image, null without one.

**`LatexTemplates`** · `src/frontend/lib/domain/latex.ts:79-82` · interface · ×1 files · ×2 uses

```ts
export interface LatexTemplates
```

The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty.

**`LearnDeleteMode`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](lib/backend/api/learn.ts.md#interface-LearnDeleteMode)

**`LearnDeleteMode`** · `src/frontend/lib/backend/api/learn.ts:22` · type · ×1 files · ×2 uses

```ts
export type LearnDeleteMode
```

How a learn session is deleted: its Knowledge stays in the graph, or (LearnHarness's "Also remove its graph traces") goes too.

**`LegacySessionItems`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-LegacySessionItems)

**`LegacySessionItems`** · `src/frontend/lib/backend/api/threads.ts:69-73` · interface · ×1 files · ×1 uses

```ts
export interface LegacySessionItems
```

**`MEMORY_MCP_PREFIX`** · `src/frontend/lib/domain/memoryTool.ts:10` · constant · ×1 files · ×1 uses

```ts
export const MEMORY_MCP_PREFIX
```

How Pi names the memory MCP server's tools: `mcp__<server>__<tool>`.

**`MemoryListing`** · `src/frontend/lib/domain/memory.ts:20-25` · interface · ×1 files · ×1 uses

```ts
export interface MemoryListing
```

One level of a root or memory_store: `memory_stores` are root-relative, everything else memory_store-relative.

**`MemoryOp`** · `src/frontend/lib/domain/memory.ts:40-45` · type · ×1 files · ×1 uses

```ts
export type MemoryOp
```

One write of a batch. `update` replaces a fact under a new id, `retire` hides it, `describe` sets a memory's description.

**`MemoryOpLine`** · `src/frontend/lib/domain/memoryTool.ts:15-19` · interface · ×1 files · ×1 uses

```ts
export interface MemoryOpLine
```

One op of an `apply_memory_ops` call: `marker` (`+`, `~`, `−`, `write_doc`, `describe`), `ref` the id or path it names.

**`MemoryOpResult`** · `src/frontend/lib/domain/memory.ts:48-50` · type · ×1 files · ×1 uses

```ts
export type MemoryOpResult
```

Outcome of one op, in batch order; `id` is the new fact's id for add and update.

**`MemoryRead`** · `src/frontend/lib/domain/memory.ts:35-37` · type · ×1 files · ×1 uses

```ts
export type MemoryRead
```

**`NewThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-NewThread)

**`NewThread`** · `src/frontend/lib/backend/api/threads.ts:16-22` · interface · ×1 files · ×1 uses

```ts
export interface NewThread
```

**`OpenedWorkbenchChat`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](lib/backend/api/workbench.ts.md#interface-OpenedWorkbenchChat)

**`OpenedWorkbenchChat`** · `src/frontend/lib/backend/api/workbench.ts:52-61` · interface · ×1 files · ×4 uses

```ts
export interface OpenedWorkbenchChat
```

An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute folder of the template sets.

**`OrchestrationOverhead`** · `src/frontend/lib/factory-answers/answers.ts:556-559` · type · ×1 files · ×2 uses

```ts
export type OrchestrationOverhead
```

Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to its first task's start.

**`Overrule`** · `src/frontend/lib/domain/decisions.ts:58-63` · interface · ×1 files · ×2 uses

```ts
export interface Overrule
```

**`PI_LITELLM_ID`** · `src/frontend/lib/models.ts:4` · constant · ×1 files · ×1 uses

```ts
export const PI_LITELLM_ID
```

Stored selector prefix of Pi gateway models, kept from before Pi: `litellm_proxy/<pi-provider>/<id>`.

**`ParallelismInsight`** · `src/frontend/lib/factory-answers/answers.ts:563` · type · ×1 files · ×2 uses

```ts
export type ParallelismInsight
```

**`PathTreeNode`** · `src/frontend/lib/pathTree.ts:9-16` · interface · ×1 files · ×3 uses

```ts
export interface PathTreeNode
```

**`PreparedWorkbench`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](lib/backend/api/workbench.ts.md#interface-PreparedWorkbench)

**`PreparedWorkbench`** · `src/frontend/lib/backend/api/workbench.ts:11-13` · interface · ×1 files · ×2 uses

```ts
export interface PreparedWorkbench
```

What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives it from the path.

**`ProjectData`** · `src/frontend/lib/domain/projects.ts:21-26` · interface · ×1 files · ×7 uses

```ts
export interface ProjectData
```

**`PromptMeta`** · `src/frontend/lib/domain/types.ts:257` · interface · ×1 files · ×4 uses

```ts
export interface PromptMeta
```

**`ProviderEventKind`** · `src/frontend/lib/factory-answers/answers.ts:517` · type · ×1 files · ×1 uses

```ts
export type ProviderEventKind
```

**`ProviderUsageReport`** · `src/frontend/lib/domain/types.ts:248-255` · interface · ×1 files · ×1 uses

```ts
export interface ProviderUsageReport
```

**`REASONING_LEVELS`** · `src/frontend/lib/backend/config.ts:40` · constant · ×1 files · ×1 uses

```ts
export const REASONING_LEVELS
```

**`RUNTIME_PARTS`** · `src/frontend/lib/factory-answers/answers.ts:535` · constant · ×1 files · ×1 uses

```ts
export const RUNTIME_PARTS
```

A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`.

**`RenamedDocument`** · `src/frontend/lib/backend/api/documents.ts:45` · type · ×1 files · ×1 uses

```ts
export type RenamedDocument
```

The renamed document, and the absolute paths of other files the rename rewrote to follow it (references to it).

**`RenamedDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](lib/backend/api/documents.ts.md#interface-RenamedDocument)

**`ResourceFamily`** · `src/frontend/lib/resource.ts:181-185` · interface · ×1 files · ×2 uses

```ts
export interface ResourceFamily<T>
```

One resource per key, created on first use, and the members created so far.

**`RoleContext`** · `src/frontend/lib/factory-answers/answers.ts:527-532` · type · ×1 files · ×3 uses

```ts
export type RoleContext
```

Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no launch recorded in scope.

**`RoleInsight`** · `src/frontend/lib/factory-answers/answers.ts:499-510` · interface · ×1 files · ×2 uses

```ts
export interface RoleInsight
```

One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a separate total.

**`RoleWaiting`** · `src/frontend/lib/factory-answers/answers.ts:569` · type · ×1 files · ×3 uses

```ts
export type RoleWaiting
```

waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first.

**`RootFile`** · `src/frontend/lib/domain/files.ts:3-6` · interface · ×1 files · ×2 uses

```ts
export interface RootFile
```

**`RuntimeBreakdown`** · `src/frontend/lib/factory-answers/answers.ts:539-545` · type · ×1 files · ×3 uses

```ts
export type RuntimeBreakdown
```

**`SERVER_ORIGIN_STORAGE_KEY`** · `src/frontend/lib/platform/desktop.ts:20` · constant · ×1 files · ×1 uses

```ts
export const SERVER_ORIGIN_STORAGE_KEY
```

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

**`STROKE_OPTIONS`** · `src/frontend/lib/drawing.ts:26-31` · constant · ×1 files · ×1 uses

```ts
export const STROKE_OPTIONS
```

**`SandboxOutputRecord`** · `src/frontend/lib/domain/types.ts:126-131` · interface · ×1 files · ×1 uses

```ts
export interface SandboxOutputRecord
```

**`SandboxToolResultRecord`** · `src/frontend/lib/domain/types.ts:133-138` · interface · ×1 files · ×1 uses

```ts
export interface SandboxToolResultRecord
```

**`SecretRequest`** · `src/frontend/lib/domain/threads.ts:136-141` · interface · ×1 files · ×1 uses

```ts
export interface SecretRequest
```

**`SessionFigures`** · `src/frontend/lib/factory-answers/answers.ts:366-382` · interface · ×1 files · ×1 uses

```ts
export interface SessionFigures
```

What an agent's session files give, summed over its sessions.

**`ShareAccess`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](lib/backend/api/shareLinks.ts.md#interface-ShareAccess)

**`ShareAccess`** · `src/frontend/lib/backend/api/shareLinks.ts:7` · type · ×1 files · ×1 uses

```ts
export type ShareAccess
```

**`ShareTarget`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](lib/backend/api/shareLinks.ts.md#interface-ShareTarget)

**`ShareTarget`** · `src/frontend/lib/backend/api/shareLinks.ts:10-13` · interface · ×1 files · ×2 uses

```ts
export interface ShareTarget
```

One shareable resource of the owner: a document key or an asset path.

**`SharedResource`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](lib/backend/api/shareLinks.ts.md#interface-SharedResource)

**`SharedResource`** · `src/frontend/lib/backend/api/shareLinks.ts:16-19` · interface · ×1 files · ×1 uses

```ts
export interface SharedResource
```

What a link opens and how. Only the resource's name is shown, never the owner's key.

**`SpecificationOutcome`** · `src/frontend/lib/factory-answers/answers.ts:581-587` · type · ×1 files · ×7 uses

```ts
export type SpecificationOutcome
```

A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null while a wave runs.

**`StoredImage`** · `src/frontend/lib/domain/latex.ts:53-58` · interface · ×1 files · ×1 uses

```ts
export interface StoredImage
```

A pasted image stored on disk: its absolute `path`, its `placeholder_path` (image folder and file name) relative to the folder it is stored under, the `reference` line to insert into the open file and the `changed` absolute paths of other files the paste rewrote (the root when `graphicx` was added).

**`TEXT_DEFAULT_HEIGHT`** · `src/frontend/lib/domain/canvasDocument.ts:9` · constant · ×1 files · ×2 uses

```ts
export const TEXT_DEFAULT_HEIGHT
```

**`TEXT_DEFAULT_WIDTH`** · `src/frontend/lib/domain/canvasDocument.ts:8` · constant · ×1 files · ×3 uses

```ts
export const TEXT_DEFAULT_WIDTH
```

**`ThinkingLevel`** · `src/frontend/lib/domain/threads.ts:39` · type · ×1 files · ×0 uses

```ts
export type ThinkingLevel
```

**`ThreadClientFrame`** · `src/frontend/lib/domain/threads.ts:282-284` · type · ×1 files · ×1 uses

```ts
export type ThreadClientFrame
```

**`ThreadServerFrame`** · `src/frontend/lib/domain/threads.ts:286-297` · type · ×1 files · ×2 uses

```ts
export type ThreadServerFrame
```

**`ToolFailures`** · `src/frontend/lib/factory-answers/answers.ts:566` · type · ×1 files · ×2 uses

```ts
export type ToolFailures
```

Failed calls of a tool, from the tool-failure logs.

**`ToolInputShare`** · `src/frontend/lib/factory-answers/answers.ts:553` · type · ×1 files · ×2 uses

```ts
export type ToolInputShare
```

Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first.

**`ToolResult`** · `src/frontend/lib/domain/threads.ts:183-187` · interface · ×1 files · ×0 uses

```ts
export interface ToolResult
```

**`ToolSource`** · `src/frontend/lib/domain/types.ts:39-43` · interface · ×1 files · ×1 uses

```ts
export interface ToolSource
```

A cited source as it reaches the browser: the backend strips the model-only evidence
 `content` from every source before emitting the result event.

**`TranscriptItem`** · `src/frontend/lib/domain/threads.ts:93-101` · type · ×1 files · ×3 uses

```ts
export type TranscriptItem
```

**`TrendPoint`** · `src/frontend/lib/factory-answers/answers.ts:591` · type · ×1 files · ×2 uses

```ts
export type TrendPoint
```

One landed plan's waves in scope, per done task; every per-task figure is null at 0 done tasks.

**`UsageMeter`** · `src/frontend/lib/domain/threads.ts:125-129` · interface · ×1 files · ×0 uses

```ts
export interface UsageMeter
```

One quota meter of a harness; `resetsAt` is an ISO time.

**`ViewportSize`** · `src/frontend/lib/domain/viewport.ts:3-6` · interface · ×1 files · ×2 uses

```ts
export interface ViewportSize
```

**`WaveTable`** · `src/frontend/lib/factory-answers/answers.ts:454-466` · interface · ×1 files · ×3 uses

```ts
export interface WaveTable
```

**`WaveTableRow`** · `src/frontend/lib/factory-answers/answers.ts:417-437` · interface · ×1 files · ×5 uses

```ts
export interface WaveTableRow
```

One agent of a wave.

**`Worktree`** · `src/frontend/lib/domain/files.ts:49-56` · interface · ×1 files · ×4 uses

```ts
export interface Worktree
```

**`ZoomAnchor`** · `src/frontend/lib/domain/viewport.ts:14` · type · ×1 files · ×1 uses

```ts
export type ZoomAnchor
```

**`abbreviatePath`** · `src/frontend/lib/paths.ts:19-23` · function · ×1 files · ×2 uses

```ts
export function abbreviatePath(path: string): string
```

`path` cut to `<root><first dir>/.../<last dir>`, e.g. `~/git/.../feat`; paths with fewer than three dirs stay whole.

**`addDocument`** · `src/frontend/lib/backend/api/documents.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function addDocument(slug: string, path: string): Promise<ProjectDocument>
```

**`addDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](lib/backend/api/documents.ts.md#interface-addDocument)

**`addProjectCard`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](lib/backend/api/projects.ts.md#interface-addProjectCard)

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

Defined in [`src/frontend/lib/backend/api/documents.ts`](lib/backend/api/documents.ts.md#interface-addRootFilesToProject)

**`afterColorReveal`** · `src/frontend/lib/themeTransition.ts:10-21` · function · ×1 files · ×1 uses

```ts
export function afterColorReveal(callback: () => void): () => void
```

Run `callback` once the running color switch shows its reveal, at once without one. Returns the cancel.

- For cross-origin frames: Chrome paints their updates while it holds the page for the switch, so they recolor
  only once the old snapshot (with their old colors) covers them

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

Defined in [`src/frontend/lib/backend/api/decisions.ts`](lib/backend/api/decisions.ts.md#interface-answerAsk)

**`answerThreadDialog`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-answerThreadDialog)

**`answerThreadDialog`** · `src/frontend/lib/backend/api/threads.ts:160-162` · function · ×1 files · ×1 uses

```ts
export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void>
```

**`answerThreadSecret`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-answerThreadSecret)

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

Defined in [`src/frontend/lib/backend/api/memory.ts`](lib/backend/api/memory.ts.md#interface-applyMemoryOps)

**`applyMemoryOps`** · `src/frontend/lib/backend/api/memory.ts:17-20` · function · ×1 files · ×1 uses

```ts
export async function applyMemoryOps(memoryStore: string, ops: MemoryOp[]): Promise<MemoryOpResult[]>
```

Apply `ops` in order; a failing op is reported in its result and the others still apply.

**`arrowHeadPath`** · `src/frontend/lib/domain/edgeRouting.ts:297-304` · function · ×1 files · ×3 uses

```ts
export function arrowHeadPath(tip: Point, from: Point): string
```

Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side.

**`assignLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](lib/backend/api/learn.ts.md#interface-assignLearnSession)

**`assignLearnSession`** · `src/frontend/lib/backend/api/learn.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function assignLearnSession(sessionId: string, projectSlug: string | null): Promise<void>
```

Group a learn session under `projectSlug` (out of any other project), or under none.

**`attachmentName`** · `src/frontend/lib/domain/canvasAttachments.ts:29-32` · function · ×1 files · ×1 uses

```ts
export function attachmentName(attachment: CanvasAttachment, shownName?: string): string
```

Title shown on an attachment window; `shownName` is the display name its project gives the file, if any.

**`backendConfigResource`** · `src/frontend/lib/backend/resources.ts:26` · constant · ×1 files · ×1 uses

```ts
export const backendConfigResource
```

The backend's config for this login: default models, host access, Neovim, LearnHarness, the animated background.

**`bendPoint`** · `src/frontend/lib/domain/edgeRouting.ts:187` · constant · ×1 files · ×1 uses

```ts
export const bendPoint
```

Where a connection with this bend passes: off the midpoint between the card centres, along the normal of the line joining them.

**`bendThrough`** · `src/frontend/lib/domain/edgeRouting.ts:190` · constant · ×1 files · ×1 uses

```ts
export const bendThrough
```

The bend that makes a connection pass `point`'s projection onto the normal: the inverse of `bendPoint`.

**`browseDirectories`** · `src/frontend/lib/backend/api/fileroots.ts:37-39` · function · ×1 files · ×1 uses

```ts
export async function browseDirectories(path: string): Promise<DirectoryListing>
```

List a backend directory for picking a workspace; `~` is the backend user's home.

**`browseDirectories`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](lib/backend/api/fileroots.ts.md#interface-browseDirectories)

**`buildHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function buildHistoryFile(filename: string, slug: string | null): string
```

Inverse of `parseHistoryFile`.

**`buildLatex`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](lib/backend/api/latex.ts.md#interface-buildLatex)

**`buildLatex`** · `src/frontend/lib/backend/api/latex.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function buildLatex(path: string): Promise<LatexBuild>
```

Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError 503.

**`buildPathTree`** · `src/frontend/lib/pathTree.ts:39-59` · function · ×1 files · ×1 uses

```ts
export function buildPathTree(paths: string[]): PathTreeNode
```

`paths` are file paths split on "/". Each file lands in its parent directory node. Returns the collapsed root.

**`cameraToOffset`** · `src/frontend/lib/domain/viewport.ts:17-22` · function · ×1 files · ×3 uses

```ts
export function cameraToOffset(camera: InfiniteViewportCamera, viewport: ViewportSize): Point
```

Screen offset of the world origin for a camera centered on `centerX/centerY`.

**`cascadeDelete`** · `src/frontend/lib/backend/api/chat.ts:66-68` · function · ×1 files · ×1 uses

```ts
export async function cascadeDelete(filename: string): Promise<{ status: string; deleted: string[] }>
```

**`cascadeDelete`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](lib/backend/api/chat.ts.md#interface-cascadeDelete)

**`centre`** · `src/frontend/lib/domain/edgeRouting.ts:172` · constant · ×1 files · ×1 uses

```ts
export const centre
```

**`chatFileUrl`** · `src/frontend/lib/backend/urls.ts:47-49` · function · ×1 files · ×1 uses

```ts
export function chatFileUrl(chatId: string, filename: string, slug: string | null = null): string
```

**`chooseTexRoot`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](lib/backend/api/latex.ts.md#interface-chooseTexRoot)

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

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](lib/backend/api/fileroots.ts.md#interface-cloneFileRoot)

**`createArchitectureSource`** · `src/frontend/lib/backend/api/architecture.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function createArchitectureSource(slug: string, path: string): Promise<ArchitectureWorkspace>
```

Adds a source file exactly as named, empty: for writing `.c4` by hand.

**`createArchitectureSource`** · `src/frontend/lib/backend/api/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/architecture.ts`](lib/backend/api/architecture.ts.md#interface-createArchitectureSource)

**`createBranch`** · `src/frontend/lib/backend/api/chat.ts:58-60` · function · ×1 files · ×1 uses

```ts
export async function createBranch(parentFile: string, branchMessageIdx: number): Promise<{ status: string; child_file: string; chat_id: string }>
```

**`createBranch`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](lib/backend/api/chat.ts.md#interface-createBranch)

**`createOCRStream`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](lib/backend/api/system.ts.md#interface-createOCRStream)

**`createOCRStream`** · `src/frontend/lib/backend/api/system.ts:21-26` · function · ×1 files · ×1 uses

```ts
export function createOCRStream(
  imgBase64: string,
  model?: string
): SSEStreamResult
```

**`createProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](lib/backend/api/projects.ts.md#interface-createProject)

**`createProject`** · `src/frontend/lib/backend/api/projects.ts:19-21` · function · ×1 files · ×1 uses

```ts
export async function createProject(name: string): Promise<ProjectData>
```

**`createShare`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](lib/backend/api/shareLinks.ts.md#interface-createShare)

**`createShare`** · `src/frontend/lib/backend/api/shareLinks.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function createShare(target: ShareTarget): Promise<{ secret: string; access: ShareAccess }>
```

Issue the target's link secret, replacing any previous link. The backend never shows it again.

**`createTexProjectFile`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](lib/backend/api/latex.ts.md#interface-createTexProjectFile)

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

Defined in [`src/frontend/lib/backend/api/workbench.ts`](lib/backend/api/workbench.ts.md#interface-createWorkbenchDocument)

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

Defined in [`src/frontend/lib/backend/api/git.ts`](lib/backend/api/git.ts.md#interface-createWorktree)

**`declineThreadSecret`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-declineThreadSecret)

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

Defined in [`src/frontend/lib/backend/api/architecture.ts`](lib/backend/api/architecture.ts.md#interface-deleteArchitectureSources)

**`deleteAttachment`** · `src/frontend/lib/backend/api/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/uploads.ts`](lib/backend/api/uploads.ts.md#interface-deleteAttachment)

**`deleteAttachment`** · `src/frontend/lib/backend/api/uploads.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function deleteAttachment(chatId: string, filename: string, slug: string | null = null): Promise<void>
```

**`deleteLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](lib/backend/api/learn.ts.md#interface-deleteLearnSession)

**`deleteLearnSession`** · `src/frontend/lib/backend/api/learn.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function deleteLearnSession(sessionId: string, mode: LearnDeleteMode = "preserve-graph"): Promise<void>
```

Delete a learn session in LearnHarness and drop it from its project.

**`deleteProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](lib/backend/api/projects.ts.md#interface-deleteProject)

**`deleteProject`** · `src/frontend/lib/backend/api/projects.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function deleteProject(name: string): Promise<void>
```

**`deleteProjectCard`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](lib/backend/api/projects.ts.md#interface-deleteProjectCard)

**`deleteProjectCard`** · `src/frontend/lib/backend/api/projects.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function deleteProjectCard(name: string, cardId: string): Promise<void>
```

**`deletePrompt`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](lib/backend/api/models.ts.md#interface-deletePrompt)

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

Defined in [`src/frontend/lib/backend/api/git.ts`](lib/backend/api/git.ts.md#interface-deleteWorktreeBranch)

**`deviceHeaders`** · `src/frontend/lib/backend/deviceId.ts:17-20` · function · ×1 files · ×1 uses

```ts
export function deviceHeaders(): Record<string, string>
```

**`diffEntities`** · `src/frontend/lib/domain/canvasDocument.ts:222-239` · function · ×1 files · ×1 uses

```ts
export function diffEntities<T extends { id: string }>(
  before: readonly T[],
  after: readonly T[],
  same: (a: T, b: T) => boolean = jsonEqual,
): EntityChange<T>[]
```

Per-entity delta between two id-keyed lists. Unchanged references and entities `same` calls equal are ignored.
Upserts and new entities come first in `after` order, deletions follow in `before` order.

**`displayName`** · `src/frontend/lib/domain/projects.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function displayName(projects: ProjectListItem[], slug: string | null | undefined, path: string): string | undefined
```

The display name project `slug` gives its file `path`, undefined when it has none.

**`edgeAttachments`** · `src/frontend/lib/domain/edgeRouting.ts:228-261` · function · ×1 files · ×1 uses

```ts
export function edgeAttachments(cards: readonly RouteCard[], edges: ReadonlyArray<Pick<RouteEdge, "id" | "source" | "target">>): Map<string, EdgeAttachment>
```

Slot points for every edge, keyed by edge id. An edge with an endpoint
missing from `cards` is omitted.

**`exportLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](lib/backend/api/learn.ts.md#interface-exportLearnSession)

**`exportLearnSession`** · `src/frontend/lib/backend/api/learn.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function exportLearnSession(sessionId: string): Promise<{ filename: string; markdown: string }>
```

A learn session as LearnHarness exports it: one Markdown document and the file name it suggests.

**`fetchHarnessUsage`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-fetchHarnessUsage)

**`fetchHarnessUsage`** · `src/frontend/lib/backend/api/threads.ts:233-235` · function · ×1 files · ×1 uses

```ts
export function fetchHarnessUsage(signal?: AbortSignal): Promise<HarnessUsage[]>
```

Quota meters per harness that reports them.

**`fetchHarnesses`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-fetchHarnesses)

**`fetchHarnesses`** · `src/frontend/lib/backend/api/threads.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function fetchHarnesses(signal?: AbortSignal): Promise<Harness[]>
```

**`fetchImportableSessions`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-fetchImportableSessions)

**`fetchImportableSessions`** · `src/frontend/lib/backend/api/threads.ts:106-109` · function · ×1 files · ×1 uses

```ts
export function fetchImportableSessions(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ImportableSession[]>
```

Interactive Pi and OMP session files not imported yet, newest first.

**`fetchKernelSpecs`** · `src/frontend/lib/backend/api/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/jupyter.ts`](lib/backend/api/jupyter.ts.md#interface-fetchKernelSpecs)

**`fetchKernelSpecs`** · `src/frontend/lib/backend/api/jupyter.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function fetchKernelSpecs(path: string, signal?: AbortSignal): Promise<KernelSpecs>
```

The kernel environments for the notebook at absolute `path`, and the one it opens with.

**`fetchLearnSessions`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](lib/backend/api/learn.ts.md#interface-fetchLearnSessions)

**`fetchLearnSessions`** · `src/frontend/lib/backend/api/learn.ts:7-9` · function · ×1 files · ×1 uses

```ts
export async function fetchLearnSessions(signal?: AbortSignal): Promise<LearnSession[]>
```

Every learn session with the project it is grouped under. Host-access logins only.

**`fetchModels`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](lib/backend/api/models.ts.md#interface-fetchModels)

**`fetchModels`** · `src/frontend/lib/backend/api/models.ts:6-8` · function · ×1 files · ×1 uses

```ts
export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse>
```

**`fetchPiCatalog`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](lib/backend/api/models.ts.md#interface-fetchPiCatalog)

**`fetchPiCatalog`** · `src/frontend/lib/backend/api/models.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function fetchPiCatalog(refresh = false): Promise<PiCatalog>
```

**`fetchPiFiles`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](lib/backend/api/pi.ts.md#interface-fetchPiFiles)

**`fetchPiFiles`** · `src/frontend/lib/backend/api/pi.ts:19-23` · function · ×1 files · ×1 uses

```ts
export async function fetchPiFiles(scope: PiFileScope): Promise<string[]>
```

Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion.

**`fetchPiPackages`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](lib/backend/api/pi.ts.md#interface-fetchPiPackages)

**`fetchPiPackages`** · `src/frontend/lib/backend/api/pi.ts:37-39` · function · ×1 files · ×1 uses

```ts
export async function fetchPiPackages(signal?: AbortSignal): Promise<PiInstalledPackage[]>
```

**`fetchPiRepositories`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](lib/backend/api/pi.ts.md#interface-fetchPiRepositories)

**`fetchPiRepositories`** · `src/frontend/lib/backend/api/pi.ts:14-16` · function · ×1 files · ×1 uses

```ts
export async function fetchPiRepositories(): Promise<PiRepository[]>
```

Git checkouts directly under `~/git` a Pi session may start in.

**`fetchPromptBlocks`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](lib/backend/api/models.ts.md#interface-fetchPromptBlocks)

**`fetchPromptBlocks`** · `src/frontend/lib/backend/api/models.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptBlocks(): Promise<Record<string, string>>
```

**`fetchPromptList`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](lib/backend/api/models.ts.md#interface-fetchPromptList)

**`fetchPromptList`** · `src/frontend/lib/backend/api/models.ts:39-41` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptList(): Promise<PromptMeta[]>
```

**`fetchPromptRaw`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](lib/backend/api/models.ts.md#interface-fetchPromptRaw)

**`fetchPromptRaw`** · `src/frontend/lib/backend/api/models.ts:47-49` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptRaw(slug: string): Promise<{ slug: string; content: string }>
```

**`fetchPrompts`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](lib/backend/api/models.ts.md#interface-fetchPrompts)

**`fetchPrompts`** · `src/frontend/lib/backend/api/models.ts:34-37` · function · ×1 files · ×1 uses

```ts
export async function fetchPrompts(signal?: AbortSignal): Promise<Record<string, string>>
```

**`fetchRootDiffContent`** · `src/frontend/lib/backend/api/git.ts:40-42` · function · ×1 files · ×1 uses

```ts
export async function fetchRootDiffContent(root: string, path: string): Promise<{ base_content: string; content: string }>
```

**`fetchRootDiffContent`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](lib/backend/api/git.ts.md#interface-fetchRootDiffContent)

**`fetchRootFileDiff`** · `src/frontend/lib/backend/api/git.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function fetchRootFileDiff(root: string, path: string): Promise<{ supported: boolean; status?: DiffStatus; patch?: string }>
```

Unified patch of one changed file, `supported` is false for binary or oversized files.

**`fetchRootFileDiff`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](lib/backend/api/git.ts.md#interface-fetchRootFileDiff)

**`fetchSideQuestions`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-fetchSideQuestions)

**`fetchSideQuestions`** · `src/frontend/lib/backend/api/threads.ts:193-195` · function · ×1 files · ×1 uses

```ts
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]>
```

The thread's side-question forks, oldest first.

**`fetchThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-fetchThread)

**`fetchThread`** · `src/frontend/lib/backend/api/threads.ts:59-61` · function · ×1 files · ×2 uses

```ts
export function fetchThread(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary>
```

**`fetchThreadCheckpoints`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-fetchThreadCheckpoints)

**`fetchThreadCheckpoints`** · `src/frontend/lib/backend/api/threads.ts:170-172` · function · ×1 files · ×1 uses

```ts
export function fetchThreadCheckpoints(threadId: ThreadId, signal?: AbortSignal): Promise<Checkpoint[]>
```

The turns the thread can return to, one checkpoint per completed turn, oldest first.

**`fetchThreadCommands`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-fetchThreadCommands)

**`fetchThreadCommands`** · `src/frontend/lib/backend/api/threads.ts:152-154` · function · ×1 files · ×1 uses

```ts
export function fetchThreadCommands(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadCommand[]>
```

**`fetchThreadSecrets`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-fetchThreadSecrets)

**`fetchThreadSecrets`** · `src/frontend/lib/backend/api/threads.ts:202-205` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadSecrets(threadId: ThreadId, signal?: AbortSignal): Promise<OpenSecretRequest[]>
```

The thread's open secret requests, oldest first.

**`fetchThreadUiParts`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-fetchThreadUiParts)

**`fetchThreadUiParts`** · `src/frontend/lib/backend/api/threads.ts:221-226` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadUiParts(threadId: ThreadId, signal?: AbortSignal): Promise<UiPart[]>
```

The thread's UI-only tool output, oldest first.

**`fetchThreadUsage`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-fetchThreadUsage)

**`fetchThreadUsage`** · `src/frontend/lib/backend/api/threads.ts:228-230` · function · ×1 files · ×1 uses

```ts
export function fetchThreadUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadUsage>
```

**`fetchWorkbenchChats`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](lib/backend/api/workbench.ts.md#interface-fetchWorkbenchChats)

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

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](lib/backend/api/fileroots.ts.md#interface-fileRootTree)

**`findSlideEnd`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](lib/backend/api/latex.ts.md#interface-findSlideEnd)

**`findSlideEnd`** · `src/frontend/lib/backend/api/latex.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function findSlideEnd(root: string, page: number): Promise<SynctexSource>
```

The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor makes "Add slide" put the next frame: the slide's `\end{frame}`, or the heading of a theme's chapter slide. Rejects with ApiError 404 when there is none, 403 for a file outside the roots.

**`findSynctexSource`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](lib/backend/api/latex.ts.md#interface-findSynctexSource)

**`findSynctexSource`** · `src/frontend/lib/backend/api/latex.ts:17-19` · function · ×1 files · ×1 uses

```ts
export function findSynctexSource(root: string, page: number, x: number, y: number, word = "", offset = 0, occurrence = 0): Promise<SynctexClickedSource>
```

The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page* of the PDF the root at absolute *root* built. The double-clicked *word* picks its own line of a beamer frame, whose whole body SyncTeX puts on `\end{frame}`, then the clicked character's 0-based *offset* in it and the word's 0-based *occurrence* among equal words of its rendered line give the column. Rejects with ApiError 404 when there is none, 503 without `synctex`.

**`findSynctexView`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](lib/backend/api/latex.ts.md#interface-findSynctexView)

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

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-forkThread)

**`forkThread`** · `src/frontend/lib/backend/api/threads.ts:183-185` · function · ×1 files · ×1 uses

```ts
export function forkThread(threadId: ThreadId, checkpointId: CheckpointId): Promise<ThreadSummary>
```

A new thread holding the transcript up to the checkpoint, registered to the current user.

**`formatDuration`** · `src/frontend/lib/domain/factory.ts:476-487` · function · ×1 files · ×1 uses

```ts
export function formatDuration(ms: MaybeKnown): string
```

`42s`, `2m57s`, `1h05m`; whole seconds floored, negative as `0s`.

**`getAmbientCanvas`** · `src/frontend/lib/ambientCanvas.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function getAmbientCanvas(): HTMLCanvasElement | null
```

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

Defined in [`src/frontend/lib/backend/api/factory.ts`](lib/backend/api/factory.ts.md#interface-getFactoryActions)

**`getFactoryPreview`** · `src/frontend/lib/backend/api/factory.ts:36-38` · function · ×1 files · ×2 uses

```ts
export function getFactoryPreview(id: string): Promise<FactoryPreview | null>
```

The task's preview, null when none was started.

**`getFactoryPreview`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](lib/backend/api/factory.ts.md#interface-getFactoryPreview)

**`getFactoryTaskDiff`** · `src/frontend/lib/backend/api/factory.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function getFactoryTaskDiff(id: string): Promise<FactoryTaskDiff>
```

The backend's diff of the task's code against where it branched off its target.

**`getFactoryTaskDiff`** · `src/frontend/lib/backend/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/factory.ts`](lib/backend/api/factory.ts.md#interface-getFactoryTaskDiff)

**`historiesResource`** · `src/frontend/lib/backend/resources.ts:102-105` · constant · ×1 files · ×3 uses

```ts
export const historiesResource
```

Every chat history file and the branch metadata of each, read together.

**`historyChanges`** · `src/frontend/lib/domain/canvasDocument.ts:258-265` · function · ×1 files · ×1 uses

```ts
export function historyChanges(before: CanvasDocument, after: CanvasDocument): CanvasHistoryChange[]
```

Per-entity delta between two docs, matched by id.

**`importSession`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-importSession)

**`importSession`** · `src/frontend/lib/backend/api/threads.ts:112-114` · function · ×1 files · ×2 uses

```ts
export function importSession(sessionId: string): Promise<ThreadSummary>
```

The session file's thread, imported now when it was not yet; registered to the current user.

**`injectThreadContext`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-injectThreadContext)

**`injectThreadContext`** · `src/frontend/lib/backend/api/threads.ts:165-167` · function · ×1 files · ×1 uses

```ts
export function injectThreadContext(threadId: ThreadId, text: string): Promise<void>
```

Context the next turn sees, not a user message.

**`isPlotFigure`** · `src/frontend/lib/domain/types.ts:53-55` · function · ×1 files · ×1 uses

```ts
export function isPlotFigure(value: unknown): value is PlotFigure
```

Any JSON object passes: Plotly validates the interior, so the guard only rejects non-objects.

**`keyPairs`** · `src/frontend/lib/domain/pairs.ts:34-47` · function · ×1 files · ×2 uses

```ts
export function keyPairs(pairs: readonly Pair[], previous?: PairKeys): PairKeys
```

A key per pair that survives the delete of an earlier pair and the replacement of one of its messages (a streamed answer,
a toggled attachment): a pair keeps the key of the earlier pair that shares a message with it, else it takes a new one.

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

Defined in [`src/frontend/lib/backend/api/chat.ts`](lib/backend/api/chat.ts.md#interface-listAllChats)

**`listDecided`** · `src/frontend/lib/backend/api/decisions.ts:28-31` · function · ×1 files · ×1 uses

```ts
export async function listDecided(origin: string | null = null): Promise<DecidedEntry[]>
```

Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first.

**`listDecided`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/decisions.ts`](lib/backend/api/decisions.ts.md#interface-listDecided)

**`listMemories`** · `src/frontend/lib/backend/api/index.ts:14` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/backend/api/memory.ts`](lib/backend/api/memory.ts.md#interface-listMemories)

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

Defined in [`src/frontend/lib/backend/api/decisions.ts`](lib/backend/api/decisions.ts.md#interface-listOpenAsks)

**`listRootFiles`** · `src/frontend/lib/backend/api/fileroots.ts:7-9` · function · ×1 files · ×1 uses

```ts
export async function listRootFiles(signal?: AbortSignal): Promise<{ enabled: boolean; files: RootFile[] }>
```

**`listRootFiles`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](lib/backend/api/fileroots.ts.md#interface-listRootFiles)

**`loadCanvasSnapshot`** · `src/frontend/lib/backend/api/canvases.ts:20-22` · function · ×1 files · ×1 uses

```ts
export async function loadCanvasSnapshot(endpoint: CanvasEndpoint): Promise<CanvasSnapshot>
```

Canvas snapshots carry their durable mutation revision for gapless stream resume.

**`loadCanvasSnapshot`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](lib/backend/api/canvases.ts.md#interface-loadCanvasSnapshot)

**`loadLatexTemplates`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](lib/backend/api/latex.ts.md#interface-loadLatexTemplates)

**`loadLatexTemplates`** · `src/frontend/lib/backend/api/latex.ts:47-49` · function · ×1 files · ×1 uses

```ts
export function loadLatexTemplates(root: string): Promise<LatexTemplates>
```

The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation.

**`loadProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](lib/backend/api/projects.ts.md#interface-loadProject)

**`loadProject`** · `src/frontend/lib/backend/api/projects.ts:15-17` · function · ×1 files · ×1 uses

```ts
export async function loadProject(name: string): Promise<ProjectData>
```

**`loadRouter`** · `src/frontend/lib/domain/edgeRouting.ts:80-89` · function · ×1 files · ×1 uses

```ts
export function loadRouter(wasmUrl = appPath("/libavoid.wasm")): Promise<boolean>
```

Loads libavoid once; resolves false (and logs why) if it cannot load, leaving connections unrouted.

**`loadTexProject`** · `src/frontend/lib/backend/api/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/latex.ts`](lib/backend/api/latex.ts.md#interface-loadTexProject)

**`loadTexProject`** · `src/frontend/lib/backend/api/latex.ts:12-14` · function · ×1 files · ×1 uses

```ts
export function loadTexProject(path: string): Promise<TexProject>
```

The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates.

**`markWorkbenchChatInformed`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](lib/backend/api/workbench.ts.md#interface-markWorkbenchChatInformed)

**`markWorkbenchChatInformed`** · `src/frontend/lib/backend/api/workbench.ts:106-108` · function · ×1 files · ×1 uses

```ts
export async function markWorkbenchChatInformed(path: string, threadId: string): Promise<WorkbenchChatLink>
```

Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link.

**`memoryToolView`** · `src/frontend/lib/domain/memoryTool.ts:51-70` · function · ×1 files · ×1 uses

```ts
export function memoryToolView(name: string, args: unknown): MemoryToolView | null
```

The summary and op lines of a memory tool call; null for another tool or arguments that cannot be read.

**`mergeBranch`** · `src/frontend/lib/backend/api/chat.ts:62-64` · function · ×1 files · ×1 uses

```ts
export async function mergeBranch(childFile: string): Promise<{ status: string }>
```

**`mergeBranch`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](lib/backend/api/chat.ts.md#interface-mergeBranch)

**`moveDocument`** · `src/frontend/lib/backend/api/documents.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function moveDocument(path: string, fromSlug: string, toSlug: string): Promise<ProjectDocument>
```

**`moveDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](lib/backend/api/documents.ts.md#interface-moveDocument)

**`moveDocumentToFolder`** · `src/frontend/lib/backend/api/documents.ts:40-42` · function · ×1 files · ×1 uses

```ts
export async function moveDocumentToFolder(path: string, folder: string): Promise<ProjectDocument>
```

Move the stored project file `path` into the file-root `folder`, every project then references the file on disk.

**`moveDocumentToFolder`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](lib/backend/api/documents.ts.md#interface-moveDocumentToFolder)

**`moveHistoryItem`** · `src/frontend/lib/backend/api/chat.ts:54-56` · function · ×1 files · ×1 uses

```ts
export async function moveHistoryItem(filename: string, targetDir: string): Promise<{ status: string; new_path: string }>
```

**`moveHistoryItem`** · `src/frontend/lib/backend/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/chat.ts`](lib/backend/api/chat.ts.md#interface-moveHistoryItem)

**`moveProjectCard`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](lib/backend/api/projects.ts.md#interface-moveProjectCard)

**`moveProjectCard`** · `src/frontend/lib/backend/api/projects.ts:39-41` · function · ×1 files · ×1 uses

```ts
export async function moveProjectCard(name: string, cardId: string, state: string): Promise<KanbanCard>
```

**`neovimSessionUrl`** · `src/frontend/lib/backend/urls.ts:75-77` · function · ×1 files · ×1 uses

```ts
export function neovimSessionUrl(): string
```

WebSocket for one Neovim terminal session, see `backend/routes/neovim.py`.

**`normalOffset`** · `src/frontend/lib/domain/edgeRouting.ts:181-184` · function · ×1 files · ×1 uses

```ts
export function normalOffset(a: Point, b: Point, point: Point): number
```

The offset that puts `normalPoint(a, b, offset)` level with `point`: its inverse.

**`normalPoint`** · `src/frontend/lib/domain/edgeRouting.ts:175-178` · function · ×1 files · ×2 uses

```ts
export function normalPoint(a: Point, b: Point, offset: number): Point
```

The point `offset` off the midpoint of `a` and `b`, along the normal of the line joining them.

**`omitKey`** · `src/frontend/lib/domain/canvasDocument.ts:159-161` · function · ×1 files · ×1 uses

```ts
export function omitKey<T extends object>(value: T, key: string): T
```

Copy of `value` without `key`; the type stays that of `value` since the key may be a legacy field.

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

Defined in [`src/frontend/lib/backend/api/git.ts`](lib/backend/api/git.ts.md#interface-openDefaultWorktree)

**`openPdfAnnotations`** · `src/frontend/lib/backend/api/canvases.ts:7-10` · function · ×1 files · ×1 uses

```ts
export async function openPdfAnnotations(path: string): Promise<string>
```

Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use.

**`openPdfAnnotations`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](lib/backend/api/canvases.ts.md#interface-openPdfAnnotations)

**`openWorkbenchChat`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](lib/backend/api/workbench.ts.md#interface-openWorkbenchChat)

**`openWorkbenchChat`** · `src/frontend/lib/backend/api/workbench.ts:79-88` · function · ×1 files · ×4 uses

```ts
export async function openWorkbenchChat({ path, threadId, new: fresh = false, model }: { path: string; threadId?: string; new?: boolean; model?: ModelRef | null }): Promise<OpenedWorkbenchChat>
```

Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the file's active one.

- *threadId* resumes that thread, *new* starts one, otherwise the active thread resumes (a new one without)
- *model* applies to a new thread only (none: the role's defaults), a resumed one keeps its own

**`opensInWorkbench`** · `src/frontend/lib/domain/workbench.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function opensInWorkbench(path: string): boolean
```

Whether storage key or disk path `path` opens in the workbench: a `.tex .bib .sty .cls` or `.md` file, except notes (`note/<name>`), which stay in the document editor.

**`orderProviders`** · `src/frontend/lib/models.ts:53-62` · function · ×1 files · ×1 uses

```ts
export function orderProviders<T extends { label: string }>(providers: T[], tabOrder: string[]): T[]
```

`providers` in the saved tab order. Unlisted providers (never dragged, or new
 since the order was saved) fall to the end, alphabetical, the same rank rule
 PromptStore uses for prompt display order.

**`orthogonalRoute`** · `src/frontend/lib/domain/edgeRouting.ts:312-332` · function · ×1 files · ×1 uses

```ts
export function orthogonalRoute(from: AttachPoint, to: AttachPoint, bend: number)
```

The unrouted elbow between two attach points; `axis` is the way a Z's middle lane slides, null for an L.

**`overruleDecided`** · `src/frontend/lib/backend/api/decisions.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function overruleDecided(overrule: OverruleRequest): Promise<DecidedEntry>
```

Stores the overrule, then delivers it to the decider. 409 once overruled.

**`overruleDecided`** · `src/frontend/lib/backend/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/decisions.ts`](lib/backend/api/decisions.ts.md#interface-overruleDecided)

**`parseFiles`** · `src/frontend/lib/backend/api/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/uploads.ts`](lib/backend/api/uploads.ts.md#interface-parseFiles)

**`parseFiles`** · `src/frontend/lib/backend/api/uploads.ts:22-25` · function · ×1 files · ×1 uses

```ts
export async function parseFiles(chatId: string, filenames: string[], slug: string | null = null): Promise<ParsedAttachment[]>
```

**`parsePatchFiles`** · `src/frontend/lib/diff.ts:29-67` · function · ×1 files · ×1 uses

```ts
export function parsePatchFiles(patch: string): PatchFile[]
```

The files of a unified patch with numbered display lines, the one parser for every diff view (K5).

- A `--- ` line followed by `+++ ` starts a file, a hunk header before any starts a pathless one
- Lines before a file's first hunk (`diff --git`, `index`) and lines no hunk prefix matches are dropped
- `\ No newline at end of file` becomes a `note`

**`pastePiVideo`** · `src/frontend/lib/backend/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](lib/backend/api/pi.ts.md#interface-pastePiVideo)

**`pastePiVideo`** · `src/frontend/lib/backend/api/pi.ts:26-29` · function · ×1 files · ×1 uses

```ts
export async function pastePiVideo(video: File, scope: PiFileScope): Promise<string>
```

Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`).

**`pdfFileNameOf`** · `src/frontend/lib/domain/latex.ts:85-87` · function · ×1 files · ×1 uses

```ts
export function pdfFileNameOf(root: string): string
```

The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`.

**`piCatalogResource`** · `src/frontend/lib/backend/resources.ts:31` · constant · ×1 files · ×1 uses

```ts
export const piCatalogResource
```

Models the Pi gateway serves, with each one's context window and thinking ladder.

**`polylineMidpoint`** · `src/frontend/lib/domain/edgeRouting.ts:282-294` · function · ×1 files · ×1 uses

```ts
export function polylineMidpoint(points: readonly Point[]): Point
```

The point halfway along a polyline.

**`postSideQuestion`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-postSideQuestion)

**`postSideQuestion`** · `src/frontend/lib/backend/api/threads.ts:188-190` · function · ×1 files · ×1 uses

```ts
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary>
```

A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it.

**`postThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-postThread)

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

Defined in [`src/frontend/lib/backend/api/latex.ts`](lib/backend/api/latex.ts.md#interface-promoteToTexProject)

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

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-putThreadModel)

**`putThreadModel`** · `src/frontend/lib/backend/api/threads.ts:136-138` · function · ×1 files · ×1 uses

```ts
export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void>
```

**`readFileRootRendered`** · `src/frontend/lib/backend/api/fileroots.ts:41-44` · function · ×1 files · ×1 uses

```ts
export async function readFileRootRendered(path: string): Promise<string>
```

**`readFileRootRendered`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](lib/backend/api/fileroots.ts.md#interface-readFileRootRendered)

**`readShareAccess`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](lib/backend/api/shareLinks.ts.md#interface-readShareAccess)

**`readShareAccess`** · `src/frontend/lib/backend/api/shareLinks.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function readShareAccess(target: ShareTarget): Promise<ShareAccess | null>
```

What the target's live link allows, null without one.

**`readSharedResource`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](lib/backend/api/shareLinks.ts.md#interface-readSharedResource)

**`readSharedResource`** · `src/frontend/lib/backend/api/shareLinks.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function readSharedResource(secret: string): Promise<SharedResource>
```

**`reasoningLevelsResource`** · `src/frontend/lib/backend/resources.ts:37` · constant · ×1 files · ×1 uses

```ts
export const reasoningLevelsResource
```

Reasoning levels a model accepts, `[]` when it cannot reason.

**`reframeCamera`** · `src/frontend/lib/domain/viewport.ts:63-67` · function · ×1 files · ×1 uses

```ts
export function reframeCamera(offset: Point, scale: number, previous: ViewportSize, next: ViewportSize, factor = 1): { offset: Point, scale: number }
```

Carry a view across a frame resize and an optional host zoom `factor`. The world
point at the frame center stays centered, so an embedded canvas magnifies with its
host while still showing the same view.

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

**`relativeName`** · `src/frontend/lib/pathTree.ts:62-67` · function · ×1 files · ×2 uses

```ts
export function relativeName(parentPath: string, childPath: string): string
```

Display label of *childPath* relative to its parent directory *parentPath*.

**`relativeTo`** · `src/frontend/lib/paths.ts:84-91` · function · ×1 files · ×1 uses

```ts
export function relativeTo(folder: string, path: string): string
```

`path` relative to the directory `folder`: `chapters/intro.tex`, or `../main.tex` when it lies above or beside the folder.

**`relocatedWorkbenchPath`** · `src/frontend/lib/domain/workbench.ts:29-40` · function · ×1 files · ×1 uses

```ts
export function relocatedWorkbenchPath(path: string, oldSlug: string, newSlug: string): string
```

Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself.

- A project's workbench files live under `<root>/workbench/<kind>/<slug>/<stem>/`, a project rename moves that folder
- Only a path at or below a `<stem>` folder of that shape (or a `<slug>` folder plus one segment, indistinguishable from a folder entry) changes, so a root or file merely named like the folders stays

**`remarkInlineCodeFileLinks`** · `src/frontend/lib/fileLinks.ts:43-54` · function · ×1 files · ×1 uses

```ts
export function remarkInlineCodeFileLinks()
```

Remark plugin: inline code holding one local path becomes a link to it, code already inside a link stays.

**`removeFileRoot`** · `src/frontend/lib/backend/api/fileroots.ts:32-34` · function · ×1 files · ×1 uses

```ts
export async function removeFileRoot(path: string): Promise<RootTree>
```

**`removeFileRoot`** · `src/frontend/lib/backend/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/fileroots.ts`](lib/backend/api/fileroots.ts.md#interface-removeFileRoot)

**`removeStorageUnder`** · `src/frontend/lib/storage.ts:34-41` · function · ×1 files · ×1 uses

```ts
export function removeStorageUnder(prefix: string, keptKeys: ReadonlySet<string>): void
```

Remove every `localStorage` key starting with `prefix` except `keptKeys`.

**`removeWorktree`** · `src/frontend/lib/backend/api/git.ts:21-23` · function · ×1 files · ×2 uses

```ts
export async function removeWorktree(root: string, path: string, force = false): Promise<void>
```

Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off.

**`removeWorktree`** · `src/frontend/lib/backend/api/index.ts:8` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/git.ts`](lib/backend/api/git.ts.md#interface-removeWorktree)

**`renameDocument`** · `src/frontend/lib/backend/api/documents.ts:47-49` · function · ×1 files · ×1 uses

```ts
export async function renameDocument(slug: string, path: string, name: string): Promise<RenamedDocument>
```

**`renameDocument`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](lib/backend/api/documents.ts.md#interface-renameDocument)

**`renameLearnSession`** · `src/frontend/lib/backend/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/learn.ts`](lib/backend/api/learn.ts.md#interface-renameLearnSession)

**`renameLearnSession`** · `src/frontend/lib/backend/api/learn.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function renameLearnSession(sessionId: string, title: string): Promise<string>
```

Rename a learn session in LearnHarness, resolving to the title it stored.

**`renameProject`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](lib/backend/api/projects.ts.md#interface-renameProject)

**`renameProject`** · `src/frontend/lib/backend/api/projects.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function renameProject(slug: string, name: string): Promise<{ name: string; slug: string; archived: boolean }>
```

**`renderCanvasTextToJpeg`** · `src/frontend/lib/domain/canvasRender.ts:23-29` · function · ×1 files · ×1 uses

```ts
export async function renderCanvasTextToJpeg(text: string): Promise<Blob | null>
```

Rasterize saved canvas text into a JPEG, or null when it holds no ink, text or images.

**`renderCanvasToJpeg`** · `src/frontend/lib/canvasExport.ts:209-217` · function · ×1 files · ×1 uses

```ts
export async function renderCanvasToJpeg(strokes: StrokeData[], padding = 20, images: EmbedRect[] = [], texts: TextData[] = []): Promise<Blob>
```

Crops to the bounding box of all content plus `padding`. Rejects when there is nothing to render.

**`renderStrokesToJpeg`** · `src/frontend/lib/canvasExport.ts:219-226` · function · ×1 files · ×1 uses

```ts
export async function renderStrokesToJpeg(
  strokes: StrokeData[],
  width: number,
  height: number,
  bgColor: string,
): Promise<Blob>
```

**`resetResources`** · `src/frontend/lib/resource.ts:222-225` · function · ×1 files · ×1 uses

```ts
export function resetResources(): void
```

Forget every resource's value and read in progress without notifying, so one test's values never reach the next.

**`restoreHistory`** · `src/frontend/lib/domain/canvasDocument.ts:271-305` · function · ×1 files · ×1 uses

```ts
export function restoreHistory(doc: CanvasDocument, changes: CanvasHistoryChange[], direction: "undo" | "redo"): CanvasDocument
```

Replay a recorded delta onto the live doc. A change is skipped when its entity was edited since
(no longer equals the expected state), and removed entities return at their recorded index.

**`retryImport`** · `src/frontend/lib/retryImport.ts:8-17` · function · ×1 files · ×1 uses

```ts
export async function retryImport<T>(load: () => Promise<T>): Promise<T>
```

`load()`, called again with backoff when it rejects, up to `ATTEMPTS` times. Rejects with the last error.

**`retryWhenStale`** · `src/frontend/lib/resource.ts:214-219` · function · ×1 files · ×1 uses

```ts
export function retryWhenStale(read: () => void, signal: AbortSignal): void
```

Run `read` once at the next `revalidateStale`, unless `signal` aborted by then.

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

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](lib/backend/api/shareLinks.ts.md#interface-revokeShare)

**`revokeShare`** · `src/frontend/lib/backend/api/shareLinks.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function revokeShare(target: ShareTarget): Promise<void>
```

**`rewindThread`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-rewindThread)

**`rewindThread`** · `src/frontend/lib/backend/api/threads.ts:178-180` · function · ×1 files · ×1 uses

```ts
export function rewindThread(threadId: ThreadId, checkpointId: CheckpointId, restoreFiles: boolean): Promise<void>
```

Drop every turn after the checkpoint's turn, with `restoreFiles` the workspace changes too. Answers once done;
the engine emits no item removal, so the caller re-reads the items.

**`roundedPath`** · `src/frontend/lib/domain/edgeRouting.ts:264-279` · function · ×1 files · ×1 uses

```ts
export function roundedPath(points: readonly Point[], radius: number): string
```

A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment.

**`routeEdges`** · `src/frontend/lib/domain/edgeRouting.ts:97-170` · function · ×1 files · ×1 uses

```ts
export function routeEdges(cards: readonly RouteCard[], edges: readonly RouteEdge[]): Map<string, Point[]> | null
```

Routes every connection; null when libavoid has not loaded. A connection is
missing from the result when it cannot be routed, e.g. one end inside the other.
Every card is an obstacle, frames are not: all connections share one router,
which is what lets libavoid see them all and nudge them apart.

**`runThreadCommand`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-runThreadCommand)

**`runThreadCommand`** · `src/frontend/lib/backend/api/threads.ts:156-158` · function · ×1 files · ×1 uses

```ts
export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void>
```

**`runThreadShell`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-runThreadShell)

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

Defined in [`src/frontend/lib/backend/api/system.ts`](lib/backend/api/system.ts.md#interface-saveAnimatedBackground)

**`saveAnimatedBackground`** · `src/frontend/lib/backend/api/system.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function saveAnimatedBackground(enabled: boolean): Promise<void>
```

Store whether the animated app background shows, for this user.

**`saveChat`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](lib/backend/api/projects.ts.md#interface-saveChat)

**`saveChat`** · `src/frontend/lib/backend/api/projects.ts:60-64` · function · ×1 files · ×2 uses

```ts
export async function saveChat(historyFile: string, projectSlug: string | null, messages: Message[], opts: { chatId: string; title: string; usage?: Usage }): Promise<void>
```

Save a chat to `historyFile`: through its project's tab when it belongs to `projectSlug`, as a plain history otherwise.

**`saveModelDefaults`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](lib/backend/api/models.ts.md#interface-saveModelDefaults)

**`saveModelDefaults`** · `src/frontend/lib/backend/api/models.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function saveModelDefaults(defaults: ModelDefaults): Promise<ModelsResponse>
```

**`saveModelProviders`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](lib/backend/api/models.ts.md#interface-saveModelProviders)

**`saveModelProviders`** · `src/frontend/lib/backend/api/models.ts:14-20` · function · ×1 files · ×1 uses

```ts
export async function saveModelProviders(providers: ModelProvider[]): Promise<ModelsResponse>
```

**`saveModelTabOrder`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](lib/backend/api/models.ts.md#interface-saveModelTabOrder)

**`saveModelTabOrder`** · `src/frontend/lib/backend/api/models.ts:22-24` · function · ×1 files · ×1 uses

```ts
export async function saveModelTabOrder(order: string[]): Promise<ModelsResponse>
```

**`savePrompt`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](lib/backend/api/models.ts.md#interface-savePrompt)

**`savePrompt`** · `src/frontend/lib/backend/api/models.ts:51-53` · function · ×1 files · ×2 uses

```ts
export async function savePrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

**`savePromptOrder`** · `src/frontend/lib/backend/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/models.ts`](lib/backend/api/models.ts.md#interface-savePromptOrder)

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

Defined in [`src/frontend/lib/backend/api/chat.ts`](lib/backend/api/chat.ts.md#interface-searchChats)

**`searchThreads`** · `src/frontend/lib/backend/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-searchThreads)

**`searchThreads`** · `src/frontend/lib/backend/api/threads.ts:55-57` · function · ×1 files · ×1 uses

```ts
export function searchThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

**`setAmbientCanvas`** · `src/frontend/lib/ambientCanvas.ts:10-13` · function · ×1 files · ×2 uses

```ts
export function setAmbientCanvas(next: HTMLCanvasElement | null): void
```

**`setProjectArchived`** · `src/frontend/lib/backend/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/projects.ts`](lib/backend/api/projects.ts.md#interface-setProjectArchived)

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

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](lib/backend/api/shareLinks.ts.md#interface-shareLinkUrl)

**`shareLinkUrl`** · `src/frontend/lib/backend/api/shareLinks.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function shareLinkUrl(secret: string): string
```

The page opening a link. The secret rides in the fragment, which browsers never send to the page's host.

**`sharedCanvasEndpoint`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](lib/backend/api/shareLinks.ts.md#interface-sharedCanvasEndpoint)

**`sharedCanvasEndpoint`** · `src/frontend/lib/backend/api/shareLinks.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function sharedCanvasEndpoint(secret: string): CanvasEndpoint
```

**`sharedContentUrl`** · `src/frontend/lib/backend/api/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/shareLinks.ts`](lib/backend/api/shareLinks.ts.md#interface-sharedContentUrl)

**`sharedContentUrl`** · `src/frontend/lib/backend/api/shareLinks.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function sharedContentUrl(secret: string): string
```

**`shutdownKernel`** · `src/frontend/lib/backend/api/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/jupyter.ts`](lib/backend/api/jupyter.ts.md#interface-shutdownKernel)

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

Defined in [`src/frontend/lib/backend/api/factory.ts`](lib/backend/api/factory.ts.md#interface-startFactoryPreview)

**`startKernel`** · `src/frontend/lib/backend/api/index.ts:22` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/jupyter.ts`](lib/backend/api/jupyter.ts.md#interface-startKernel)

**`startKernel`** · `src/frontend/lib/backend/api/jupyter.ts:12-14` · function · ×1 files · ×2 uses

```ts
export function startKernel(path: string, name: string): Promise<RunningKernel>
```

Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one.

**`startRedeploy`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](lib/backend/api/system.ts.md#interface-startRedeploy)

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

Defined in [`src/frontend/lib/backend/api/factory.ts`](lib/backend/api/factory.ts.md#interface-stopFactoryPreview)

**`storeDrawing`** · `src/frontend/lib/backend/api/documents.ts:63-65` · function · ×1 files · ×1 uses

```ts
export async function storeDrawing(filename: string, blob: Blob): Promise<void>
```

Store a rendered canvas (.jpg) as a database asset.

**`storeDrawing`** · `src/frontend/lib/backend/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/documents.ts`](lib/backend/api/documents.ts.md#interface-storeDrawing)

**`storeWorkbenchImage`** · `src/frontend/lib/backend/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/workbench.ts`](lib/backend/api/workbench.ts.md#interface-storeWorkbenchImage)

**`storeWorkbenchImage`** · `src/frontend/lib/backend/api/workbench.ts:30-32` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchImage(path: string, image: Blob): Promise<StoredImage>
```

Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder path and the line to insert.

**`strokeOutlinePath`** · `src/frontend/lib/drawing.ts:59-61` · function · ×1 files · ×2 uses

```ts
export function strokeOutlinePath(points: number[][], size: number, options: Parameters<typeof getStroke>[1] = STROKE_OPTIONS): string
```

SVG path of a freehand stroke's outline. Returns "" when the stroke is too short to outline.

**`submitCanvasMutations`** · `src/frontend/lib/backend/api/canvases.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function submitCanvasMutations(endpoint: CanvasEndpoint, mutations: CanvasMutation[]): Promise<{ revision: number }>
```

Resolves with the revision holding these mutations; the stream delivers their content.

**`submitCanvasMutations`** · `src/frontend/lib/backend/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/backend/api/canvases.ts`](lib/backend/api/canvases.ts.md#interface-submitCanvasMutations)

**`subscribeAmbientCanvas`** · `src/frontend/lib/ambientCanvas.ts:19-22` · function · ×1 files · ×1 uses

```ts
export function subscribeAmbientCanvas(listener: () => void): () => void
```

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

Defined in [`src/frontend/lib/backend/api/threads.ts`](lib/backend/api/threads.ts.md#interface-threadImageUrl)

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

**`toSplitRows`** · `src/frontend/lib/diff.ts:78-94` · function · ×1 files · ×1 uses

```ts
export function toSplitRows(lines: PatchLine[]): SplitRow[]
```

Pair each run of removed lines with the added run after it, context lines appear on both sides.

**`toggled`** · `src/frontend/lib/utils.ts:45-49` · function · ×1 files · ×2 uses

```ts
export function toggled<T>(set: ReadonlySet<T>, value: T): Set<T>
```

Copy of `set` with `value` removed when present, added otherwise.

**`transcribeDictation`** · `src/frontend/lib/backend/api/index.ts:4` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/backend/api/system.ts`](lib/backend/api/system.ts.md#interface-transcribeDictation)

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

Defined in [`src/frontend/lib/backend/api/factory.ts`](lib/backend/api/factory.ts.md#interface-uploadFactoryImage)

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

**`zoomCamera`** · `src/frontend/lib/domain/viewport.ts:42-58` · function · ×1 files · ×2 uses

```ts
export function zoomCamera(
  camera: InfiniteViewportCamera,
  factor: number,
  viewport: ViewportSize,
  anchor: ZoomAnchor,
  cursor?: Point,
): InfiniteViewportCamera
```

Scale the camera by `factor`. A "cursor" anchor keeps the world point under `cursor` fixed on screen.
