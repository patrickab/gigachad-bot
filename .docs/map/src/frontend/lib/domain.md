# `src/frontend/lib/domain`

?

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`architecture.ts`](domain/architecture.ts.md)           | Wire types for /api/architecture: the LikeC4 workspace the C4 service returns and the operations it accepts. The `.c4`… |
| [`architecturePaths.ts`](domain/architecturePaths.ts.md) | Any `.c4` source in a project's workspace, nested folders included: `graph/&lt;slug>/backend/api.c4`. |
| [`brainstorm.ts`](domain/brainstorm.ts.md)               | The factory's brainstorm as `brainstorm.get {repo}` and `waves.list`'s `brainstorm` answer it, and what of it is… |
| [`canvasAttachments.ts`](domain/canvasAttachments.ts.md) | ? |
| [`canvasDocument.ts`](domain/canvasDocument.ts.md)       | ? |
| [`canvasRender.ts`](domain/canvasRender.ts.md)           | ? |
| [`decisions.ts`](domain/decisions.ts.md)                 | Wire shapes of the decision asks and "Decided for you" API (`/api/decisions`, contract decision-asks-api): JSON keys… |
| [`edgeRouting.ts`](domain/edgeRouting.ts.md)             | Connection routing with libavoid (WebAssembly, served from /libavoid.wasm): right-angled routes that keep clear of… |
| [`factory.ts`](domain/factory.ts.md)                     | The factory core's JSON answers as `POST /api/factory/call` gives them, the backend's task preview, and the one cost… |
| [`factoryAnswers.ts`](domain/factoryAnswers.ts.md)       | The one parser of the factory answers `waves.list`, `brainstorm.get`, `plans.get`, `insights`, `release.status`,… |
| [`files.ts`](domain/files.ts.md)                         | ? |
| [`histories.ts`](domain/histories.ts.md)                 | ? |
| [`historyFile.ts`](domain/historyFile.ts.md)             | Split `slug/filename` (project chat) into parts. A bare filename has no slug. |
| [`jupyter.ts`](domain/jupyter.ts.md)                     | One kernel environment the backend offers for a notebook, see `GET /api/jupyter/kernelspecs`. |
| [`latex.ts`](domain/latex.ts.md)                         | ? |
| [`memory.ts`](domain/memory.ts.md)                       | Shapes of the memory-store REST API (`/api/memory`): memory_stores hold directories, memories (fact lists) and… |
| [`memoryTool.ts`](domain/memoryTool.ts.md)               | The text of a memory tool call's row (`list_memories`, `read_memories`, `apply_memory_ops`), shared by the chat's tool… |
| [`pairs.ts`](domain/pairs.ts.md)                         | ? |
| [`projects.ts`](domain/projects.ts.md)                   | ? |
| [`threads.ts`](domain/threads.ts.md)                     | Wire shapes of the agent-thread routes (`/api/threads`, contract threads-http-api). |
| [`types.ts`](domain/types.ts.md)                         | The frontend's shared domain types: chat usage and messages, model catalogs, workspace views (Pi, learn) and the shapes… |
| [`viewport.ts`](domain/viewport.ts.md)                   | ? |
| [`workbench.ts`](domain/workbench.ts.md)                 | ? |

## Imports from

- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/backend/`](backend.md)
- [`src/frontend/lib/factory-answers/`](factory-answers.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/file-tree/`](../components/ui/file-tree.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/chat/`](../features/chat.md)
- [`src/frontend/features/chat/composer/`](../features/chat/composer.md)
- [`src/frontend/features/chat/messages/`](../features/chat/messages.md)
- [`src/frontend/features/chat/preview/`](../features/chat/preview.md)
- [`src/frontend/features/editor/`](../features/editor.md)
- [`src/frontend/features/editor/architecture/`](../features/editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](../features/editor/canvas.md)
- [`src/frontend/features/editor/canvas/attachments/`](../features/editor/canvas/attachments.md)
- [`src/frontend/features/editor/canvas/camera/`](../features/editor/canvas/camera.md)
- [`src/frontend/features/editor/canvas/ink/`](../features/editor/canvas/ink.md)
- [`src/frontend/features/editor/canvas/selection/`](../features/editor/canvas/selection.md)
- [`src/frontend/features/editor/diff/`](../features/editor/diff.md)
- [`src/frontend/features/editor/pdf/`](../features/editor/pdf.md)
- [`src/frontend/features/factory/`](../features/factory.md)
- [`src/frontend/features/latex/`](../features/latex.md)
- [`src/frontend/features/learn/`](../features/learn.md)
- [`src/frontend/features/memory/`](../features/memory.md)
- [`src/frontend/features/navigation/`](../features/navigation.md)
- [`src/frontend/features/notebook/`](../features/notebook.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/projects/`](../features/projects.md)
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/features/threads/`](../features/threads.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/backend/`](backend.md)
- [`src/frontend/lib/backend/api/`](backend/api.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Attachment`](domain/types.ts.md#interface-Attachment) | interface | ×23 | ×75 |  | `src/frontend/lib/domain/types.ts:13-28` |
| [`ThreadSummary`](domain/threads.ts.md#interface-ThreadSummary) | interface | ×15 | ×53 |  | `src/frontend/lib/domain/threads.ts:223-239` |
| [`CanvasDocument`](domain/canvasDocument.ts.md#interface-CanvasDocument) | interface | ×14 | ×42 |  | `src/frontend/lib/domain/canvasDocument.ts:74-81` |
| [`ThreadItem`](domain/threads.ts.md#interface-ThreadItem) | type | ×13 | ×65 | The engine-neutral transcript item every agent view renders (contract thread-view). | `src/frontend/lib/domain/threads.ts:196-210` |
| [`Point`](domain/edgeRouting.ts.md#interface-Point) | interface | ×12 | ×28 |  | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`FactoryTask`](domain/factory.ts.md#interface-FactoryTask) | interface | ×9 | ×29 | A task as every client sees it (the core's `TaskView`). | `src/frontend/lib/domain/factory.ts:171-208` |
| [`LearnView`](domain/types.ts.md#interface-LearnView) | type | ×9 | ×24 | What a learn tab shows in LearnHarness's shared frame. | `src/frontend/lib/domain/types.ts:269-273` |
| [`Message`](domain/types.ts.md#interface-Message) | interface | ×9 | ×53 |  | `src/frontend/lib/domain/types.ts:140-147` |
| [`ModelsResponse`](domain/types.ts.md#interface-ModelsResponse) | interface | ×8 | ×22 |  | `src/frontend/lib/domain/types.ts:177-185` |
| [`parseFactoryAnswer`](domain/factoryAnswers.ts.md#interface-parseFactoryAnswer) | function | ×8 | ×10 | Checks a factory answer against the types this frontend knows; never throws. | `src/frontend/lib/domain/factoryAnswers.ts:709-713` |
| [`ModelRef`](domain/threads.ts.md#interface-ModelRef) | interface | ×7 | ×14 | The model a thread runs: harness, model id and thinking level. | `src/frontend/lib/domain/threads.ts:168-172` |
| [`ProjectDocument`](domain/projects.ts.md#interface-ProjectDocument) | interface | ×7 | ×31 |  | `src/frontend/lib/domain/projects.ts:3-10` |
| [`ProjectListItem`](domain/projects.ts.md#interface-ProjectListItem) | interface | ×7 | ×16 |  | `src/frontend/lib/domain/projects.ts:34-42` |
| [`isArchitecturePath`](domain/architecturePaths.ts.md#interface-isArchitecturePath) | constant | ×7 | ×9 | Any `.c4` source in a project's workspace, nested folders included: `graph/&lt;slug>/backend/api.c4`. | `src/frontend/lib/domain/architecturePaths.ts:2` |
| [`CheckpointId`](domain/threads.ts.md#interface-CheckpointId) | type | ×6 | ×9 |  | `src/frontend/lib/domain/threads.ts:13` |
| [`FactoryWave`](domain/factory.ts.md#interface-FactoryWave) | type | ×6 | ×12 | A wave as every client sees it: tasks on one branch, reviewed and merged as a whole. | `src/frontend/lib/domain/factory.ts:343` |
| [`LearnSession`](domain/types.ts.md#interface-LearnSession) | interface | ×6 | ×19 | A LearnHarness learn session and the project it is grouped under (`GET /api/learn/sessions`). | `src/frontend/lib/domain/types.ts:276-291` |
| [`OutgoingImage`](domain/threads.ts.md#interface-OutgoingImage) | interface | ×6 | ×8 | An image the user attaches to a message, its bytes base64-encoded. | `src/frontend/lib/domain/threads.ts:277-280` |
| [`Usage`](domain/types.ts.md#interface-Usage) | interface | ×6 | ×16 |  | `src/frontend/lib/domain/types.ts:7-11` |
| [`ArchitectureOperation`](domain/architecture.ts.md#interface-ArchitectureOperation) | type | ×5 | ×7 |  | `src/frontend/lib/domain/architecture.ts:90-111` |
| [`BrainstormSpecification`](domain/brainstorm.ts.md#interface-BrainstormSpecification) | type | ×5 | ×9 |  | `src/frontend/lib/domain/brainstorm.ts:54` |
| [`ChatRequest`](domain/types.ts.md#interface-ChatRequest) | interface | ×5 | ×11 |  | `src/frontend/lib/domain/types.ts:149-162` |
| [`DiffStatus`](domain/files.ts.md#interface-DiffStatus) | type | ×5 | ×6 |  | `src/frontend/lib/domain/files.ts:67` |
| [`EdgeStyle`](domain/edgeRouting.ts.md#interface-EdgeStyle) | type | ×5 | ×10 | How connections are drawn: a preference of the window or canvas hosting the graph. | `src/frontend/lib/domain/edgeRouting.ts:10` |
| [`FactoryTimelineEntry`](domain/factory.ts.md#interface-FactoryTimelineEntry) | type | ×5 | ×12 | One entry of a task's timeline (the core's `TimelineEntry`), discriminated on `kind`. | `src/frontend/lib/domain/factory.ts:322-324` |
| [`FileTreeNode`](domain/files.ts.md#interface-FileTreeNode) | interface | ×5 | ×12 |  | `src/frontend/lib/domain/files.ts:8-15` |
| [`Harness`](domain/threads.ts.md#interface-Harness) | interface | ×5 | ×13 | An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI. | `src/frontend/lib/domain/threads.ts:49-57` |
| [`Json`](domain/threads.ts.md#interface-Json) | type | ×5 | ×10 |  | `src/frontend/lib/domain/threads.ts:18` |
| [`ModelProvider`](domain/types.ts.md#interface-ModelProvider) | interface | ×5 | ×12 |  | `src/frontend/lib/domain/types.ts:192-199` |
| [`PlotFigure`](domain/types.ts.md#interface-PlotFigure) | interface | ×5 | ×6 | Plotly figure JSON exactly as `fig.to_json()` writes it; Plotly validates the interior. | `src/frontend/lib/domain/types.ts:46-50` |
| [`RootDiffFiles`](domain/files.ts.md#interface-RootDiffFiles) | interface | ×5 | ×6 |  | `src/frontend/lib/domain/files.ts:69-72` |
| [`ThreadId`](domain/threads.ts.md#interface-ThreadId) | type | ×5 | ×41 |  | `src/frontend/lib/domain/threads.ts:11` |
| [`ThreadImage`](domain/threads.ts.md#interface-ThreadImage) | interface | ×5 | ×6 | An image a transcript item shows, `url` under `/api/threads`. | `src/frontend/lib/domain/threads.ts:178-181` |
| [`ToolCallRecord`](domain/types.ts.md#interface-ToolCallRecord) | interface | ×5 | ×14 | A tool invocation the model made on its own, rendered as its own chat element. Unlike a QA pair it has no user turn: it… | `src/frontend/lib/domain/types.ts:106-117` |
| [`architectureSlug`](domain/architecturePaths.ts.md#interface-architectureSlug) | constant | ×5 | ×5 | `graph/&lt;slug>/backend/api.c4` -> `&lt;slug>`. | `src/frontend/lib/domain/architecturePaths.ts:4` |
| [`emptyCanvasDoc`](domain/canvasDocument.ts.md#interface-emptyCanvasDoc) | function | ×5 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:127-129` |
| [`ArchitectureWorkspace`](domain/architecture.ts.md#interface-ArchitectureWorkspace) | interface | ×4 | ×15 |  | `src/frontend/lib/domain/architecture.ts:85-88` |
| [`Ask`](domain/decisions.ts.md#interface-Ask) | interface | ×4 | ×16 | A structured ask; `answer` and `delivery` are null while it is open. | `src/frontend/lib/domain/decisions.ts:27-44` |
| [`BrainstormItem`](domain/brainstorm.ts.md#interface-BrainstormItem) | type | ×4 | ×7 | An item of record `R`: meta always, record fields only when the factory wrote them (an old item lacks newer ones). | `src/frontend/lib/domain/brainstorm.ts:49` |
| [`BranchMeta`](domain/histories.ts.md#interface-BranchMeta) | interface | ×4 | ×9 |  | `src/frontend/lib/domain/histories.ts:7-13` |
| [`Checkpoint`](domain/threads.ts.md#interface-Checkpoint) | interface | ×4 | ×9 | The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one. | `src/frontend/lib/domain/threads.ts:109-113` |
| [`FactoryAgentRow`](domain/factory.ts.md#interface-FactoryAgentRow) | type | ×4 | ×10 | One agent of the agents table; its tier is its launch's (`agent`), null before one is recorded. | `src/frontend/lib/domain/factory.ts:374` |
| [`FactoryUsage`](domain/factory.ts.md#interface-FactoryUsage) | type | ×4 | ×8 | Tokens and dollars (rounded to cents) of model calls; `input` is uncached input tokens. | `src/frontend/lib/domain/factory.ts:165` |
| [`ModelDefaults`](domain/types.ts.md#interface-ModelDefaults) | interface | ×4 | ×10 |  | `src/frontend/lib/domain/types.ts:190` |
| [`SendMode`](domain/threads.ts.md#interface-SendMode) | type | ×4 | ×3 | `prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end. | `src/frontend/lib/domain/threads.ts:274` |
| [`ThreadStatus`](domain/threads.ts.md#interface-ThreadStatus) | type | ×4 | ×9 | `waiting`: a dialog or secret request is open. | `src/frontend/lib/domain/threads.ts:175` |
| [`UiPart`](domain/threads.ts.md#interface-UiPart) | interface | ×4 | ×9 | Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread"). | `src/frontend/lib/domain/threads.ts:213-221` |
| [`architectureSource`](domain/architecturePaths.ts.md#interface-architectureSource) | constant | ×4 | ×4 | `graph/&lt;slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace. | `src/frontend/lib/domain/architecturePaths.ts:6` |
| [`attachmentTraits`](domain/canvasAttachments.ts.md#interface-attachmentTraits) | constant | ×4 | ×4 | Everything that differs between attachment kinds, in one place. | `src/frontend/lib/domain/canvasAttachments.ts:20-26` |
| [`canvasEntityId`](domain/canvasDocument.ts.md#interface-canvasEntityId) | function | ×4 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:131-133` |
| [`formatCost`](domain/factory.ts.md#interface-formatCost) | function | ×4 | ×5 | Dollars, to the tenth of a cent below ten cents: a review on a small model costs less than one cent. | `src/frontend/lib/domain/factory.ts:471-473` |
| [`mountOf`](domain/files.ts.md#interface-mountOf) | constant | ×4 | ×8 | Registered path of a file-root node: its mount when set, else its own path. | `src/frontend/lib/domain/files.ts:18` |
| [`parseHistoryFile`](domain/historyFile.ts.md#interface-parseHistoryFile) | function | ×4 | ×5 | Split `slug/filename` (project chat) into parts. A bare filename has no slug. | `src/frontend/lib/domain/historyFile.ts:2-8` |
| [`BrainstormDecision`](domain/brainstorm.ts.md#interface-BrainstormDecision) | type | ×3 | ×12 |  | `src/frontend/lib/domain/brainstorm.ts:52` |
| [`BrainstormPoint`](domain/brainstorm.ts.md#interface-BrainstormPoint) | type | ×3 | ×9 |  | `src/frontend/lib/domain/brainstorm.ts:55` |
| [`BrainstormRef`](domain/brainstorm.ts.md#interface-BrainstormRef) | type | ×3 | ×3 | The repository and store of a session's brainstorm. | `src/frontend/lib/domain/brainstorm.ts:73` |
| [`CanvasAttachment`](domain/canvasDocument.ts.md#interface-CanvasAttachment) | type | ×3 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:57` |
| [`ContextUsage`](domain/threads.ts.md#interface-ContextUsage) | interface | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:103-106` |
| [`EngineEvent`](domain/threads.ts.md#interface-EngineEvent) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:156-165` |
| [`Fact`](domain/memory.ts.md#interface-Fact) | interface | ×3 | ×5 | An active fact of a memory. | `src/frontend/lib/domain/memory.ts:28-33` |
| [`HarnessUsage`](domain/threads.ts.md#interface-HarnessUsage) | interface | ×3 | ×5 |  | `src/frontend/lib/domain/threads.ts:131-134` |
| [`KernelSpecs`](domain/jupyter.ts.md#interface-KernelSpecs) | interface | ×3 | ×7 |  | `src/frontend/lib/domain/jupyter.ts:10-14` |
| [`OpenSecretRequest`](domain/threads.ts.md#interface-OpenSecretRequest) | interface | ×3 | ×5 | A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the… | `src/frontend/lib/domain/threads.ts:300-306` |
| [`PiCatalog`](domain/types.ts.md#interface-PiCatalog) | interface | ×3 | ×5 |  | `src/frontend/lib/domain/types.ts:217-227` |
| [`ProviderUsageReport`](domain/types.ts.md#interface-ProviderUsageReport) | interface | ×3 | ×4 |  | `src/frontend/lib/domain/types.ts:248-255` |
| [`RootFile`](domain/files.ts.md#interface-RootFile) | interface | ×3 | ×5 |  | `src/frontend/lib/domain/files.ts:3-6` |
| [`RouteCard`](domain/edgeRouting.ts.md#interface-RouteCard) | interface | ×3 | ×5 |  | `src/frontend/lib/domain/edgeRouting.ts:21-26` |
| [`TexProject`](domain/latex.ts.md#interface-TexProject) | interface | ×3 | ×6 | The LaTeX project a file belongs to. | `src/frontend/lib/domain/latex.ts:27-31` |
| [`ThreadCommand`](domain/threads.ts.md#interface-ThreadCommand) | interface | ×3 | ×3 | A harness command (Pi `/compact`, extension commands). | `src/frontend/lib/domain/threads.ts:267-271` |
| [`ThreadSearchResult`](domain/threads.ts.md#interface-ThreadSearchResult) | interface | ×3 | ×3 |  | `src/frontend/lib/domain/threads.ts:261-264` |
| [`ThreadUsage`](domain/threads.ts.md#interface-ThreadUsage) | interface | ×3 | ×5 | The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null when the harness reports none. | `src/frontend/lib/domain/threads.ts:116-122` |
| [`imageFrameEmbeds`](domain/canvasRender.ts.md#interface-imageFrameEmbeds) | function | ×3 | ×3 | Embed rects of a canvas's image frames. | `src/frontend/lib/domain/canvasRender.ts:7-11` |
| [`A4_ASPECT`](domain/canvasDocument.ts.md#interface-A4_ASPECT) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:5` |
| [`A4_WIDTH`](domain/canvasDocument.ts.md#interface-A4_WIDTH) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:4` |
| [`ArchitectureElement`](domain/architecture.ts.md#interface-ArchitectureElement) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/architecture.ts:6-15` |
| [`ArchitectureView`](domain/architecture.ts.md#interface-ArchitectureView) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/architecture.ts:41-54` |
| [`AskAnswerChoice`](domain/decisions.ts.md#interface-AskAnswerChoice) | type | ×2 | ×3 | Exactly one: an option's index, or the owner's own non-empty text. | `src/frontend/lib/domain/decisions.ts:56` |
| [`AttachmentPatch`](domain/canvasDocument.ts.md#interface-AttachmentPatch) | type | ×2 | ×3 | Fields a placed attachment window may change. | `src/frontend/lib/domain/canvasDocument.ts:61` |
| [`Brainstorm`](domain/brainstorm.ts.md#interface-Brainstorm) | type | ×2 | ×6 | The factory's `brainstorm.get` answer with each log's items narrowed to their record's fields and its graph's tokens… | `src/frontend/lib/domain/brainstorm.ts:68-71` |
| [`BrainstormFields`](domain/brainstorm.ts.md#interface-BrainstormFields) | interface | ×2 | ×3 | The fields per record, the factory's items narrowed to what the frontend reads. Refs are item ids; `from` (parent ids)… | `src/frontend/lib/domain/brainstorm.ts:31-47` |
| [`BrainstormGraphNode`](domain/brainstorm.ts.md#interface-BrainstormGraphNode) | type | ×2 | ×44 |  | `src/frontend/lib/domain/brainstorm.ts:65` |
| [`BrainstormGraphTokens`](domain/brainstorm.ts.md#interface-BrainstormGraphTokens) | type | ×2 | ×2 | A graph node's tokens; `cacheRead` and `cacheWrite` absent from an older factory (unknown). | `src/frontend/lib/domain/brainstorm.ts:64` |
| [`BrainstormIdea`](domain/brainstorm.ts.md#interface-BrainstormIdea) | type | ×2 | ×5 |  | `src/frontend/lib/domain/brainstorm.ts:50` |
| [`CanvasAcceptedBatch`](domain/canvasDocument.ts.md#interface-CanvasAcceptedBatch) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:115-119` |
| [`CanvasFrame`](domain/canvasDocument.ts.md#interface-CanvasFrame) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:16-23` |
| [`CanvasMutation`](domain/canvasDocument.ts.md#interface-CanvasMutation) | interface | ×2 | ×8 | One canvas change: upsert sets `value` on entity `id`, delete omits it. | `src/frontend/lib/domain/canvasDocument.ts:107-113` |
| [`Cursor`](domain/threads.ts.md#interface-Cursor) | type | ×2 | ×1 | Opaque resume point of an event stream: subscribing with it replays every event after it. | `src/frontend/lib/domain/threads.ts:16` |
| [`DecidedEntry`](domain/decisions.ts.md#interface-DecidedEntry) | interface | ×2 | ×12 | A decision taken without the owner; `id` is `recorded:&lt;uuid>` or `factory:&lt;key>`. | `src/frontend/lib/domain/decisions.ts:66-76` |
| [`DirectoryListing`](domain/files.ts.md#interface-DirectoryListing) | interface | ×2 | ×2 | Subdirectories of `path` on the backend host; `parent` is null at the filesystem root. | `src/frontend/lib/domain/files.ts:43-47` |
| [`EditableRecordKind`](domain/brainstorm.ts.md#interface-EditableRecordKind) | type | ×2 | ×4 | The records a card edits; plan notes are only shown. | `src/frontend/lib/domain/brainstorm.ts:21` |
| [`FALLBACK_ASPECT`](domain/canvasDocument.ts.md#interface-FALLBACK_ASPECT) | constant | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:6` |
| [`FactoryActions`](domain/factory.ts.md#interface-FactoryActions) | interface | ×2 | ×6 | `GET /api/factory/actions`: the core's `ACTIONS`. | `src/frontend/lib/domain/factory.ts:63-65` |
| [`FactoryListedTask`](domain/factory.ts.md#interface-FactoryListedTask) | type | ×2 | ×10 | The part of a `tasks.list` task the Plans tab reads (parsed by `parseFactoryAnswer("tasks.list")`). | `src/frontend/lib/domain/factory.ts:211-218` |
| [`FactoryPlan`](domain/factory.ts.md#interface-FactoryPlan) | type | ×2 | ×3 | `plans.get {plan: &lt;store>}`. | `src/frontend/lib/domain/factory.ts:404` |
| [`FactoryPreview`](domain/factory.ts.md#interface-FactoryPreview) | interface | ×2 | ×7 |  | `src/frontend/lib/domain/factory.ts:254-258` |
| [`FactoryRoundTrigger`](domain/factory.ts.md#interface-FactoryRoundTrigger) | type | ×2 | ×2 |  | `src/frontend/lib/domain/factory.ts:260` |
| [`FactoryTaskDiff`](domain/factory.ts.md#interface-FactoryTaskDiff) | interface | ×2 | ×4 | The backend's diff of the task's code (its branch, or its worktree while that still holds the branch) against where it… | `src/frontend/lib/domain/factory.ts:242-246` |
| [`FactoryTier`](domain/factory.ts.md#interface-FactoryTier) | type | ×2 | ×11 |  | `src/frontend/lib/domain/factory.ts:118` |
| [`FactoryTimelineData`](domain/factory.ts.md#interface-FactoryTimelineData) | interface | ×2 | ×5 | `data` of each timeline entry kind: the `factory-*` entry's data unchanged, the coder's and the user's text. | `src/frontend/lib/domain/factory.ts:282-317` |
| [`FactoryWaveDetail`](domain/factory.ts.md#interface-FactoryWaveDetail) | interface | ×2 | ×2 | `waves.get` answers `{ wave: FactoryWaveDetail }`. | `src/frontend/lib/domain/factory.ts:396-401` |
| [`FactoryWaveList`](domain/factory.ts.md#interface-FactoryWaveList) | type | ×2 | ×7 | `waves.list`; `brainstorm` is null outside a factory session. | `src/frontend/lib/domain/factory.ts:390` |
| [`FactoryWaveReview`](domain/factory.ts.md#interface-FactoryWaveReview) | type | ×2 | ×5 | One review of a wave's whole diff; its model is `agent.model`. | `src/frontend/lib/domain/factory.ts:339` |
| [`ImageRef`](domain/threads.ts.md#interface-ImageRef) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:88-91` |
| [`ImportableSession`](domain/threads.ts.md#interface-ImportableSession) | interface | ×2 | ×5 | An interactive Pi or OMP session file not imported yet (contract pi-tab-threads); `importSession` makes it a thread. | `src/frontend/lib/domain/threads.ts:250-259` |
| [`KernelSpecInfo`](domain/jupyter.ts.md#interface-KernelSpecInfo) | interface | ×2 | ×2 | One kernel environment the backend offers for a notebook, see `GET /api/jupyter/kernelspecs`. | `src/frontend/lib/domain/jupyter.ts:2-8` |
| [`LatexBuild`](domain/latex.ts.md#interface-LatexBuild) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/latex.ts:11-18` |
| [`LatexTemplates`](domain/latex.ts.md#interface-LatexTemplates) | interface | ×2 | ×4 | The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty. | `src/frontend/lib/domain/latex.ts:79-82` |
| [`MEMORY_TOOL_NAMES`](domain/memoryTool.ts.md#interface-MEMORY_TOOL_NAMES) | constant | ×2 | ×2 | The memory tools' names; the backend expands the chat's `memory` toggle into these. | `src/frontend/lib/domain/memoryTool.ts:7` |
| [`MaybeKnown`](domain/factory.ts.md#interface-MaybeKnown) | type | ×2 | ×4 | A cost, time or token count as the factory answers it: null or absent while unknown. | `src/frontend/lib/domain/factory.ts:461` |
| [`MemoryListing`](domain/memory.ts.md#interface-MemoryListing) | interface | ×2 | ×3 | One level of a root or memory_store: `memory_stores` are root-relative, everything else memory_store-relative. | `src/frontend/lib/domain/memory.ts:20-25` |
| [`MemoryOp`](domain/memory.ts.md#interface-MemoryOp) | type | ×2 | ×2 | One write of a batch. `update` replaces a fact under a new id, `retire` hides it, `describe` sets a memory's… | `src/frontend/lib/domain/memory.ts:40-45` |
| [`MemoryOpResult`](domain/memory.ts.md#interface-MemoryOpResult) | type | ×2 | ×3 | Outcome of one op, in batch order; `id` is the new fact's id for add and update. | `src/frontend/lib/domain/memory.ts:48-50` |
| [`MemoryRead`](domain/memory.ts.md#interface-MemoryRead) | type | ×2 | ×3 |  | `src/frontend/lib/domain/memory.ts:35-37` |
| [`Model`](domain/threads.ts.md#interface-Model) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:41-46` |
| [`NestedCanvasAttachment`](domain/canvasDocument.ts.md#interface-NestedCanvasAttachment) | type | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:40-44` |
| [`Pair`](domain/pairs.ts.md#interface-Pair) | interface | ×2 | ×5 | One question and its answer. Messages alternate user, assistant, so a pair starts at an even message index. | `src/frontend/lib/domain/pairs.ts:4-11` |
| [`PiView`](domain/types.ts.md#interface-PiView) | type | ×2 | ×3 | What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null… | `src/frontend/lib/domain/types.ts:264-266` |
| [`ProjectData`](domain/projects.ts.md#interface-ProjectData) | interface | ×2 | ×11 |  | `src/frontend/lib/domain/projects.ts:21-26` |
| [`PromptMeta`](domain/types.ts.md#interface-PromptMeta) | interface | ×2 | ×6 |  | `src/frontend/lib/domain/types.ts:257` |
| [`Rect`](domain/edgeRouting.ts.md#interface-Rect) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/edgeRouting.ts:16-19` |
| [`StoredImage`](domain/latex.ts.md#interface-StoredImage) | interface | ×2 | ×3 | A pasted image stored on disk: its absolute `path`, its `placeholder_path` (image folder and file name) relative to the… | `src/frontend/lib/domain/latex.ts:53-58` |
| [`ToolName`](domain/types.ts.md#interface-ToolName) | type | ×2 | ×11 | The tools this build can actually offer the model. | `src/frontend/lib/domain/types.ts:31` |
| [`TranscriptItem`](domain/threads.ts.md#interface-TranscriptItem) | type | ×2 | ×5 |  | `src/frontend/lib/domain/threads.ts:93-101` |
| [`TurnId`](domain/threads.ts.md#interface-TurnId) | type | ×2 | ×6 |  | `src/frontend/lib/domain/threads.ts:12` |
| [`formatKnown`](domain/factory.ts.md#interface-formatKnown) | function | ×2 | ×4 | `format(value)`, or `UNKNOWN_MARK` for an unknown value. | `src/frontend/lib/domain/factory.ts:464-466` |
| [`offsetToCamera`](domain/viewport.ts.md#interface-offsetToCamera) | function | ×2 | ×4 | Inverse of `cameraToOffset` at a given scale. | `src/frontend/lib/domain/viewport.ts:25-31` |
| [`pairMessages`](domain/pairs.ts.md#interface-pairMessages) | function | ×2 | ×2 | Pair user/assistant messages, padding a missing assistant reply with an empty one. | `src/frontend/lib/domain/pairs.ts:14-21` |
| [`parseCanvasDoc`](domain/canvasDocument.ts.md#interface-parseCanvasDoc) | function | ×2 | ×2 | Parse and migrate a saved canvas, returning an empty document for invalid JSON or unknown versions. | `src/frontend/lib/domain/canvasDocument.ts:194-200` |
| [`serializeCanvasDoc`](domain/canvasDocument.ts.md#interface-serializeCanvasDoc) | function | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:202-204` |
| [`waveStageLabel`](domain/factory.ts.md#interface-waveStageLabel) | function | ×2 | ×2 | A wave's stage as the board and a Pi tab show it: interrupted over the stage, a blocked wave's reason after it. | `src/frontend/lib/domain/factory.ts:428-431` |
| [`workbenchKindOf`](domain/workbench.ts.md#interface-workbenchKindOf) | function | ×2 | ×6 | The workbench kind of the file at `path` by its extension: `.tex .bib .sty .cls` LaTeX, `.md` Markdown, else null. | `src/frontend/lib/domain/workbench.ts:11-16` |
| [`ArchitectureTreeEntry`](domain/architecture.ts.md#interface-ArchitectureTreeEntry) | interface | ×1 | ×3 | How a source file is listed, from what it declares: a system declares one top-level element (`backend/backend.c4`), a… | `src/frontend/lib/domain/architecture.ts:70-76` |
| [`ArchitectureViewNode`](domain/architecture.ts.md#interface-ArchitectureViewNode) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/architecture.ts:17-28` |
| [`BRAINSTORM_DIFF_TYPE`](domain/brainstorm.ts.md#interface-BRAINSTORM_DIFF_TYPE) | constant | ×1 | ×1 | The Pi custom message type of the diff the supervisor received at a turn. | `src/frontend/lib/domain/brainstorm.ts:79` |
| [`BackendConfig`](domain/types.ts.md#interface-BackendConfig) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/types.ts:229-240` |
| [`BrainstormPlan`](domain/brainstorm.ts.md#interface-BrainstormPlan) | type | ×1 | ×4 |  | `src/frontend/lib/domain/brainstorm.ts:53` |
| [`BrainstormQuestion`](domain/brainstorm.ts.md#interface-BrainstormQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:51` |
| [`BranchChild`](domain/histories.ts.md#interface-BranchChild) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/histories.ts:15-18` |
| [`CANVAS_ASPECT`](domain/canvasDocument.ts.md#interface-CANVAS_ASPECT) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:7` |
| [`CANVAS_COLLECTIONS`](domain/canvasDocument.ts.md#interface-CANVAS_COLLECTIONS) | constant | ×1 | ×1 | The document's id-keyed entity arrays. Order is the order mutations are derived in. | `src/frontend/lib/domain/canvasDocument.ts:86` |
| [`COLLECTION_KIND`](domain/canvasDocument.ts.md#interface-COLLECTION_KIND) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:99-104` |
| [`CORNER_RADIUS`](domain/edgeRouting.ts.md#interface-CORNER_RADIUS) | constant | ×1 | ×1 | Orthogonal connector, like a flowchart: leave each card perpendicular to its side. Facing sides give a Z whose middle… | `src/frontend/lib/domain/edgeRouting.ts:309` |
| [`CanvasCollection`](domain/canvasDocument.ts.md#interface-CanvasCollection) | type | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:87` |
| [`CanvasSnapshot`](domain/canvasDocument.ts.md#interface-CanvasSnapshot) | interface | ×1 | ×2 | A canonical materialized canvas: every entity carries a stable `id`. | `src/frontend/lib/domain/canvasDocument.ts:122-125` |
| [`CanvasText`](domain/canvasDocument.ts.md#interface-CanvasText) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:63-72` |
| [`Capability`](domain/threads.ts.md#interface-Capability) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:20-37` |
| [`ChatHistoriesResponse`](domain/histories.ts.md#interface-ChatHistoriesResponse) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/histories.ts:3-5` |
| [`ChatHistory`](domain/histories.ts.md#interface-ChatHistory) | interface | ×1 | ×1 | A saved chat as `GET /chat-histories/&lt;file>` returns it. | `src/frontend/lib/domain/histories.ts:21-30` |
| [`DIFF_RECORDS`](domain/brainstorm.ts.md#interface-DIFF_RECORDS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:84` |
| [`DialogRequest`](domain/threads.ts.md#interface-DialogRequest) | type | ×1 | ×1 | `kind` input covers Pi's editor dialog too (`multiline`). | `src/frontend/lib/domain/threads.ts:144-154` |
| [`EDITABLE_FIELDS`](domain/brainstorm.ts.md#interface-EDITABLE_FIELDS) | constant | ×1 | ×3 | The one table of what a card edits: its title field and its text fields. | `src/frontend/lib/domain/brainstorm.ts:101-114` |
| [`EdgeAttachment`](domain/edgeRouting.ts.md#interface-EdgeAttachment) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/edgeRouting.ts:201-204` |
| [`FACTORY_REPO`](domain/factory.ts.md#interface-FACTORY_REPO) | constant | ×1 | ×2 | The factory's own repository: `release.status` and `release.promote` compare and promote its master. | `src/frontend/lib/domain/factory.ts:68` |
| [`FACTORY_TIERS`](domain/factory.ts.md#interface-FACTORY_TIERS) | constant | ×1 | ×5 |  | `src/frontend/lib/domain/factory.ts:122` |
| [`FactoryActionName`](domain/factory.ts.md#interface-FactoryActionName) | type | ×1 | ×1 | Every action of the core, called as `callFactory(action, params)`. | `src/frontend/lib/domain/factory.ts:19-34` |
| [`FactoryConfig`](domain/factory.ts.md#interface-FactoryConfig) | interface | ×1 | ×2 | `config.get`: the repo's `factory.yaml`, or a draft of one with the files it was drawn from. | `src/frontend/lib/domain/factory.ts:155-160` |
| [`FactoryModelList`](domain/factory.ts.md#interface-FactoryModelList) | interface | ×1 | ×2 | `models.get` and `models.set`: the user's factory models (`provider/model` ids), the only ones a task may use. | `src/frontend/lib/domain/factory.ts:109-111` |
| [`FactoryOrchestrator`](domain/factory.ts.md#interface-FactoryOrchestrator) | type | ×1 | ×1 | A wave's orchestrator; `wave` (its wave's id) is its key. | `src/frontend/lib/domain/factory.ts:380` |
| [`FactoryParamSchema`](domain/factory.ts.md#interface-FactoryParamSchema) | interface | ×1 | ×1 | A JSON schema of one parameter of an action, the keys the core uses. | `src/frontend/lib/domain/factory.ts:45-52` |
| [`FactoryPlanSpecification`](domain/factory.ts.md#interface-FactoryPlanSpecification) | type | ×1 | ×1 | A specification of a plan with what it cost (dollars) and its waves' tags, oldest first. | `src/frontend/lib/domain/factory.ts:406` |
| [`FactoryPlanWave`](domain/factory.ts.md#interface-FactoryPlanWave) | type | ×1 | ×3 | A declared wave of a plan; `cost` in dollars. | `src/frontend/lib/domain/factory.ts:408` |
| [`FactoryReleaseStatus`](domain/factory.ts.md#interface-FactoryReleaseStatus) | interface | ×1 | ×3 | `release.status`: the release the factory runs against its master, what runs, the last promotion. | `src/frontend/lib/domain/factory.ts:86-100` |
| [`FactoryRepoAdd`](domain/factory.ts.md#interface-FactoryRepoAdd) | interface | ×1 | ×1 | `repos.add`: the repo it registered (the primary checkout of the path given) and every registered one. | `src/frontend/lib/domain/factory.ts:103-106` |
| [`FactoryRepoSettings`](domain/factory.ts.md#interface-FactoryRepoSettings) | interface | ×1 | ×5 | `settings.get` and `settings.set`. | `src/frontend/lib/domain/factory.ts:148-152` |
| [`FactoryResolvedSettings`](domain/factory.ts.md#interface-FactoryResolvedSettings) | interface | ×1 | ×2 | A repo's settings over the defaults, with `preview`, which only gigachad reads (the core's `ResolvedSettings`). | `src/frontend/lib/domain/factory.ts:133-137` |
| [`FactoryRoles`](domain/factory.ts.md#interface-FactoryRoles) | type | ×1 | ×2 | The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default. | `src/frontend/lib/domain/factory.ts:130` |
| [`FactoryStoredSettings`](domain/factory.ts.md#interface-FactoryStoredSettings) | type | ×1 | ×1 | What a repo's settings file holds: only the keys set (the core's `StoredSettings`). | `src/frontend/lib/domain/factory.ts:140-145` |
| [`FactoryTaskAction`](domain/factory.ts.md#interface-FactoryTaskAction) | type | ×1 | ×1 | The task actions the core would accept for a task now, as `FactoryTask.actions` lists them. | `src/frontend/lib/domain/factory.ts:42` |
| [`FactoryTaskCommand`](domain/factory.ts.md#interface-FactoryTaskCommand) | type | ×1 | ×3 | Transitions the core takes with the task id alone (`tasks.&lt;command>`). | `src/frontend/lib/domain/factory.ts:239` |
| [`FactoryTaskOverrides`](domain/factory.ts.md#interface-FactoryTaskOverrides) | type | ×1 | ×2 | Settings over the repo's stored ones for one new task. | `src/frontend/lib/domain/factory.ts:226` |
| [`FactoryTaskRemoval`](domain/factory.ts.md#interface-FactoryTaskRemoval) | interface | ×1 | ×1 | `tasks.remove`: the removed id and, under `force`, what work it dropped. | `src/frontend/lib/domain/factory.ts:249-252` |
| [`FactoryTaskStart`](domain/factory.ts.md#interface-FactoryTaskStart) | interface | ×1 | ×2 | The params of `tasks.start`. | `src/frontend/lib/domain/factory.ts:229-236` |
| [`FactoryTaskState`](domain/factory.ts.md#interface-FactoryTaskState) | type | ×1 | ×2 |  | `src/frontend/lib/domain/factory.ts:162` |
| [`FactoryTierModels`](domain/factory.ts.md#interface-FactoryTierModels) | type | ×1 | ×2 | The model (`provider/model`) of each tier. | `src/frontend/lib/domain/factory.ts:125` |
| [`FactoryTimeline`](domain/factory.ts.md#interface-FactoryTimeline) | interface | ×1 | ×1 | `tasks.timeline`: the entries after `since`, `next` the cursor for the following read. | `src/frontend/lib/domain/factory.ts:327-330` |
| [`FactoryTree`](domain/factory.ts.md#interface-FactoryTree) | type | ×1 | ×1 | The factory tree, grouped by the factory. | `src/frontend/lib/domain/factory.ts:365` |
| [`FactoryWaveMessage`](domain/factory.ts.md#interface-FactoryWaveMessage) | interface | ×1 | ×1 | `waves.message {id: &lt;wave id>, text}`: `question` is the orchestrator's open question it answers, null when none was… | `src/frontend/lib/domain/factory.ts:411-414` |
| [`FactoryWaveStage`](domain/factory.ts.md#interface-FactoryWaveStage) | type | ×1 | ×1 | Where a wave is: a rejected wave is `blocked` with reason `rejected`. | `src/frontend/lib/domain/factory.ts:333` |
| [`ImportedFrom`](domain/threads.ts.md#interface-ImportedFrom) | interface | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:241-247` |
| [`KIND_COLLECTION`](domain/canvasDocument.ts.md#interface-KIND_COLLECTION) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:92-97` |
| [`KanbanCard`](domain/projects.ts.md#interface-KanbanCard) | interface | ×1 | ×4 |  | `src/frontend/lib/domain/projects.ts:14-19` |
| [`KanbanColumnId`](domain/projects.ts.md#interface-KanbanColumnId) | type | ×1 | ×11 |  | `src/frontend/lib/domain/projects.ts:12` |
| [`LatexIssue`](domain/latex.ts.md#interface-LatexIssue) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/latex.ts:3-9` |
| [`LatexPrimitive`](domain/latex.ts.md#interface-LatexPrimitive) | interface | ×1 | ×4 | One slide primitive of a template set: `id` is `&lt;group>/&lt;name>`, `group_label` the group's heading, `summary` a… | `src/frontend/lib/domain/latex.ts:67-76` |
| [`MEMORY_MCP_PREFIX`](domain/memoryTool.ts.md#interface-MEMORY_MCP_PREFIX) | constant | ×1 | ×1 | How Pi names the memory MCP server's tools: `mcp__&lt;server>__&lt;tool>`. | `src/frontend/lib/domain/memoryTool.ts:10` |
| [`MemoryOpLine`](domain/memoryTool.ts.md#interface-MemoryOpLine) | interface | ×1 | ×1 | One op of an `apply_memory_ops` call: `marker` (`+`, `~`, `−`, `write_doc`, `describe`), `ref` the id or path it names. | `src/frontend/lib/domain/memoryTool.ts:15-19` |
| [`NewAsk`](domain/decisions.ts.md#interface-NewAsk) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/decisions.ts:46-53` |
| [`NewDecidedEntry`](domain/decisions.ts.md#interface-NewDecidedEntry) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/decisions.ts:78-83` |
| [`Overrule`](domain/decisions.ts.md#interface-Overrule) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/decisions.ts:58-63` |
| [`OverruleRequest`](domain/decisions.ts.md#interface-OverruleRequest) | interface | ×1 | ×1 | `decider` as the entry shows it: the store needs it for `factory:` ids it does not hold yet. | `src/frontend/lib/domain/decisions.ts:86-90` |
| [`ReasoningLevels`](domain/types.ts.md#interface-ReasoningLevels) | interface | ×1 | ×2 | Ordered `reasoning_effort` values the model accepts, `none` = off, empty = can't reason. | `src/frontend/lib/domain/types.ts:188` |
| [`RunningKernel`](domain/jupyter.ts.md#interface-RunningKernel) | interface | ×1 | ×2 | The kernel the backend runs for one notebook path. | `src/frontend/lib/domain/jupyter.ts:17-20` |
| [`SandboxOutputRecord`](domain/types.ts.md#interface-SandboxOutputRecord) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:126-131` |
| [`SandboxToolResultRecord`](domain/types.ts.md#interface-SandboxToolResultRecord) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:133-138` |
| [`SecretRequest`](domain/threads.ts.md#interface-SecretRequest) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:136-141` |
| [`SynctexClickedSource`](domain/latex.ts.md#interface-SynctexClickedSource) | interface | ×1 | ×2 | The source spot SyncTeX finds for a double-clicked spot in the PDF, with the 0-based UTF-8 byte `column` of the clicked… | `src/frontend/lib/domain/latex.ts:40-42` |
| [`SynctexSource`](domain/latex.ts.md#interface-SynctexSource) | interface | ×1 | ×2 | The source spot SyncTeX finds for a spot in the PDF: the absolute `path` of the source file and its 1-based `line`. | `src/frontend/lib/domain/latex.ts:34-37` |
| [`SynctexView`](domain/latex.ts.md#interface-SynctexView) | interface | ×1 | ×2 | The PDF spot SyncTeX finds for a source line: 1-based `page`, `x`, `y` in PDF points from its top-left corner and the… | `src/frontend/lib/domain/latex.ts:45-50` |
| [`TEXT_DEFAULT_HEIGHT`](domain/canvasDocument.ts.md#interface-TEXT_DEFAULT_HEIGHT) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:9` |
| [`TEXT_DEFAULT_WIDTH`](domain/canvasDocument.ts.md#interface-TEXT_DEFAULT_WIDTH) | constant | ×1 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:8` |
| [`TemplateSetInfo`](domain/latex.ts.md#interface-TemplateSetInfo) | interface | ×1 | ×2 | A template set a new presentation can start from: `name` goes to the create request, `label` is what the file type… | `src/frontend/lib/domain/latex.ts:61-64` |
| [`ThinkingLevel`](domain/threads.ts.md#interface-ThinkingLevel) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:39` |
| [`ThreadClientFrame`](domain/threads.ts.md#interface-ThreadClientFrame) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:282-284` |
| [`ThreadServerFrame`](domain/threads.ts.md#interface-ThreadServerFrame) | type | ×1 | ×2 |  | `src/frontend/lib/domain/threads.ts:286-297` |
| [`ToolCallProgress`](domain/types.ts.md#interface-ToolCallProgress) | interface | ×1 | ×3 | `tool_progress` SSE payload: an updated timeline for a running tool. | `src/frontend/lib/domain/types.ts:78-81` |
| [`ToolCallResult`](domain/types.ts.md#interface-ToolCallResult) | interface | ×1 | ×3 | `tool_result` SSE payload: every field is always present on the wire. It carries no arguments or status, so the browser… | `src/frontend/lib/domain/types.ts:92-101` |
| [`ToolCallStarted`](domain/types.ts.md#interface-ToolCallStarted) | interface | ×1 | ×3 | `tool_call` SSE payload: the call the model made, before it runs. | `src/frontend/lib/domain/types.ts:84-88` |
| [`ToolResult`](domain/threads.ts.md#interface-ToolResult) | interface | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:183-187` |
| [`ToolSource`](domain/types.ts.md#interface-ToolSource) | interface | ×1 | ×1 | A cited source as it reaches the browser: the backend strips the model-only evidence `content` from every source before… | `src/frontend/lib/domain/types.ts:39-43` |
| [`UsageMeter`](domain/threads.ts.md#interface-UsageMeter) | interface | ×1 | ×0 | One quota meter of a harness; `resetsAt` is an ISO time. | `src/frontend/lib/domain/threads.ts:125-129` |
| [`ViewportSize`](domain/viewport.ts.md#interface-ViewportSize) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/viewport.ts:3-6` |
| [`Worktree`](domain/files.ts.md#interface-Worktree) | interface | ×1 | ×4 |  | `src/frontend/lib/domain/files.ts:49-56` |
| [`WorktreeList`](domain/files.ts.md#interface-WorktreeList) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/files.ts:58-65` |
| [`ZoomAnchor`](domain/viewport.ts.md#interface-ZoomAnchor) | type | ×1 | ×1 |  | `src/frontend/lib/domain/viewport.ts:14` |
| [`arrowHeadPath`](domain/edgeRouting.ts.md#interface-arrowHeadPath) | function | ×1 | ×3 | Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side. | `src/frontend/lib/domain/edgeRouting.ts:297-304` |
| [`attachmentName`](domain/canvasAttachments.ts.md#interface-attachmentName) | function | ×1 | ×1 | Title shown on an attachment window; `shownName` is the display name its project gives the file, if any. | `src/frontend/lib/domain/canvasAttachments.ts:29-32` |
| [`bendPoint`](domain/edgeRouting.ts.md#interface-bendPoint) | constant | ×1 | ×1 | Where a connection with this bend passes: off the midpoint between the card centres, along the normal of the line… | `src/frontend/lib/domain/edgeRouting.ts:187` |
| [`bendThrough`](domain/edgeRouting.ts.md#interface-bendThrough) | constant | ×1 | ×1 | The bend that makes a connection pass `point`'s projection onto the normal: the inverse of `bendPoint`. | `src/frontend/lib/domain/edgeRouting.ts:190` |
| [`buildHistoryFile`](domain/historyFile.ts.md#interface-buildHistoryFile) | function | ×1 | ×1 | Inverse of `parseHistoryFile`. | `src/frontend/lib/domain/historyFile.ts:11-13` |
| [`cameraToOffset`](domain/viewport.ts.md#interface-cameraToOffset) | function | ×1 | ×3 | Screen offset of the world origin for a camera centered on `centerX/centerY`. | `src/frontend/lib/domain/viewport.ts:17-22` |
| [`centre`](domain/edgeRouting.ts.md#interface-centre) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/edgeRouting.ts:172` |
| [`diffEntities`](domain/canvasDocument.ts.md#interface-diffEntities) | function | ×1 | ×1 | Per-entity delta between two id-keyed lists. Unchanged references and entities `same` calls equal are ignored. Upserts… | `src/frontend/lib/domain/canvasDocument.ts:222-239` |
| [`displayName`](domain/projects.ts.md#interface-displayName) | function | ×1 | ×1 | The display name project `slug` gives its file `path`, undefined when it has none. | `src/frontend/lib/domain/projects.ts:45-47` |
| [`edgeAttachments`](domain/edgeRouting.ts.md#interface-edgeAttachments) | function | ×1 | ×1 | Slot points for every edge, keyed by edge id. An edge with an endpoint missing from `cards` is omitted. | `src/frontend/lib/domain/edgeRouting.ts:228-261` |
| [`formatDuration`](domain/factory.ts.md#interface-formatDuration) | function | ×1 | ×1 | `42s`, `2m57s`, `1h05m`; whole seconds floored, negative as `0s`. | `src/frontend/lib/domain/factory.ts:476-487` |
| [`historyChanges`](domain/canvasDocument.ts.md#interface-historyChanges) | function | ×1 | ×1 | Per-entity delta between two docs, matched by id. | `src/frontend/lib/domain/canvasDocument.ts:258-265` |
| [`isNewFileIn`](domain/files.ts.md#interface-isNewFileIn) | function | ×1 | ×1 | Whether `path` lies below one of `folders` without being in their listed trees yet: a file created since they were… | `src/frontend/lib/domain/files.ts:37-40` |
| [`isPlotFigure`](domain/types.ts.md#interface-isPlotFigure) | function | ×1 | ×1 | Any JSON object passes: Plotly validates the interior, so the guard only rejects non-objects. | `src/frontend/lib/domain/types.ts:53-55` |
| [`keyPairs`](domain/pairs.ts.md#interface-keyPairs) | function | ×1 | ×2 | A key per pair that survives the delete of an earlier pair and the replacement of one of its messages (a streamed… | `src/frontend/lib/domain/pairs.ts:34-47` |
| [`loadRouter`](domain/edgeRouting.ts.md#interface-loadRouter) | function | ×1 | ×1 | Loads libavoid once; resolves false (and logs why) if it cannot load, leaving connections unrouted. | `src/frontend/lib/domain/edgeRouting.ts:80-89` |
| [`memoryToolView`](domain/memoryTool.ts.md#interface-memoryToolView) | function | ×1 | ×1 | The summary and op lines of a memory tool call; null for another tool or arguments that cannot be read. | `src/frontend/lib/domain/memoryTool.ts:51-70` |
| [`normalOffset`](domain/edgeRouting.ts.md#interface-normalOffset) | function | ×1 | ×1 | The offset that puts `normalPoint(a, b, offset)` level with `point`: its inverse. | `src/frontend/lib/domain/edgeRouting.ts:181-184` |
| [`normalPoint`](domain/edgeRouting.ts.md#interface-normalPoint) | function | ×1 | ×2 | The point `offset` off the midpoint of `a` and `b`, along the normal of the line joining them. | `src/frontend/lib/domain/edgeRouting.ts:175-178` |
| [`omitKey`](domain/canvasDocument.ts.md#interface-omitKey) | function | ×1 | ×1 | Copy of `value` without `key`; the type stays that of `value` since the key may be a legacy field. | `src/frontend/lib/domain/canvasDocument.ts:159-161` |
| [`opensInWorkbench`](domain/workbench.ts.md#interface-opensInWorkbench) | function | ×1 | ×1 | Whether storage key or disk path `path` opens in the workbench: a `.tex .bib .sty .cls` or `.md` file, except notes… | `src/frontend/lib/domain/workbench.ts:19-21` |
| [`orthogonalRoute`](domain/edgeRouting.ts.md#interface-orthogonalRoute) | function | ×1 | ×1 | The unrouted elbow between two attach points; `axis` is the way a Z's middle lane slides, null for an L. | `src/frontend/lib/domain/edgeRouting.ts:312-332` |
| [`pdfFileNameOf`](domain/latex.ts.md#interface-pdfFileNameOf) | function | ×1 | ×1 | The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`. | `src/frontend/lib/domain/latex.ts:85-87` |
| [`polylineMidpoint`](domain/edgeRouting.ts.md#interface-polylineMidpoint) | function | ×1 | ×1 | The point halfway along a polyline. | `src/frontend/lib/domain/edgeRouting.ts:282-294` |
| [`reframeCamera`](domain/viewport.ts.md#interface-reframeCamera) | function | ×1 | ×1 | Carry a view across a frame resize and an optional host zoom `factor`. The world point at the frame center stays… | `src/frontend/lib/domain/viewport.ts:63-67` |
| [`relocatedWorkbenchPath`](domain/workbench.ts.md#interface-relocatedWorkbenchPath) | function | ×1 | ×1 | Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself. | `src/frontend/lib/domain/workbench.ts:29-40` |
| [`renderCanvasTextToJpeg`](domain/canvasRender.ts.md#interface-renderCanvasTextToJpeg) | function | ×1 | ×1 | Rasterize saved canvas text into a JPEG, or null when it holds no ink, text or images. | `src/frontend/lib/domain/canvasRender.ts:23-29` |
| [`restoreHistory`](domain/canvasDocument.ts.md#interface-restoreHistory) | function | ×1 | ×1 | Replay a recorded delta onto the live doc. A change is skipped when its entity was edited since (no longer equals the… | `src/frontend/lib/domain/canvasDocument.ts:271-305` |
| [`roundedPath`](domain/edgeRouting.ts.md#interface-roundedPath) | function | ×1 | ×1 | A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment. | `src/frontend/lib/domain/edgeRouting.ts:264-279` |
| [`routeEdges`](domain/edgeRouting.ts.md#interface-routeEdges) | function | ×1 | ×1 | Routes every connection; null when libavoid has not loaded. A connection is missing from the result when it cannot be… | `src/frontend/lib/domain/edgeRouting.ts:97-170` |
| [`zoomCamera`](domain/viewport.ts.md#interface-zoomCamera) | function | ×1 | ×2 | Scale the camera by `factor`. A "cursor" anchor keeps the world point under `cursor` fixed on screen. | `src/frontend/lib/domain/viewport.ts:42-58` |

**`Attachment`** · `src/frontend/lib/domain/types.ts:13-28` · interface · ×23 files · ×75 uses

```ts
export interface Attachment
```

**`ThreadSummary`** · `src/frontend/lib/domain/threads.ts:223-239` · interface · ×15 files · ×53 uses

```ts
export interface ThreadSummary
```

**`CanvasDocument`** · `src/frontend/lib/domain/canvasDocument.ts:74-81` · interface · ×14 files · ×42 uses

```ts
export interface CanvasDocument
```

**`ThreadItem`** · `src/frontend/lib/domain/threads.ts:196-210` · type · ×13 files · ×65 uses

```ts
export type ThreadItem
```

The engine-neutral transcript item every agent view renders (contract thread-view).

**`Point`** · `src/frontend/lib/domain/edgeRouting.ts:12` · interface · ×12 files · ×28 uses

```ts
export interface Point
```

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

**`Message`** · `src/frontend/lib/domain/types.ts:140-147` · interface · ×9 files · ×53 uses

```ts
export interface Message
```

**`ModelsResponse`** · `src/frontend/lib/domain/types.ts:177-185` · interface · ×8 files · ×22 uses

```ts
export interface ModelsResponse
```

**`parseFactoryAnswer`** · `src/frontend/lib/domain/factoryAnswers.ts:709-713` · function · ×8 files · ×10 uses

```ts
export function parseFactoryAnswer<A extends FactoryAnswerAction>(action: A, value: unknown): ParsedAnswer<FactoryAnswers[A]>
```

Checks a factory answer against the types this frontend knows; never throws.

**`ModelRef`** · `src/frontend/lib/domain/threads.ts:168-172` · interface · ×7 files · ×14 uses

```ts
export interface ModelRef
```

The model a thread runs: harness, model id and thinking level.

**`ProjectDocument`** · `src/frontend/lib/domain/projects.ts:3-10` · interface · ×7 files · ×31 uses

```ts
export interface ProjectDocument
```

**`ProjectListItem`** · `src/frontend/lib/domain/projects.ts:34-42` · interface · ×7 files · ×16 uses

```ts
export interface ProjectListItem
```

**`isArchitecturePath`** · `src/frontend/lib/domain/architecturePaths.ts:2` · constant · ×7 files · ×9 uses

```ts
export const isArchitecturePath
```

Any `.c4` source in a project's workspace, nested folders included: `graph/<slug>/backend/api.c4`.

**`CheckpointId`** · `src/frontend/lib/domain/threads.ts:13` · type · ×6 files · ×9 uses

```ts
export type CheckpointId
```

**`FactoryWave`** · `src/frontend/lib/domain/factory.ts:343` · type · ×6 files · ×12 uses

```ts
export type FactoryWave
```

A wave as every client sees it: tasks on one branch, reviewed and merged as a whole.

**`LearnSession`** · `src/frontend/lib/domain/types.ts:276-291` · interface · ×6 files · ×19 uses

```ts
export interface LearnSession
```

A LearnHarness learn session and the project it is grouped under (`GET /api/learn/sessions`).

**`OutgoingImage`** · `src/frontend/lib/domain/threads.ts:277-280` · interface · ×6 files · ×8 uses

```ts
export interface OutgoingImage
```

An image the user attaches to a message, its bytes base64-encoded.

**`Usage`** · `src/frontend/lib/domain/types.ts:7-11` · interface · ×6 files · ×16 uses

```ts
export interface Usage
```

**`ArchitectureOperation`** · `src/frontend/lib/domain/architecture.ts:90-111` · type · ×5 files · ×7 uses

```ts
export type ArchitectureOperation
```

**`BrainstormSpecification`** · `src/frontend/lib/domain/brainstorm.ts:54` · type · ×5 files · ×9 uses

```ts
export type BrainstormSpecification
```

**`ChatRequest`** · `src/frontend/lib/domain/types.ts:149-162` · interface · ×5 files · ×11 uses

```ts
export interface ChatRequest
```

**`DiffStatus`** · `src/frontend/lib/domain/files.ts:67` · type · ×5 files · ×6 uses

```ts
export type DiffStatus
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

**`FileTreeNode`** · `src/frontend/lib/domain/files.ts:8-15` · interface · ×5 files · ×12 uses

```ts
export interface FileTreeNode
```

**`Harness`** · `src/frontend/lib/domain/threads.ts:49-57` · interface · ×5 files · ×13 uses

```ts
export interface Harness
```

An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI.

**`Json`** · `src/frontend/lib/domain/threads.ts:18` · type · ×5 files · ×10 uses

```ts
export type Json
```

**`ModelProvider`** · `src/frontend/lib/domain/types.ts:192-199` · interface · ×5 files · ×12 uses

```ts
export interface ModelProvider
```

**`PlotFigure`** · `src/frontend/lib/domain/types.ts:46-50` · interface · ×5 files · ×6 uses

```ts
export interface PlotFigure
```

Plotly figure JSON exactly as `fig.to_json()` writes it; Plotly validates the interior.

**`RootDiffFiles`** · `src/frontend/lib/domain/files.ts:69-72` · interface · ×5 files · ×6 uses

```ts
export interface RootDiffFiles
```

**`ThreadId`** · `src/frontend/lib/domain/threads.ts:11` · type · ×5 files · ×41 uses

```ts
export type ThreadId
```

**`ThreadImage`** · `src/frontend/lib/domain/threads.ts:178-181` · interface · ×5 files · ×6 uses

```ts
export interface ThreadImage
```

An image a transcript item shows, `url` under `/api/threads`.

**`ToolCallRecord`** · `src/frontend/lib/domain/types.ts:106-117` · interface · ×5 files · ×14 uses

```ts
export interface ToolCallRecord
```

A tool invocation the model made on its own, rendered as its own chat element.
 Unlike a QA pair it has no user turn: it is produced mid-answer and belongs to the
 assistant message it interrupted, so pair indexing and branching stay untouched.

**`architectureSlug`** · `src/frontend/lib/domain/architecturePaths.ts:4` · constant · ×5 files · ×5 uses

```ts
export const architectureSlug
```

`graph/<slug>/backend/api.c4` -> `<slug>`.

**`emptyCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:127-129` · function · ×5 files · ×6 uses

```ts
export function emptyCanvasDoc(): CanvasDocument
```

**`ArchitectureWorkspace`** · `src/frontend/lib/domain/architecture.ts:85-88` · interface · ×4 files · ×15 uses

```ts
export interface ArchitectureWorkspace
```

**`Ask`** · `src/frontend/lib/domain/decisions.ts:27-44` · interface · ×4 files · ×16 uses

```ts
export interface Ask
```

A structured ask; `answer` and `delivery` are null while it is open.

**`BrainstormItem`** · `src/frontend/lib/domain/brainstorm.ts:49` · type · ×4 files · ×7 uses

```ts
export type BrainstormItem<R extends BrainstormRecordName>
```

An item of record `R`: meta always, record fields only when the factory wrote them (an old item lacks newer ones).

**`BranchMeta`** · `src/frontend/lib/domain/histories.ts:7-13` · interface · ×4 files · ×9 uses

```ts
export interface BranchMeta
```

**`Checkpoint`** · `src/frontend/lib/domain/threads.ts:109-113` · interface · ×4 files · ×9 uses

```ts
export interface Checkpoint
```

The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one.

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

**`ModelDefaults`** · `src/frontend/lib/domain/types.ts:190` · interface · ×4 files · ×10 uses

```ts
export interface ModelDefaults
```

**`SendMode`** · `src/frontend/lib/domain/threads.ts:274` · type · ×4 files · ×3 uses

```ts
export type SendMode
```

`prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end.

**`ThreadStatus`** · `src/frontend/lib/domain/threads.ts:175` · type · ×4 files · ×9 uses

```ts
export type ThreadStatus
```

`waiting`: a dialog or secret request is open.

**`UiPart`** · `src/frontend/lib/domain/threads.ts:213-221` · interface · ×4 files · ×9 uses

```ts
export interface UiPart
```

Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread").

**`architectureSource`** · `src/frontend/lib/domain/architecturePaths.ts:6` · constant · ×4 files · ×4 uses

```ts
export const architectureSource
```

`graph/<slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace.

**`attachmentTraits`** · `src/frontend/lib/domain/canvasAttachments.ts:20-26` · constant · ×4 files · ×4 uses

```ts
export const attachmentTraits: Record<AttachmentKind, AttachmentTraits>
```

Everything that differs between attachment kinds, in one place.

**`canvasEntityId`** · `src/frontend/lib/domain/canvasDocument.ts:131-133` · function · ×4 files · ×6 uses

```ts
export function canvasEntityId(): string
```

**`formatCost`** · `src/frontend/lib/domain/factory.ts:471-473` · function · ×4 files · ×5 uses

```ts
export function formatCost(dollars: MaybeKnown): string
```

Dollars, to the tenth of a cent below ten cents: a review on a small model costs less than one cent.

**`mountOf`** · `src/frontend/lib/domain/files.ts:18` · constant · ×4 files · ×8 uses

```ts
export const mountOf
```

Registered path of a file-root node: its mount when set, else its own path.

**`parseHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:2-8` · function · ×4 files · ×5 uses

```ts
export function parseHistoryFile(historyFile: string): { slug: string | null; filename: string }
```

Split `slug/filename` (project chat) into parts. A bare filename has no slug.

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

**`CanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:57` · type · ×3 files · ×6 uses

```ts
export type CanvasAttachment
```

**`ContextUsage`** · `src/frontend/lib/domain/threads.ts:103-106` · interface · ×3 files · ×4 uses

```ts
export interface ContextUsage
```

**`EngineEvent`** · `src/frontend/lib/domain/threads.ts:156-165` · type · ×3 files · ×4 uses

```ts
export type EngineEvent
```

**`Fact`** · `src/frontend/lib/domain/memory.ts:28-33` · interface · ×3 files · ×5 uses

```ts
export interface Fact
```

An active fact of a memory.

**`HarnessUsage`** · `src/frontend/lib/domain/threads.ts:131-134` · interface · ×3 files · ×5 uses

```ts
export interface HarnessUsage
```

**`KernelSpecs`** · `src/frontend/lib/domain/jupyter.ts:10-14` · interface · ×3 files · ×7 uses

```ts
export interface KernelSpecs
```

**`OpenSecretRequest`** · `src/frontend/lib/domain/threads.ts:300-306` · interface · ×3 files · ×5 uses

```ts
export interface OpenSecretRequest
```

A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the engine's).

**`PiCatalog`** · `src/frontend/lib/domain/types.ts:217-227` · interface · ×3 files · ×5 uses

```ts
export interface PiCatalog
```

**`ProviderUsageReport`** · `src/frontend/lib/domain/types.ts:248-255` · interface · ×3 files · ×4 uses

```ts
export interface ProviderUsageReport
```

**`RootFile`** · `src/frontend/lib/domain/files.ts:3-6` · interface · ×3 files · ×5 uses

```ts
export interface RootFile
```

**`RouteCard`** · `src/frontend/lib/domain/edgeRouting.ts:21-26` · interface · ×3 files · ×5 uses

```ts
export interface RouteCard extends Rect
```

**`TexProject`** · `src/frontend/lib/domain/latex.ts:27-31` · interface · ×3 files · ×6 uses

```ts
export interface TexProject
```

The LaTeX project a file belongs to.

- `folder` is the project folder (the root's folder), the chat and the rebuild watch are keyed by it
- `root` is the `.tex` that builds, null when no rule found one
- `candidates` are the root `.tex` files a picker offers when `root` is null (empty for non-`.tex` files)

**`ThreadCommand`** · `src/frontend/lib/domain/threads.ts:267-271` · interface · ×3 files · ×3 uses

```ts
export interface ThreadCommand
```

A harness command (Pi `/compact`, extension commands).

**`ThreadSearchResult`** · `src/frontend/lib/domain/threads.ts:261-264` · interface · ×3 files · ×3 uses

```ts
export interface ThreadSearchResult
```

**`ThreadUsage`** · `src/frontend/lib/domain/threads.ts:116-122` · interface · ×3 files · ×5 uses

```ts
export interface ThreadUsage
```

The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null when the harness reports none.

**`imageFrameEmbeds`** · `src/frontend/lib/domain/canvasRender.ts:7-11` · function · ×3 files · ×3 uses

```ts
export function imageFrameEmbeds(frames: readonly CanvasFrame[]): EmbedRect[]
```

Embed rects of a canvas's image frames.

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

**`AskAnswerChoice`** · `src/frontend/lib/domain/decisions.ts:56` · type · ×2 files · ×3 uses

```ts
export type AskAnswerChoice
```

Exactly one: an option's index, or the owner's own non-empty text.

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

**`CanvasAcceptedBatch`** · `src/frontend/lib/domain/canvasDocument.ts:115-119` · interface · ×2 files · ×2 uses

```ts
export interface CanvasAcceptedBatch
```

**`CanvasFrame`** · `src/frontend/lib/domain/canvasDocument.ts:16-23` · interface · ×2 files · ×2 uses

```ts
export interface CanvasFrame
```

**`CanvasMutation`** · `src/frontend/lib/domain/canvasDocument.ts:107-113` · interface · ×2 files · ×8 uses

```ts
export interface CanvasMutation
```

One canvas change: upsert sets `value` on entity `id`, delete omits it.

**`Cursor`** · `src/frontend/lib/domain/threads.ts:16` · type · ×2 files · ×1 uses

```ts
export type Cursor
```

Opaque resume point of an event stream: subscribing with it replays every event after it.

**`DecidedEntry`** · `src/frontend/lib/domain/decisions.ts:66-76` · interface · ×2 files · ×12 uses

```ts
export interface DecidedEntry
```

A decision taken without the owner; `id` is `recorded:<uuid>` or `factory:<key>`.

**`DirectoryListing`** · `src/frontend/lib/domain/files.ts:43-47` · interface · ×2 files · ×2 uses

```ts
export interface DirectoryListing
```

Subdirectories of `path` on the backend host; `parent` is null at the filesystem root.

**`EditableRecordKind`** · `src/frontend/lib/domain/brainstorm.ts:21` · type · ×2 files · ×4 uses

```ts
export type EditableRecordKind
```

The records a card edits; plan notes are only shown.

**`FALLBACK_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:6` · constant · ×2 files · ×3 uses

```ts
export const FALLBACK_ASPECT
```

**`FactoryActions`** · `src/frontend/lib/domain/factory.ts:63-65` · interface · ×2 files · ×6 uses

```ts
export interface FactoryActions
```

`GET /api/factory/actions`: the core's `ACTIONS`.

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

**`FactoryPreview`** · `src/frontend/lib/domain/factory.ts:254-258` · interface · ×2 files · ×7 uses

```ts
export interface FactoryPreview
```

**`FactoryRoundTrigger`** · `src/frontend/lib/domain/factory.ts:260` · type · ×2 files · ×2 uses

```ts
export type FactoryRoundTrigger
```

**`FactoryTaskDiff`** · `src/frontend/lib/domain/factory.ts:242-246` · interface · ×2 files · ×4 uses

```ts
export interface FactoryTaskDiff
```

The backend's diff of the task's code (its branch, or its worktree while that still holds the branch) against where it branched off its target.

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

**`ImageRef`** · `src/frontend/lib/domain/threads.ts:88-91` · interface · ×2 files · ×2 uses

```ts
export interface ImageRef
```

**`ImportableSession`** · `src/frontend/lib/domain/threads.ts:250-259` · interface · ×2 files · ×5 uses

```ts
export interface ImportableSession
```

An interactive Pi or OMP session file not imported yet (contract pi-tab-threads); `importSession` makes it a thread.

**`KernelSpecInfo`** · `src/frontend/lib/domain/jupyter.ts:2-8` · interface · ×2 files · ×2 uses

```ts
export interface KernelSpecInfo
```

One kernel environment the backend offers for a notebook, see `GET /api/jupyter/kernelspecs`.

**`LatexBuild`** · `src/frontend/lib/domain/latex.ts:11-18` · interface · ×2 files · ×3 uses

```ts
export interface LatexBuild
```

**`LatexTemplates`** · `src/frontend/lib/domain/latex.ts:79-82` · interface · ×2 files · ×4 uses

```ts
export interface LatexTemplates
```

The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty.

**`MEMORY_TOOL_NAMES`** · `src/frontend/lib/domain/memoryTool.ts:7` · constant · ×2 files · ×2 uses

```ts
export const MEMORY_TOOL_NAMES
```

The memory tools' names; the backend expands the chat's `memory` toggle into these.

**`MaybeKnown`** · `src/frontend/lib/domain/factory.ts:461` · type · ×2 files · ×4 uses

```ts
export type MaybeKnown
```

A cost, time or token count as the factory answers it: null or absent while unknown.

**`MemoryListing`** · `src/frontend/lib/domain/memory.ts:20-25` · interface · ×2 files · ×3 uses

```ts
export interface MemoryListing
```

One level of a root or memory_store: `memory_stores` are root-relative, everything else memory_store-relative.

**`MemoryOp`** · `src/frontend/lib/domain/memory.ts:40-45` · type · ×2 files · ×2 uses

```ts
export type MemoryOp
```

One write of a batch. `update` replaces a fact under a new id, `retire` hides it, `describe` sets a memory's description.

**`MemoryOpResult`** · `src/frontend/lib/domain/memory.ts:48-50` · type · ×2 files · ×3 uses

```ts
export type MemoryOpResult
```

Outcome of one op, in batch order; `id` is the new fact's id for add and update.

**`MemoryRead`** · `src/frontend/lib/domain/memory.ts:35-37` · type · ×2 files · ×3 uses

```ts
export type MemoryRead
```

**`Model`** · `src/frontend/lib/domain/threads.ts:41-46` · interface · ×2 files · ×2 uses

```ts
export interface Model
```

**`NestedCanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:40-44` · type · ×2 files · ×3 uses

```ts
export type NestedCanvasAttachment
```

**`Pair`** · `src/frontend/lib/domain/pairs.ts:4-11` · interface · ×2 files · ×5 uses

```ts
export interface Pair
```

One question and its answer. Messages alternate user, assistant, so a pair starts at an even message index.

**`PiView`** · `src/frontend/lib/domain/types.ts:264-266` · type · ×2 files · ×3 uses

```ts
export type PiView
```

What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null until its
first message creates one. Legacy: a tab naming a Pi session from before agent threads (`sessionId`), read only until that
session is imported as a thread.

**`ProjectData`** · `src/frontend/lib/domain/projects.ts:21-26` · interface · ×2 files · ×11 uses

```ts
export interface ProjectData
```

**`PromptMeta`** · `src/frontend/lib/domain/types.ts:257` · interface · ×2 files · ×6 uses

```ts
export interface PromptMeta
```

**`Rect`** · `src/frontend/lib/domain/edgeRouting.ts:16-19` · interface · ×2 files · ×3 uses

```ts
export interface Rect extends Point
```

**`StoredImage`** · `src/frontend/lib/domain/latex.ts:53-58` · interface · ×2 files · ×3 uses

```ts
export interface StoredImage
```

A pasted image stored on disk: its absolute `path`, its `placeholder_path` (image folder and file name) relative to the folder it is stored under, the `reference` line to insert into the open file and the `changed` absolute paths of other files the paste rewrote (the root when `graphicx` was added).

**`ToolName`** · `src/frontend/lib/domain/types.ts:31` · type · ×2 files · ×11 uses

```ts
export type ToolName
```

The tools this build can actually offer the model.

**`TranscriptItem`** · `src/frontend/lib/domain/threads.ts:93-101` · type · ×2 files · ×5 uses

```ts
export type TranscriptItem
```

**`TurnId`** · `src/frontend/lib/domain/threads.ts:12` · type · ×2 files · ×6 uses

```ts
export type TurnId
```

**`formatKnown`** · `src/frontend/lib/domain/factory.ts:464-466` · function · ×2 files · ×4 uses

```ts
export function formatKnown(value: MaybeKnown, format: (known: number) => string): string
```

`format(value)`, or `UNKNOWN_MARK` for an unknown value.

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

**`serializeCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:202-204` · function · ×2 files · ×3 uses

```ts
export function serializeCanvasDoc(doc: CanvasDocument): string
```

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

**`BRAINSTORM_DIFF_TYPE`** · `src/frontend/lib/domain/brainstorm.ts:79` · constant · ×1 files · ×1 uses

```ts
export const BRAINSTORM_DIFF_TYPE
```

The Pi custom message type of the diff the supervisor received at a turn.

**`BackendConfig`** · `src/frontend/lib/domain/types.ts:229-240` · interface · ×1 files · ×2 uses

```ts
export interface BackendConfig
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

**`CORNER_RADIUS`** · `src/frontend/lib/domain/edgeRouting.ts:309` · constant · ×1 files · ×1 uses

```ts
export const CORNER_RADIUS
```

Orthogonal connector, like a flowchart: leave each card perpendicular to its
side. Facing sides give a Z whose middle lane `bend` shifts along the axis;
perpendicular sides give a single L. Corners are rounded.

**`CanvasCollection`** · `src/frontend/lib/domain/canvasDocument.ts:87` · type · ×1 files · ×1 uses

```ts
export type CanvasCollection
```

**`CanvasSnapshot`** · `src/frontend/lib/domain/canvasDocument.ts:122-125` · interface · ×1 files · ×2 uses

```ts
export interface CanvasSnapshot
```

A canonical materialized canvas: every entity carries a stable `id`.

**`CanvasText`** · `src/frontend/lib/domain/canvasDocument.ts:63-72` · interface · ×1 files · ×2 uses

```ts
export interface CanvasText
```

**`Capability`** · `src/frontend/lib/domain/threads.ts:20-37` · type · ×1 files · ×0 uses

```ts
export type Capability
```

**`ChatHistoriesResponse`** · `src/frontend/lib/domain/histories.ts:3-5` · interface · ×1 files · ×2 uses

```ts
export interface ChatHistoriesResponse
```

**`ChatHistory`** · `src/frontend/lib/domain/histories.ts:21-30` · interface · ×1 files · ×1 uses

```ts
export interface ChatHistory
```

A saved chat as `GET /chat-histories/<file>` returns it.

**`DIFF_RECORDS`** · `src/frontend/lib/domain/brainstorm.ts:84` · constant · ×1 files · ×1 uses

```ts
export const DIFF_RECORDS
```

**`DialogRequest`** · `src/frontend/lib/domain/threads.ts:144-154` · type · ×1 files · ×1 uses

```ts
export type DialogRequest
```

`kind` input covers Pi's editor dialog too (`multiline`).

**`EDITABLE_FIELDS`** · `src/frontend/lib/domain/brainstorm.ts:101-114` · constant · ×1 files · ×3 uses

```ts
export const EDITABLE_FIELDS: EditableFields
```

The one table of what a card edits: its title field and its text fields.

**`EdgeAttachment`** · `src/frontend/lib/domain/edgeRouting.ts:201-204` · interface · ×1 files · ×2 uses

```ts
export interface EdgeAttachment
```

**`FACTORY_REPO`** · `src/frontend/lib/domain/factory.ts:68` · constant · ×1 files · ×2 uses

```ts
export const FACTORY_REPO
```

The factory's own repository: `release.status` and `release.promote` compare and promote its master.

**`FACTORY_TIERS`** · `src/frontend/lib/domain/factory.ts:122` · constant · ×1 files · ×5 uses

```ts
export const FACTORY_TIERS
```

**`FactoryActionName`** · `src/frontend/lib/domain/factory.ts:19-34` · type · ×1 files · ×1 uses

```ts
export type FactoryActionName
```

Every action of the core, called as `callFactory(action, params)`.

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

**`ImportedFrom`** · `src/frontend/lib/domain/threads.ts:241-247` · interface · ×1 files · ×0 uses

```ts
export interface ImportedFrom
```

**`KIND_COLLECTION`** · `src/frontend/lib/domain/canvasDocument.ts:92-97` · constant · ×1 files · ×1 uses

```ts
export const KIND_COLLECTION: Record<CanvasEntityKind, CanvasCollection>
```

**`KanbanCard`** · `src/frontend/lib/domain/projects.ts:14-19` · interface · ×1 files · ×4 uses

```ts
export interface KanbanCard
```

**`KanbanColumnId`** · `src/frontend/lib/domain/projects.ts:12` · type · ×1 files · ×11 uses

```ts
export type KanbanColumnId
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

**`MEMORY_MCP_PREFIX`** · `src/frontend/lib/domain/memoryTool.ts:10` · constant · ×1 files · ×1 uses

```ts
export const MEMORY_MCP_PREFIX
```

How Pi names the memory MCP server's tools: `mcp__<server>__<tool>`.

**`MemoryOpLine`** · `src/frontend/lib/domain/memoryTool.ts:15-19` · interface · ×1 files · ×1 uses

```ts
export interface MemoryOpLine
```

One op of an `apply_memory_ops` call: `marker` (`+`, `~`, `−`, `write_doc`, `describe`), `ref` the id or path it names.

**`NewAsk`** · `src/frontend/lib/domain/decisions.ts:46-53` · interface · ×1 files · ×1 uses

```ts
export interface NewAsk
```

**`NewDecidedEntry`** · `src/frontend/lib/domain/decisions.ts:78-83` · interface · ×1 files · ×1 uses

```ts
export interface NewDecidedEntry
```

**`Overrule`** · `src/frontend/lib/domain/decisions.ts:58-63` · interface · ×1 files · ×2 uses

```ts
export interface Overrule
```

**`OverruleRequest`** · `src/frontend/lib/domain/decisions.ts:86-90` · interface · ×1 files · ×1 uses

```ts
export interface OverruleRequest
```

`decider` as the entry shows it: the store needs it for `factory:` ids it does not hold yet.

**`ReasoningLevels`** · `src/frontend/lib/domain/types.ts:188` · interface · ×1 files · ×2 uses

```ts
export interface ReasoningLevels
```

Ordered `reasoning_effort` values the model accepts, `none` = off, empty = can't reason.

**`RunningKernel`** · `src/frontend/lib/domain/jupyter.ts:17-20` · interface · ×1 files · ×2 uses

```ts
export interface RunningKernel
```

The kernel the backend runs for one notebook path.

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

**`SynctexClickedSource`** · `src/frontend/lib/domain/latex.ts:40-42` · interface · ×1 files · ×2 uses

```ts
export interface SynctexClickedSource extends SynctexSource
```

The source spot SyncTeX finds for a double-clicked spot in the PDF, with the 0-based UTF-8 byte `column` of the clicked character in its line (0 when unknown), what Neovim's cursor takes.

**`SynctexSource`** · `src/frontend/lib/domain/latex.ts:34-37` · interface · ×1 files · ×2 uses

```ts
export interface SynctexSource
```

The source spot SyncTeX finds for a spot in the PDF: the absolute `path` of the source file and its 1-based `line`.

**`SynctexView`** · `src/frontend/lib/domain/latex.ts:45-50` · interface · ×1 files · ×2 uses

```ts
export interface SynctexView
```

The PDF spot SyncTeX finds for a source line: 1-based `page`, `x`, `y` in PDF points from its top-left corner and the line's `words` to find on the page.

**`TEXT_DEFAULT_HEIGHT`** · `src/frontend/lib/domain/canvasDocument.ts:9` · constant · ×1 files · ×2 uses

```ts
export const TEXT_DEFAULT_HEIGHT
```

**`TEXT_DEFAULT_WIDTH`** · `src/frontend/lib/domain/canvasDocument.ts:8` · constant · ×1 files · ×3 uses

```ts
export const TEXT_DEFAULT_WIDTH
```

**`TemplateSetInfo`** · `src/frontend/lib/domain/latex.ts:61-64` · interface · ×1 files · ×2 uses

```ts
export interface TemplateSetInfo
```

A template set a new presentation can start from: `name` goes to the create request, `label` is what the file type choice shows.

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

**`ToolCallProgress`** · `src/frontend/lib/domain/types.ts:78-81` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallProgress
```

`tool_progress` SSE payload: an updated timeline for a running tool.

**`ToolCallResult`** · `src/frontend/lib/domain/types.ts:92-101` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallResult
```

`tool_result` SSE payload: every field is always present on the wire. It carries no
 arguments or status, so the browser keeps the arguments it already has and derives status.

**`ToolCallStarted`** · `src/frontend/lib/domain/types.ts:84-88` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallStarted
```

`tool_call` SSE payload: the call the model made, before it runs.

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

**`UsageMeter`** · `src/frontend/lib/domain/threads.ts:125-129` · interface · ×1 files · ×0 uses

```ts
export interface UsageMeter
```

One quota meter of a harness; `resetsAt` is an ISO time.

**`ViewportSize`** · `src/frontend/lib/domain/viewport.ts:3-6` · interface · ×1 files · ×2 uses

```ts
export interface ViewportSize
```

**`Worktree`** · `src/frontend/lib/domain/files.ts:49-56` · interface · ×1 files · ×4 uses

```ts
export interface Worktree
```

**`WorktreeList`** · `src/frontend/lib/domain/files.ts:58-65` · interface · ×1 files · ×1 uses

```ts
export interface WorktreeList
```

**`ZoomAnchor`** · `src/frontend/lib/domain/viewport.ts:14` · type · ×1 files · ×1 uses

```ts
export type ZoomAnchor
```

**`arrowHeadPath`** · `src/frontend/lib/domain/edgeRouting.ts:297-304` · function · ×1 files · ×3 uses

```ts
export function arrowHeadPath(tip: Point, from: Point): string
```

Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side.

**`attachmentName`** · `src/frontend/lib/domain/canvasAttachments.ts:29-32` · function · ×1 files · ×1 uses

```ts
export function attachmentName(attachment: CanvasAttachment, shownName?: string): string
```

Title shown on an attachment window; `shownName` is the display name its project gives the file, if any.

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

**`buildHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function buildHistoryFile(filename: string, slug: string | null): string
```

Inverse of `parseHistoryFile`.

**`cameraToOffset`** · `src/frontend/lib/domain/viewport.ts:17-22` · function · ×1 files · ×3 uses

```ts
export function cameraToOffset(camera: InfiniteViewportCamera, viewport: ViewportSize): Point
```

Screen offset of the world origin for a camera centered on `centerX/centerY`.

**`centre`** · `src/frontend/lib/domain/edgeRouting.ts:172` · constant · ×1 files · ×1 uses

```ts
export const centre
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

**`formatDuration`** · `src/frontend/lib/domain/factory.ts:476-487` · function · ×1 files · ×1 uses

```ts
export function formatDuration(ms: MaybeKnown): string
```

`42s`, `2m57s`, `1h05m`; whole seconds floored, negative as `0s`.

**`historyChanges`** · `src/frontend/lib/domain/canvasDocument.ts:258-265` · function · ×1 files · ×1 uses

```ts
export function historyChanges(before: CanvasDocument, after: CanvasDocument): CanvasHistoryChange[]
```

Per-entity delta between two docs, matched by id.

**`isNewFileIn`** · `src/frontend/lib/domain/files.ts:37-40` · function · ×1 files · ×1 uses

```ts
export function isNewFileIn(folders: ListedFolder[], path: string): boolean
```

Whether `path` lies below one of `folders` without being in their listed trees yet: a file created since they were listed.
A file the tree hides on purpose (ignored, build output) counts as new every time.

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

**`loadRouter`** · `src/frontend/lib/domain/edgeRouting.ts:80-89` · function · ×1 files · ×1 uses

```ts
export function loadRouter(wasmUrl = appPath("/libavoid.wasm")): Promise<boolean>
```

Loads libavoid once; resolves false (and logs why) if it cannot load, leaving connections unrouted.

**`memoryToolView`** · `src/frontend/lib/domain/memoryTool.ts:51-70` · function · ×1 files · ×1 uses

```ts
export function memoryToolView(name: string, args: unknown): MemoryToolView | null
```

The summary and op lines of a memory tool call; null for another tool or arguments that cannot be read.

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

**`opensInWorkbench`** · `src/frontend/lib/domain/workbench.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function opensInWorkbench(path: string): boolean
```

Whether storage key or disk path `path` opens in the workbench: a `.tex .bib .sty .cls` or `.md` file, except notes (`note/<name>`), which stay in the document editor.

**`orthogonalRoute`** · `src/frontend/lib/domain/edgeRouting.ts:312-332` · function · ×1 files · ×1 uses

```ts
export function orthogonalRoute(from: AttachPoint, to: AttachPoint, bend: number)
```

The unrouted elbow between two attach points; `axis` is the way a Z's middle lane slides, null for an L.

**`pdfFileNameOf`** · `src/frontend/lib/domain/latex.ts:85-87` · function · ×1 files · ×1 uses

```ts
export function pdfFileNameOf(root: string): string
```

The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`.

**`polylineMidpoint`** · `src/frontend/lib/domain/edgeRouting.ts:282-294` · function · ×1 files · ×1 uses

```ts
export function polylineMidpoint(points: readonly Point[]): Point
```

The point halfway along a polyline.

**`reframeCamera`** · `src/frontend/lib/domain/viewport.ts:63-67` · function · ×1 files · ×1 uses

```ts
export function reframeCamera(offset: Point, scale: number, previous: ViewportSize, next: ViewportSize, factor = 1): { offset: Point, scale: number }
```

Carry a view across a frame resize and an optional host zoom `factor`. The world
point at the frame center stays centered, so an embedded canvas magnifies with its
host while still showing the same view.

**`relocatedWorkbenchPath`** · `src/frontend/lib/domain/workbench.ts:29-40` · function · ×1 files · ×1 uses

```ts
export function relocatedWorkbenchPath(path: string, oldSlug: string, newSlug: string): string
```

Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself.

- A project's workbench files live under `<root>/workbench/<kind>/<slug>/<stem>/`, a project rename moves that folder
- Only a path at or below a `<stem>` folder of that shape (or a `<slug>` folder plus one segment, indistinguishable from a folder entry) changes, so a root or file merely named like the folders stays

**`renderCanvasTextToJpeg`** · `src/frontend/lib/domain/canvasRender.ts:23-29` · function · ×1 files · ×1 uses

```ts
export async function renderCanvasTextToJpeg(text: string): Promise<Blob | null>
```

Rasterize saved canvas text into a JPEG, or null when it holds no ink, text or images.

**`restoreHistory`** · `src/frontend/lib/domain/canvasDocument.ts:271-305` · function · ×1 files · ×1 uses

```ts
export function restoreHistory(doc: CanvasDocument, changes: CanvasHistoryChange[], direction: "undo" | "redo"): CanvasDocument
```

Replay a recorded delta onto the live doc. A change is skipped when its entity was edited since
(no longer equals the expected state), and removed entities return at their recorded index.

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
