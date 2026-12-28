# `src/frontend/lib/domain`

The web frontend's shared vocabulary: types of what the backend answers, and the display-free rules all views agree on.

Desktop views, phone views and the API clients all handle the same things: chats, agent threads, canvases, projects, diagrams and the agent factory's background coding tasks. Naming those things and their rules once keeps a saved canvas or a model choice reading the same everywhere. API clients type the backend's answers with these definitions, and views draw from them.

Many shapes come from the generated API schema, sometimes narrowed by assertion without a runtime check. The engine data of agent threads is derived from the contract of harness-bridge, the library that runs those threads, and the factory's tasks, timeline, settings and waves are aliases of the factory's published types, so the type check fails when the frontend no longer fits them. Others are hand-written copies, and no type check notices when they drift: architecture models, memory edits, the usage report and a few factory answers such as a wave's detail. The factory is released separately, so its answers to the supported actions pass through a parser that returns either the typed answer or one readable problem; answers of other actions, such as a single task or wave, are read unchecked. Blank text of a saved canvas is read as a new, empty canvas; text that is no canvas, or one of another version, is refused with an error, because shown as empty it would be overwritten by the next save. The routing of diagram connections around cards lives here too; it runs in web workers, since a dense diagram takes seconds. Without a worker or its library no routes arrive, and callers draw the geometry that needs neither.

## Boundaries

- Depends only on the frontend's `lib`, the committed factory answer types in `lib/factory-answers`, the types of harness-bridge's contract and the npm package `libavoid-js`, never on features, components, hooks or contexts
- Any part of the frontend may import from here: the app shell, features, components, contexts, hooks and the API clients
- Only the factory answer parser takes runtime values from the factory's published package; the other files import types only, so they add nothing of the release to the bundle

## Where to change

- Change how an engine type differs over JSON, or follow a changed event or transcript item in the thread rules: `src/frontend/lib/domain/threads.ts`
- Accept a new or changed answer of the agent factory, or a new state or action in its graph of plans, waves and tasks: `src/frontend/lib/domain/brainstorm.ts`, `src/frontend/lib/domain/factory.ts`, `src/frontend/lib/domain/factoryAnswers.ts`
- Add a kind of live window that can be placed on a canvas: `src/frontend/lib/domain/canvasAttachments.ts`, `src/frontend/lib/domain/canvasDocument.ts`
- Offer the chat model another tool, or change the shape of a chat message: `src/frontend/lib/domain/types.ts`
- Change which model and thinking level a thread starts on or may switch to: `src/frontend/lib/domain/threads.ts`
- Change what undo and redo restore on a canvas: `src/frontend/lib/domain/canvasDocument.ts`

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`architecture.ts`](domain/architecture.ts.md)           | Types of the architecture diagram API: the LikeC4 workspace the frontend reads and the edit operations it may send |
| [`architecturePaths.ts`](domain/architecturePaths.ts.md) | Recognises and splits architecture file paths, and picks the diagram a window opens by default |
| [`brainstorm.ts`](domain/brainstorm.ts.md)               | Types of a factory brainstorm (ideas, questions, decisions, plans) and the rules for which card fields can be edited |
| [`canvasAttachments.ts`](domain/canvasAttachments.ts.md) | Defines how each kind of window on a canvas behaves: its title, default size, resizing and renaming |
| [`canvasDocument.ts`](domain/canvasDocument.ts.md)       | The canvas document model: what a canvas contains, how it loads, how changes are applied, compared and undone |
| [`decisions.ts`](domain/decisions.ts.md)                 | Types of the decisions API: questions agents ask the owner, and decisions taken without the owner that can be overruled |
| [`edgeBend.ts`](domain/edgeBend.ts.md)                   | Geometry of a connection's bend: the point a bend passes through between two cards, and the bend that reaches a point.… |
| [`edgeRouting.ts`](domain/edgeRouting.ts.md)             | Geometry of connection lines in diagrams, and the requests that have them routed around cards in the background |
| [`edgeRoutingWorker.ts`](domain/edgeRoutingWorker.ts.md) | Web worker that answers each routing request with the routes of its connections, in the order the requests come. |
| [`factory.ts`](domain/factory.ts.md)                     | Types of everything the agent factory answers, plus the shared figure formats and state words of its views |
| [`factoryAnswers.ts`](domain/factoryAnswers.ts.md)       | Checks the agent factory's answers before views use them, turning an unknown shape into one problem line |
| [`factoryNotices.ts`](domain/factoryNotices.ts.md)       | Reads the factory's notices out of the text that woke a thread, so people can read them. |
| [`fileContent.ts`](domain/fileContent.ts.md)             | Decides from a text file's path and content what kind of content it is, so that every view treats a file alike. |
| [`files.ts`](domain/files.ts.md)                         | Types of browsed folders, worktrees, git and branch changes, and the check whether a file is new since a listing |
| [`histories.ts`](domain/histories.ts.md)                 | Types of saved chats and their branches as the chat history API returns them |
| [`historyFile.ts`](domain/historyFile.ts.md)             | Splits and builds the identifier of a saved chat: its file name, preceded by the project's slug for a project chat |
| [`jupyter.ts`](domain/jupyter.ts.md)                     | Types of the notebook kernel API: the Python environments on offer and the kernel running for a notebook |
| [`latex.ts`](domain/latex.ts.md)                         | Types of the LaTeX API: builds, projects, source-to-PDF jumps, slide templates and pasted images |
| [`libavoidRouting.ts`](domain/libavoidRouting.ts.md)     | Routes diagram connections with libavoid so that they keep clear of the cards they do not join. |
| [`memory.ts`](domain/memory.ts.md)                       | Types of the user memory: topics, the facts stored in them and the edits a person can make |
| [`memoryTool.ts`](domain/memoryTool.ts.md)               | Turns an agent's memory tool call into the readable summary and change lines shown in a transcript |
| [`pairs.ts`](domain/pairs.ts.md)                         | Groups chat messages into question and answer pairs and gives each pair a key that stays stable across edits |
| [`projects.ts`](domain/projects.ts.md)                   | Types of projects, their files and kanban cards, and the lookup of a file's display name within a project |
| [`schedules.ts`](domain/schedules.ts.md)                 | Converts between the choices of the scheduled task form ("Weekdays at 08:00") and the backend's `Schedule`. Times are… |
| [`severities.ts`](domain/severities.ts.md)               | The severities of review findings: their names, their rank, which of them reject, and reading a recorded or received… |
| [`threads.ts`](domain/threads.ts.md)                     | Types of agent threads and their live events, plus the agent, model, turn and transcript rules thread views share. |
| [`types.ts`](domain/types.ts.md)                         | Shared types of the chat (messages, attachments, tool calls), the model catalogue and what an agent tab shows |
| [`usageReport.ts`](domain/usageReport.ts.md)             | Types of the usage dashboard's report: cost and tokens by provider, model, day and project |
| [`viewport.ts`](domain/viewport.ts.md)                   | Camera maths for zoomable, pannable surfaces: converting between screen and world points, zooming and resizing |
| [`workbench.ts`](domain/workbench.ts.md)                 | Decides which files open in the LaTeX and Markdown workbench and updates their paths when a project is renamed |

## Imports from

- [`packages/harness-bridge/src/`](../../../packages/harness-bridge/src.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/factory-answers/`](factory-answers.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/diagram/`](../components/diagram.md)
- [`src/frontend/components/ui/file-tree/`](../components/ui/file-tree.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/chat/`](../features/chat.md)
- [`src/frontend/features/chat/messages/`](../features/chat/messages.md)
- [`src/frontend/features/conversation/`](../features/conversation.md)
- [`src/frontend/features/conversation/composer/`](../features/conversation/composer.md)
- [`src/frontend/features/conversation/preview/`](../features/conversation/preview.md)
- [`src/frontend/features/conversation/tools/`](../features/conversation/tools.md)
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
- [`src/frontend/features/factory/panel/`](../features/factory/panel.md)
- [`src/frontend/features/factory/panel/planGraph/`](../features/factory/panel/planGraph.md)
- [`src/frontend/features/factory/panel/setup/`](../features/factory/panel/setup.md)
- [`src/frontend/features/latex/`](../features/latex.md)
- [`src/frontend/features/memory/`](../features/memory.md)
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
- [`src/frontend/features/projects/`](../features/projects.md)
- [`src/frontend/features/schedules/`](../features/schedules.md)
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/features/threads/`](../features/threads.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/api/`](client/api.md)
- [`src/frontend/lib/client/http/`](client/http.md)
- [`src/frontend/lib/client/state/`](client/state.md)
- [`src/frontend/lib/client/streams/`](client/streams.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Attachment`](domain/types.ts.md#interface-Attachment) | interface | ×26 | ×105 |  | `src/frontend/lib/domain/types.ts:14-33` |
| [`Point`](domain/edgeBend.ts.md#interface-Point) | interface | ×22 | ×78 |  | `src/frontend/lib/domain/edgeBend.ts:4` |
| [`Point`](domain/edgeBend.ts.md#interface-Point) | re-export | ×21 | ×74 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`ThreadSummary`](domain/threads.ts.md#interface-ThreadSummary) | type | ×19 | ×47 | A thread as lists and headers show it. | `src/frontend/lib/domain/threads.ts:231` |
| [`ThreadItem`](domain/threads.ts.md#interface-ThreadItem) | type | ×17 | ×97 | One item of a transcript as every agent view shows it, whatever harness ran the thread. | `src/frontend/lib/domain/threads.ts:188-211` |
| [`formatCost`](domain/factory.ts.md#interface-formatCost) | function | ×16 | ×25 | `$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two. | `src/frontend/lib/domain/factory.ts:239-241` |
| [`CanvasDocument`](domain/canvasDocument.ts.md#interface-CanvasDocument) | interface | ×15 | ×51 |  | `src/frontend/lib/domain/canvasDocument.ts:75-82` |
| [`formatDuration`](domain/factory.ts.md#interface-formatDuration) | function | ×15 | ×32 | `42s`, `12m 34s`, `1h 5m`. | `src/frontend/lib/domain/factory.ts:252-259` |
| [`Message`](domain/types.ts.md#interface-Message) | type | ×13 | ×82 |  | `src/frontend/lib/domain/types.ts:143-150` |
| [`FactoryTask`](domain/factory.ts.md#interface-FactoryTask) | type | ×12 | ×40 | A row of `tasks.list`; an older factory lists whole tasks. | `src/frontend/lib/domain/factory.ts:99` |
| [`ModelRef`](domain/threads.ts.md#interface-ModelRef) | type | ×11 | ×21 | The model a thread runs; `thinking` is null for the harness's own level. | `src/frontend/lib/domain/threads.ts:80` |
| [`ProjectDocument`](domain/projects.ts.md#interface-ProjectDocument) | type | ×10 | ×31 | A project file; `name` is its display name, else its file name. A folder entry (`mime` "inode/directory", a promoted… | `src/frontend/lib/domain/projects.ts:12-15` |
| [`ProjectListItem`](domain/projects.ts.md#interface-ProjectListItem) | type | ×10 | ×17 | `file_names` holds the display names the project gives its files, by path. `folder` is its folder on disk:… | `src/frontend/lib/domain/projects.ts:27` |
| [`ModelsResponse`](domain/types.ts.md#interface-ModelsResponse) | type | ×9 | ×25 |  | `src/frontend/lib/domain/types.ts:160` |
| [`TakenBackMessage`](domain/threads.ts.md#interface-TakenBackMessage) | type | ×9 | ×9 | A waiting message taken off the queue, to change and send again. | `src/frontend/lib/domain/threads.ts:77` |
| [`BrainstormRef`](domain/brainstorm.ts.md#interface-BrainstormRef) | type | ×8 | ×8 | The repository and store of a session's brainstorm. | `src/frontend/lib/domain/brainstorm.ts:79` |
| [`Harness`](domain/threads.ts.md#interface-Harness) | type | ×8 | ×10 | An agent program such as Pi and what it can do; `available` false: it cannot start threads now. | `src/frontend/lib/domain/threads.ts:50` |
| [`OutgoingImage`](domain/threads.ts.md#interface-OutgoingImage) | type | ×8 | ×11 | An image the user attaches to a message, its bytes base64-encoded. | `src/frontend/lib/domain/threads.ts:258` |
| [`PlotFigure`](domain/types.ts.md#interface-PlotFigure) | interface | ×8 | ×12 | Plotly figure JSON as `fig.to_json()` writes it. | `src/frontend/lib/domain/types.ts:43-47` |
| [`ThreadId`](domain/threads.ts.md#interface-ThreadId) | type | ×8 | ×64 |  | `src/frontend/lib/domain/threads.ts:21` |
| [`ThreadWorkspace`](domain/threads.ts.md#interface-ThreadWorkspace) | type | ×8 | ×26 | The factory workspace a thread works in; `follow_up` is what the backend does next by itself. | `src/frontend/lib/domain/threads.ts:264` |
| [`Usage`](domain/types.ts.md#interface-Usage) | type | ×8 | ×20 | `Usage` and `Message` are type aliases, not interfaces: only those fit the schema's loose dicts of a saved chat | `src/frontend/lib/domain/types.ts:8-12` |
| [`isArchitecturePath`](domain/architecturePaths.ts.md#interface-isArchitecturePath) | constant | ×8 | ×11 |  | `src/frontend/lib/domain/architecturePaths.ts:4` |
| [`ContextBreakdown`](domain/threads.ts.md#interface-ContextBreakdown) | type | ×7 | ×14 | Where the thread's context tokens go; `estimated` parts are not measured. | `src/frontend/lib/domain/threads.ts:56` |
| [`EdgeStyle`](domain/edgeRouting.ts.md#interface-EdgeStyle) | type | ×7 | ×9 | How connections are drawn: a preference of the window or canvas hosting the graph. | `src/frontend/lib/domain/edgeRouting.ts:10` |
| [`Json`](domain/threads.ts.md#interface-Json) | type | ×7 | ×16 |  | `src/frontend/lib/domain/threads.ts:27` |
| [`RootDiffFiles`](domain/files.ts.md#interface-RootDiffFiles) | type | ×7 | ×10 | The changed files of a working tree; a file's line counts are null without a text diff. | `src/frontend/lib/domain/files.ts:55` |
| [`architectureSlug`](domain/architecturePaths.ts.md#interface-architectureSlug) | constant | ×7 | ×7 |  | `src/frontend/lib/domain/architecturePaths.ts:5` |
| [`formatTokens`](domain/factory.ts.md#interface-formatTokens) | function | ×7 | ×15 | `950`, `48.2k`, `3.1M`. | `src/frontend/lib/domain/factory.ts:244-249` |
| [`workbenchKindOf`](domain/workbench.ts.md#interface-workbenchKindOf) | function | ×7 | ×10 |  | `src/frontend/lib/domain/workbench.ts:10-15` |
| [`ChatRequest`](domain/types.ts.md#interface-ChatRequest) | type | ×6 | ×13 | The request of `POST /api/chat`. The server ignores tools it does not offer; no `tools` means a tool-free completion. | `src/frontend/lib/domain/types.ts:156-158` |
| [`CheckpointId`](domain/threads.ts.md#interface-CheckpointId) | type | ×6 | ×6 |  | `src/frontend/lib/domain/threads.ts:23` |
| [`DiffStart`](domain/files.ts.md#interface-DiffStart) | type | ×6 | ×7 | What a branch's diff starts from: its target branch, or the commit its task or workspace started on. | `src/frontend/lib/domain/files.ts:10` |
| [`FileTreeNode`](domain/files.ts.md#interface-FileTreeNode) | type | ×6 | ×20 | A file-root node; a root node's `mount` is the registered mount, its `path` differs when one of its worktrees is shown. | `src/frontend/lib/domain/files.ts:13` |
| [`Rect`](domain/edgeBend.ts.md#interface-Rect) | interface | ×6 | ×15 |  | `src/frontend/lib/domain/edgeBend.ts:6-9` |
| [`Rect`](domain/edgeBend.ts.md#interface-Rect) | re-export | ×6 | ×15 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`ThreadImage`](domain/threads.ts.md#interface-ThreadImage) | interface | ×6 | ×10 | An image a transcript item shows, `url` under `/api/threads`. | `src/frontend/lib/domain/threads.ts:121-126` |
| [`ToolCallRecord`](domain/types.ts.md#interface-ToolCallRecord) | interface | ×6 | ×17 | A tool call the model made mid-answer. It belongs to that assistant message and is no pair of its own. | `src/frontend/lib/domain/types.ts:108-120` |
| [`architectureSource`](domain/architecturePaths.ts.md#interface-architectureSource) | constant | ×6 | ×6 | `graph/&lt;slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace. | `src/frontend/lib/domain/architecturePaths.ts:7` |
| [`attachmentTraits`](domain/canvasAttachments.ts.md#interface-attachmentTraits) | constant | ×6 | ×6 |  | `src/frontend/lib/domain/canvasAttachments.ts:18-24` |
| [`fileContentOf`](domain/fileContent.ts.md#interface-fileContentOf) | function | ×6 | ×6 |  | `src/frontend/lib/domain/fileContent.ts:52-59` |
| [`parseFactoryAnswer`](domain/factoryAnswers.ts.md#interface-parseFactoryAnswer) | function | ×6 | ×6 | Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a… | `src/frontend/lib/domain/factoryAnswers.ts:933-938` |
| [`parseHistoryFile`](domain/historyFile.ts.md#interface-parseHistoryFile) | function | ×6 | ×8 | A bare filename has no slug. | `src/frontend/lib/domain/historyFile.ts:4-10` |
| [`ArchitectureOperation`](domain/architecture.ts.md#interface-ArchitectureOperation) | type | ×5 | ×7 |  | `src/frontend/lib/domain/architecture.ts:100-121` |
| [`ArchitectureWorkspace`](domain/architecture.ts.md#interface-ArchitectureWorkspace) | type | ×5 | ×13 | `created`: per operation, the element id or new file path it created. | `src/frontend/lib/domain/architecture.ts:95-98` |
| [`Ask`](domain/decisions.ts.md#interface-Ask) | type | ×5 | ×12 | A structured ask; `answer` and `delivery` are null while it is open. | `src/frontend/lib/domain/decisions.ts:7` |
| [`BrainstormSpecification`](domain/brainstorm.ts.md#interface-BrainstormSpecification) | type | ×5 | ×9 |  | `src/frontend/lib/domain/brainstorm.ts:50` |
| [`CanvasAttachment`](domain/canvasDocument.ts.md#interface-CanvasAttachment) | type | ×5 | ×9 | A live window on a file or nested canvas, not part of the export. | `src/frontend/lib/domain/canvasDocument.ts:58` |
| [`CanvasFrame`](domain/canvasDocument.ts.md#interface-CanvasFrame) | interface | ×5 | ×5 | A page or image that is part of the artwork and so of the export. | `src/frontend/lib/domain/canvasDocument.ts:16-23` |
| [`FactoryBoardWave`](domain/factory.ts.md#interface-FactoryBoardWave) | type | ×5 | ×16 | A wave row with the fields an older factory's row lacks. | `src/frontend/lib/domain/factory.ts:184` |
| [`ModelProvider`](domain/types.ts.md#interface-ModelProvider) | type | ×5 | ×16 |  | `src/frontend/lib/domain/types.ts:167` |
| [`NestedToolCall`](domain/threads.ts.md#interface-NestedToolCall) | interface | ×5 | ×7 | A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept. | `src/frontend/lib/domain/threads.ts:155-163` |
| [`PendingMessage`](domain/threads.ts.md#interface-PendingMessage) | type | ×5 | ×8 | A message to a running thread that the agent has not read yet. | `src/frontend/lib/domain/threads.ts:53` |
| [`SendMode`](domain/threads.ts.md#interface-SendMode) | type | ×5 | ×4 | `prompt` starts a turn, `steer` goes into the running one, `followUp` waits for it to end. | `src/frontend/lib/domain/threads.ts:255` |
| [`ThreadWorkspaceState`](domain/threads.ts.md#interface-ThreadWorkspaceState) | type | ×5 | ×14 | A thread's factory workspace, null when it has none, and its preview. | `src/frontend/lib/domain/threads.ts:261` |
| [`TopicNode`](domain/memory.ts.md#interface-TopicNode) | type | ×5 | ×15 | A topic in the tree: `path` is slash-separated from the top (`coding/python`), `descriptor` its one-line description. | `src/frontend/lib/domain/memory.ts:7` |
| [`UiPart`](domain/threads.ts.md#interface-UiPart) | type | ×5 | ×13 | Tool output for people, which the agent never reads; `at` is an ISO time. | `src/frontend/lib/domain/threads.ts:219` |
| [`isTurnInProgress`](domain/threads.ts.md#interface-isTurnInProgress) | constant | ×5 | ×6 | A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up. | `src/frontend/lib/domain/threads.ts:118` |
| [`modelRefFor`](domain/threads.ts.md#interface-modelRefFor) | function | ×5 | ×7 | `model` of `harness` at the level nearest to `thinking` (medium when null) it offers, null for a model without… | `src/frontend/lib/domain/threads.ts:308-311` |
| [`selectableHarnesses`](domain/threads.ts.md#interface-selectableHarnesses) | function | ×5 | ×6 | The harnesses a thread may start on or switch to: available, with models, and without a system prompt or tools of their… | `src/frontend/lib/domain/threads.ts:327-329` |
| [`AgentChoice`](domain/threads.ts.md#interface-AgentChoice) | type | ×4 | ×9 | An agent a new thread can start with; `source` may hold values this client does not know. | `src/frontend/lib/domain/threads.ts:92` |
| [`Brainstorm`](domain/brainstorm.ts.md#interface-Brainstorm) | type | ×4 | ×18 | The `brainstorm.get` answer, also part of `waves.list`. | `src/frontend/lib/domain/brainstorm.ts:62-69` |
| [`BrainstormItem`](domain/brainstorm.ts.md#interface-BrainstormItem) | type | ×4 | ×7 | An item of record `R`. Record fields are optional: an item written before a field existed lacks it. | `src/frontend/lib/domain/brainstorm.ts:42-45` |
| [`BranchChanges`](domain/files.ts.md#interface-BranchChanges) | type | ×4 | ×5 | A branch's changes against its `DiffStart`. | `src/frontend/lib/domain/files.ts:52` |
| [`BranchMeta`](domain/histories.ts.md#interface-BranchMeta) | type | ×4 | ×8 | Empty for a chat that cannot be read; `qa_count` is null when its messages are malformed. | `src/frontend/lib/domain/histories.ts:10` |
| [`Checkpoint`](domain/threads.ts.md#interface-Checkpoint) | type | ×4 | ×8 | The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one. | `src/frontend/lib/domain/threads.ts:71` |
| [`DiffStatus`](domain/files.ts.md#interface-DiffStatus) | type | ×4 | ×8 |  | `src/frontend/lib/domain/files.ts:49` |
| [`FALLBACK_ASPECT`](domain/canvasDocument.ts.md#interface-FALLBACK_ASPECT) | constant | ×4 | ×5 | Height / width of an image or PDF until its real aspect is measured. | `src/frontend/lib/domain/canvasDocument.ts:9` |
| [`FactoryTimelineEntry`](domain/factory.ts.md#interface-FactoryTimelineEntry) | type | ×4 | ×10 |  | `src/frontend/lib/domain/factory.ts:144-146` |
| [`FactoryUsage`](domain/factory.ts.md#interface-FactoryUsage) | type | ×4 | ×8 | `input` is uncached input tokens; `cost` is dollars rounded to cents. | `src/frontend/lib/domain/factory.ts:96` |
| [`FactoryWaveDetail`](domain/factory.ts.md#interface-FactoryWaveDetail) | interface | ×4 | ×6 | `waves.get` answers `{ wave: FactoryWaveDetail }`. | `src/frontend/lib/domain/factory.ts:191-196` |
| [`FactoryWaveRow`](domain/factory.ts.md#interface-FactoryWaveRow) | type | ×4 | ×9 | A row of part `waveRows` of `waves.list`. | `src/frontend/lib/domain/factory.ts:182` |
| [`ModelDefaults`](domain/types.ts.md#interface-ModelDefaults) | type | ×4 | ×11 |  | `src/frontend/lib/domain/types.ts:165` |
| [`OpenSecretRequest`](domain/threads.ts.md#interface-OpenSecretRequest) | type | ×4 | ×5 | A secret an agent asked for, open until the user answers or declines it. | `src/frontend/lib/domain/threads.ts:297` |
| [`PI_HARNESS`](domain/threads.ts.md#interface-PI_HARNESS) | constant | ×4 | ×8 | The id of Pi as gigachad runs it, loading only what the thread's role lists. | `src/frontend/lib/domain/threads.ts:314` |
| [`RootFile`](domain/files.ts.md#interface-RootFile) | type | ×4 | ×8 |  | `src/frontend/lib/domain/files.ts:7` |
| [`RouteCard`](domain/edgeRouting.ts.md#interface-RouteCard) | interface | ×4 | ×14 |  | `src/frontend/lib/domain/edgeRouting.ts:14-19` |
| [`TASK_STATE_LABELS`](domain/factory.ts.md#interface-TASK_STATE_LABELS) | constant | ×4 | ×5 |  | `src/frontend/lib/domain/factory.ts:75-86` |
| [`TexProject`](domain/latex.ts.md#interface-TexProject) | type | ×4 | ×6 | The LaTeX project a file belongs to. | `src/frontend/lib/domain/latex.ts:19` |
| [`ThreadCommand`](domain/threads.ts.md#interface-ThreadCommand) | type | ×4 | ×6 | A command of the harness or its extensions, such as Pi's `/compact`; `description` is empty when it has none. | `src/frontend/lib/domain/threads.ts:240` |
| [`ThreadUsage`](domain/threads.ts.md#interface-ThreadUsage) | type | ×4 | ×8 | The thread's token and cost sums; `costUsd` is null when the harness reports none. | `src/frontend/lib/domain/threads.ts:74` |
| [`ToolStatusLine`](domain/threads.ts.md#interface-ToolStatusLine) | type | ×4 | ×7 | A status line a tool server set on a thread. | `src/frontend/lib/domain/threads.ts:59` |
| [`TurnId`](domain/threads.ts.md#interface-TurnId) | type | ×4 | ×11 |  | `src/frontend/lib/domain/threads.ts:22` |
| [`canvasEntityId`](domain/canvasDocument.ts.md#interface-canvasEntityId) | function | ×4 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:150-152` |
| [`centre`](domain/edgeBend.ts.md#interface-centre) | constant | ×4 | ×4 |  | `src/frontend/lib/domain/edgeBend.ts:11` |
| [`centre`](domain/edgeBend.ts.md#interface-centre) | re-export | ×4 | ×4 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`opensInWorkbench`](domain/workbench.ts.md#interface-opensInWorkbench) | function | ×4 | ×5 | Takes a storage key or disk path. Notes (`note/&lt;name>`) stay in the document editor. | `src/frontend/lib/domain/workbench.ts:18-20` |
| [`parseCanvasDoc`](domain/canvasDocument.ts.md#interface-parseCanvasDoc) | function | ×4 | ×4 | Reads a saved canvas, upgrading a legacy one; blank text is a new, empty one. Throws for anything else that is no… | `src/frontend/lib/domain/canvasDocument.ts:226-236` |
| [`waveStageLabel`](domain/factory.ts.md#interface-waveStageLabel) | function | ×4 | ×4 | A wave's stage in words: "interrupted" replaces it, a blocked wave's reason follows it. | `src/frontend/lib/domain/factory.ts:222-225` |
| [`A4_ASPECT`](domain/canvasDocument.ts.md#interface-A4_ASPECT) | constant | ×3 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:7` |
| [`ArchitectureView`](domain/architecture.ts.md#interface-ArchitectureView) | interface | ×3 | ×5 |  | `src/frontend/lib/domain/architecture.ts:41-54` |
| [`ArchitectureViewNode`](domain/architecture.ts.md#interface-ArchitectureViewNode) | interface | ×3 | ×3 |  | `src/frontend/lib/domain/architecture.ts:17-28` |
| [`AskAnswerChoice`](domain/decisions.ts.md#interface-AskAnswerChoice) | type | ×3 | ×4 | Exactly one: an option's index, or the owner's own non-empty text (the backend refuses anything else). | `src/frontend/lib/domain/decisions.ts:10` |
| [`BrainstormDecision`](domain/brainstorm.ts.md#interface-BrainstormDecision) | type | ×3 | ×12 |  | `src/frontend/lib/domain/brainstorm.ts:48` |
| [`BrainstormGraphNode`](domain/brainstorm.ts.md#interface-BrainstormGraphNode) | type | ×3 | ×51 |  | `src/frontend/lib/domain/brainstorm.ts:59` |
| [`BrainstormPoint`](domain/brainstorm.ts.md#interface-BrainstormPoint) | type | ×3 | ×12 |  | `src/frontend/lib/domain/brainstorm.ts:51` |
| [`CanvasMutation`](domain/canvasDocument.ts.md#interface-CanvasMutation) | interface | ×3 | ×8 | One canvas change: upsert sets `value` on entity `id`, delete omits it. | `src/frontend/lib/domain/canvasDocument.ts:108-114` |
| [`Capability`](domain/threads.ts.md#interface-Capability) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:28` |
| [`ContextUsage`](domain/threads.ts.md#interface-ContextUsage) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:42` |
| [`EditResult`](domain/memory.ts.md#interface-EditResult) | type | ×3 | ×3 | Outcome of one edit, in batch order; `id` is the new fact's id of an add. | `src/frontend/lib/domain/memory.ts:24` |
| [`EngineEvent`](domain/threads.ts.md#interface-EngineEvent) | type | ×3 | ×5 |  | `src/frontend/lib/domain/threads.ts:45` |
| [`FactoryAgentRow`](domain/factory.ts.md#interface-FactoryAgentRow) | type | ×3 | ×6 | A row of the agents table; `agent` is null before a launch is recorded. | `src/frontend/lib/domain/factory.ts:173` |
| [`FactoryAnswers`](domain/factoryAnswers.ts.md#interface-FactoryAnswers) | interface | ×3 | ×3 |  | `src/frontend/lib/domain/factoryAnswers.ts:19-23` |
| [`FactoryTaskDetail`](domain/factory.ts.md#interface-FactoryTaskDetail) | type | ×3 | ×5 |  | `src/frontend/lib/domain/factory.ts:100` |
| [`KernelSpecs`](domain/jupyter.ts.md#interface-KernelSpecs) | type | ×3 | ×6 | `default`: the spec a notebook opens with when it names none. | `src/frontend/lib/domain/jupyter.ts:10` |
| [`NoticeAction`](domain/threads.ts.md#interface-NoticeAction) | type | ×3 | ×2 |  | `src/frontend/lib/domain/threads.ts:33` |
| [`PLOT_UI_PART_TOOL`](domain/threads.ts.md#interface-PLOT_UI_PART_TOOL) | constant | ×3 | ×3 |  | `src/frontend/lib/domain/threads.ts:378` |
| [`PiCatalog`](domain/types.ts.md#interface-PiCatalog) | type | ×3 | ×8 |  | `src/frontend/lib/domain/types.ts:169` |
| [`PiView`](domain/types.ts.md#interface-PiView) | type | ×3 | ×4 | What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null… | `src/frontend/lib/domain/types.ts:181-184` |
| [`ProviderUsageReport`](domain/types.ts.md#interface-ProviderUsageReport) | type | ×3 | ×7 |  | `src/frontend/lib/domain/types.ts:173` |
| [`RIGHTWARD_ROUTING`](domain/edgeRouting.ts.md#interface-RIGHTWARD_ROUTING) | constant | ×3 | ×3 | For a left-to-right diagram with narrow gaps between its columns. | `src/frontend/lib/domain/edgeRouting.ts:42` |
| [`SEVERITIES`](domain/severities.ts.md#interface-SEVERITIES) | constant | ×3 | ×4 | Most severe first. | `src/frontend/lib/domain/severities.ts:4` |
| [`SKILL_CALL`](domain/threads.ts.md#interface-SKILL_CALL) | constant | ×3 | ×3 | Matches a text that opens with `$&lt;name>`, whether or not a skill has that name. | `src/frontend/lib/domain/threads.ts:243` |
| [`ScheduledTask`](domain/schedules.ts.md#interface-ScheduledTask) | type | ×3 | ×22 |  | `src/frontend/lib/domain/schedules.ts:6` |
| [`Severity`](domain/severities.ts.md#interface-Severity) | type | ×3 | ×3 |  | `src/frontend/lib/domain/severities.ts:6` |
| [`ShortenedOutput`](domain/threads.ts.md#interface-ShortenedOutput) | interface | ×3 | ×3 | Where the whole of a shortened tool output is read (`fetchToolOutput`), and how long it is. | `src/frontend/lib/domain/threads.ts:129-133` |
| [`SkillSummary`](domain/threads.ts.md#interface-SkillSummary) | type | ×3 | ×2 | A skill of the user's library, called as `$&lt;name>`. | `src/frontend/lib/domain/threads.ts:252` |
| [`StoredImage`](domain/latex.ts.md#interface-StoredImage) | type | ×3 | ×10 | A picture stored next to a document. | `src/frontend/lib/domain/latex.ts:36` |
| [`ThreadContextFold`](domain/threads.ts.md#interface-ThreadContextFold) | type | ×3 | ×2 | A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first. | `src/frontend/lib/domain/threads.ts:174-185` |
| [`ThreadDefaults`](domain/threads.ts.md#interface-ThreadDefaults) | type | ×3 | ×3 | What a new thread starts on without a model pick; `modelPlace` is the place whose settings chose the model. | `src/frontend/lib/domain/threads.ts:83` |
| [`ThreadSearchResult`](domain/threads.ts.md#interface-ThreadSearchResult) | type | ×3 | ×2 | The hits of a search in one thread; a hit's `itemId` is null when the engine names no item. | `src/frontend/lib/domain/threads.ts:237` |
| [`ThreadStatus`](domain/threads.ts.md#interface-ThreadStatus) | type | ×3 | ×7 | `waiting`: a dialog or secret request is open. | `src/frontend/lib/domain/threads.ts:115` |
| [`TopicEdit`](domain/memory.ts.md#interface-TopicEdit) | type | ×3 | ×3 | One edit of a batch; `expect` on update is the text last seen, a different stored text fails with `conflict`. | `src/frontend/lib/domain/memory.ts:16-21` |
| [`TranscriptItem`](domain/threads.ts.md#interface-TranscriptItem) | type | ×3 | ×14 | The engine's item as the backend sends it: a long tool output shortened, then `outputChars` tells how long it is. | `src/frontend/lib/domain/threads.ts:39-41` |
| [`ViewportSize`](domain/viewport.ts.md#interface-ViewportSize) | interface | ×3 | ×6 |  | `src/frontend/lib/domain/viewport.ts:4-7` |
| [`WorkspacePreview`](domain/threads.ts.md#interface-WorkspacePreview) | type | ×3 | ×6 | A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the… | `src/frontend/lib/domain/threads.ts:267` |
| [`compactStateLabel`](domain/factory.ts.md#interface-compactStateLabel) | function | ×3 | ×4 | A task state's words in lower case for compact views; text that names no task state stays as it is. | `src/frontend/lib/domain/factory.ts:91-93` |
| [`emptyCanvasDoc`](domain/canvasDocument.ts.md#interface-emptyCanvasDoc) | function | ×3 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:146-148` |
| [`mountOf`](domain/files.ts.md#interface-mountOf) | constant | ×3 | ×8 |  | `src/frontend/lib/domain/files.ts:15` |
| [`pairMessages`](domain/pairs.ts.md#interface-pairMessages) | function | ×3 | ×4 | A missing assistant reply is padded with an empty one. | `src/frontend/lib/domain/pairs.ts:15-22` |
| [`piCustomText`](domain/threads.ts.md#interface-piCustomText) | function | ×3 | ×3 | The text of a Pi custom message's `content`: a string, or the text blocks of a block list. | `src/frontend/lib/domain/threads.ts:537-541` |
| [`withReadSeverities`](domain/severities.ts.md#interface-withReadSeverities) | function | ×3 | ×3 | The findings of an answer, which an older factory release may have sent, under today's names; an unknown name stays as… | `src/frontend/lib/domain/severities.ts:21-23` |
| [`A4_WIDTH`](domain/canvasDocument.ts.md#interface-A4_WIDTH) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:6` |
| [`AgentIssue`](domain/threads.ts.md#interface-AgentIssue) | type | ×2 | ×2 | Why an agent does not work as described; `text` is ready to show. It never blocks a start. | `src/frontend/lib/domain/threads.ts:89` |
| [`ArchitectureElement`](domain/architecture.ts.md#interface-ArchitectureElement) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/architecture.ts:6-15` |
| [`AttachmentPatch`](domain/canvasDocument.ts.md#interface-AttachmentPatch) | type | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:61` |
| [`BrainstormFields`](domain/brainstorm.ts.md#interface-BrainstormFields) | interface | ×2 | ×3 | The fields per record the frontend reads. `from` holds the ids of parent items; only links between specifications order… | `src/frontend/lib/domain/brainstorm.ts:22-40` |
| [`BrainstormGraphTokens`](domain/brainstorm.ts.md#interface-BrainstormGraphTokens) | type | ×2 | ×2 | `cacheRead` and `cacheWrite` are absent, so unknown, from an older factory. | `src/frontend/lib/domain/brainstorm.ts:58` |
| [`BrainstormIdea`](domain/brainstorm.ts.md#interface-BrainstormIdea) | type | ×2 | ×4 |  | `src/frontend/lib/domain/brainstorm.ts:46` |
| [`CANVAS_COLLECTIONS`](domain/canvasDocument.ts.md#interface-CANVAS_COLLECTIONS) | constant | ×2 | ×2 | The document's entity arrays, in the order mutations are derived in. | `src/frontend/lib/domain/canvasDocument.ts:87` |
| [`CODING_AGENT_NAME`](domain/threads.ts.md#interface-CODING_AGENT_NAME) | constant | ×2 | ×4 | The name clients show where no agent was chosen. | `src/frontend/lib/domain/threads.ts:101` |
| [`CanvasAcceptedBatch`](domain/canvasDocument.ts.md#interface-CanvasAcceptedBatch) | interface | ×2 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:116-120` |
| [`CanvasText`](domain/canvasDocument.ts.md#interface-CanvasText) | interface | ×2 | ×3 | A note in a resizable box, part of the export. | `src/frontend/lib/domain/canvasDocument.ts:64-73` |
| [`ConfigForm`](factory-answers/answers.ts.md#interface-ConfigForm) | re-export | ×2 | ×5 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:63` |
| [`Cursor`](domain/threads.ts.md#interface-Cursor) | type | ×2 | ×1 | Opaque resume point of an event stream: subscribing with it replays every event after it. | `src/frontend/lib/domain/threads.ts:25` |
| [`DecidedEntry`](domain/decisions.ts.md#interface-DecidedEntry) | type | ×2 | ×8 | A decision taken without the owner; `id` is `recorded:&lt;uuid>` or `factory:&lt;key>`. | `src/frontend/lib/domain/decisions.ts:15` |
| [`DialogRequest`](domain/threads.ts.md#interface-DialogRequest) | type | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:43` |
| [`DirectoryListing`](domain/files.ts.md#interface-DirectoryListing) | type | ×2 | ×2 | Subdirectories of `path` on the backend host; `parent` is null at the filesystem root. | `src/frontend/lib/domain/files.ts:42` |
| [`EdgeAttachment`](domain/edgeRouting.ts.md#interface-EdgeAttachment) | interface | ×2 | ×4 |  | `src/frontend/lib/domain/edgeRouting.ts:213-216` |
| [`EditableRecordKind`](domain/brainstorm.ts.md#interface-EditableRecordKind) | type | ×2 | ×4 | The records a card edits; plan notes are only shown. | `src/frontend/lib/domain/brainstorm.ts:13` |
| [`FactoryInsights`](domain/factoryAnswers.ts.md#interface-FactoryInsights) | type | ×2 | ×6 | The `insights` answer; `standstills` is absent from an older factory, which the published type does not say. | `src/frontend/lib/domain/factoryAnswers.ts:18` |
| [`FactoryNotice`](domain/factoryNotices.ts.md#interface-FactoryNotice) | interface | ×2 | ×6 |  | `src/frontend/lib/domain/factoryNotices.ts:12-23` |
| [`FactoryPreview`](domain/factory.ts.md#interface-FactoryPreview) | type | ×2 | ×4 |  | `src/frontend/lib/domain/factory.ts:127` |
| [`FactoryRoundTrigger`](domain/factory.ts.md#interface-FactoryRoundTrigger) | type | ×2 | ×2 | What opened a round; `hooks` only in rounds an older factory stored. | `src/frontend/lib/domain/factory.ts:130` |
| [`FactoryScout`](domain/factory.ts.md#interface-FactoryScout) | type | ×2 | ×2 |  | `src/frontend/lib/domain/factory.ts:174` |
| [`FactoryTier`](domain/factory.ts.md#interface-FactoryTier) | type | ×2 | ×2 |  | `src/frontend/lib/domain/factory.ts:37` |
| [`FactoryTimelineData`](domain/factory.ts.md#interface-FactoryTimelineData) | type | ×2 | ×5 |  | `src/frontend/lib/domain/factory.ts:136-140` |
| [`FactoryWave`](domain/factory.ts.md#interface-FactoryWave) | type | ×2 | ×2 | Tasks on one branch, reviewed and merged as a whole. | `src/frontend/lib/domain/factory.ts:161` |
| [`FactoryWaveReview`](domain/factory.ts.md#interface-FactoryWaveReview) | type | ×2 | ×4 | A review of a wave's whole diff. | `src/frontend/lib/domain/factory.ts:159` |
| [`FormChange`](factory-answers/answers.ts.md#interface-FormChange) | re-export | ×2 | ×2 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:63` |
| [`INHERITED_MODEL`](domain/threads.ts.md#interface-INHERITED_MODEL) | constant | ×2 | ×2 | The model id a harness lists for its own pick, which names no model. | `src/frontend/lib/domain/threads.ts:317` |
| [`ImageRef`](domain/threads.ts.md#interface-ImageRef) | type | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:30` |
| [`KernelSpecInfo`](domain/jupyter.ts.md#interface-KernelSpecInfo) | type | ×2 | ×2 | A kernel environment offered for a notebook; `needs_ipykernel`: starting a kernel in it installs ipykernel first. | `src/frontend/lib/domain/jupyter.ts:7` |
| [`LatexBuild`](domain/latex.ts.md#interface-LatexBuild) | type | ×2 | ×2 | `pdf_path`: the newest PDF on disk, from an earlier build when this one failed, null when none exists. | `src/frontend/lib/domain/latex.ts:11` |
| [`LatexIssue`](domain/latex.ts.md#interface-LatexIssue) | type | ×2 | ×2 | A TeX error: `file` (absolute) and `line` are null when the log names none. | `src/frontend/lib/domain/latex.ts:8` |
| [`LatexTemplates`](domain/latex.ts.md#interface-LatexTemplates) | type | ×2 | ×3 | The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty. | `src/frontend/lib/domain/latex.ts:45` |
| [`MEMORY_TOOL_NAMES`](domain/memoryTool.ts.md#interface-MEMORY_TOOL_NAMES) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/memoryTool.ts:5` |
| [`Model`](domain/threads.ts.md#interface-Model) | type | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:47` |
| [`NestedCallState`](domain/threads.ts.md#interface-NestedCallState) | type | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:512` |
| [`NestedCanvasAttachment`](domain/canvasDocument.ts.md#interface-NestedCanvasAttachment) | type | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:40-44` |
| [`NoticeLevel`](domain/threads.ts.md#interface-NoticeLevel) | type | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:32` |
| [`PREVIEW_UI_PART_TOOL`](domain/threads.ts.md#interface-PREVIEW_UI_PART_TOOL) | constant | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:377` |
| [`Pair`](domain/pairs.ts.md#interface-Pair) | interface | ×2 | ×5 | One question and its answer. Messages alternate user, assistant, so a pair starts at an even message index. | `src/frontend/lib/domain/pairs.ts:5-12` |
| [`ProjectData`](domain/projects.ts.md#interface-ProjectData) | type | ×2 | ×8 |  | `src/frontend/lib/domain/projects.ts:21` |
| [`PromptMeta`](domain/types.ts.md#interface-PromptMeta) | type | ×2 | ×2 |  | `src/frontend/lib/domain/types.ts:175` |
| [`Routes`](domain/edgeRouting.ts.md#interface-Routes) | type | ×2 | ×6 | Routes by connection id; a connection that cannot be routed is missing. | `src/frontend/lib/domain/edgeRouting.ts:51` |
| [`SHELL_UI_PART_TOOL`](domain/threads.ts.md#interface-SHELL_UI_PART_TOOL) | constant | ×2 | ×2 | The tool name of the part a `!` or `!!` run of a thread records. | `src/frontend/lib/domain/threads.ts:349` |
| [`ShownField`](factory-answers/answers.ts.md#interface-ShownField) | re-export | ×2 | ×7 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:63` |
| [`TaskDefinition`](domain/schedules.ts.md#interface-TaskDefinition) | type | ×2 | ×3 |  | `src/frontend/lib/domain/schedules.ts:7` |
| [`TaskRun`](domain/schedules.ts.md#interface-TaskRun) | type | ×2 | ×3 |  | `src/frontend/lib/domain/schedules.ts:8` |
| [`ThreadBranches`](domain/threads.ts.md#interface-ThreadBranches) | type | ×2 | ×3 | The branches a new thread can start from, `current` preselected. | `src/frontend/lib/domain/threads.ts:86` |
| [`ToolNotice`](domain/threads.ts.md#interface-ToolNotice) | interface | ×2 | ×2 | A tool server's notice; `id` is unique per notice. | `src/frontend/lib/domain/threads.ts:62-68` |
| [`Topic`](domain/memory.ts.md#interface-Topic) | type | ×2 | ×2 | A topic with its facts. | `src/frontend/lib/domain/memory.ts:13` |
| [`TopicFact`](domain/memory.ts.md#interface-TopicFact) | type | ×2 | ×2 | A fact of a topic; `at`, `by` and `why` belong to its last change. | `src/frontend/lib/domain/memory.ts:10` |
| [`UsageGranularity`](domain/usageReport.ts.md#interface-UsageGranularity) | type | ×2 | ×3 |  | `src/frontend/lib/domain/usageReport.ts:5` |
| [`UsageReport`](domain/usageReport.ts.md#interface-UsageReport) | interface | ×2 | ×7 |  | `src/frontend/lib/domain/usageReport.ts:9-54` |
| [`UsageTimeRange`](domain/usageReport.ts.md#interface-UsageTimeRange) | type | ×2 | ×4 |  | `src/frontend/lib/domain/usageReport.ts:4` |
| [`WIDGET_ERROR_UI_PART_TOOL`](domain/threads.ts.md#interface-WIDGET_ERROR_UI_PART_TOOL) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:407` |
| [`WIDGET_UI_PART_TOOL`](domain/threads.ts.md#interface-WIDGET_UI_PART_TOOL) | constant | ×2 | ×3 | The tool whose parts are widgets: HTML pages the agent shows the user. | `src/frontend/lib/domain/threads.ts:376` |
| [`WorktreeList`](domain/files.ts.md#interface-WorktreeList) | type | ×2 | ×2 | A mount's worktrees; `is_clone`: the mount holds a `.git` folder, only clones have worktrees. | `src/frontend/lib/domain/files.ts:47` |
| [`ZoomAnchor`](domain/viewport.ts.md#interface-ZoomAnchor) | type | ×2 | ×2 |  | `src/frontend/lib/domain/viewport.ts:15` |
| [`applyCanvasMutations`](domain/canvasDocument.ts.md#interface-applyCanvasMutations) | function | ×2 | ×4 | Copy of `document` with the upserts and deletes applied in order; unaffected collections stay the same arrays. | `src/frontend/lib/domain/canvasDocument.ts:128-144` |
| [`attachmentName`](domain/canvasAttachments.ts.md#interface-attachmentName) | function | ×2 | ×2 | Title shown on an attachment window; `shownName` is the display name its project gives the file, if any. | `src/frontend/lib/domain/canvasAttachments.ts:27-30` |
| [`bendPoint`](domain/edgeBend.ts.md#interface-bendPoint) | constant | ×2 | ×2 | Where a connection with this bend passes. | `src/frontend/lib/domain/edgeBend.ts:26` |
| [`bendPoint`](domain/edgeBend.ts.md#interface-bendPoint) | re-export | ×2 | ×2 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`buildHistoryFile`](domain/historyFile.ts.md#interface-buildHistoryFile) | function | ×2 | ×2 |  | `src/frontend/lib/domain/historyFile.ts:12-14` |
| [`cameraToOffset`](domain/viewport.ts.md#interface-cameraToOffset) | function | ×2 | ×3 | Screen offset of the world origin for a camera centered on `centerX/centerY`. | `src/frontend/lib/domain/viewport.ts:18-23` |
| [`codemodeScriptOf`](domain/threads.ts.md#interface-codemodeScriptOf) | function | ×2 | ×2 | The script of a codemode call; null for any other call or arguments without a script. | `src/frontend/lib/domain/threads.ts:507-510` |
| [`defaultArchitectureEntry`](domain/architecturePaths.ts.md#interface-defaultArchitectureEntry) | constant | ×2 | ×3 | The entry a window opens without a file: the first system, else the first entry that has a view. | `src/frontend/lib/domain/architecturePaths.ts:9-10` |
| [`factoryNoticesLabel`](domain/factoryNotices.ts.md#interface-factoryNoticesLabel) | function | ×2 | ×2 | The one line of `notices` closed: a single one's title, else their number and the newest that needs attention, or the… | `src/frontend/lib/domain/factoryNotices.ts:133-136` |
| [`factoryNoticesOf`](domain/factoryNotices.ts.md#interface-factoryNoticesOf) | function | ×2 | ×3 | The notices of an injection by the factory's tool server; null for any other injection. | `src/frontend/lib/domain/factoryNotices.ts:122-125` |
| [`filePreviewOf`](domain/threads.ts.md#interface-filePreviewOf) | function | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:391-395` |
| [`firstNamedModel`](domain/threads.ts.md#interface-firstNamedModel) | function | ×2 | ×2 | A harness's first model that names a model, else its first. | `src/frontend/lib/domain/threads.ts:320-322` |
| [`hasWaveSummary`](domain/factoryNotices.ts.md#interface-hasWaveSummary) | function | ×2 | ×3 | Whether the notice's body is a merged wave's summary, written for the user. | `src/frontend/lib/domain/factoryNotices.ts:128-130` |
| [`injectedContextLabel`](domain/threads.ts.md#interface-injectedContextLabel) | function | ×2 | ×2 | The one line an injected context shows. | `src/frontend/lib/domain/threads.ts:498-501` |
| [`isFolderNode`](domain/files.ts.md#interface-isFolderNode) | constant | ×2 | ×7 | Whether a tree node can hold others; a folder that was not listed yet has no `children`. | `src/frontend/lib/domain/files.ts:23` |
| [`isModelSetByPlace`](domain/threads.ts.md#interface-isModelSetByPlace) | function | ×2 | ×2 | Whether the model is set by a place the user's most recently used model does not override: project, agent or thread. | `src/frontend/lib/domain/threads.ts:110-112` |
| [`isRejecting`](domain/severities.ts.md#interface-isRejecting) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/severities.ts:10` |
| [`nestedCallDepths`](domain/threads.ts.md#interface-nestedCallDepths) | function | ×2 | ×2 | Each nested call's depth below the row's own call: 0 for a call the row's tool made itself. | `src/frontend/lib/domain/threads.ts:520-524` |
| [`nestedCallState`](domain/threads.ts.md#interface-nestedCallState) | function | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:514-517` |
| [`newestWidgets`](domain/threads.ts.md#interface-newestWidgets) | function | ×2 | ×2 | The newest version of every widget, by id. | `src/frontend/lib/domain/threads.ts:438-441` |
| [`offsetToCamera`](domain/viewport.ts.md#interface-offsetToCamera) | function | ×2 | ×3 |  | `src/frontend/lib/domain/viewport.ts:25-31` |
| [`plotTitleOf`](domain/threads.ts.md#interface-plotTitleOf) | function | ×2 | ×2 | The name of the plot a part's content shows, null for any other content. | `src/frontend/lib/domain/threads.ts:381-383` |
| [`polylineMidpoint`](domain/edgeRouting.ts.md#interface-polylineMidpoint) | function | ×2 | ×2 | The point halfway along a polyline. | `src/frontend/lib/domain/edgeRouting.ts:294-306` |
| [`poolMessageOf`](domain/threads.ts.md#interface-poolMessageOf) | function | ×2 | ×2 | A message of another agent as people read it: its sender, and its Markdown without the ids; null for any other… | `src/frontend/lib/domain/threads.ts:483-495` |
| [`shellRunOf`](domain/threads.ts.md#interface-shellRunOf) | function | ×2 | ×2 | The run a `shell` part's content holds; null for content without a command. | `src/frontend/lib/domain/threads.ts:363-373` |
| [`shownFiles`](domain/threads.ts.md#interface-shownFiles) | function | ×2 | ×2 | The files the agent showed, each with its newest title. | `src/frontend/lib/domain/threads.ts:444-447` |
| [`threadAgentName`](domain/threads.ts.md#interface-threadAgentName) | function | ×2 | ×2 | The agent a thread's header names: its agent's stored name, else `Coding`; null where neither is true (a role or an… | `src/frontend/lib/domain/threads.ts:104-107` |
| [`threadTurnKey`](domain/threads.ts.md#interface-threadTurnKey) | function | ×2 | ×3 | The key of the turn that `firstItem` opens: a turn starts at each user item, or at the transcript's first item. | `src/frontend/lib/domain/threads.ts:214-216` |
| [`widgetErrorOf`](domain/threads.ts.md#interface-widgetErrorOf) | function | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:416-420` |
| [`widgetOf`](domain/threads.ts.md#interface-widgetOf) | function | ×2 | ×3 | The widget version a part's content holds, null for any other content. | `src/frontend/lib/domain/threads.ts:430-435` |
| [`ArchitectureTreeEntry`](domain/architecture.ts.md#interface-ArchitectureTreeEntry) | interface | ×1 | ×3 | A listed source file. Its role follows from what it declares: a system one top-level element, a module one element… | `src/frontend/lib/domain/architecture.ts:79-85` |
| [`AttachmentKind`](domain/canvasDocument.ts.md#interface-AttachmentKind) | type | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:59` |
| [`BRAINSTORM_DIFF_TYPE`](domain/brainstorm.ts.md#interface-BRAINSTORM_DIFF_TYPE) | constant | ×1 | ×1 | The Pi custom message type of the diff the supervisor received at a turn. | `src/frontend/lib/domain/brainstorm.ts:85` |
| [`BackendConfig`](domain/types.ts.md#interface-BackendConfig) | type | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:171` |
| [`BrainstormDetails`](domain/brainstorm.ts.md#interface-BrainstormDetails) | type | ×1 | ×2 | The `brainstorm.details` answer: loads the parts that `settledPlans` names. | `src/frontend/lib/domain/brainstorm.ts:77` |
| [`BrainstormPlan`](domain/brainstorm.ts.md#interface-BrainstormPlan) | type | ×1 | ×4 |  | `src/frontend/lib/domain/brainstorm.ts:49` |
| [`BrainstormPlanPart`](domain/brainstorm.ts.md#interface-BrainstormPlanPart) | type | ×1 | ×1 | What hangs under one ended plan. | `src/frontend/lib/domain/brainstorm.ts:71-75` |
| [`BrainstormQuestion`](domain/brainstorm.ts.md#interface-BrainstormQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:47` |
| [`BranchChild`](domain/histories.ts.md#interface-BranchChild) | type | ×1 | ×1 |  | `src/frontend/lib/domain/histories.ts:12` |
| [`CANVAS_ASPECT`](domain/canvasDocument.ts.md#interface-CANVAS_ASPECT) | constant | ×1 | ×2 | Height / width of a nested canvas window. | `src/frontend/lib/domain/canvasDocument.ts:11` |
| [`CODEMODE_TOOL`](domain/threads.ts.md#interface-CODEMODE_TOOL) | constant | ×1 | ×2 | Pi's tool that runs a JavaScript script, whose tool calls are the call's nested calls. | `src/frontend/lib/domain/threads.ts:504` |
| [`COLLECTION_KIND`](domain/canvasDocument.ts.md#interface-COLLECTION_KIND) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:100-105` |
| [`CORNER_RADIUS`](domain/edgeRouting.ts.md#interface-CORNER_RADIUS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/edgeRouting.ts:318` |
| [`CanvasSnapshot`](domain/canvasDocument.ts.md#interface-CanvasSnapshot) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:122-125` |
| [`ChatHistoriesResponse`](domain/histories.ts.md#interface-ChatHistoriesResponse) | type | ×1 | ×1 |  | `src/frontend/lib/domain/histories.ts:7` |
| [`ChatHistory`](domain/histories.ts.md#interface-ChatHistory) | type | ×1 | ×2 | A saved chat as `GET /chat-histories/&lt;file>` returns it, with the revision it was read at. | `src/frontend/lib/domain/histories.ts:15` |
| [`DIFF_RECORDS`](domain/brainstorm.ts.md#interface-DIFF_RECORDS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:90` |
| [`EDITABLE_FIELDS`](domain/brainstorm.ts.md#interface-EDITABLE_FIELDS) | constant | ×1 | ×3 | The title field and text fields a card edits, per record. | `src/frontend/lib/domain/brainstorm.ts:99-112` |
| [`FACTORY_REPO`](domain/factory.ts.md#interface-FACTORY_REPO) | constant | ×1 | ×2 | The factory's own repository, whose master `release.promote` promotes. | `src/frontend/lib/domain/factory.ts:18` |
| [`FACTORY_TIERS`](domain/factory.ts.md#interface-FACTORY_TIERS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:41` |
| [`FactoryActionName`](factory-answers/action-names.ts.md#interface-FactoryActionName) | re-export | ×1 | ×2 | from src/frontend/lib/factory-answers/action-names.ts | `src/frontend/lib/domain/factory.ts:13` |
| [`FactoryConfig`](domain/factory.ts.md#interface-FactoryConfig) | interface | ×1 | ×2 | `config.get`: whether the repo has a `factory.yaml`. | `src/frontend/lib/domain/factory.ts:66-68` |
| [`FactoryModelList`](domain/factory.ts.md#interface-FactoryModelList) | interface | ×1 | ×2 | `models.get` and `models.set`: the `provider/model` ids, the only ones a task may use. | `src/frontend/lib/domain/factory.ts:30-32` |
| [`FactoryOrchestrator`](domain/factory.ts.md#interface-FactoryOrchestrator) | type | ×1 | ×1 | A wave's orchestrator; `wave`, its wave's id, is its key. | `src/frontend/lib/domain/factory.ts:176` |
| [`FactoryPlan`](domain/factory.ts.md#interface-FactoryPlan) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:198` |
| [`FactoryPlanSpecification`](domain/factory.ts.md#interface-FactoryPlanSpecification) | type | ×1 | ×1 | `cost` is in dollars, `waves` are tags, oldest first. | `src/frontend/lib/domain/factory.ts:200` |
| [`FactoryPlanWave`](domain/factory.ts.md#interface-FactoryPlanWave) | type | ×1 | ×3 | `cost` is in dollars. | `src/frontend/lib/domain/factory.ts:202` |
| [`FactoryPromotion`](domain/factory.ts.md#interface-FactoryPromotion) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:20` |
| [`FactoryReleaseStatus`](domain/factory.ts.md#interface-FactoryReleaseStatus) | type | ×1 | ×5 |  | `src/frontend/lib/domain/factory.ts:21` |
| [`FactoryRepoAdd`](domain/factory.ts.md#interface-FactoryRepoAdd) | interface | ×1 | ×1 | `repos.add`: the repo it registered (the primary checkout of the path given) and every registered one. | `src/frontend/lib/domain/factory.ts:24-27` |
| [`FactoryRepoSettings`](domain/factory.ts.md#interface-FactoryRepoSettings) | interface | ×1 | ×6 | `settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`. | `src/frontend/lib/domain/factory.ts:55-60` |
| [`FactoryResolvedSettings`](domain/factory.ts.md#interface-FactoryResolvedSettings) | type | ×1 | ×2 | A repo's settings over the defaults. | `src/frontend/lib/domain/factory.ts:50` |
| [`FactoryRoles`](domain/factory.ts.md#interface-FactoryRoles) | type | ×1 | ×2 | The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default. | `src/frontend/lib/domain/factory.ts:47` |
| [`FactoryShownState`](domain/factory.ts.md#interface-FactoryShownState) | type | ×1 | ×6 | A task's state as shown: `starting` while the factory has none yet. | `src/frontend/lib/domain/factory.ts:73` |
| [`FactoryTaskAction`](domain/factory.ts.md#interface-FactoryTaskAction) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:15` |
| [`FactoryTaskCommand`](domain/factory.ts.md#interface-FactoryTaskCommand) | type | ×1 | ×3 | The `tasks.&lt;command>` actions that take the task id alone. | `src/frontend/lib/domain/factory.ts:119` |
| [`FactoryTaskOverrides`](domain/factory.ts.md#interface-FactoryTaskOverrides) | type | ×1 | ×2 | Settings over the repo's for one new task. | `src/frontend/lib/domain/factory.ts:107` |
| [`FactoryTaskRemoval`](domain/factory.ts.md#interface-FactoryTaskRemoval) | interface | ×1 | ×1 | `tasks.remove`; `dropped` names the work that `force` discarded. | `src/frontend/lib/domain/factory.ts:122-125` |
| [`FactoryTaskStart`](domain/factory.ts.md#interface-FactoryTaskStart) | interface | ×1 | ×3 |  | `src/frontend/lib/domain/factory.ts:109-116` |
| [`FactoryTaskState`](domain/factory.ts.md#interface-FactoryTaskState) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:70` |
| [`FactoryTierModels`](domain/factory.ts.md#interface-FactoryTierModels) | type | ×1 | ×2 | The model (`provider/model`) of each tier. | `src/frontend/lib/domain/factory.ts:44` |
| [`FactoryTimeline`](domain/factory.ts.md#interface-FactoryTimeline) | interface | ×1 | ×1 | `tasks.timeline`: the entries after `since`, `next` the cursor for the following read. | `src/frontend/lib/domain/factory.ts:149-152` |
| [`FactoryWaveList`](domain/factory.ts.md#interface-FactoryWaveList) | type | ×1 | ×2 | `waves.list`; `brainstorm` is null outside a factory session. | `src/frontend/lib/domain/factory.ts:180` |
| [`FactoryWaveListParts`](domain/factory.ts.md#interface-FactoryWaveListParts) | type | ×1 | ×4 | `waves.list` read with `parts`: only the parts asked for are there. | `src/frontend/lib/domain/factory.ts:186` |
| [`FactoryWaveMessage`](domain/factory.ts.md#interface-FactoryWaveMessage) | interface | ×1 | ×1 | `waves.message`; `question` is the orchestrator's question the message answered, null when none was open. | `src/frontend/lib/domain/factory.ts:205-208` |
| [`FactoryWaveStage`](domain/factory.ts.md#interface-FactoryWaveStage) | type | ×1 | ×1 | A rejected wave is `blocked` with reason `rejected`. | `src/frontend/lib/domain/factory.ts:155` |
| [`FactoryWaveTask`](domain/factory.ts.md#interface-FactoryWaveTask) | type | ×1 | ×1 | A declared task of a wave; `taskId` is set once it started, its state is `pending` before. | `src/frontend/lib/domain/factory.ts:157` |
| [`Frequency`](domain/schedules.ts.md#interface-Frequency) | type | ×1 | ×2 |  | `src/frontend/lib/domain/schedules.ts:11` |
| [`ImportedFrom`](domain/threads.ts.md#interface-ImportedFrom) | type | ×1 | ×0 | The original session file (absolute `path`); `continuable` false: the thread can only be read. | `src/frontend/lib/domain/threads.ts:234` |
| [`KanbanCard`](domain/projects.ts.md#interface-KanbanCard) | type | ×1 | ×4 |  | `src/frontend/lib/domain/projects.ts:19` |
| [`KanbanColumnId`](domain/projects.ts.md#interface-KanbanColumnId) | type | ×1 | ×11 |  | `src/frontend/lib/domain/projects.ts:17` |
| [`LatexPrimitive`](domain/latex.ts.md#interface-LatexPrimitive) | type | ×1 | ×4 | One slide of a template set: `id` is `&lt;group>/&lt;name>`, `text` the frame to insert, `preview` the version of its preview… | `src/frontend/lib/domain/latex.ts:42` |
| [`MEMORY_MCP_PREFIX`](domain/memoryTool.ts.md#interface-MEMORY_MCP_PREFIX) | constant | ×1 | ×1 | How Pi names the memory MCP server's tools: `mcp__&lt;server>__&lt;tool>`. | `src/frontend/lib/domain/memoryTool.ts:8` |
| [`MONTH_DAYS`](domain/schedules.ts.md#interface-MONTH_DAYS) | constant | ×1 | ×1 | The days every month has: cron skips the months without a 29th, 30th or 31st. | `src/frontend/lib/domain/schedules.ts:38` |
| [`MaybeKnown`](domain/factory.ts.md#interface-MaybeKnown) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:230` |
| [`MemoryOpLine`](domain/memoryTool.ts.md#interface-MemoryOpLine) | interface | ×1 | ×1 | One op of an `apply_memory_ops` call: `marker` (`+`, `~`, `−`, `write_doc`, `describe`), `ref` the id or path it names. | `src/frontend/lib/domain/memoryTool.ts:13-17` |
| [`Overrule`](domain/decisions.ts.md#interface-Overrule) | type | ×1 | ×2 |  | `src/frontend/lib/domain/decisions.ts:12` |
| [`OverruleRequest`](domain/decisions.ts.md#interface-OverruleRequest) | type | ×1 | ×1 | `decider` as the entry shows it; needed for a `factory:` entry that is not stored yet. | `src/frontend/lib/domain/decisions.ts:18` |
| [`ProcessExit`](domain/threads.ts.md#interface-ProcessExit) | interface | ×1 | ×4 | How a background process ended. | `src/frontend/lib/domain/threads.ts:452-459` |
| [`ReasoningLevels`](domain/types.ts.md#interface-ReasoningLevels) | type | ×1 | ×1 | Ordered `reasoning_effort` values the model accepts, `none` = off, empty = can't reason. | `src/frontend/lib/domain/types.ts:163` |
| [`RouteEnds`](domain/edgeRouting.ts.md#interface-RouteEnds) | interface | ×1 | ×1 | Two cards a route joins. | `src/frontend/lib/domain/edgeRouting.ts:116` |
| [`RouteInput`](domain/edgeRouting.ts.md#interface-RouteInput) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/edgeRouting.ts:44-48` |
| [`RouterName`](domain/edgeRouting.ts.md#interface-RouterName) | type | ×1 | ×2 | "settled" routes whole diagrams, "quick" the few connections a drag moves, which must not wait behind a whole diagram. | `src/frontend/lib/domain/edgeRouting.ts:54` |
| [`RunningKernel`](domain/jupyter.ts.md#interface-RunningKernel) | type | ×1 | ×1 | The kernel running for one notebook path. | `src/frontend/lib/domain/jupyter.ts:13` |
| [`SEVERITY_NAMES`](domain/severities.ts.md#interface-SEVERITY_NAMES) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/severities.ts:8` |
| [`SandboxOutputRecord`](domain/types.ts.md#interface-SandboxOutputRecord) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:129-134` |
| [`SandboxToolResultRecord`](domain/types.ts.md#interface-SandboxToolResultRecord) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:136-141` |
| [`ScheduleDraft`](domain/schedules.ts.md#interface-ScheduleDraft) | interface | ×1 | ×4 | What the form holds; only the fields of its `frequency` count. | `src/frontend/lib/domain/schedules.ts:14-28` |
| [`ShellRun`](domain/threads.ts.md#interface-ShellRun) | interface | ×1 | ×2 | A finished `!` or `!!` run; `context`: its output is for the agent too, `contextPending` until the next message took it… | `src/frontend/lib/domain/threads.ts:352-360` |
| [`Side`](domain/edgeRouting.ts.md#interface-Side) | type | ×1 | ×1 |  | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`SynctexClickedSource`](domain/latex.ts.md#interface-SynctexClickedSource) | type | ×1 | ×1 | The source of a double-clicked spot in the PDF, with the 0-based UTF-8 byte `column` of the clicked character, 0 when… | `src/frontend/lib/domain/latex.ts:25` |
| [`SynctexSource`](domain/latex.ts.md#interface-SynctexSource) | type | ×1 | ×1 | The source of a spot in the PDF: the file's absolute `path` and the 1-based `line`. | `src/frontend/lib/domain/latex.ts:22` |
| [`SynctexView`](domain/latex.ts.md#interface-SynctexView) | type | ×1 | ×1 | The PDF spot of a source line: 1-based `page`, `x`, `y` in PDF points from its top-left corner and the line's `words`… | `src/frontend/lib/domain/latex.ts:28` |
| [`TERMINAL_UI_PART_TOOL`](domain/threads.ts.md#interface-TERMINAL_UI_PART_TOOL) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/threads.ts:449` |
| [`TEXT_DEFAULT_HEIGHT`](domain/canvasDocument.ts.md#interface-TEXT_DEFAULT_HEIGHT) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:13` |
| [`TEXT_DEFAULT_WIDTH`](domain/canvasDocument.ts.md#interface-TEXT_DEFAULT_WIDTH) | constant | ×1 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:12` |
| [`TemplateSetInfo`](domain/latex.ts.md#interface-TemplateSetInfo) | type | ×1 | ×1 | A template set a new presentation can start from, shown as `label`. | `src/frontend/lib/domain/latex.ts:39` |
| [`ThinkingLevel`](domain/threads.ts.md#interface-ThinkingLevel) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:29` |
| [`ThreadActivity`](domain/threads.ts.md#interface-ThreadActivity) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:44` |
| [`ThreadClientFrame`](domain/threads.ts.md#interface-ThreadClientFrame) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:269-271` |
| [`ThreadConfiguration`](domain/threads.ts.md#interface-ThreadConfiguration) | type | ×1 | ×1 | What a thread was started with and what that means now; `agent` is as at the start, `issues` are today's. | `src/frontend/lib/domain/threads.ts:98` |
| [`ThreadServerFrame`](domain/threads.ts.md#interface-ThreadServerFrame) | type | ×1 | ×5 |  | `src/frontend/lib/domain/threads.ts:273-294` |
| [`ToolCallProgress`](domain/types.ts.md#interface-ToolCallProgress) | interface | ×1 | ×3 | `tool_progress` SSE payload: the updated stages of a running tool. | `src/frontend/lib/domain/types.ts:84-87` |
| [`ToolCallResult`](domain/types.ts.md#interface-ToolCallResult) | interface | ×1 | ×3 | `tool_result` SSE payload; it carries no arguments or status. | `src/frontend/lib/domain/types.ts:97-105` |
| [`ToolCallStarted`](domain/types.ts.md#interface-ToolCallStarted) | interface | ×1 | ×3 | `tool_call` SSE payload: the call the model made, before it runs. | `src/frontend/lib/domain/types.ts:90-94` |
| [`ToolResult`](domain/threads.ts.md#interface-ToolResult) | interface | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:135-147` |
| [`ToolSource`](domain/types.ts.md#interface-ToolSource) | interface | ×1 | ×1 | A cited source, without the evidence text that only the model sees. | `src/frontend/lib/domain/types.ts:36-40` |
| [`TurnResult`](domain/threads.ts.md#interface-TurnResult) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:31` |
| [`UsageBreakdownView`](domain/usageReport.ts.md#interface-UsageBreakdownView) | type | ×1 | ×1 |  | `src/frontend/lib/domain/usageReport.ts:7` |
| [`UsageMetricView`](domain/usageReport.ts.md#interface-UsageMetricView) | type | ×1 | ×1 |  | `src/frontend/lib/domain/usageReport.ts:6` |
| [`WireContextFold`](domain/threads.ts.md#interface-WireContextFold) | type | ×1 | ×1 | A fold of the transcript items `from` to `to`, both included. | `src/frontend/lib/domain/threads.ts:36` |
| [`Worktree`](domain/files.ts.md#interface-Worktree) | type | ×1 | ×4 |  | `src/frontend/lib/domain/files.ts:44` |
| [`ZETTELKASTEN_UI_PART_TOOL`](domain/threads.ts.md#interface-ZETTELKASTEN_UI_PART_TOOL) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:397` |
| [`arrowHeadPath`](domain/edgeRouting.ts.md#interface-arrowHeadPath) | function | ×1 | ×1 | Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side. | `src/frontend/lib/domain/edgeRouting.ts:309-316` |
| [`bendThrough`](domain/edgeBend.ts.md#interface-bendThrough) | constant | ×1 | ×3 | The bend that makes a connection pass level with `point`. | `src/frontend/lib/domain/edgeBend.ts:29` |
| [`bendThrough`](domain/edgeBend.ts.md#interface-bendThrough) | re-export | ×1 | ×3 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`branchSyncTitle`](domain/threads.ts.md#interface-branchSyncTitle) | function | ×1 | ×1 | One line for the user on the factory's message about changes it merged into the thread's branch. | `src/frontend/lib/domain/threads.ts:527-534` |
| [`browserTimezone`](domain/schedules.ts.md#interface-browserTimezone) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:42` |
| [`choiceOnServedHarness`](domain/threads.ts.md#interface-choiceOnServedHarness) | function | ×1 | ×1 | A stored model choice as Pi serves it: one on the retired Claude harness becomes Pi's `anthropic/&lt;slug>`, any other is… | `src/frontend/lib/domain/threads.ts:339-346` |
| [`dayAndTime`](domain/schedules.ts.md#interface-dayAndTime) | function | ×1 | ×4 | `Today 08:00`, `Tomorrow 08:00`, `Mon 08:00` within six days, else `12 May 08:00`, on this browser's clocks. | `src/frontend/lib/domain/schedules.ts:92-102` |
| [`diffEntities`](domain/canvasDocument.ts.md#interface-diffEntities) | function | ×1 | ×1 | The entities that differ between two lists, ignoring those `same` calls equal. Changed and new ones come first in… | `src/frontend/lib/domain/canvasDocument.ts:267-284` |
| [`displayName`](domain/projects.ts.md#interface-displayName) | function | ×1 | ×1 | The display name project `slug` gives its file `path`, undefined when it has none. | `src/frontend/lib/domain/projects.ts:32-34` |
| [`draftOf`](domain/schedules.ts.md#interface-draftOf) | function | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:55-73` |
| [`edgeAttachments`](domain/edgeRouting.ts.md#interface-edgeAttachments) | function | ×1 | ×2 | Unrouted ends for every edge, keyed by edge id: edges sharing a card side get their own point on it. An edge with an… | `src/frontend/lib/domain/edgeRouting.ts:240-273` |
| [`formatKnown`](domain/factory.ts.md#interface-formatKnown) | function | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:232-234` |
| [`historyChanges`](domain/canvasDocument.ts.md#interface-historyChanges) | function | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:300-307` |
| [`isBrowserTool`](domain/threads.ts.md#interface-isBrowserTool) | constant | ×1 | ×3 |  | `src/frontend/lib/domain/threads.ts:152` |
| [`isClearOfCards`](domain/edgeRouting.ts.md#interface-isClearOfCards) | function | ×1 | ×1 | Whether no segment of a right-angled route runs through a card. | `src/frontend/lib/domain/edgeRouting.ts:145-154` |
| [`isNewFileIn`](domain/files.ts.md#interface-isNewFileIn) | function | ×1 | ×1 | Whether `path` lies below one of `folders` without being in their listed trees yet: a file created since they were… | `src/frontend/lib/domain/files.ts:36-39` |
| [`keyPairs`](domain/pairs.ts.md#interface-keyPairs) | function | ×1 | ×2 | A key per pair that survives the delete of an earlier pair and the replacement of one of its two messages. | `src/frontend/lib/domain/pairs.ts:32-45` |
| [`loadRouter`](domain/edgeRouting.ts.md#interface-loadRouter) | function | ×1 | ×1 | Starts the settled router ahead of its first request; resolves false if it cannot route. | `src/frontend/lib/domain/edgeRouting.ts:70-73` |
| [`memoryToolView`](domain/memoryTool.ts.md#interface-memoryToolView) | function | ×1 | ×1 | The summary and op lines of a memory tool call; null for another tool or arguments that cannot be read. | `src/frontend/lib/domain/memoryTool.ts:49-68` |
| [`newScheduleDraft`](domain/schedules.ts.md#interface-newScheduleDraft) | function | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:49-53` |
| [`omitKey`](domain/canvasDocument.ts.md#interface-omitKey) | function | ×1 | ×1 | Copy of `value` without `key`; the type stays that of `value` since the key may be a legacy field. | `src/frontend/lib/domain/canvasDocument.ts:177-179` |
| [`orthogonalRoute`](domain/edgeRouting.ts.md#interface-orthogonalRoute) | function | ×1 | ×1 | The unrouted elbow between two attach points: a Z between facing sides, whose middle lane `bend` shifts, else an L.… | `src/frontend/lib/domain/edgeRouting.ts:324-344` |
| [`pdfFileNameOf`](domain/latex.ts.md#interface-pdfFileNameOf) | function | ×1 | ×1 | The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`. | `src/frontend/lib/domain/latex.ts:48-50` |
| [`processExitOf`](domain/threads.ts.md#interface-processExitOf) | function | ×1 | ×2 | The end a `processExit` part's content holds; null for any other content. | `src/frontend/lib/domain/threads.ts:462-466` |
| [`readSeverity`](domain/severities.ts.md#interface-readSeverity) | function | ×1 | ×1 | The severity a name stands for, an older one included; null for a name that is none. | `src/frontend/lib/domain/severities.ts:16-18` |
| [`reframeCamera`](domain/viewport.ts.md#interface-reframeCamera) | function | ×1 | ×1 | Carries a view across a frame resize and a host zoom `factor`, keeping the world point at the frame's center centered. | `src/frontend/lib/domain/viewport.ts:61-65` |
| [`relocatedProjectPath`](domain/workbench.ts.md#interface-relocatedProjectPath) | function | ×1 | ×1 | `path`, a file or a workbench folder of project `oldSlug`, as it is named once the project is `newSlug`; any other path… | `src/frontend/lib/domain/workbench.ts:40-45` |
| [`relocatedWorkbenchPath`](domain/workbench.ts.md#interface-relocatedWorkbenchPath) | function | ×1 | ×1 | Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself. Only a path below… | `src/frontend/lib/domain/workbench.ts:26-37` |
| [`requestRoutes`](domain/edgeRouting.ts.md#interface-requestRoutes) | function | ×1 | ×1 | Routes in the background, in the order asked; null when routing is unavailable or failed. | `src/frontend/lib/domain/edgeRouting.ts:61-65` |
| [`restoreHistory`](domain/canvasDocument.ts.md#interface-restoreHistory) | function | ×1 | ×2 | Undoes or redoes a recorded delta on the live document. A change whose entity was edited since is skipped; removed… | `src/frontend/lib/domain/canvasDocument.ts:313-347` |
| [`roundedPath`](domain/edgeRouting.ts.md#interface-roundedPath) | function | ×1 | ×2 | A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment. | `src/frontend/lib/domain/edgeRouting.ts:276-291` |
| [`scheduleOf`](domain/schedules.ts.md#interface-scheduleOf) | function | ×1 | ×1 | The schedule a draft stands for, null while a field it needs is empty. | `src/frontend/lib/domain/schedules.ts:76-89` |
| [`serializeCanvasDoc`](domain/canvasDocument.ts.md#interface-serializeCanvasDoc) | function | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:238-240` |
| [`sessionSkillText`](domain/threads.ts.md#interface-sessionSkillText) | function | ×1 | ×1 | `text` with a `$&lt;name>` call of a skill only the session itself offers as `/skill:&lt;name>`, how the harness expands it. | `src/frontend/lib/domain/threads.ts:246-249` |
| [`severityCountLabel`](domain/severities.ts.md#interface-severityCountLabel) | constant | ×1 | ×1 | How many findings of a severity, e.g. "2 critical". | `src/frontend/lib/domain/severities.ts:26` |
| [`steppedRoute`](domain/edgeRouting.ts.md#interface-steppedRoute) | function | ×1 | ×1 | A right-angled route from the right side of `source` to the left side of `target` that steps past the cards in between. | `src/frontend/lib/domain/edgeRouting.ts:188-204` |
| [`stretchedRoute`](domain/edgeRouting.ts.md#interface-stretchedRoute) | function | ×1 | ×1 | A right-angled route after its cards moved: still attached and right-angled, but ignoring cards in the way. | `src/frontend/lib/domain/edgeRouting.ts:119-142` |
| [`withoutToolHeading`](domain/fileContent.ts.md#interface-withoutToolHeading) | function | ×1 | ×1 | A diagram tool's document without its heading, for a view that has no room for it. | `src/frontend/lib/domain/fileContent.ts:43-45` |
| [`writtenNoteOf`](domain/threads.ts.md#interface-writtenNoteOf) | function | ×1 | ×1 | The zettelkasten note a part's content says was written, null for any other content. | `src/frontend/lib/domain/threads.ts:400-405` |
| [`zoomCamera`](domain/viewport.ts.md#interface-zoomCamera) | function | ×1 | ×2 | Scale the camera by `factor`. A "cursor" anchor keeps the world point under `cursor` fixed on screen. | `src/frontend/lib/domain/viewport.ts:42-58` |

**`Attachment`** · `src/frontend/lib/domain/types.ts:14-33` · interface · ×26 files · ×105 uses

```ts
export interface Attachment
```

**`Point`** · `src/frontend/lib/domain/edgeBend.ts:4` · interface · ×22 files · ×78 uses

```ts
export interface Point
```

**`Point`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×21 files · ×74 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](domain/edgeBend.ts.md#interface-Point)

**`ThreadSummary`** · `src/frontend/lib/domain/threads.ts:231` · type · ×19 files · ×47 uses

```ts
export type ThreadSummary
```

A thread as lists and headers show it.
- `role` is null for a plain coding thread
- `harnessSessionId` is the harness's own id of the session, null until the harness started it
- `isSupervisor`: it started a factory wave
- `imported` is set for a thread made from an old Pi or OMP session

**`ThreadItem`** · `src/frontend/lib/domain/threads.ts:188-211` · type · ×17 files · ×97 uses

```ts
export type ThreadItem
```

One item of a transcript as every agent view shows it, whatever harness ran the thread.

**`formatCost`** · `src/frontend/lib/domain/factory.ts:239-241` · function · ×16 files · ×25 uses

```ts
export function formatCost(dollars: MaybeKnown): string
```

`$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two.

**`CanvasDocument`** · `src/frontend/lib/domain/canvasDocument.ts:75-82` · interface · ×15 files · ×51 uses

```ts
export interface CanvasDocument
```

**`formatDuration`** · `src/frontend/lib/domain/factory.ts:252-259` · function · ×15 files · ×32 uses

```ts
export function formatDuration(ms: MaybeKnown): string
```

`42s`, `12m 34s`, `1h 5m`.

**`Message`** · `src/frontend/lib/domain/types.ts:143-150` · type · ×13 files · ×82 uses

```ts
export type Message
```

**`FactoryTask`** · `src/frontend/lib/domain/factory.ts:99` · type · ×12 files · ×40 uses

```ts
export type FactoryTask
```

A row of `tasks.list`; an older factory lists whole tasks.

**`ModelRef`** · `src/frontend/lib/domain/threads.ts:80` · type · ×11 files · ×21 uses

```ts
export type ModelRef
```

The model a thread runs; `thinking` is null for the harness's own level.

**`ProjectDocument`** · `src/frontend/lib/domain/projects.ts:12-15` · type · ×10 files · ×31 uses

```ts
export type ProjectDocument
```

A project file; `name` is its display name, else its file name.
A folder entry (`mime` "inode/directory", a promoted LaTeX project) carries its file tree in `children`, null for a file.
A PDF's extraction, listed in a project, names the PDF's path in `extraction_of`.

**`ProjectListItem`** · `src/frontend/lib/domain/projects.ts:27` · type · ×10 files · ×17 uses

```ts
export type ProjectListItem
```

`file_names` holds the display names the project gives its files, by path. `folder` is its folder on disk:
`linked_root`, what the user linked, else the mount named like its slug.

**`ModelsResponse`** · `src/frontend/lib/domain/types.ts:160` · type · ×9 files · ×25 uses

```ts
export type ModelsResponse
```

**`TakenBackMessage`** · `src/frontend/lib/domain/threads.ts:77` · type · ×9 files · ×9 uses

```ts
export type TakenBackMessage
```

A waiting message taken off the queue, to change and send again.

**`BrainstormRef`** · `src/frontend/lib/domain/brainstorm.ts:79` · type · ×8 files · ×8 uses

```ts
export type BrainstormRef
```

The repository and store of a session's brainstorm.

**`Harness`** · `src/frontend/lib/domain/threads.ts:50` · type · ×8 files · ×10 uses

```ts
export type Harness
```

An agent program such as Pi and what it can do; `available` false: it cannot start threads now.

**`OutgoingImage`** · `src/frontend/lib/domain/threads.ts:258` · type · ×8 files · ×11 uses

```ts
export type OutgoingImage
```

An image the user attaches to a message, its bytes base64-encoded.

**`PlotFigure`** · `src/frontend/lib/domain/types.ts:43-47` · interface · ×8 files · ×12 uses

```ts
export interface PlotFigure
```

Plotly figure JSON as `fig.to_json()` writes it.

**`ThreadId`** · `src/frontend/lib/domain/threads.ts:21` · type · ×8 files · ×64 uses

```ts
export type ThreadId
```

**`ThreadWorkspace`** · `src/frontend/lib/domain/threads.ts:264` · type · ×8 files · ×26 uses

```ts
export type ThreadWorkspace
```

The factory workspace a thread works in; `follow_up` is what the backend does next by itself.

**`Usage`** · `src/frontend/lib/domain/types.ts:8-12` · type · ×8 files · ×20 uses

```ts
export type Usage
```

`Usage` and `Message` are type aliases, not interfaces: only those fit the schema's loose dicts of a saved chat

**`isArchitecturePath`** · `src/frontend/lib/domain/architecturePaths.ts:4` · constant · ×8 files · ×11 uses

```ts
export const isArchitecturePath
```

**`ContextBreakdown`** · `src/frontend/lib/domain/threads.ts:56` · type · ×7 files · ×14 uses

```ts
export type ContextBreakdown
```

Where the thread's context tokens go; `estimated` parts are not measured.

**`EdgeStyle`** · `src/frontend/lib/domain/edgeRouting.ts:10` · type · ×7 files · ×9 uses

```ts
export type EdgeStyle
```

How connections are drawn: a preference of the window or canvas hosting the graph.

**`Json`** · `src/frontend/lib/domain/threads.ts:27` · type · ×7 files · ×16 uses

```ts
export type Json
```

**`RootDiffFiles`** · `src/frontend/lib/domain/files.ts:55` · type · ×7 files · ×10 uses

```ts
export type RootDiffFiles
```

The changed files of a working tree; a file's line counts are null without a text diff.

**`architectureSlug`** · `src/frontend/lib/domain/architecturePaths.ts:5` · constant · ×7 files · ×7 uses

```ts
export const architectureSlug
```

**`formatTokens`** · `src/frontend/lib/domain/factory.ts:244-249` · function · ×7 files · ×15 uses

```ts
export function formatTokens(count: MaybeKnown): string
```

`950`, `48.2k`, `3.1M`.

**`workbenchKindOf`** · `src/frontend/lib/domain/workbench.ts:10-15` · function · ×7 files · ×10 uses

```ts
export function workbenchKindOf(path: string): WorkbenchKind | null
```

**`ChatRequest`** · `src/frontend/lib/domain/types.ts:156-158` · type · ×6 files · ×13 uses

```ts
export type ChatRequest
```

The request of `POST /api/chat`. The server ignores tools it does not offer; no `tools` means a tool-free completion.

**`CheckpointId`** · `src/frontend/lib/domain/threads.ts:23` · type · ×6 files · ×6 uses

```ts
export type CheckpointId
```

**`DiffStart`** · `src/frontend/lib/domain/files.ts:10` · type · ×6 files · ×7 uses

```ts
export type DiffStart
```

What a branch's diff starts from: its target branch, or the commit its task or workspace started on.

**`FileTreeNode`** · `src/frontend/lib/domain/files.ts:13` · type · ×6 files · ×20 uses

```ts
export type FileTreeNode
```

A file-root node; a root node's `mount` is the registered mount, its `path` differs when one of its worktrees is shown.

**`Rect`** · `src/frontend/lib/domain/edgeBend.ts:6-9` · interface · ×6 files · ×15 uses

```ts
export interface Rect extends Point
```

**`Rect`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×6 files · ×15 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](domain/edgeBend.ts.md#interface-Rect)

**`ThreadImage`** · `src/frontend/lib/domain/threads.ts:121-126` · interface · ×6 files · ×10 uses

```ts
export interface ThreadImage
```

An image a transcript item shows, `url` under `/api/threads`.

**`ToolCallRecord`** · `src/frontend/lib/domain/types.ts:108-120` · interface · ×6 files · ×17 uses

```ts
export interface ToolCallRecord
```

A tool call the model made mid-answer. It belongs to that assistant message and is no pair of its own.

**`architectureSource`** · `src/frontend/lib/domain/architecturePaths.ts:7` · constant · ×6 files · ×6 uses

```ts
export const architectureSource
```

`graph/<slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace.

**`attachmentTraits`** · `src/frontend/lib/domain/canvasAttachments.ts:18-24` · constant · ×6 files · ×6 uses

```ts
export const attachmentTraits: Record<AttachmentKind, AttachmentTraits>
```

**`fileContentOf`** · `src/frontend/lib/domain/fileContent.ts:52-59` · function · ×6 files · ×6 uses

```ts
export function fileContentOf(path: string, text: string): FileContent
```

**`parseFactoryAnswer`** · `src/frontend/lib/domain/factoryAnswers.ts:933-938` · function · ×6 files · ×6 uses

```ts
export function parseFactoryAnswer<A extends FactoryAnswerAction>(action: A, value: unknown, waveListParts?: readonly WavesListPart[]): ParsedAnswer<FactoryAnswers[A]>
```

Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a `waves.list` call named.

**`parseHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:4-10` · function · ×6 files · ×8 uses

```ts
export function parseHistoryFile(historyFile: string): { slug: string | null; filename: string }
```

A bare filename has no slug.

**`ArchitectureOperation`** · `src/frontend/lib/domain/architecture.ts:100-121` · type · ×5 files · ×7 uses

```ts
export type ArchitectureOperation
```

**`ArchitectureWorkspace`** · `src/frontend/lib/domain/architecture.ts:95-98` · type · ×5 files · ×13 uses

```ts
export type ArchitectureWorkspace
```

`created`: per operation, the element id or new file path it created.

**`Ask`** · `src/frontend/lib/domain/decisions.ts:7` · type · ×5 files · ×12 uses

```ts
export type Ask
```

A structured ask; `answer` and `delivery` are null while it is open.

**`BrainstormSpecification`** · `src/frontend/lib/domain/brainstorm.ts:50` · type · ×5 files · ×9 uses

```ts
export type BrainstormSpecification
```

**`CanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:58` · type · ×5 files · ×9 uses

```ts
export type CanvasAttachment
```

A live window on a file or nested canvas, not part of the export.

**`CanvasFrame`** · `src/frontend/lib/domain/canvasDocument.ts:16-23` · interface · ×5 files · ×5 uses

```ts
export interface CanvasFrame
```

A page or image that is part of the artwork and so of the export.

**`FactoryBoardWave`** · `src/frontend/lib/domain/factory.ts:184` · type · ×5 files · ×16 uses

```ts
export type FactoryBoardWave
```

A wave row with the fields an older factory's row lacks.

**`ModelProvider`** · `src/frontend/lib/domain/types.ts:167` · type · ×5 files · ×16 uses

```ts
export type ModelProvider
```

**`NestedToolCall`** · `src/frontend/lib/domain/threads.ts:155-163` · interface · ×5 files · ×7 uses

```ts
export interface NestedToolCall
```

A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept.

**`PendingMessage`** · `src/frontend/lib/domain/threads.ts:53` · type · ×5 files · ×8 uses

```ts
export type PendingMessage
```

A message to a running thread that the agent has not read yet.

**`SendMode`** · `src/frontend/lib/domain/threads.ts:255` · type · ×5 files · ×4 uses

```ts
export type SendMode
```

`prompt` starts a turn, `steer` goes into the running one, `followUp` waits for it to end.

**`ThreadWorkspaceState`** · `src/frontend/lib/domain/threads.ts:261` · type · ×5 files · ×14 uses

```ts
export type ThreadWorkspaceState
```

A thread's factory workspace, null when it has none, and its preview.

**`TopicNode`** · `src/frontend/lib/domain/memory.ts:7` · type · ×5 files · ×15 uses

```ts
export type TopicNode
```

A topic in the tree: `path` is slash-separated from the top (`coding/python`), `descriptor` its one-line description.

**`UiPart`** · `src/frontend/lib/domain/threads.ts:219` · type · ×5 files · ×13 uses

```ts
export type UiPart
```

Tool output for people, which the agent never reads; `at` is an ISO time.

**`isTurnInProgress`** · `src/frontend/lib/domain/threads.ts:118` · constant · ×5 files · ×6 uses

```ts
export const isTurnInProgress
```

A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up.

**`modelRefFor`** · `src/frontend/lib/domain/threads.ts:308-311` · function · ×5 files · ×7 uses

```ts
export function modelRefFor(harness: Harness, model: Model, thinking: string | null): ModelRef
```

`model` of `harness` at the level nearest to `thinking` (medium when null) it offers, null for a model without reasoning.

**`selectableHarnesses`** · `src/frontend/lib/domain/threads.ts:327-329` · function · ×5 files · ×6 uses

```ts
export function selectableHarnesses(harnesses: Harness[]): Harness[]
```

The harnesses a thread may start on or switch to: available, with models, and without a system prompt or tools of their own.

**`AgentChoice`** · `src/frontend/lib/domain/threads.ts:92` · type · ×4 files · ×9 uses

```ts
export type AgentChoice
```

An agent a new thread can start with; `source` may hold values this client does not know.

**`Brainstorm`** · `src/frontend/lib/domain/brainstorm.ts:62-69` · type · ×4 files · ×18 uses

```ts
export type Brainstorm
```

The `brainstorm.get` answer, also part of `waves.list`.

**`BrainstormItem`** · `src/frontend/lib/domain/brainstorm.ts:42-45` · type · ×4 files · ×7 uses

```ts
export type BrainstormItem<R extends BrainstormRecordName>
```

An item of record `R`. Record fields are optional: an item written before a field existed lacks it.

**`BranchChanges`** · `src/frontend/lib/domain/files.ts:52` · type · ×4 files · ×5 uses

```ts
export type BranchChanges
```

A branch's changes against its `DiffStart`.

**`BranchMeta`** · `src/frontend/lib/domain/histories.ts:10` · type · ×4 files · ×8 uses

```ts
export type BranchMeta
```

Empty for a chat that cannot be read; `qa_count` is null when its messages are malformed.

**`Checkpoint`** · `src/frontend/lib/domain/threads.ts:71` · type · ×4 files · ×8 uses

```ts
export type Checkpoint
```

The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one.

**`DiffStatus`** · `src/frontend/lib/domain/files.ts:49` · type · ×4 files · ×8 uses

```ts
export type DiffStatus
```

**`FALLBACK_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:9` · constant · ×4 files · ×5 uses

```ts
export const FALLBACK_ASPECT
```

Height / width of an image or PDF until its real aspect is measured.

**`FactoryTimelineEntry`** · `src/frontend/lib/domain/factory.ts:144-146` · type · ×4 files · ×10 uses

```ts
export type FactoryTimelineEntry
```

**`FactoryUsage`** · `src/frontend/lib/domain/factory.ts:96` · type · ×4 files · ×8 uses

```ts
export type FactoryUsage
```

`input` is uncached input tokens; `cost` is dollars rounded to cents.

**`FactoryWaveDetail`** · `src/frontend/lib/domain/factory.ts:191-196` · interface · ×4 files · ×6 uses

```ts
export interface FactoryWaveDetail extends Omit<FactoryWave, "tasks">
```

`waves.get` answers `{ wave: FactoryWaveDetail }`.

**`FactoryWaveRow`** · `src/frontend/lib/domain/factory.ts:182` · type · ×4 files · ×9 uses

```ts
export type FactoryWaveRow
```

A row of part `waveRows` of `waves.list`.

**`ModelDefaults`** · `src/frontend/lib/domain/types.ts:165` · type · ×4 files · ×11 uses

```ts
export type ModelDefaults
```

**`OpenSecretRequest`** · `src/frontend/lib/domain/threads.ts:297` · type · ×4 files · ×5 uses

```ts
export type OpenSecretRequest
```

A secret an agent asked for, open until the user answers or declines it.

**`PI_HARNESS`** · `src/frontend/lib/domain/threads.ts:314` · constant · ×4 files · ×8 uses

```ts
export const PI_HARNESS
```

The id of Pi as gigachad runs it, loading only what the thread's role lists.

**`RootFile`** · `src/frontend/lib/domain/files.ts:7` · type · ×4 files · ×8 uses

```ts
export type RootFile
```

**`RouteCard`** · `src/frontend/lib/domain/edgeRouting.ts:14-19` · interface · ×4 files · ×14 uses

```ts
export interface RouteCard extends Rect
```

**`TASK_STATE_LABELS`** · `src/frontend/lib/domain/factory.ts:75-86` · constant · ×4 files · ×5 uses

```ts
export const TASK_STATE_LABELS: Record<FactoryShownState, string>
```

**`TexProject`** · `src/frontend/lib/domain/latex.ts:19` · type · ×4 files · ×6 uses

```ts
export type TexProject
```

The LaTeX project a file belongs to.

- `root` is the `.tex` that builds, null when none was found; `folder` holds it
- `candidates` are the root `.tex` files to choose from when `root` is null (empty for non-`.tex` files)

**`ThreadCommand`** · `src/frontend/lib/domain/threads.ts:240` · type · ×4 files · ×6 uses

```ts
export type ThreadCommand
```

A command of the harness or its extensions, such as Pi's `/compact`; `description` is empty when it has none.

**`ThreadUsage`** · `src/frontend/lib/domain/threads.ts:74` · type · ×4 files · ×8 uses

```ts
export type ThreadUsage
```

The thread's token and cost sums; `costUsd` is null when the harness reports none.

**`ToolStatusLine`** · `src/frontend/lib/domain/threads.ts:59` · type · ×4 files · ×7 uses

```ts
export type ToolStatusLine
```

A status line a tool server set on a thread.

**`TurnId`** · `src/frontend/lib/domain/threads.ts:22` · type · ×4 files · ×11 uses

```ts
export type TurnId
```

**`canvasEntityId`** · `src/frontend/lib/domain/canvasDocument.ts:150-152` · function · ×4 files · ×6 uses

```ts
export function canvasEntityId(): string
```

**`centre`** · `src/frontend/lib/domain/edgeBend.ts:11` · constant · ×4 files · ×4 uses

```ts
export const centre
```

**`centre`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](domain/edgeBend.ts.md#interface-centre)

**`opensInWorkbench`** · `src/frontend/lib/domain/workbench.ts:18-20` · function · ×4 files · ×5 uses

```ts
export function opensInWorkbench(path: string): boolean
```

Takes a storage key or disk path. Notes (`note/<name>`) stay in the document editor.

**`parseCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:226-236` · function · ×4 files · ×4 uses

```ts
export function parseCanvasDoc(text: string): CanvasDocument
```

Reads a saved canvas, upgrading a legacy one; blank text is a new, empty one. Throws for anything else that is no version 1 canvas.

**`waveStageLabel`** · `src/frontend/lib/domain/factory.ts:222-225` · function · ×4 files · ×4 uses

```ts
export function waveStageLabel(wave: Pick<FactoryWave, "stage" | "reason" | "interrupted">): string
```

A wave's stage in words: "interrupted" replaces it, a blocked wave's reason follows it.

**`A4_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:7` · constant · ×3 files · ×3 uses

```ts
export const A4_ASPECT
```

**`ArchitectureView`** · `src/frontend/lib/domain/architecture.ts:41-54` · interface · ×3 files · ×5 uses

```ts
export interface ArchitectureView
```

**`ArchitectureViewNode`** · `src/frontend/lib/domain/architecture.ts:17-28` · interface · ×3 files · ×3 uses

```ts
export interface ArchitectureViewNode
```

**`AskAnswerChoice`** · `src/frontend/lib/domain/decisions.ts:10` · type · ×3 files · ×4 uses

```ts
export type AskAnswerChoice
```

Exactly one: an option's index, or the owner's own non-empty text (the backend refuses anything else).

**`BrainstormDecision`** · `src/frontend/lib/domain/brainstorm.ts:48` · type · ×3 files · ×12 uses

```ts
export type BrainstormDecision
```

**`BrainstormGraphNode`** · `src/frontend/lib/domain/brainstorm.ts:59` · type · ×3 files · ×51 uses

```ts
export type BrainstormGraphNode
```

**`BrainstormPoint`** · `src/frontend/lib/domain/brainstorm.ts:51` · type · ×3 files · ×12 uses

```ts
export type BrainstormPoint
```

**`CanvasMutation`** · `src/frontend/lib/domain/canvasDocument.ts:108-114` · interface · ×3 files · ×8 uses

```ts
export interface CanvasMutation
```

One canvas change: upsert sets `value` on entity `id`, delete omits it.

**`Capability`** · `src/frontend/lib/domain/threads.ts:28` · type · ×3 files · ×4 uses

```ts
export type Capability
```

**`ContextUsage`** · `src/frontend/lib/domain/threads.ts:42` · type · ×3 files · ×4 uses

```ts
export type ContextUsage
```

**`EditResult`** · `src/frontend/lib/domain/memory.ts:24` · type · ×3 files · ×3 uses

```ts
export type EditResult
```

Outcome of one edit, in batch order; `id` is the new fact's id of an add.

**`EngineEvent`** · `src/frontend/lib/domain/threads.ts:45` · type · ×3 files · ×5 uses

```ts
export type EngineEvent
```

**`FactoryAgentRow`** · `src/frontend/lib/domain/factory.ts:173` · type · ×3 files · ×6 uses

```ts
export type FactoryAgentRow
```

A row of the agents table; `agent` is null before a launch is recorded.

**`FactoryAnswers`** · `src/frontend/lib/domain/factoryAnswers.ts:19-23` · interface · ×3 files · ×3 uses

```ts
export interface FactoryAnswers
```

**`FactoryTaskDetail`** · `src/frontend/lib/domain/factory.ts:100` · type · ×3 files · ×5 uses

```ts
export type FactoryTaskDetail
```

**`KernelSpecs`** · `src/frontend/lib/domain/jupyter.ts:10` · type · ×3 files · ×6 uses

```ts
export type KernelSpecs
```

`default`: the spec a notebook opens with when it names none.

**`NoticeAction`** · `src/frontend/lib/domain/threads.ts:33` · type · ×3 files · ×2 uses

```ts
export type NoticeAction
```

**`PLOT_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:378` · constant · ×3 files · ×3 uses

```ts
export const PLOT_UI_PART_TOOL
```

**`PiCatalog`** · `src/frontend/lib/domain/types.ts:169` · type · ×3 files · ×8 uses

```ts
export type PiCatalog
```

**`PiView`** · `src/frontend/lib/domain/types.ts:181-184` · type · ×3 files · ×4 uses

```ts
export type PiView
```

What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null
until its first message creates one.

**`ProviderUsageReport`** · `src/frontend/lib/domain/types.ts:173` · type · ×3 files · ×7 uses

```ts
export type ProviderUsageReport
```

**`RIGHTWARD_ROUTING`** · `src/frontend/lib/domain/edgeRouting.ts:42` · constant · ×3 files · ×3 uses

```ts
export const RIGHTWARD_ROUTING: RoutingStyle
```

For a left-to-right diagram with narrow gaps between its columns.

**`SEVERITIES`** · `src/frontend/lib/domain/severities.ts:4` · constant · ×3 files · ×4 uses

```ts
export const SEVERITIES
```

Most severe first.

**`SKILL_CALL`** · `src/frontend/lib/domain/threads.ts:243` · constant · ×3 files · ×3 uses

```ts
export const SKILL_CALL
```

Matches a text that opens with `$<name>`, whether or not a skill has that name.

**`ScheduledTask`** · `src/frontend/lib/domain/schedules.ts:6` · type · ×3 files · ×22 uses

```ts
export type ScheduledTask
```

**`Severity`** · `src/frontend/lib/domain/severities.ts:6` · type · ×3 files · ×3 uses

```ts
export type Severity
```

**`ShortenedOutput`** · `src/frontend/lib/domain/threads.ts:129-133` · interface · ×3 files · ×3 uses

```ts
export interface ShortenedOutput
```

Where the whole of a shortened tool output is read (`fetchToolOutput`), and how long it is.

**`SkillSummary`** · `src/frontend/lib/domain/threads.ts:252` · type · ×3 files · ×2 uses

```ts
export type SkillSummary
```

A skill of the user's library, called as `$<name>`.

**`StoredImage`** · `src/frontend/lib/domain/latex.ts:36` · type · ×3 files · ×10 uses

```ts
export type StoredImage
```

A picture stored next to a document.
- `path` is absolute, `placeholder_path` its image folder and file name
- `reference` is the line to insert into the document
- `changed` are the absolute paths of other files that were rewritten for it

**`ThreadContextFold`** · `src/frontend/lib/domain/threads.ts:174-185` · type · ×3 files · ×2 uses

```ts
export type ThreadContextFold
```

A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first.

**`ThreadDefaults`** · `src/frontend/lib/domain/threads.ts:83` · type · ×3 files · ×3 uses

```ts
export type ThreadDefaults
```

What a new thread starts on without a model pick; `modelPlace` is the place whose settings chose the model.

**`ThreadSearchResult`** · `src/frontend/lib/domain/threads.ts:237` · type · ×3 files · ×2 uses

```ts
export type ThreadSearchResult
```

The hits of a search in one thread; a hit's `itemId` is null when the engine names no item.

**`ThreadStatus`** · `src/frontend/lib/domain/threads.ts:115` · type · ×3 files · ×7 uses

```ts
export type ThreadStatus
```

`waiting`: a dialog or secret request is open.

**`TopicEdit`** · `src/frontend/lib/domain/memory.ts:16-21` · type · ×3 files · ×3 uses

```ts
export type TopicEdit
```

One edit of a batch; `expect` on update is the text last seen, a different stored text fails with `conflict`.

**`TranscriptItem`** · `src/frontend/lib/domain/threads.ts:39-41` · type · ×3 files · ×14 uses

```ts
export type TranscriptItem
```

The engine's item as the backend sends it: a long tool output shortened, then `outputChars` tells how long it is.

**`ViewportSize`** · `src/frontend/lib/domain/viewport.ts:4-7` · interface · ×3 files · ×6 uses

```ts
export interface ViewportSize
```

**`WorkspacePreview`** · `src/frontend/lib/domain/threads.ts:267` · type · ×3 files · ×6 uses

```ts
export type WorkspacePreview
```

A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the whole window.

**`compactStateLabel`** · `src/frontend/lib/domain/factory.ts:91-93` · function · ×3 files · ×4 uses

```ts
export function compactStateLabel(state: string): string
```

A task state's words in lower case for compact views; text that names no task state stays as it is.

**`emptyCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:146-148` · function · ×3 files · ×3 uses

```ts
export function emptyCanvasDoc(): CanvasDocument
```

**`mountOf`** · `src/frontend/lib/domain/files.ts:15` · constant · ×3 files · ×8 uses

```ts
export const mountOf
```

**`pairMessages`** · `src/frontend/lib/domain/pairs.ts:15-22` · function · ×3 files · ×4 uses

```ts
export function pairMessages(messages: Message[]): Pair[]
```

A missing assistant reply is padded with an empty one.

**`piCustomText`** · `src/frontend/lib/domain/threads.ts:537-541` · function · ×3 files · ×3 uses

```ts
export function piCustomText(content: unknown): string
```

The text of a Pi custom message's `content`: a string, or the text blocks of a block list.

**`withReadSeverities`** · `src/frontend/lib/domain/severities.ts:21-23` · function · ×3 files · ×3 uses

```ts
export function withReadSeverities<Finding extends { severity: Severity }>(findings: readonly Finding[]): Finding[]
```

The findings of an answer, which an older factory release may have sent, under today's names; an unknown name stays as it is.

**`A4_WIDTH`** · `src/frontend/lib/domain/canvasDocument.ts:6` · constant · ×2 files · ×2 uses

```ts
export const A4_WIDTH
```

**`AgentIssue`** · `src/frontend/lib/domain/threads.ts:89` · type · ×2 files · ×2 uses

```ts
export type AgentIssue
```

Why an agent does not work as described; `text` is ready to show. It never blocks a start.

**`ArchitectureElement`** · `src/frontend/lib/domain/architecture.ts:6-15` · interface · ×2 files · ×3 uses

```ts
export interface ArchitectureElement
```

**`AttachmentPatch`** · `src/frontend/lib/domain/canvasDocument.ts:61` · type · ×2 files · ×3 uses

```ts
export type AttachmentPatch
```

**`BrainstormFields`** · `src/frontend/lib/domain/brainstorm.ts:22-40` · interface · ×2 files · ×3 uses

```ts
export interface BrainstormFields extends Record<BrainstormRecordName, object>
```

The fields per record the frontend reads. `from` holds the ids of parent items; only links between specifications order plans.

- decision: answers the questions its `from` names
- plan: `factory_plans` is non-empty once the plan started
- specification: an empty `repo` is the brainstorm's repo; what it waits for is in `Brainstorm.work`

**`BrainstormGraphTokens`** · `src/frontend/lib/domain/brainstorm.ts:58` · type · ×2 files · ×2 uses

```ts
export type BrainstormGraphTokens
```

`cacheRead` and `cacheWrite` are absent, so unknown, from an older factory.

**`BrainstormIdea`** · `src/frontend/lib/domain/brainstorm.ts:46` · type · ×2 files · ×4 uses

```ts
export type BrainstormIdea
```

**`CANVAS_COLLECTIONS`** · `src/frontend/lib/domain/canvasDocument.ts:87` · constant · ×2 files · ×2 uses

```ts
export const CANVAS_COLLECTIONS
```

The document's entity arrays, in the order mutations are derived in.

**`CODING_AGENT_NAME`** · `src/frontend/lib/domain/threads.ts:101` · constant · ×2 files · ×4 uses

```ts
export const CODING_AGENT_NAME
```

The name clients show where no agent was chosen.

**`CanvasAcceptedBatch`** · `src/frontend/lib/domain/canvasDocument.ts:116-120` · interface · ×2 files · ×6 uses

```ts
export interface CanvasAcceptedBatch
```

**`CanvasText`** · `src/frontend/lib/domain/canvasDocument.ts:64-73` · interface · ×2 files · ×3 uses

```ts
export interface CanvasText
```

A note in a resizable box, part of the export.

**`ConfigForm`** · `src/frontend/lib/domain/factory.ts:63` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](factory-answers/answers.ts.md#interface-ConfigForm)

**`Cursor`** · `src/frontend/lib/domain/threads.ts:25` · type · ×2 files · ×1 uses

```ts
export type Cursor
```

Opaque resume point of an event stream: subscribing with it replays every event after it.

**`DecidedEntry`** · `src/frontend/lib/domain/decisions.ts:15` · type · ×2 files · ×8 uses

```ts
export type DecidedEntry
```

A decision taken without the owner; `id` is `recorded:<uuid>` or `factory:<key>`.

**`DialogRequest`** · `src/frontend/lib/domain/threads.ts:43` · type · ×2 files · ×2 uses

```ts
export type DialogRequest
```

**`DirectoryListing`** · `src/frontend/lib/domain/files.ts:42` · type · ×2 files · ×2 uses

```ts
export type DirectoryListing
```

Subdirectories of `path` on the backend host; `parent` is null at the filesystem root.

**`EdgeAttachment`** · `src/frontend/lib/domain/edgeRouting.ts:213-216` · interface · ×2 files · ×4 uses

```ts
export interface EdgeAttachment
```

**`EditableRecordKind`** · `src/frontend/lib/domain/brainstorm.ts:13` · type · ×2 files · ×4 uses

```ts
export type EditableRecordKind
```

The records a card edits; plan notes are only shown.

**`FactoryInsights`** · `src/frontend/lib/domain/factoryAnswers.ts:18` · type · ×2 files · ×6 uses

```ts
export type FactoryInsights
```

The `insights` answer; `standstills` is absent from an older factory, which the published type does not say.

**`FactoryNotice`** · `src/frontend/lib/domain/factoryNotices.ts:12-23` · interface · ×2 files · ×6 uses

```ts
export interface FactoryNotice
```

**`FactoryPreview`** · `src/frontend/lib/domain/factory.ts:127` · type · ×2 files · ×4 uses

```ts
export type FactoryPreview
```

**`FactoryRoundTrigger`** · `src/frontend/lib/domain/factory.ts:130` · type · ×2 files · ×2 uses

```ts
export type FactoryRoundTrigger
```

What opened a round; `hooks` only in rounds an older factory stored.

**`FactoryScout`** · `src/frontend/lib/domain/factory.ts:174` · type · ×2 files · ×2 uses

```ts
export type FactoryScout
```

**`FactoryTier`** · `src/frontend/lib/domain/factory.ts:37` · type · ×2 files · ×2 uses

```ts
export type FactoryTier
```

**`FactoryTimelineData`** · `src/frontend/lib/domain/factory.ts:136-140` · type · ×2 files · ×5 uses

```ts
export type FactoryTimelineData
```

**`FactoryWave`** · `src/frontend/lib/domain/factory.ts:161` · type · ×2 files · ×2 uses

```ts
export type FactoryWave
```

Tasks on one branch, reviewed and merged as a whole.

**`FactoryWaveReview`** · `src/frontend/lib/domain/factory.ts:159` · type · ×2 files · ×4 uses

```ts
export type FactoryWaveReview
```

A review of a wave's whole diff.

**`FormChange`** · `src/frontend/lib/domain/factory.ts:63` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](factory-answers/answers.ts.md#interface-FormChange)

**`INHERITED_MODEL`** · `src/frontend/lib/domain/threads.ts:317` · constant · ×2 files · ×2 uses

```ts
export const INHERITED_MODEL
```

The model id a harness lists for its own pick, which names no model.

**`ImageRef`** · `src/frontend/lib/domain/threads.ts:30` · type · ×2 files · ×2 uses

```ts
export type ImageRef
```

**`KernelSpecInfo`** · `src/frontend/lib/domain/jupyter.ts:7` · type · ×2 files · ×2 uses

```ts
export type KernelSpecInfo
```

A kernel environment offered for a notebook; `needs_ipykernel`: starting a kernel in it installs ipykernel first.

**`LatexBuild`** · `src/frontend/lib/domain/latex.ts:11` · type · ×2 files · ×2 uses

```ts
export type LatexBuild
```

`pdf_path`: the newest PDF on disk, from an earlier build when this one failed, null when none exists.

**`LatexIssue`** · `src/frontend/lib/domain/latex.ts:8` · type · ×2 files · ×2 uses

```ts
export type LatexIssue
```

A TeX error: `file` (absolute) and `line` are null when the log names none.

**`LatexTemplates`** · `src/frontend/lib/domain/latex.ts:45` · type · ×2 files · ×3 uses

```ts
export type LatexTemplates
```

The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty.

**`MEMORY_TOOL_NAMES`** · `src/frontend/lib/domain/memoryTool.ts:5` · constant · ×2 files · ×2 uses

```ts
export const MEMORY_TOOL_NAMES
```

**`Model`** · `src/frontend/lib/domain/threads.ts:47` · type · ×2 files · ×1 uses

```ts
export type Model
```

**`NestedCallState`** · `src/frontend/lib/domain/threads.ts:512` · type · ×2 files · ×3 uses

```ts
export type NestedCallState
```

**`NestedCanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:40-44` · type · ×2 files · ×3 uses

```ts
export type NestedCanvasAttachment
```

**`NoticeLevel`** · `src/frontend/lib/domain/threads.ts:32` · type · ×2 files · ×1 uses

```ts
export type NoticeLevel
```

**`PREVIEW_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:377` · constant · ×2 files · ×3 uses

```ts
export const PREVIEW_UI_PART_TOOL
```

**`Pair`** · `src/frontend/lib/domain/pairs.ts:5-12` · interface · ×2 files · ×5 uses

```ts
export interface Pair
```

One question and its answer. Messages alternate user, assistant, so a pair starts at an even message index.

**`ProjectData`** · `src/frontend/lib/domain/projects.ts:21` · type · ×2 files · ×8 uses

```ts
export type ProjectData
```

**`PromptMeta`** · `src/frontend/lib/domain/types.ts:175` · type · ×2 files · ×2 uses

```ts
export type PromptMeta
```

**`Routes`** · `src/frontend/lib/domain/edgeRouting.ts:51` · type · ×2 files · ×6 uses

```ts
export type Routes
```

Routes by connection id; a connection that cannot be routed is missing.

**`SHELL_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:349` · constant · ×2 files · ×2 uses

```ts
export const SHELL_UI_PART_TOOL
```

The tool name of the part a `!` or `!!` run of a thread records.

**`ShownField`** · `src/frontend/lib/domain/factory.ts:63` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](factory-answers/answers.ts.md#interface-ShownField)

**`TaskDefinition`** · `src/frontend/lib/domain/schedules.ts:7` · type · ×2 files · ×3 uses

```ts
export type TaskDefinition
```

**`TaskRun`** · `src/frontend/lib/domain/schedules.ts:8` · type · ×2 files · ×3 uses

```ts
export type TaskRun
```

**`ThreadBranches`** · `src/frontend/lib/domain/threads.ts:86` · type · ×2 files · ×3 uses

```ts
export type ThreadBranches
```

The branches a new thread can start from, `current` preselected.

**`ToolNotice`** · `src/frontend/lib/domain/threads.ts:62-68` · interface · ×2 files · ×2 uses

```ts
export interface ToolNotice
```

A tool server's notice; `id` is unique per notice.

**`Topic`** · `src/frontend/lib/domain/memory.ts:13` · type · ×2 files · ×2 uses

```ts
export type Topic
```

A topic with its facts.

**`TopicFact`** · `src/frontend/lib/domain/memory.ts:10` · type · ×2 files · ×2 uses

```ts
export type TopicFact
```

A fact of a topic; `at`, `by` and `why` belong to its last change.

**`UsageGranularity`** · `src/frontend/lib/domain/usageReport.ts:5` · type · ×2 files · ×3 uses

```ts
export type UsageGranularity
```

**`UsageReport`** · `src/frontend/lib/domain/usageReport.ts:9-54` · interface · ×2 files · ×7 uses

```ts
export interface UsageReport
```

**`UsageTimeRange`** · `src/frontend/lib/domain/usageReport.ts:4` · type · ×2 files · ×4 uses

```ts
export type UsageTimeRange
```

**`WIDGET_ERROR_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:407` · constant · ×2 files · ×2 uses

```ts
export const WIDGET_ERROR_UI_PART_TOOL
```

**`WIDGET_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:376` · constant · ×2 files · ×3 uses

```ts
export const WIDGET_UI_PART_TOOL
```

The tool whose parts are widgets: HTML pages the agent shows the user.

**`WorktreeList`** · `src/frontend/lib/domain/files.ts:47` · type · ×2 files · ×2 uses

```ts
export type WorktreeList
```

A mount's worktrees; `is_clone`: the mount holds a `.git` folder, only clones have worktrees.

**`ZoomAnchor`** · `src/frontend/lib/domain/viewport.ts:15` · type · ×2 files · ×2 uses

```ts
export type ZoomAnchor
```

**`applyCanvasMutations`** · `src/frontend/lib/domain/canvasDocument.ts:128-144` · function · ×2 files · ×4 uses

```ts
export function applyCanvasMutations(document: CanvasDocument, mutations: CanvasMutation[]): CanvasDocument
```

Copy of `document` with the upserts and deletes applied in order; unaffected collections stay the same arrays.

**`attachmentName`** · `src/frontend/lib/domain/canvasAttachments.ts:27-30` · function · ×2 files · ×2 uses

```ts
export function attachmentName(attachment: CanvasAttachment, shownName?: string): string
```

Title shown on an attachment window; `shownName` is the display name its project gives the file, if any.

**`bendPoint`** · `src/frontend/lib/domain/edgeBend.ts:26` · constant · ×2 files · ×2 uses

```ts
export const bendPoint
```

Where a connection with this bend passes.

**`bendPoint`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](domain/edgeBend.ts.md#interface-bendPoint)

**`buildHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:12-14` · function · ×2 files · ×2 uses

```ts
export function buildHistoryFile(filename: string, slug: string | null): string
```

**`cameraToOffset`** · `src/frontend/lib/domain/viewport.ts:18-23` · function · ×2 files · ×3 uses

```ts
export function cameraToOffset(camera: InfiniteViewportCamera, viewport: ViewportSize): Point
```

Screen offset of the world origin for a camera centered on `centerX/centerY`.

**`codemodeScriptOf`** · `src/frontend/lib/domain/threads.ts:507-510` · function · ×2 files · ×2 uses

```ts
export function codemodeScriptOf(toolName: string, args: unknown): string | null
```

The script of a codemode call; null for any other call or arguments without a script.

**`defaultArchitectureEntry`** · `src/frontend/lib/domain/architecturePaths.ts:9-10` · constant · ×2 files · ×3 uses

```ts
export const defaultArchitectureEntry
```

The entry a window opens without a file: the first system, else the first entry that has a view.

**`factoryNoticesLabel`** · `src/frontend/lib/domain/factoryNotices.ts:133-136` · function · ×2 files · ×2 uses

```ts
export function factoryNoticesLabel(notices: readonly FactoryNotice[]): string
```

The one line of `notices` closed: a single one's title, else their number and the newest that needs attention, or the newest.

**`factoryNoticesOf`** · `src/frontend/lib/domain/factoryNotices.ts:122-125` · function · ×2 files · ×3 uses

```ts
export function factoryNoticesOf({ source, text }: Pick<InjectedContextItem, "source" | "text">): FactoryNotice[] | null
```

The notices of an injection by the factory's tool server; null for any other injection.

**`filePreviewOf`** · `src/frontend/lib/domain/threads.ts:391-395` · function · ×2 files · ×3 uses

```ts
export function filePreviewOf(content: unknown): ShownFilePreview | null
```

**`firstNamedModel`** · `src/frontend/lib/domain/threads.ts:320-322` · function · ×2 files · ×2 uses

```ts
export function firstNamedModel(harness: Harness): Model | undefined
```

A harness's first model that names a model, else its first.

**`hasWaveSummary`** · `src/frontend/lib/domain/factoryNotices.ts:128-130` · function · ×2 files · ×3 uses

```ts
export function hasWaveSummary(notice: FactoryNotice): boolean
```

Whether the notice's body is a merged wave's summary, written for the user.

**`injectedContextLabel`** · `src/frontend/lib/domain/threads.ts:498-501` · function · ×2 files · ×2 uses

```ts
export function injectedContextLabel(item: InjectedContextItem): string
```

The one line an injected context shows.

**`isFolderNode`** · `src/frontend/lib/domain/files.ts:23` · constant · ×2 files · ×7 uses

```ts
export const isFolderNode
```

Whether a tree node can hold others; a folder that was not listed yet has no `children`.

**`isModelSetByPlace`** · `src/frontend/lib/domain/threads.ts:110-112` · function · ×2 files · ×2 uses

```ts
export function isModelSetByPlace({ modelPlace }: ThreadDefaults): boolean
```

Whether the model is set by a place the user's most recently used model does not override: project, agent or thread.

**`isRejecting`** · `src/frontend/lib/domain/severities.ts:10` · constant · ×2 files · ×2 uses

```ts
export const isRejecting
```

**`nestedCallDepths`** · `src/frontend/lib/domain/threads.ts:520-524` · function · ×2 files · ×2 uses

```ts
export function nestedCallDepths(calls: readonly NestedToolCall[]): Map<string, number>
```

Each nested call's depth below the row's own call: 0 for a call the row's tool made itself.

**`nestedCallState`** · `src/frontend/lib/domain/threads.ts:514-517` · function · ×2 files · ×2 uses

```ts
export function nestedCallState(call: NestedToolCall): NestedCallState
```

**`newestWidgets`** · `src/frontend/lib/domain/threads.ts:438-441` · function · ×2 files · ×2 uses

```ts
export function newestWidgets(parts: readonly UiPart[]): Map<string, ThreadWidget>
```

The newest version of every widget, by id.

**`offsetToCamera`** · `src/frontend/lib/domain/viewport.ts:25-31` · function · ×2 files · ×3 uses

```ts
export function offsetToCamera(offset: Point, scale: number, viewport: ViewportSize): InfiniteViewportCamera
```

**`plotTitleOf`** · `src/frontend/lib/domain/threads.ts:381-383` · function · ×2 files · ×2 uses

```ts
export function plotTitleOf(content: unknown): string | null
```

The name of the plot a part's content shows, null for any other content.

**`polylineMidpoint`** · `src/frontend/lib/domain/edgeRouting.ts:294-306` · function · ×2 files · ×2 uses

```ts
export function polylineMidpoint(points: readonly Point[]): Point
```

The point halfway along a polyline.

**`poolMessageOf`** · `src/frontend/lib/domain/threads.ts:483-495` · function · ×2 files · ×2 uses

```ts
export function poolMessageOf(item: InjectedContextItem): { label: string; markdown: string } | null
```

A message of another agent as people read it: its sender, and its Markdown without the ids; null for any other injection.

**`shellRunOf`** · `src/frontend/lib/domain/threads.ts:363-373` · function · ×2 files · ×2 uses

```ts
export function shellRunOf(content: unknown): ShellRun | null
```

The run a `shell` part's content holds; null for content without a command.

**`shownFiles`** · `src/frontend/lib/domain/threads.ts:444-447` · function · ×2 files · ×2 uses

```ts
export function shownFiles(parts: readonly UiPart[]): ShownFilePreview[]
```

The files the agent showed, each with its newest title.

**`threadAgentName`** · `src/frontend/lib/domain/threads.ts:104-107` · function · ×2 files · ×2 uses

```ts
export function threadAgentName(summary: ThreadSummary): string | null
```

The agent a thread's header names: its agent's stored name, else `Coding`; null where neither is true (a role or an imported thread).

**`threadTurnKey`** · `src/frontend/lib/domain/threads.ts:214-216` · function · ×2 files · ×3 uses

```ts
export function threadTurnKey(firstItem: ThreadItem): string
```

The key of the turn that `firstItem` opens: a turn starts at each user item, or at the transcript's first item.

**`widgetErrorOf`** · `src/frontend/lib/domain/threads.ts:416-420` · function · ×2 files · ×2 uses

```ts
export function widgetErrorOf(content: unknown): ThreadWidgetError | null
```

**`widgetOf`** · `src/frontend/lib/domain/threads.ts:430-435` · function · ×2 files · ×3 uses

```ts
export function widgetOf(content: unknown): ThreadWidget | null
```

The widget version a part's content holds, null for any other content.

**`ArchitectureTreeEntry`** · `src/frontend/lib/domain/architecture.ts:79-85` · interface · ×1 files · ×3 uses

```ts
export interface ArchitectureTreeEntry
```

A listed source file. Its role follows from what it declares: a system one top-level element, a module one element
extending another file's, a view file only views.

**`AttachmentKind`** · `src/frontend/lib/domain/canvasDocument.ts:59` · type · ×1 files · ×2 uses

```ts
export type AttachmentKind
```

**`BRAINSTORM_DIFF_TYPE`** · `src/frontend/lib/domain/brainstorm.ts:85` · constant · ×1 files · ×1 uses

```ts
export const BRAINSTORM_DIFF_TYPE
```

The Pi custom message type of the diff the supervisor received at a turn.

**`BackendConfig`** · `src/frontend/lib/domain/types.ts:171` · type · ×1 files · ×1 uses

```ts
export type BackendConfig
```

**`BrainstormDetails`** · `src/frontend/lib/domain/brainstorm.ts:77` · type · ×1 files · ×2 uses

```ts
export type BrainstormDetails
```

The `brainstorm.details` answer: loads the parts that `settledPlans` names.

**`BrainstormPlan`** · `src/frontend/lib/domain/brainstorm.ts:49` · type · ×1 files · ×4 uses

```ts
export type BrainstormPlan
```

**`BrainstormPlanPart`** · `src/frontend/lib/domain/brainstorm.ts:71-75` · type · ×1 files · ×1 uses

```ts
export type BrainstormPlanPart
```

What hangs under one ended plan.

**`BrainstormQuestion`** · `src/frontend/lib/domain/brainstorm.ts:47` · type · ×1 files · ×1 uses

```ts
export type BrainstormQuestion
```

**`BranchChild`** · `src/frontend/lib/domain/histories.ts:12` · type · ×1 files · ×1 uses

```ts
export type BranchChild
```

**`CANVAS_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:11` · constant · ×1 files · ×2 uses

```ts
export const CANVAS_ASPECT
```

Height / width of a nested canvas window.

**`CODEMODE_TOOL`** · `src/frontend/lib/domain/threads.ts:504` · constant · ×1 files · ×2 uses

```ts
export const CODEMODE_TOOL
```

Pi's tool that runs a JavaScript script, whose tool calls are the call's nested calls.

**`COLLECTION_KIND`** · `src/frontend/lib/domain/canvasDocument.ts:100-105` · constant · ×1 files · ×1 uses

```ts
export const COLLECTION_KIND: Record<CanvasCollection, CanvasEntityKind>
```

**`CORNER_RADIUS`** · `src/frontend/lib/domain/edgeRouting.ts:318` · constant · ×1 files · ×1 uses

```ts
export const CORNER_RADIUS
```

**`CanvasSnapshot`** · `src/frontend/lib/domain/canvasDocument.ts:122-125` · interface · ×1 files · ×2 uses

```ts
export interface CanvasSnapshot
```

**`ChatHistoriesResponse`** · `src/frontend/lib/domain/histories.ts:7` · type · ×1 files · ×1 uses

```ts
export type ChatHistoriesResponse
```

**`ChatHistory`** · `src/frontend/lib/domain/histories.ts:15` · type · ×1 files · ×2 uses

```ts
export type ChatHistory
```

A saved chat as `GET /chat-histories/<file>` returns it, with the revision it was read at.

**`DIFF_RECORDS`** · `src/frontend/lib/domain/brainstorm.ts:90` · constant · ×1 files · ×1 uses

```ts
export const DIFF_RECORDS
```

**`EDITABLE_FIELDS`** · `src/frontend/lib/domain/brainstorm.ts:99-112` · constant · ×1 files · ×3 uses

```ts
export const EDITABLE_FIELDS: EditableFields
```

The title field and text fields a card edits, per record.

**`FACTORY_REPO`** · `src/frontend/lib/domain/factory.ts:18` · constant · ×1 files · ×2 uses

```ts
export const FACTORY_REPO
```

The factory's own repository, whose master `release.promote` promotes.

**`FACTORY_TIERS`** · `src/frontend/lib/domain/factory.ts:41` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_TIERS
```

**`FactoryActionName`** · `src/frontend/lib/domain/factory.ts:13` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/factory-answers/action-names.ts`](factory-answers/action-names.ts.md#interface-FactoryActionName)

**`FactoryConfig`** · `src/frontend/lib/domain/factory.ts:66-68` · interface · ×1 files · ×2 uses

```ts
export interface FactoryConfig
```

`config.get`: whether the repo has a `factory.yaml`.

**`FactoryModelList`** · `src/frontend/lib/domain/factory.ts:30-32` · interface · ×1 files · ×2 uses

```ts
export interface FactoryModelList
```

`models.get` and `models.set`: the `provider/model` ids, the only ones a task may use.

**`FactoryOrchestrator`** · `src/frontend/lib/domain/factory.ts:176` · type · ×1 files · ×1 uses

```ts
export type FactoryOrchestrator
```

A wave's orchestrator; `wave`, its wave's id, is its key.

**`FactoryPlan`** · `src/frontend/lib/domain/factory.ts:198` · type · ×1 files · ×1 uses

```ts
export type FactoryPlan
```

**`FactoryPlanSpecification`** · `src/frontend/lib/domain/factory.ts:200` · type · ×1 files · ×1 uses

```ts
export type FactoryPlanSpecification
```

`cost` is in dollars, `waves` are tags, oldest first.

**`FactoryPlanWave`** · `src/frontend/lib/domain/factory.ts:202` · type · ×1 files · ×3 uses

```ts
export type FactoryPlanWave
```

`cost` is in dollars.

**`FactoryPromotion`** · `src/frontend/lib/domain/factory.ts:20` · type · ×1 files · ×1 uses

```ts
export type FactoryPromotion
```

**`FactoryReleaseStatus`** · `src/frontend/lib/domain/factory.ts:21` · type · ×1 files · ×5 uses

```ts
export type FactoryReleaseStatus
```

**`FactoryRepoAdd`** · `src/frontend/lib/domain/factory.ts:24-27` · interface · ×1 files · ×1 uses

```ts
export interface FactoryRepoAdd
```

`repos.add`: the repo it registered (the primary checkout of the path given) and every registered one.

**`FactoryRepoSettings`** · `src/frontend/lib/domain/factory.ts:55-60` · interface · ×1 files · ×6 uses

```ts
export interface FactoryRepoSettings
```

`settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`.

**`FactoryResolvedSettings`** · `src/frontend/lib/domain/factory.ts:50` · type · ×1 files · ×2 uses

```ts
export type FactoryResolvedSettings
```

A repo's settings over the defaults.

**`FactoryRoles`** · `src/frontend/lib/domain/factory.ts:47` · type · ×1 files · ×2 uses

```ts
export type FactoryRoles
```

The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default.

**`FactoryShownState`** · `src/frontend/lib/domain/factory.ts:73` · type · ×1 files · ×6 uses

```ts
export type FactoryShownState
```

A task's state as shown: `starting` while the factory has none yet.

**`FactoryTaskAction`** · `src/frontend/lib/domain/factory.ts:15` · type · ×1 files · ×1 uses

```ts
export type FactoryTaskAction
```

**`FactoryTaskCommand`** · `src/frontend/lib/domain/factory.ts:119` · type · ×1 files · ×3 uses

```ts
export type FactoryTaskCommand
```

The `tasks.<command>` actions that take the task id alone.

**`FactoryTaskOverrides`** · `src/frontend/lib/domain/factory.ts:107` · type · ×1 files · ×2 uses

```ts
export type FactoryTaskOverrides
```

Settings over the repo's for one new task.

**`FactoryTaskRemoval`** · `src/frontend/lib/domain/factory.ts:122-125` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTaskRemoval
```

`tasks.remove`; `dropped` names the work that `force` discarded.

**`FactoryTaskStart`** · `src/frontend/lib/domain/factory.ts:109-116` · interface · ×1 files · ×3 uses

```ts
export interface FactoryTaskStart
```

**`FactoryTaskState`** · `src/frontend/lib/domain/factory.ts:70` · type · ×1 files · ×1 uses

```ts
export type FactoryTaskState
```

**`FactoryTierModels`** · `src/frontend/lib/domain/factory.ts:44` · type · ×1 files · ×2 uses

```ts
export type FactoryTierModels
```

The model (`provider/model`) of each tier.

**`FactoryTimeline`** · `src/frontend/lib/domain/factory.ts:149-152` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTimeline
```

`tasks.timeline`: the entries after `since`, `next` the cursor for the following read.

**`FactoryWaveList`** · `src/frontend/lib/domain/factory.ts:180` · type · ×1 files · ×2 uses

```ts
export type FactoryWaveList
```

`waves.list`; `brainstorm` is null outside a factory session.

**`FactoryWaveListParts`** · `src/frontend/lib/domain/factory.ts:186` · type · ×1 files · ×4 uses

```ts
export type FactoryWaveListParts
```

`waves.list` read with `parts`: only the parts asked for are there.

**`FactoryWaveMessage`** · `src/frontend/lib/domain/factory.ts:205-208` · interface · ×1 files · ×1 uses

```ts
export interface FactoryWaveMessage
```

`waves.message`; `question` is the orchestrator's question the message answered, null when none was open.

**`FactoryWaveStage`** · `src/frontend/lib/domain/factory.ts:155` · type · ×1 files · ×1 uses

```ts
export type FactoryWaveStage
```

A rejected wave is `blocked` with reason `rejected`.

**`FactoryWaveTask`** · `src/frontend/lib/domain/factory.ts:157` · type · ×1 files · ×1 uses

```ts
export type FactoryWaveTask
```

A declared task of a wave; `taskId` is set once it started, its state is `pending` before.

**`Frequency`** · `src/frontend/lib/domain/schedules.ts:11` · type · ×1 files · ×2 uses

```ts
export type Frequency
```

**`ImportedFrom`** · `src/frontend/lib/domain/threads.ts:234` · type · ×1 files · ×0 uses

```ts
export type ImportedFrom
```

The original session file (absolute `path`); `continuable` false: the thread can only be read.

**`KanbanCard`** · `src/frontend/lib/domain/projects.ts:19` · type · ×1 files · ×4 uses

```ts
export type KanbanCard
```

**`KanbanColumnId`** · `src/frontend/lib/domain/projects.ts:17` · type · ×1 files · ×11 uses

```ts
export type KanbanColumnId
```

**`LatexPrimitive`** · `src/frontend/lib/domain/latex.ts:42` · type · ×1 files · ×4 uses

```ts
export type LatexPrimitive
```

One slide of a template set: `id` is `<group>/<name>`, `text` the frame to insert, `preview` the version of its preview image, null without one.

**`MEMORY_MCP_PREFIX`** · `src/frontend/lib/domain/memoryTool.ts:8` · constant · ×1 files · ×1 uses

```ts
export const MEMORY_MCP_PREFIX
```

How Pi names the memory MCP server's tools: `mcp__<server>__<tool>`.

**`MONTH_DAYS`** · `src/frontend/lib/domain/schedules.ts:38` · constant · ×1 files · ×1 uses

```ts
export const MONTH_DAYS
```

The days every month has: cron skips the months without a 29th, 30th or 31st.

**`MaybeKnown`** · `src/frontend/lib/domain/factory.ts:230` · type · ×1 files · ×1 uses

```ts
export type MaybeKnown
```

**`MemoryOpLine`** · `src/frontend/lib/domain/memoryTool.ts:13-17` · interface · ×1 files · ×1 uses

```ts
export interface MemoryOpLine
```

One op of an `apply_memory_ops` call: `marker` (`+`, `~`, `−`, `write_doc`, `describe`), `ref` the id or path it names.

**`Overrule`** · `src/frontend/lib/domain/decisions.ts:12` · type · ×1 files · ×2 uses

```ts
export type Overrule
```

**`OverruleRequest`** · `src/frontend/lib/domain/decisions.ts:18` · type · ×1 files · ×1 uses

```ts
export type OverruleRequest
```

`decider` as the entry shows it; needed for a `factory:` entry that is not stored yet.

**`ProcessExit`** · `src/frontend/lib/domain/threads.ts:452-459` · interface · ×1 files · ×4 uses

```ts
export interface ProcessExit
```

How a background process ended.

**`ReasoningLevels`** · `src/frontend/lib/domain/types.ts:163` · type · ×1 files · ×1 uses

```ts
export type ReasoningLevels
```

Ordered `reasoning_effort` values the model accepts, `none` = off, empty = can't reason.

**`RouteEnds`** · `src/frontend/lib/domain/edgeRouting.ts:116` · interface · ×1 files · ×1 uses

```ts
export interface RouteEnds
```

Two cards a route joins.

**`RouteInput`** · `src/frontend/lib/domain/edgeRouting.ts:44-48` · interface · ×1 files · ×2 uses

```ts
export interface RouteInput
```

**`RouterName`** · `src/frontend/lib/domain/edgeRouting.ts:54` · type · ×1 files · ×2 uses

```ts
export type RouterName
```

"settled" routes whole diagrams, "quick" the few connections a drag moves, which must not wait behind a whole diagram.

**`RunningKernel`** · `src/frontend/lib/domain/jupyter.ts:13` · type · ×1 files · ×1 uses

```ts
export type RunningKernel
```

The kernel running for one notebook path.

**`SEVERITY_NAMES`** · `src/frontend/lib/domain/severities.ts:8` · constant · ×1 files · ×2 uses

```ts
export const SEVERITY_NAMES: Record<Severity, string>
```

**`SandboxOutputRecord`** · `src/frontend/lib/domain/types.ts:129-134` · interface · ×1 files · ×1 uses

```ts
export interface SandboxOutputRecord
```

**`SandboxToolResultRecord`** · `src/frontend/lib/domain/types.ts:136-141` · interface · ×1 files · ×1 uses

```ts
export interface SandboxToolResultRecord
```

**`ScheduleDraft`** · `src/frontend/lib/domain/schedules.ts:14-28` · interface · ×1 files · ×4 uses

```ts
export interface ScheduleDraft
```

What the form holds; only the fields of its `frequency` count.

**`ShellRun`** · `src/frontend/lib/domain/threads.ts:352-360` · interface · ×1 files · ×2 uses

```ts
export interface ShellRun
```

A finished `!` or `!!` run; `context`: its output is for the agent too, `contextPending` until the next message took it along.

**`Side`** · `src/frontend/lib/domain/edgeRouting.ts:12` · type · ×1 files · ×1 uses

```ts
export type Side
```

**`SynctexClickedSource`** · `src/frontend/lib/domain/latex.ts:25` · type · ×1 files · ×1 uses

```ts
export type SynctexClickedSource
```

The source of a double-clicked spot in the PDF, with the 0-based UTF-8 byte `column` of the clicked character, 0 when unknown.

**`SynctexSource`** · `src/frontend/lib/domain/latex.ts:22` · type · ×1 files · ×1 uses

```ts
export type SynctexSource
```

The source of a spot in the PDF: the file's absolute `path` and the 1-based `line`.

**`SynctexView`** · `src/frontend/lib/domain/latex.ts:28` · type · ×1 files · ×1 uses

```ts
export type SynctexView
```

The PDF spot of a source line: 1-based `page`, `x`, `y` in PDF points from its top-left corner and the line's `words` to find on the page.

**`TERMINAL_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:449` · constant · ×1 files · ×2 uses

```ts
export const TERMINAL_UI_PART_TOOL
```

**`TEXT_DEFAULT_HEIGHT`** · `src/frontend/lib/domain/canvasDocument.ts:13` · constant · ×1 files · ×2 uses

```ts
export const TEXT_DEFAULT_HEIGHT
```

**`TEXT_DEFAULT_WIDTH`** · `src/frontend/lib/domain/canvasDocument.ts:12` · constant · ×1 files · ×3 uses

```ts
export const TEXT_DEFAULT_WIDTH
```

**`TemplateSetInfo`** · `src/frontend/lib/domain/latex.ts:39` · type · ×1 files · ×1 uses

```ts
export type TemplateSetInfo
```

A template set a new presentation can start from, shown as `label`.

**`ThinkingLevel`** · `src/frontend/lib/domain/threads.ts:29` · type · ×1 files · ×0 uses

```ts
export type ThinkingLevel
```

**`ThreadActivity`** · `src/frontend/lib/domain/threads.ts:44` · type · ×1 files · ×1 uses

```ts
export type ThreadActivity
```

**`ThreadClientFrame`** · `src/frontend/lib/domain/threads.ts:269-271` · type · ×1 files · ×1 uses

```ts
export type ThreadClientFrame
```

**`ThreadConfiguration`** · `src/frontend/lib/domain/threads.ts:98` · type · ×1 files · ×1 uses

```ts
export type ThreadConfiguration
```

What a thread was started with and what that means now; `agent` is as at the start, `issues` are today's.

**`ThreadServerFrame`** · `src/frontend/lib/domain/threads.ts:273-294` · type · ×1 files · ×5 uses

```ts
export type ThreadServerFrame
```

**`ToolCallProgress`** · `src/frontend/lib/domain/types.ts:84-87` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallProgress
```

`tool_progress` SSE payload: the updated stages of a running tool.

**`ToolCallResult`** · `src/frontend/lib/domain/types.ts:97-105` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallResult
```

`tool_result` SSE payload; it carries no arguments or status.

**`ToolCallStarted`** · `src/frontend/lib/domain/types.ts:90-94` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallStarted
```

`tool_call` SSE payload: the call the model made, before it runs.

**`ToolResult`** · `src/frontend/lib/domain/threads.ts:135-147` · interface · ×1 files · ×0 uses

```ts
export interface ToolResult
```

**`ToolSource`** · `src/frontend/lib/domain/types.ts:36-40` · interface · ×1 files · ×1 uses

```ts
export interface ToolSource
```

A cited source, without the evidence text that only the model sees.

**`TurnResult`** · `src/frontend/lib/domain/threads.ts:31` · type · ×1 files · ×1 uses

```ts
export type TurnResult
```

**`UsageBreakdownView`** · `src/frontend/lib/domain/usageReport.ts:7` · type · ×1 files · ×1 uses

```ts
export type UsageBreakdownView
```

**`UsageMetricView`** · `src/frontend/lib/domain/usageReport.ts:6` · type · ×1 files · ×1 uses

```ts
export type UsageMetricView
```

**`WireContextFold`** · `src/frontend/lib/domain/threads.ts:36` · type · ×1 files · ×1 uses

```ts
export type WireContextFold
```

A fold of the transcript items `from` to `to`, both included.

**`Worktree`** · `src/frontend/lib/domain/files.ts:44` · type · ×1 files · ×4 uses

```ts
export type Worktree
```

**`ZETTELKASTEN_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:397` · constant · ×1 files · ×1 uses

```ts
export const ZETTELKASTEN_UI_PART_TOOL
```

**`arrowHeadPath`** · `src/frontend/lib/domain/edgeRouting.ts:309-316` · function · ×1 files · ×1 uses

```ts
export function arrowHeadPath(tip: Point, from: Point): string
```

Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side.

**`bendThrough`** · `src/frontend/lib/domain/edgeBend.ts:29` · constant · ×1 files · ×3 uses

```ts
export const bendThrough
```

The bend that makes a connection pass level with `point`.

**`bendThrough`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](domain/edgeBend.ts.md#interface-bendThrough)

**`branchSyncTitle`** · `src/frontend/lib/domain/threads.ts:527-534` · function · ×1 files · ×1 uses

```ts
export function branchSyncTitle(text: string): string
```

One line for the user on the factory's message about changes it merged into the thread's branch.

**`browserTimezone`** · `src/frontend/lib/domain/schedules.ts:42` · constant · ×1 files · ×1 uses

```ts
export const browserTimezone
```

**`choiceOnServedHarness`** · `src/frontend/lib/domain/threads.ts:339-346` · function · ×1 files · ×1 uses

```ts
export function choiceOnServedHarness(choice: ModelRef, harnesses: Harness[]): ModelRef | null
```

A stored model choice as Pi serves it: one on the retired Claude harness becomes Pi's `anthropic/<slug>`, any other is unchanged.
Thinking the Pi model does not offer is dropped; null when Pi lists no such model.

**`dayAndTime`** · `src/frontend/lib/domain/schedules.ts:92-102` · function · ×1 files · ×4 uses

```ts
export function dayAndTime(iso: string, now: number): string
```

`Today 08:00`, `Tomorrow 08:00`, `Mon 08:00` within six days, else `12 May 08:00`, on this browser's clocks.

**`diffEntities`** · `src/frontend/lib/domain/canvasDocument.ts:267-284` · function · ×1 files · ×1 uses

```ts
export function diffEntities<T extends { id: string }>(
  before: readonly T[],
  after: readonly T[],
  same: (a: T, b: T) => boolean = jsonEqual,
): EntityChange<T>[]
```

The entities that differ between two lists, ignoring those `same` calls equal. Changed and new ones come first in
`after` order, deleted ones follow in `before` order.

**`displayName`** · `src/frontend/lib/domain/projects.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function displayName(projects: ProjectDisplayNames[], slug: string | null | undefined, path: string): string | undefined
```

The display name project `slug` gives its file `path`, undefined when it has none.

**`draftOf`** · `src/frontend/lib/domain/schedules.ts:55-73` · function · ×1 files · ×1 uses

```ts
export function draftOf(schedule: Schedule, now: number): ScheduleDraft
```

**`edgeAttachments`** · `src/frontend/lib/domain/edgeRouting.ts:240-273` · function · ×1 files · ×2 uses

```ts
export function edgeAttachments(cards: readonly RouteCard[], edges: ReadonlyArray<Pick<RouteEdge, "id" | "source" | "target">>): Map<string, EdgeAttachment>
```

Unrouted ends for every edge, keyed by edge id: edges sharing a card side get their own point on it. An edge with an
endpoint missing from `cards` is omitted.

**`formatKnown`** · `src/frontend/lib/domain/factory.ts:232-234` · function · ×1 files · ×1 uses

```ts
export function formatKnown(value: MaybeKnown, format: (known: number) => string): string
```

**`historyChanges`** · `src/frontend/lib/domain/canvasDocument.ts:300-307` · function · ×1 files · ×2 uses

```ts
export function historyChanges(before: CanvasDocument, after: CanvasDocument): CanvasHistoryChange[]
```

**`isBrowserTool`** · `src/frontend/lib/domain/threads.ts:152` · constant · ×1 files · ×3 uses

```ts
export const isBrowserTool
```

**`isClearOfCards`** · `src/frontend/lib/domain/edgeRouting.ts:145-154` · function · ×1 files · ×1 uses

```ts
export function isClearOfCards(route: readonly Point[], cards: readonly Rect[]): boolean
```

Whether no segment of a right-angled route runs through a card.

**`isNewFileIn`** · `src/frontend/lib/domain/files.ts:36-39` · function · ×1 files · ×1 uses

```ts
export function isNewFileIn(folders: ListedFolder[], path: string): boolean
```

Whether `path` lies below one of `folders` without being in their listed trees yet: a file created since they were listed.
A file the tree hides on purpose (ignored, build output) counts as new every time.

**`keyPairs`** · `src/frontend/lib/domain/pairs.ts:32-45` · function · ×1 files · ×2 uses

```ts
export function keyPairs(pairs: readonly Pair[], previous?: PairKeys): PairKeys
```

A key per pair that survives the delete of an earlier pair and the replacement of one of its two messages.

**`loadRouter`** · `src/frontend/lib/domain/edgeRouting.ts:70-73` · function · ×1 files · ×1 uses

```ts
export function loadRouter(): Promise<boolean>
```

Starts the settled router ahead of its first request; resolves false if it cannot route.

**`memoryToolView`** · `src/frontend/lib/domain/memoryTool.ts:49-68` · function · ×1 files · ×1 uses

```ts
export function memoryToolView(name: string, args: unknown): MemoryToolView | null
```

The summary and op lines of a memory tool call; null for another tool or arguments that cannot be read.

**`newScheduleDraft`** · `src/frontend/lib/domain/schedules.ts:49-53` · function · ×1 files · ×1 uses

```ts
export function newScheduleDraft(now: number): ScheduleDraft
```

**`omitKey`** · `src/frontend/lib/domain/canvasDocument.ts:177-179` · function · ×1 files · ×1 uses

```ts
export function omitKey<T extends object>(value: T, key: string): T
```

Copy of `value` without `key`; the type stays that of `value` since the key may be a legacy field.

**`orthogonalRoute`** · `src/frontend/lib/domain/edgeRouting.ts:324-344` · function · ×1 files · ×1 uses

```ts
export function orthogonalRoute(from: AttachPoint, to: AttachPoint, bend: number)
```

The unrouted elbow between two attach points: a Z between facing sides, whose middle lane `bend` shifts, else an L.
`axis` is the way that lane slides, null for a route without one.

**`pdfFileNameOf`** · `src/frontend/lib/domain/latex.ts:48-50` · function · ×1 files · ×1 uses

```ts
export function pdfFileNameOf(root: string): string
```

The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`.

**`processExitOf`** · `src/frontend/lib/domain/threads.ts:462-466` · function · ×1 files · ×2 uses

```ts
export function processExitOf(content: unknown): ProcessExit | null
```

The end a `processExit` part's content holds; null for any other content.

**`readSeverity`** · `src/frontend/lib/domain/severities.ts:16-18` · function · ×1 files · ×1 uses

```ts
export function readSeverity(name: unknown): Severity | null
```

The severity a name stands for, an older one included; null for a name that is none.

**`reframeCamera`** · `src/frontend/lib/domain/viewport.ts:61-65` · function · ×1 files · ×1 uses

```ts
export function reframeCamera(offset: Point, scale: number, previous: ViewportSize, next: ViewportSize, factor = 1): { offset: Point, scale: number }
```

Carries a view across a frame resize and a host zoom `factor`, keeping the world point at the frame's center centered.

**`relocatedProjectPath`** · `src/frontend/lib/domain/workbench.ts:40-45` · function · ×1 files · ×1 uses

```ts
export function relocatedProjectPath(path: string, oldSlug: string, newSlug: string): string
```

`path`, a file or a workbench folder of project `oldSlug`, as it is named once the project is `newSlug`; any other path stays.

**`relocatedWorkbenchPath`** · `src/frontend/lib/domain/workbench.ts:26-37` · function · ×1 files · ×1 uses

```ts
export function relocatedWorkbenchPath(path: string, oldSlug: string, newSlug: string): string
```

Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself. Only a path below
`workbench/<kind>/<slug>/` changes, so a root or file merely named like these folders stays.

**`requestRoutes`** · `src/frontend/lib/domain/edgeRouting.ts:61-65` · function · ×1 files · ×1 uses

```ts
export function requestRoutes(name: RouterName, input: RouteInput): Promise<Routes | null>
```

Routes in the background, in the order asked; null when routing is unavailable or failed.

**`restoreHistory`** · `src/frontend/lib/domain/canvasDocument.ts:313-347` · function · ×1 files · ×2 uses

```ts
export function restoreHistory(doc: CanvasDocument, changes: CanvasHistoryChange[], direction: "undo" | "redo"): CanvasDocument
```

Undoes or redoes a recorded delta on the live document. A change whose entity was edited since is skipped; removed
entities return at their recorded index.

**`roundedPath`** · `src/frontend/lib/domain/edgeRouting.ts:276-291` · function · ×1 files · ×2 uses

```ts
export function roundedPath(points: readonly Point[], radius: number): string
```

A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment.

**`scheduleOf`** · `src/frontend/lib/domain/schedules.ts:76-89` · function · ×1 files · ×1 uses

```ts
export function scheduleOf(draft: ScheduleDraft): Schedule | null
```

The schedule a draft stands for, null while a field it needs is empty.

**`serializeCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:238-240` · function · ×1 files · ×1 uses

```ts
export function serializeCanvasDoc(doc: CanvasDocument): string
```

**`sessionSkillText`** · `src/frontend/lib/domain/threads.ts:246-249` · function · ×1 files · ×1 uses

```ts
export function sessionSkillText(text: string, commands: readonly Pick<ThreadCommand, "name">[]): string
```

`text` with a `$<name>` call of a skill only the session itself offers as `/skill:<name>`, how the harness expands it.

**`severityCountLabel`** · `src/frontend/lib/domain/severities.ts:26` · constant · ×1 files · ×1 uses

```ts
export const severityCountLabel
```

How many findings of a severity, e.g. "2 critical".

**`steppedRoute`** · `src/frontend/lib/domain/edgeRouting.ts:188-204` · function · ×1 files · ×1 uses

```ts
export function steppedRoute(source: Rect, target: Rect, cards: readonly Rect[]): Point[]
```

A right-angled route from the right side of `source` to the left side of `target` that steps past the cards in between.

Routes to one target share their last turn and stretch. `cards` are all of the diagram's, `source` and `target` among them.

**`stretchedRoute`** · `src/frontend/lib/domain/edgeRouting.ts:119-142` · function · ×1 files · ×1 uses

```ts
export function stretchedRoute(route: Point[], before: RouteEnds, after: RouteEnds): Point[]
```

A right-angled route after its cards moved: still attached and right-angled, but ignoring cards in the way.

**`withoutToolHeading`** · `src/frontend/lib/domain/fileContent.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function withoutToolHeading(text: string): string
```

A diagram tool's document without its heading, for a view that has no room for it.

**`writtenNoteOf`** · `src/frontend/lib/domain/threads.ts:400-405` · function · ×1 files · ×1 uses

```ts
export function writtenNoteOf(content: unknown): { name: string; title: string; summary: string } | null
```

The zettelkasten note a part's content says was written, null for any other content.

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
