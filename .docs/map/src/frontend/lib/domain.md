# `src/frontend/lib/domain`

The web frontend's shared vocabulary: types of what the backend answers, and the display-free rules all views agree on.

Desktop views, phone views and the API clients all handle the same things: chats, agent threads, canvases, projects, diagrams and the agent factory's background coding tasks. Naming those things and their rules once keeps a saved canvas or a model choice reading the same everywhere. API clients type the backend's answers with these definitions, and views draw from them. Geometry that several views share lies here too, such as the space that canvas content takes and how diagram connections meet their shapes, as does the small helper with which builds, diff reads and factory reads run one at a time, and the rule for what a text file shows (a plot, a diagram, HTML, Markdown, source, or a notebook's cells and outputs turned into Markdown).

Many shapes come from the generated API schema, sometimes narrowed by assertion without a runtime check. Others are taken from the types of the part that produces them, so the type check fails when the frontend no longer fits: agent thread data from the contract of harness-bridge (the library that runs those threads), diagram models and edits from the diagram service, and the factory's tasks, timeline, settings and waves from the factory's published types. The repo map's answers are typed by re-exporting the types in `lib/repo-map`. Some are hand-written copies that no type check compares with their source, among them memory edits, the usage report and a few factory answers such as a wave's detail.

The factory is released separately, so its answers to the supported actions pass through a parser that returns either the typed answer or one readable problem; answers of other actions, such as a single task or wave, are read unchecked. Blank text of a saved canvas is read as a new, empty canvas; text that is no canvas, one of another version, or one of an old unsupported shape is refused with an error, because shown as empty it would be overwritten by the next save. The routing of diagram connections around cards lives here too; it runs in web workers, since a dense diagram takes seconds. Without a worker or its library no routes arrive, and callers draw the geometry that needs neither.

## Boundaries

- Depends only on the frontend's `lib`, the committed factory answer types in `lib/factory-answers`, the types of harness-bridge's contract and of the diagram service (`src/c4/wire.ts`), the code fencing of `@gigachad/chat-ui` and the npm package `libavoid-js`, never on features, components, hooks or contexts
- Any part of the frontend may import from here: the app shell, features, components, contexts, hooks and the data layer
- Of the factory's answer package only the answer parser takes runtime values; the other files import its types only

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
| [`canvasBounds.ts`](domain/canvasBounds.ts.md)           | The space that canvas content takes, in canvas units. |
| [`canvasDocument.ts`](domain/canvasDocument.ts.md)       | The canvas document model: what a canvas contains, how it loads, how changes are applied, compared and undone |
| [`decisions.ts`](domain/decisions.ts.md)                 | Types of the decisions API: decisions taken without the owner, and overruling them. |
| [`diagramGeometry.ts`](domain/diagramGeometry.ts.md)     | Geometry of a canvas diagram: where connections meet their shapes, the lines between them and which shape a point hits. |
| [`edgeBend.ts`](domain/edgeBend.ts.md)                   | Geometry of a diagram connection's bend: where a bend passes between two cards, and which bend reaches a point. |
| [`edgeRouting.ts`](domain/edgeRouting.ts.md)             | Geometry of connection lines in diagrams, and the requests that have them routed around cards in the background |
| [`edgeRoutingWorker.ts`](domain/edgeRoutingWorker.ts.md) | Web worker that routes diagram connections off the page's main thread, answering each routing request. |
| [`factory.ts`](domain/factory.ts.md)                     | Types of everything the agent factory answers, plus the shared figure formats and state words of its views |
| [`factoryAnswers.ts`](domain/factoryAnswers.ts.md)       | Checks the agent factory's answers before views use them, turning an unknown shape into one problem line. |
| [`factoryNotices.ts`](domain/factoryNotices.ts.md)       | Reads the factory's notices out of the text that woke a thread, so people can read them. |
| [`fileContent.ts`](domain/fileContent.ts.md)             | Decides from a text file's path and content what it shows: notebook, plot, diagram, HTML, Markdown or source. |
| [`files.ts`](domain/files.ts.md)                         | Types of browsed folders, worktrees, git and branch changes, and the check whether a file is new since a listing |
| [`histories.ts`](domain/histories.ts.md)                 | Types of saved chats and their branches as the chat history API returns them |
| [`historyFile.ts`](domain/historyFile.ts.md)             | Splits and builds the identifier of a saved chat: its file name, preceded by the project's slug for a project chat |
| [`jupyter.ts`](domain/jupyter.ts.md)                     | Types of the notebook kernel API: the Python environments on offer and the kernel running for a notebook |
| [`latex.ts`](domain/latex.ts.md)                         | Types of the LaTeX API: builds, projects, source-to-PDF jumps, slide templates and pasted images |
| [`libavoidRouting.ts`](domain/libavoidRouting.ts.md)     | Routes diagram connections with libavoid so that they keep clear of the cards they do not join. |
| [`memory.ts`](domain/memory.ts.md)                       | Types of the user memory: topics, the facts stored in them and the edits a person can make |
| [`pairs.ts`](domain/pairs.ts.md)                         | Groups chat messages into question and answer pairs and gives each pair a key that stays stable across edits |
| [`projects.ts`](domain/projects.ts.md)                   | Types of projects, their files and kanban cards, and the lookup of a file's display name within a project |
| [`readOneAtATime.ts`](domain/readOneAtATime.ts.md)       | Runs a read, build or other repeatable job one at a time: calls during a run share the one run that follows it. |
| [`repoMap.ts`](domain/repoMap.ts.md)                     | The shapes of the repo map's answers: a repository's graph, the page of a file or directory and the search index. |
| [`schedules.ts`](domain/schedules.ts.md)                 | Converts between the scheduled task form's choices, such as weekdays at 08:00, and the backend's schedule. |
| [`severities.ts`](domain/severities.ts.md)               | Defines the severities of review findings: their names, their order and which of them reject. |
| [`threads.ts`](domain/threads.ts.md)                     | Types of agent threads and their live events, plus the model and transcript rules that thread views share. |
| [`types.ts`](domain/types.ts.md)                         | Shared types of the chat (messages, attachments, tool calls), the model catalogue and what an agent tab shows |
| [`usageReport.ts`](domain/usageReport.ts.md)             | Types of the usage dashboard's report: cost and tokens by provider, model, day and project |
| [`viewport.ts`](domain/viewport.ts.md)                   | Camera maths for zoomable, pannable surfaces: converting between screen and world points, zooming and resizing |
| [`workbench.ts`](domain/workbench.ts.md)                 | Decides which files open in the LaTeX and Markdown workbench and which paths a project rename moves, and to where. |

## Entry points

- [`src/frontend/lib/domain/edgeRoutingWorker.ts`](domain/edgeRoutingWorker.ts.md) — Web worker that routes diagram connections

## Imports from

- [`packages/harness-bridge/src/`](../../../packages/harness-bridge/src.md)
- [`src/c4/`](../../c4.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/factory-answers/`](factory-answers.md)
- [`src/frontend/lib/repo-map/`](repo-map.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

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
- [`src/frontend/features/editor/canvas/diagram/`](../features/editor/canvas/diagram.md)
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
- [`src/frontend/features/pi/repo-map/`](../features/pi/repo-map.md)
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
| [`Attachment`](domain/types.ts.md#interface-Attachment) | interface | ×25 | ×117 |  | `src/frontend/lib/domain/types.ts:14-33` |
| [`Point`](domain/edgeBend.ts.md#interface-Point) | interface | ×25 | ×87 |  | `src/frontend/lib/domain/edgeBend.ts:4` |
| [`Point`](domain/edgeBend.ts.md#interface-Point) | re-export | ×24 | ×86 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`ThreadSummary`](domain/threads.ts.md#interface-ThreadSummary) | type | ×21 | ×49 | A thread as lists and headers show it. | `src/frontend/lib/domain/threads.ts:227` |
| [`ThreadItem`](domain/threads.ts.md#interface-ThreadItem) | type | ×19 | ×98 | One item of a transcript as every agent view shows it, whatever harness ran the thread. | `src/frontend/lib/domain/threads.ts:185-207` |
| [`CanvasDocument`](domain/canvasDocument.ts.md#interface-CanvasDocument) | interface | ×16 | ×58 |  | `src/frontend/lib/domain/canvasDocument.ts:107-116` |
| [`formatDuration`](domain/factory.ts.md#interface-formatDuration) | function | ×14 | ×29 | `42s`, `12m 34s`, `1h 5m`. | `src/frontend/lib/domain/factory.ts:237-244` |
| [`Message`](domain/types.ts.md#interface-Message) | type | ×13 | ×106 |  | `src/frontend/lib/domain/types.ts:120-129` |
| [`formatCost`](domain/factory.ts.md#interface-formatCost) | function | ×13 | ×21 | `$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two. | `src/frontend/lib/domain/factory.ts:214-216` |
| [`FactoryTask`](domain/factory.ts.md#interface-FactoryTask) | type | ×12 | ×36 | A row of `tasks.list`. | `src/frontend/lib/domain/factory.ts:98` |
| [`ModelRef`](domain/threads.ts.md#interface-ModelRef) | type | ×12 | ×27 | The model a thread runs; `thinking` is null for the harness's own level. | `src/frontend/lib/domain/threads.ts:81` |
| [`ProjectListItem`](domain/projects.ts.md#interface-ProjectListItem) | type | ×11 | ×19 | `file_names` holds the display names the project gives its files, by path. `folder` is its folder on disk:… | `src/frontend/lib/domain/projects.ts:27` |
| [`ThreadWorkspace`](domain/threads.ts.md#interface-ThreadWorkspace) | type | ×11 | ×32 | The factory workspace a thread works in; `follow_up` is what the backend does next by itself. | `src/frontend/lib/domain/threads.ts:264` |
| [`CanvasShape`](domain/canvasDocument.ts.md#interface-CanvasShape) | interface | ×10 | ×47 | A labelled shape of a diagram, part of the export. | `src/frontend/lib/domain/canvasDocument.ts:85-95` |
| [`FactoryWaveRow`](domain/factory.ts.md#interface-FactoryWaveRow) | type | ×10 | ×24 | A row of part `waveRows` of `waves.list`; the factory always sends the fields its published type leaves optional. | `src/frontend/lib/domain/factory.ts:157` |
| [`ProjectDocument`](domain/projects.ts.md#interface-ProjectDocument) | type | ×10 | ×31 | A project file; `name` is its display name, else its file name. A folder entry (`mime` "inode/directory", a promoted… | `src/frontend/lib/domain/projects.ts:12-15` |
| [`TakenBackMessage`](domain/threads.ts.md#interface-TakenBackMessage) | type | ×10 | ×12 | A waiting message taken off the queue, to change and send again. | `src/frontend/lib/domain/threads.ts:75` |
| [`ModelsResponse`](domain/types.ts.md#interface-ModelsResponse) | type | ×9 | ×25 |  | `src/frontend/lib/domain/types.ts:139` |
| [`Rect`](domain/edgeBend.ts.md#interface-Rect) | interface | ×9 | ×19 |  | `src/frontend/lib/domain/edgeBend.ts:6-9` |
| [`Rect`](domain/edgeBend.ts.md#interface-Rect) | re-export | ×9 | ×19 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`RootDiffFiles`](domain/files.ts.md#interface-RootDiffFiles) | type | ×9 | ×13 | The changed files of a working tree; a file's line counts are null without a text diff. | `src/frontend/lib/domain/files.ts:55` |
| [`Harness`](domain/threads.ts.md#interface-Harness) | type | ×8 | ×11 | An agent program such as Pi and what it can do; `available` false: it cannot start threads now. | `src/frontend/lib/domain/threads.ts:51` |
| [`ThreadCommand`](domain/threads.ts.md#interface-ThreadCommand) | type | ×8 | ×18 | A command of the harness or its extensions, such as Pi's `/compact`; `description` is empty when it has none. | `src/frontend/lib/domain/threads.ts:236` |
| [`ThreadId`](domain/threads.ts.md#interface-ThreadId) | type | ×8 | ×70 |  | `src/frontend/lib/domain/threads.ts:19` |
| [`BrainstormRef`](domain/brainstorm.ts.md#interface-BrainstormRef) | type | ×7 | ×7 | The repository and store of a session's brainstorm. | `src/frontend/lib/domain/brainstorm.ts:68` |
| [`ChatRequest`](domain/types.ts.md#interface-ChatRequest) | type | ×7 | ×13 | The request of `POST /api/chat`. The server ignores tools it does not offer; no `tools` means a tool-free completion. | `src/frontend/lib/domain/types.ts:135-137` |
| [`ConnectionLine`](domain/diagramGeometry.ts.md#interface-ConnectionLine) | interface | ×7 | ×8 | A drawn connection: its SVG path, where its label sits and where its arrow head points. | `src/frontend/lib/domain/diagramGeometry.ts:16-24` |
| [`ContextBreakdown`](domain/threads.ts.md#interface-ContextBreakdown) | type | ×7 | ×14 | Where the thread's context tokens go; `estimated` parts are not measured. | `src/frontend/lib/domain/threads.ts:57` |
| [`EdgeStyle`](domain/edgeRouting.ts.md#interface-EdgeStyle) | type | ×7 | ×9 | How connections are drawn: a preference of the window or canvas hosting the graph. | `src/frontend/lib/domain/edgeRouting.ts:10` |
| [`FileTreeNode`](domain/files.ts.md#interface-FileTreeNode) | type | ×7 | ×20 | A file-root node; a root node's `mount` is the registered mount, its `path` differs when one of its worktrees is shown. | `src/frontend/lib/domain/files.ts:13` |
| [`Json`](domain/threads.ts.md#interface-Json) | type | ×7 | ×16 |  | `src/frontend/lib/domain/threads.ts:28` |
| [`OutgoingImage`](domain/threads.ts.md#interface-OutgoingImage) | type | ×7 | ×9 | An image the user attaches to a message, its bytes base64-encoded. | `src/frontend/lib/domain/threads.ts:254` |
| [`ThreadImage`](domain/threads.ts.md#interface-ThreadImage) | interface | ×7 | ×14 | An image a transcript item shows, `url` under `/api/threads`. | `src/frontend/lib/domain/threads.ts:122-127` |
| [`Usage`](domain/types.ts.md#interface-Usage) | type | ×7 | ×18 | `Usage` and `Message` are type aliases, not interfaces: only those fit the schema's loose dicts of a saved chat | `src/frontend/lib/domain/types.ts:8-12` |
| [`architectureSlug`](domain/architecturePaths.ts.md#interface-architectureSlug) | constant | ×7 | ×7 |  | `src/frontend/lib/domain/architecturePaths.ts:5` |
| [`parseHistoryFile`](domain/historyFile.ts.md#interface-parseHistoryFile) | function | ×7 | ×11 | A bare filename has no slug. | `src/frontend/lib/domain/historyFile.ts:4-10` |
| [`CanvasConnection`](domain/canvasDocument.ts.md#interface-CanvasConnection) | interface | ×6 | ×10 | An arrow that stays attached to the shapes `from` and `to`. | `src/frontend/lib/domain/canvasDocument.ts:98-105` |
| [`DiffStart`](domain/files.ts.md#interface-DiffStart) | type | ×6 | ×7 | What a branch's diff starts from: its target branch, or the commit its task or workspace started on. | `src/frontend/lib/domain/files.ts:10` |
| [`OpenSecretRequest`](domain/threads.ts.md#interface-OpenSecretRequest) | type | ×6 | ×9 | A secret or passkey an agent asked for, open until the user answers or declines it. For a passkey `name` is the host of… | `src/frontend/lib/domain/threads.ts:295` |
| [`PlotFigure`](domain/types.ts.md#interface-PlotFigure) | interface | ×6 | ×9 | Plotly figure JSON as `fig.to_json()` writes it. | `src/frontend/lib/domain/types.ts:43-47` |
| [`architectureSource`](domain/architecturePaths.ts.md#interface-architectureSource) | constant | ×6 | ×6 | `graph/&lt;slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace. | `src/frontend/lib/domain/architecturePaths.ts:7` |
| [`formatTokens`](domain/factory.ts.md#interface-formatTokens) | function | ×6 | ×14 | `950`, `48.2k`, `3.14M`. | `src/frontend/lib/domain/factory.ts:219-221` |
| [`isArchitecturePath`](domain/architecturePaths.ts.md#interface-isArchitecturePath) | constant | ×6 | ×8 |  | `src/frontend/lib/domain/architecturePaths.ts:4` |
| [`isTurnInProgress`](domain/threads.ts.md#interface-isTurnInProgress) | constant | ×6 | ×9 | A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up. | `src/frontend/lib/domain/threads.ts:119` |
| [`workbenchKindOf`](domain/workbench.ts.md#interface-workbenchKindOf) | function | ×6 | ×10 |  | `src/frontend/lib/domain/workbench.ts:10-15` |
| [`ArchitectureOperation`](domain/architecture.ts.md#interface-ArchitectureOperation) | type | ×5 | ×7 |  | `src/frontend/lib/domain/architecture.ts:21` |
| [`ArchitectureWorkspace`](domain/architecture.ts.md#interface-ArchitectureWorkspace) | type | ×5 | ×13 | `created`: per operation, the element id or new file path it created. | `src/frontend/lib/domain/architecture.ts:16-19` |
| [`CANVAS_LOOK`](domain/diagramGeometry.ts.md#interface-CANVAS_LOOK) | constant | ×5 | ×9 | Canvases are always hand-drawn, graphs let the user choose. | `src/frontend/lib/domain/diagramGeometry.ts:10` |
| [`DiagramLook`](domain/diagramGeometry.ts.md#interface-DiagramLook) | type | ×5 | ×19 | How diagrams are drawn: with hand-traced outlines and handwriting, or exact. | `src/frontend/lib/domain/diagramGeometry.ts:7` |
| [`ModelProvider`](domain/types.ts.md#interface-ModelProvider) | type | ×5 | ×16 |  | `src/frontend/lib/domain/types.ts:146` |
| [`NestedToolCall`](domain/threads.ts.md#interface-NestedToolCall) | interface | ×5 | ×7 | A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept. | `src/frontend/lib/domain/threads.ts:156-164` |
| [`OffsetCamera`](domain/viewport.ts.md#interface-OffsetCamera) | interface | ×5 | ×8 | Shows world point `p` at screen point `p * scale + (x, y)`. | `src/frontend/lib/domain/viewport.ts:61` |
| [`PasskeyApprovalAnswer`](domain/threads.ts.md#interface-PasskeyApprovalAnswer) | type | ×5 | ×7 |  | `src/frontend/lib/domain/threads.ts:296` |
| [`PendingMessage`](domain/threads.ts.md#interface-PendingMessage) | type | ×5 | ×9 | A message to a running thread that the agent has not read yet. | `src/frontend/lib/domain/threads.ts:54` |
| [`Subagent`](domain/threads.ts.md#interface-Subagent) | type | ×5 | ×9 | A subagent a thread started; a completed one has a report. | `src/frontend/lib/domain/threads.ts:257` |
| [`TASK_STATE_LABELS`](domain/factory.ts.md#interface-TASK_STATE_LABELS) | constant | ×5 | ×5 |  | `src/frontend/lib/domain/factory.ts:74-85` |
| [`ThreadWorkspaceState`](domain/threads.ts.md#interface-ThreadWorkspaceState) | type | ×5 | ×21 | A thread's factory workspace, null when it has none, and its preview. | `src/frontend/lib/domain/threads.ts:261` |
| [`ToolCallRecord`](domain/types.ts.md#interface-ToolCallRecord) | interface | ×5 | ×11 | A tool call the model made mid-answer. It belongs to that assistant message and is no pair of its own. | `src/frontend/lib/domain/types.ts:108-118` |
| [`attachmentTraits`](domain/canvasAttachments.ts.md#interface-attachmentTraits) | constant | ×5 | ×5 |  | `src/frontend/lib/domain/canvasAttachments.ts:18-24` |
| [`canvasEntityId`](domain/canvasDocument.ts.md#interface-canvasEntityId) | function | ×5 | ×10 |  | `src/frontend/lib/domain/canvasDocument.ts:188-190` |
| [`fileContentOf`](domain/fileContent.ts.md#interface-fileContentOf) | function | ×5 | ×5 |  | `src/frontend/lib/domain/fileContent.ts:127-136` |
| [`modelRefFor`](domain/threads.ts.md#interface-modelRefFor) | function | ×5 | ×6 | `model` of `harness` at the level nearest to `thinking` (medium when null) it offers, null for a model without… | `src/frontend/lib/domain/threads.ts:307-310` |
| [`selectableHarnesses`](domain/threads.ts.md#interface-selectableHarnesses) | function | ×5 | ×6 | The harnesses a thread may start on or switch to: available, with models, and without a system prompt or tools of their… | `src/frontend/lib/domain/threads.ts:326-328` |
| [`AgentChoice`](domain/threads.ts.md#interface-AgentChoice) | type | ×4 | ×9 | An agent a new thread can start with; `source` may hold values this client does not know. | `src/frontend/lib/domain/threads.ts:93` |
| [`BrainstormGraphNode`](domain/brainstorm.ts.md#interface-BrainstormGraphNode) | type | ×4 | ×23 |  | `src/frontend/lib/domain/brainstorm.ts:52` |
| [`BrainstormItem`](domain/brainstorm.ts.md#interface-BrainstormItem) | type | ×4 | ×7 | An item of record `R`. Record fields are optional: an item written before a field existed lacks it. | `src/frontend/lib/domain/brainstorm.ts:40-43` |
| [`BranchChanges`](domain/files.ts.md#interface-BranchChanges) | type | ×4 | ×6 | A branch's changes against its `DiffStart`. | `src/frontend/lib/domain/files.ts:52` |
| [`BranchMeta`](domain/histories.ts.md#interface-BranchMeta) | type | ×4 | ×9 | Empty for a chat that cannot be read; `qa_count` is null when its messages are malformed. | `src/frontend/lib/domain/histories.ts:10` |
| [`CanvasAttachment`](domain/canvasDocument.ts.md#interface-CanvasAttachment) | type | ×4 | ×8 | A live window on a file or nested canvas, not part of the export. | `src/frontend/lib/domain/canvasDocument.ts:58` |
| [`CanvasFrame`](domain/canvasDocument.ts.md#interface-CanvasFrame) | interface | ×4 | ×4 | A page or image that is part of the artwork and so of the export. | `src/frontend/lib/domain/canvasDocument.ts:16-23` |
| [`DiagramColor`](domain/canvasDocument.ts.md#interface-DiagramColor) | type | ×4 | ×10 |  | `src/frontend/lib/domain/canvasDocument.ts:78` |
| [`DiffStatus`](domain/files.ts.md#interface-DiffStatus) | type | ×4 | ×8 |  | `src/frontend/lib/domain/files.ts:49` |
| [`FactoryTimelineEntry`](domain/factory.ts.md#interface-FactoryTimelineEntry) | type | ×4 | ×8 |  | `src/frontend/lib/domain/factory.ts:132` |
| [`FactoryUsage`](domain/factory.ts.md#interface-FactoryUsage) | type | ×4 | ×8 | `input` is uncached input tokens; `cost` is dollars rounded to cents. | `src/frontend/lib/domain/factory.ts:95` |
| [`ModelDefaults`](domain/types.ts.md#interface-ModelDefaults) | type | ×4 | ×11 |  | `src/frontend/lib/domain/types.ts:144` |
| [`PI_HARNESS`](domain/threads.ts.md#interface-PI_HARNESS) | constant | ×4 | ×7 | The id of Pi as gigachad runs it, loading only what the thread's role lists. | `src/frontend/lib/domain/threads.ts:313` |
| [`RootFile`](domain/files.ts.md#interface-RootFile) | type | ×4 | ×8 |  | `src/frontend/lib/domain/files.ts:7` |
| [`RouteCard`](domain/edgeRouting.ts.md#interface-RouteCard) | interface | ×4 | ×14 |  | `src/frontend/lib/domain/edgeRouting.ts:14-19` |
| [`TexProject`](domain/latex.ts.md#interface-TexProject) | type | ×4 | ×6 | The LaTeX project a file belongs to. | `src/frontend/lib/domain/latex.ts:19` |
| [`ThreadBranches`](domain/threads.ts.md#interface-ThreadBranches) | type | ×4 | ×5 | The branches a new thread can start from, `current` preselected. | `src/frontend/lib/domain/threads.ts:87` |
| [`ThreadDefaults`](domain/threads.ts.md#interface-ThreadDefaults) | type | ×4 | ×5 | What a new thread starts on without a model pick; `modelPlace` is the place whose settings chose the model. | `src/frontend/lib/domain/threads.ts:84` |
| [`ThreadStatus`](domain/threads.ts.md#interface-ThreadStatus) | type | ×4 | ×9 | `waiting`: a dialog or secret request is open. | `src/frontend/lib/domain/threads.ts:116` |
| [`ThreadUsage`](domain/threads.ts.md#interface-ThreadUsage) | type | ×4 | ×8 | The thread's token and cost sums; `costUsd` is null when the harness reports none. | `src/frontend/lib/domain/threads.ts:72` |
| [`TopicNode`](domain/memory.ts.md#interface-TopicNode) | type | ×4 | ×14 | A topic in the tree: `path` is slash-separated from the top (`coding/python`), `descriptor` its one-line description. | `src/frontend/lib/domain/memory.ts:7` |
| [`TurnId`](domain/threads.ts.md#interface-TurnId) | type | ×4 | ×9 |  | `src/frontend/lib/domain/threads.ts:20` |
| [`UiPart`](domain/threads.ts.md#interface-UiPart) | type | ×4 | ×12 | Tool output for people, which the agent never reads; `at` is an ISO time. | `src/frontend/lib/domain/threads.ts:215` |
| [`centre`](domain/edgeBend.ts.md#interface-centre) | constant | ×4 | ×4 |  | `src/frontend/lib/domain/edgeBend.ts:11` |
| [`centre`](domain/edgeBend.ts.md#interface-centre) | re-export | ×4 | ×4 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`emptyCanvasDoc`](domain/canvasDocument.ts.md#interface-emptyCanvasDoc) | function | ×4 | ×4 |  | `src/frontend/lib/domain/canvasDocument.ts:184-186` |
| [`formatAge`](domain/factory.ts.md#interface-formatAge) | function | ×4 | ×5 | How long ago `at` was, in the largest unit that fits: `5min`, `3h`, `2d` or `4w`; "" for an unreadable time. | `src/frontend/lib/domain/factory.ts:226-234` |
| [`opensInWorkbench`](domain/workbench.ts.md#interface-opensInWorkbench) | function | ×4 | ×7 | Takes a storage key or disk path and the kinds that can open. Notes (`note/&lt;name>`) stay in the document editor. | `src/frontend/lib/domain/workbench.ts:18-21` |
| [`parseCanvasDoc`](domain/canvasDocument.ts.md#interface-parseCanvasDoc) | function | ×4 | ×4 | Reads a saved canvas, adding missing stroke ids and note sizes; blank text is a new, empty one. Throws for anything… | `src/frontend/lib/domain/canvasDocument.ts:291-301` |
| [`readOneAtATime`](domain/readOneAtATime.ts.md#interface-readOneAtATime) | function | ×4 | ×4 | `read` one at a time: a call's answer is from a read begun after it, so what changed meanwhile is in it. | `src/frontend/lib/domain/readOneAtATime.ts:4-19` |
| [`ArchitectureView`](../../c4/wire.ts.md#interface-ViewPayload) | re-export | ×3 | ×5 | from src/c4/wire.ts | `src/frontend/lib/domain/architecture.ts:9` |
| [`ArchitectureViewNode`](../../c4/wire.ts.md#interface-NodePayload) | re-export | ×3 | ×3 | from src/c4/wire.ts | `src/frontend/lib/domain/architecture.ts:7` |
| [`Brainstorm`](domain/brainstorm.ts.md#interface-Brainstorm) | type | ×3 | ×17 | The `brainstorm.get` answer, also part of `waves.list`. | `src/frontend/lib/domain/brainstorm.ts:55-59` |
| [`BrainstormDecision`](domain/brainstorm.ts.md#interface-BrainstormDecision) | type | ×3 | ×12 |  | `src/frontend/lib/domain/brainstorm.ts:46` |
| [`CanvasDrawing`](domain/canvasDocument.ts.md#interface-CanvasDrawing) | type | ×3 | ×7 | What is drawn on a canvas and gets selected, erased and handed to another canvas together. | `src/frontend/lib/domain/canvasDocument.ts:193` |
| [`Capability`](domain/threads.ts.md#interface-Capability) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:29` |
| [`ContextUsage`](domain/threads.ts.md#interface-ContextUsage) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:43` |
| [`DecidedEntry`](domain/decisions.ts.md#interface-DecidedEntry) | type | ×3 | ×8 |  | `src/frontend/lib/domain/decisions.ts:8` |
| [`DialogRequest`](domain/threads.ts.md#interface-DialogRequest) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:44` |
| [`EngineEvent`](domain/threads.ts.md#interface-EngineEvent) | type | ×3 | ×5 |  | `src/frontend/lib/domain/threads.ts:46` |
| [`FALLBACK_ASPECT`](domain/canvasDocument.ts.md#interface-FALLBACK_ASPECT) | constant | ×3 | ×4 | Height / width of an image or PDF until its real aspect is measured. | `src/frontend/lib/domain/canvasDocument.ts:9` |
| [`FactoryAgentRow`](domain/factory.ts.md#interface-FactoryAgentRow) | type | ×3 | ×10 | A row of the agents table; `agent` is null before a launch is recorded. | `src/frontend/lib/domain/factory.ts:150` |
| [`FactoryWaveDetail`](domain/factory.ts.md#interface-FactoryWaveDetail) | interface | ×3 | ×4 | `waves.get` answers `{ wave: FactoryWaveDetail }`. | `src/frontend/lib/domain/factory.ts:166-171` |
| [`KernelSpecs`](domain/jupyter.ts.md#interface-KernelSpecs) | type | ×3 | ×6 | `default`: the spec a notebook opens with when it names none. | `src/frontend/lib/domain/jupyter.ts:10` |
| [`MapGraph`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-MapGraph) | re-export | ×3 | ×5 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/domain/repoMap.ts:2` |
| [`NodePage`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-NodePage) | re-export | ×3 | ×7 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/domain/repoMap.ts:2` |
| [`NoticeAction`](domain/threads.ts.md#interface-NoticeAction) | type | ×3 | ×2 |  | `src/frontend/lib/domain/threads.ts:34` |
| [`PLOT_UI_PART_TOOL`](domain/threads.ts.md#interface-PLOT_UI_PART_TOOL) | constant | ×3 | ×3 |  | `src/frontend/lib/domain/threads.ts:377` |
| [`PiCatalog`](domain/types.ts.md#interface-PiCatalog) | type | ×3 | ×8 |  | `src/frontend/lib/domain/types.ts:148` |
| [`PiView`](domain/types.ts.md#interface-PiView) | type | ×3 | ×4 | What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null… | `src/frontend/lib/domain/types.ts:160-163` |
| [`ProviderUsageReport`](domain/types.ts.md#interface-ProviderUsageReport) | type | ×3 | ×8 |  | `src/frontend/lib/domain/types.ts:152` |
| [`RIGHTWARD_ROUTING`](domain/edgeRouting.ts.md#interface-RIGHTWARD_ROUTING) | constant | ×3 | ×3 | For a left-to-right diagram with narrow gaps between its columns. | `src/frontend/lib/domain/edgeRouting.ts:42` |
| [`SEVERITIES`](domain/severities.ts.md#interface-SEVERITIES) | constant | ×3 | ×4 | Most severe first. | `src/frontend/lib/domain/severities.ts:4` |
| [`SKILL_CALL`](domain/threads.ts.md#interface-SKILL_CALL) | constant | ×3 | ×3 | Matches a text that opens with `$&lt;name>`, whether or not a skill has that name. | `src/frontend/lib/domain/threads.ts:239` |
| [`ScheduledTask`](domain/schedules.ts.md#interface-ScheduledTask) | type | ×3 | ×21 |  | `src/frontend/lib/domain/schedules.ts:6` |
| [`SendMode`](domain/threads.ts.md#interface-SendMode) | type | ×3 | ×3 | `prompt` starts a turn, `steer` goes into the running one, `followUp` waits for it to end. | `src/frontend/lib/domain/threads.ts:251` |
| [`Severity`](domain/severities.ts.md#interface-Severity) | type | ×3 | ×3 |  | `src/frontend/lib/domain/severities.ts:6` |
| [`ShortenedOutput`](domain/threads.ts.md#interface-ShortenedOutput) | interface | ×3 | ×3 | Where the whole of a shortened tool output is read (`fetchToolOutput`), and how long it is. | `src/frontend/lib/domain/threads.ts:130-134` |
| [`SkillSummary`](domain/threads.ts.md#interface-SkillSummary) | type | ×3 | ×2 | A skill of the user's library, called as `$&lt;name>`. | `src/frontend/lib/domain/threads.ts:248` |
| [`StoredImage`](domain/latex.ts.md#interface-StoredImage) | type | ×3 | ×10 | A picture stored next to a document. | `src/frontend/lib/domain/latex.ts:36` |
| [`ThreadContextFold`](domain/threads.ts.md#interface-ThreadContextFold) | type | ×3 | ×2 | A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first. | `src/frontend/lib/domain/threads.ts:173-182` |
| [`ThreadSearchResult`](domain/threads.ts.md#interface-ThreadSearchResult) | type | ×3 | ×2 | The hits of a search in one thread; a hit's `itemId` is null when the engine names no item. | `src/frontend/lib/domain/threads.ts:233` |
| [`ToolStatusLine`](domain/threads.ts.md#interface-ToolStatusLine) | type | ×3 | ×6 | A status line a tool server set on a thread. | `src/frontend/lib/domain/threads.ts:60` |
| [`TranscriptItem`](domain/threads.ts.md#interface-TranscriptItem) | type | ×3 | ×14 | The engine's item as the backend sends it: a long tool output shortened, then `outputChars` tells how long it is. | `src/frontend/lib/domain/threads.ts:40-42` |
| [`ViewportSize`](domain/viewport.ts.md#interface-ViewportSize) | interface | ×3 | ×6 |  | `src/frontend/lib/domain/viewport.ts:4-7` |
| [`WorkbenchKind`](domain/workbench.ts.md#interface-WorkbenchKind) | type | ×3 | ×3 |  | `src/frontend/lib/domain/workbench.ts:4` |
| [`WorkspacePreview`](domain/threads.ts.md#interface-WorkspacePreview) | type | ×3 | ×7 | A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the… | `src/frontend/lib/domain/threads.ts:267` |
| [`codemodeScriptOf`](domain/threads.ts.md#interface-codemodeScriptOf) | function | ×3 | ×3 | The script of a codemode call; null for any other call or arguments without a script. | `src/frontend/lib/domain/threads.ts:506-509` |
| [`compactStateLabel`](domain/factory.ts.md#interface-compactStateLabel) | function | ×3 | ×4 | A task state's words in lower case for compact views; text that names no task state stays as it is. | `src/frontend/lib/domain/factory.ts:90-92` |
| [`connectionEnds`](domain/diagramGeometry.ts.md#interface-connectionEnds) | function | ×3 | ×3 | Where every connection meets its shapes. Several on one side share it evenly, in the order of the shapes they lead to. | `src/frontend/lib/domain/diagramGeometry.ts:66-96` |
| [`connectionLine`](domain/diagramGeometry.ts.md#interface-connectionLine) | function | ×3 | ×3 | A line in right angles, straight between ends that lie on one axis. | `src/frontend/lib/domain/diagramGeometry.ts:99-116` |
| [`contentBounds`](domain/canvasBounds.ts.md#interface-contentBounds) | function | ×3 | ×3 | Null for an empty canvas. `ink` takes bounds of its strokes that are already known. | `src/frontend/lib/domain/canvasBounds.ts:40-50` |
| [`isFolderNode`](domain/files.ts.md#interface-isFolderNode) | constant | ×3 | ×8 | Whether a tree node can hold others; a folder that was not listed yet has no `children`. | `src/frontend/lib/domain/files.ts:23` |
| [`mountOf`](domain/files.ts.md#interface-mountOf) | constant | ×3 | ×7 |  | `src/frontend/lib/domain/files.ts:15` |
| [`pairMessages`](domain/pairs.ts.md#interface-pairMessages) | function | ×3 | ×4 | A missing assistant reply is padded with an empty one. | `src/frontend/lib/domain/pairs.ts:15-22` |
| [`parseFactoryAnswer`](domain/factoryAnswers.ts.md#interface-parseFactoryAnswer) | function | ×3 | ×3 | Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a… | `src/frontend/lib/domain/factoryAnswers.ts:161-166` |
| [`piCustomText`](domain/threads.ts.md#interface-piCustomText) | function | ×3 | ×3 | The text of a Pi custom message's `content`: a string, or the text blocks of a block list. | `src/frontend/lib/domain/threads.ts:536-540` |
| [`shapeAt`](domain/diagramGeometry.ts.md#interface-shapeAt) | function | ×3 | ×4 | The topmost shape under a point, `margin` around it included; a see-through one yields to a smaller shape it surrounds. | `src/frontend/lib/domain/diagramGeometry.ts:122-131` |
| [`waveStageLabel`](domain/factory.ts.md#interface-waveStageLabel) | function | ×3 | ×3 | A wave's stage in words: "interrupted" replaces it, a blocked wave's reason follows it. | `src/frontend/lib/domain/factory.ts:197-200` |
| [`withoutDrawn`](domain/canvasDocument.ts.md#interface-withoutDrawn) | function | ×3 | ×4 | Removes the drawn entities in `ids`; a shape takes its connections with it. | `src/frontend/lib/domain/canvasDocument.ts:214-221` |
| [`zoomOffsetCamera`](domain/viewport.ts.md#interface-zoomOffsetCamera) | function | ×3 | ×3 | Zooms to `scale`, bringing the world point shown at `from` to `to`. | `src/frontend/lib/domain/viewport.ts:64-67` |
| [`A4_ASPECT`](domain/canvasDocument.ts.md#interface-A4_ASPECT) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:7` |
| [`A4_WIDTH`](domain/canvasDocument.ts.md#interface-A4_WIDTH) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:6` |
| [`AgentIssue`](domain/threads.ts.md#interface-AgentIssue) | type | ×2 | ×2 | Why an agent does not work as described; `text` is ready to show. It never blocks a start. | `src/frontend/lib/domain/threads.ts:90` |
| [`ArchitectureElement`](../../c4/wire.ts.md#interface-ElementPayload) | re-export | ×2 | ×3 | from src/c4/wire.ts | `src/frontend/lib/domain/architecture.ts:6` |
| [`AttachmentPatch`](domain/canvasDocument.ts.md#interface-AttachmentPatch) | type | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:61` |
| [`BrainstormFields`](domain/brainstorm.ts.md#interface-BrainstormFields) | interface | ×2 | ×3 | The fields per record the frontend reads. `from` holds the ids of parent items; only links between specifications order… | `src/frontend/lib/domain/brainstorm.ts:21-38` |
| [`BrainstormPoint`](domain/brainstorm.ts.md#interface-BrainstormPoint) | type | ×2 | ×11 |  | `src/frontend/lib/domain/brainstorm.ts:49` |
| [`BrainstormSpecification`](domain/brainstorm.ts.md#interface-BrainstormSpecification) | type | ×2 | ×3 |  | `src/frontend/lib/domain/brainstorm.ts:48` |
| [`CANVAS_COLLECTIONS`](domain/canvasDocument.ts.md#interface-CANVAS_COLLECTIONS) | constant | ×2 | ×2 | The document's entity arrays, in the order mutations are derived in. | `src/frontend/lib/domain/canvasDocument.ts:121` |
| [`CODING_AGENT_NAME`](domain/threads.ts.md#interface-CODING_AGENT_NAME) | constant | ×2 | ×4 | The name clients show where no agent was chosen. | `src/frontend/lib/domain/threads.ts:102` |
| [`CanvasAcceptedBatch`](domain/canvasDocument.ts.md#interface-CanvasAcceptedBatch) | interface | ×2 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:154-158` |
| [`CanvasMutation`](domain/canvasDocument.ts.md#interface-CanvasMutation) | interface | ×2 | ×7 | One canvas change: upsert sets `value` on entity `id`, delete omits it. | `src/frontend/lib/domain/canvasDocument.ts:146-152` |
| [`CanvasText`](domain/canvasDocument.ts.md#interface-CanvasText) | interface | ×2 | ×3 | A note in a resizable box, part of the export. | `src/frontend/lib/domain/canvasDocument.ts:64-73` |
| [`ConfigForm`](factory-answers/answers.ts.md#interface-ConfigForm) | re-export | ×2 | ×5 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:62` |
| [`Cursor`](domain/threads.ts.md#interface-Cursor) | type | ×2 | ×1 | Opaque resume point of an event stream: subscribing with it replays every event after it. | `src/frontend/lib/domain/threads.ts:26` |
| [`DIAGRAM_COLORS`](domain/canvasDocument.ts.md#interface-DIAGRAM_COLORS) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:77` |
| [`DirectoryListing`](domain/files.ts.md#interface-DirectoryListing) | type | ×2 | ×2 | Subdirectories of `path` on the backend host; `parent` is null at the filesystem root. | `src/frontend/lib/domain/files.ts:42` |
| [`EdgeAttachment`](domain/edgeRouting.ts.md#interface-EdgeAttachment) | interface | ×2 | ×4 |  | `src/frontend/lib/domain/edgeRouting.ts:213-216` |
| [`EditResult`](domain/memory.ts.md#interface-EditResult) | type | ×2 | ×2 | Outcome of one edit, in batch order; `id` is the new fact's id of an add. | `src/frontend/lib/domain/memory.ts:24` |
| [`EditableRecordKind`](domain/brainstorm.ts.md#interface-EditableRecordKind) | type | ×2 | ×4 | The records a card edits; plan notes are only shown. | `src/frontend/lib/domain/brainstorm.ts:12` |
| [`FactoryAnswers`](domain/factoryAnswers.ts.md#interface-FactoryAnswers) | interface | ×2 | ×3 | The checked answer of each action. `scripts/sync-factory-answers.sh` generates the check tables from it: run it after a… | `src/frontend/lib/domain/factoryAnswers.ts:12-25` |
| [`FactoryInsights`](domain/factoryAnswers.ts.md#interface-FactoryInsights) | type | ×2 | ×6 |  | `src/frontend/lib/domain/factoryAnswers.ts:10` |
| [`FactoryNotice`](domain/factoryNotices.ts.md#interface-FactoryNotice) | interface | ×2 | ×6 |  | `src/frontend/lib/domain/factoryNotices.ts:12-23` |
| [`FactoryPreview`](domain/factory.ts.md#interface-FactoryPreview) | type | ×2 | ×4 |  | `src/frontend/lib/domain/factory.ts:126` |
| [`FactoryRoundTrigger`](domain/factory.ts.md#interface-FactoryRoundTrigger) | type | ×2 | ×2 | What opened a round. | `src/frontend/lib/domain/factory.ts:129` |
| [`FactoryScout`](domain/factory.ts.md#interface-FactoryScout) | type | ×2 | ×2 |  | `src/frontend/lib/domain/factory.ts:151` |
| [`FactoryShownState`](domain/factory.ts.md#interface-FactoryShownState) | type | ×2 | ×8 | A task's state as shown: `starting` while the factory has none yet. | `src/frontend/lib/domain/factory.ts:72` |
| [`FactoryTaskDetail`](domain/factory.ts.md#interface-FactoryTaskDetail) | type | ×2 | ×3 |  | `src/frontend/lib/domain/factory.ts:99` |
| [`FactoryTimelineData`](domain/factory.ts.md#interface-FactoryTimelineData) | type | ×2 | ×5 |  | `src/frontend/lib/domain/factory.ts:130` |
| [`FactoryWave`](domain/factory.ts.md#interface-FactoryWave) | type | ×2 | ×2 | Tasks on one branch, reviewed and merged as a whole. | `src/frontend/lib/domain/factory.ts:147` |
| [`FactoryWaveListParts`](domain/factory.ts.md#interface-FactoryWaveListParts) | type | ×2 | ×5 | `waves.list` read with `parts`: only the parts asked for are there. | `src/frontend/lib/domain/factory.ts:159-161` |
| [`FileState`](../../../packages/memory-store/ts/repo_map/notes/types.ts.md#interface-FileState) | re-export | ×2 | ×3 | from packages/memory-store/ts/repo_map/notes/types.ts | `src/frontend/lib/domain/repoMap.ts:2` |
| [`FormChange`](factory-answers/answers.ts.md#interface-FormChange) | re-export | ×2 | ×2 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:62` |
| [`INHERITED_MODEL`](domain/threads.ts.md#interface-INHERITED_MODEL) | constant | ×2 | ×2 | The model id a harness lists for its own pick, which names no model. | `src/frontend/lib/domain/threads.ts:316` |
| [`ImageRef`](domain/threads.ts.md#interface-ImageRef) | type | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:31` |
| [`KernelSpecInfo`](domain/jupyter.ts.md#interface-KernelSpecInfo) | type | ×2 | ×2 | A kernel environment offered for a notebook; `needs_ipykernel`: starting a kernel in it installs ipykernel first. | `src/frontend/lib/domain/jupyter.ts:7` |
| [`LatexBuild`](domain/latex.ts.md#interface-LatexBuild) | type | ×2 | ×2 | `pdf_path`: the newest PDF on disk, from an earlier build when this one failed, null when none exists. | `src/frontend/lib/domain/latex.ts:11` |
| [`LatexIssue`](domain/latex.ts.md#interface-LatexIssue) | type | ×2 | ×2 | A TeX error: `file` (absolute) and `line` are null when the log names none. | `src/frontend/lib/domain/latex.ts:8` |
| [`LatexTemplates`](domain/latex.ts.md#interface-LatexTemplates) | type | ×2 | ×3 | The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty. | `src/frontend/lib/domain/latex.ts:45` |
| [`MIN_SHAPE_HEIGHT`](domain/canvasDocument.ts.md#interface-MIN_SHAPE_HEIGHT) | constant | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:82` |
| [`MIN_SHAPE_WIDTH`](domain/canvasDocument.ts.md#interface-MIN_SHAPE_WIDTH) | constant | ×2 | ×3 | Resizing makes a shape no smaller. | `src/frontend/lib/domain/canvasDocument.ts:81` |
| [`Model`](domain/threads.ts.md#interface-Model) | type | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:48` |
| [`NestedCallState`](domain/threads.ts.md#interface-NestedCallState) | type | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:511` |
| [`NestedCanvasAttachment`](domain/canvasDocument.ts.md#interface-NestedCanvasAttachment) | type | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:40-44` |
| [`NoticeLevel`](domain/threads.ts.md#interface-NoticeLevel) | type | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:33` |
| [`PREVIEW_UI_PART_TOOL`](domain/threads.ts.md#interface-PREVIEW_UI_PART_TOOL) | constant | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:376` |
| [`Pair`](domain/pairs.ts.md#interface-Pair) | interface | ×2 | ×5 | One question and its answer. Messages alternate user, assistant, so a pair starts at an even message index. | `src/frontend/lib/domain/pairs.ts:5-12` |
| [`ProjectData`](domain/projects.ts.md#interface-ProjectData) | type | ×2 | ×8 |  | `src/frontend/lib/domain/projects.ts:21` |
| [`PromptMeta`](domain/types.ts.md#interface-PromptMeta) | type | ×2 | ×3 |  | `src/frontend/lib/domain/types.ts:154` |
| [`Routes`](domain/edgeRouting.ts.md#interface-Routes) | type | ×2 | ×6 | Routes by connection id; a connection that cannot be routed is missing. | `src/frontend/lib/domain/edgeRouting.ts:51` |
| [`SHELL_UI_PART_TOOL`](domain/threads.ts.md#interface-SHELL_UI_PART_TOOL) | constant | ×2 | ×2 | The tool name of the part a `!` or `!!` run of a thread records. | `src/frontend/lib/domain/threads.ts:348` |
| [`ShapeKind`](domain/canvasDocument.ts.md#interface-ShapeKind) | type | ×2 | ×5 |  | `src/frontend/lib/domain/canvasDocument.ts:75` |
| [`ShownField`](factory-answers/answers.ts.md#interface-ShownField) | re-export | ×2 | ×7 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:62` |
| [`Side`](domain/edgeRouting.ts.md#interface-Side) | type | ×2 | ×2 |  | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`SubagentReport`](domain/threads.ts.md#interface-SubagentReport) | type | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:258` |
| [`TaskDefinition`](domain/schedules.ts.md#interface-TaskDefinition) | type | ×2 | ×3 |  | `src/frontend/lib/domain/schedules.ts:7` |
| [`TaskRun`](domain/schedules.ts.md#interface-TaskRun) | type | ×2 | ×2 |  | `src/frontend/lib/domain/schedules.ts:8` |
| [`ToolNotice`](domain/threads.ts.md#interface-ToolNotice) | interface | ×2 | ×2 | A tool server's notice; `id` is unique per notice. | `src/frontend/lib/domain/threads.ts:63-69` |
| [`TopicEdit`](domain/memory.ts.md#interface-TopicEdit) | type | ×2 | ×2 | One edit of a batch; `expect` on update is the text last seen, a different stored text fails with `conflict`. | `src/frontend/lib/domain/memory.ts:16-21` |
| [`TopicFact`](domain/memory.ts.md#interface-TopicFact) | type | ×2 | ×2 | A fact of a topic; `at`, `by` and `why` belong to its last change. | `src/frontend/lib/domain/memory.ts:10` |
| [`UsageGranularity`](domain/usageReport.ts.md#interface-UsageGranularity) | type | ×2 | ×3 |  | `src/frontend/lib/domain/usageReport.ts:5` |
| [`UsageReport`](domain/usageReport.ts.md#interface-UsageReport) | interface | ×2 | ×7 |  | `src/frontend/lib/domain/usageReport.ts:9-38` |
| [`UsageTimeRange`](domain/usageReport.ts.md#interface-UsageTimeRange) | type | ×2 | ×4 |  | `src/frontend/lib/domain/usageReport.ts:4` |
| [`WIDGET_ERROR_UI_PART_TOOL`](domain/threads.ts.md#interface-WIDGET_ERROR_UI_PART_TOOL) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:406` |
| [`WIDGET_UI_PART_TOOL`](domain/threads.ts.md#interface-WIDGET_UI_PART_TOOL) | constant | ×2 | ×3 | The tool whose parts are widgets: HTML pages the agent shows the user. | `src/frontend/lib/domain/threads.ts:375` |
| [`WORKBENCH_KINDS`](domain/workbench.ts.md#interface-WORKBENCH_KINDS) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/workbench.ts:6` |
| [`WorktreeList`](domain/files.ts.md#interface-WorktreeList) | type | ×2 | ×2 | A mount's worktrees; `is_clone`: the mount holds a `.git` folder, only clones have worktrees. | `src/frontend/lib/domain/files.ts:47` |
| [`ZETTELKASTEN_UI_PART_TOOL`](domain/threads.ts.md#interface-ZETTELKASTEN_UI_PART_TOOL) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:396` |
| [`ZoomAnchor`](domain/viewport.ts.md#interface-ZoomAnchor) | type | ×2 | ×2 |  | `src/frontend/lib/domain/viewport.ts:15` |
| [`arrowHeadPath`](domain/edgeRouting.ts.md#interface-arrowHeadPath) | function | ×2 | ×2 | Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side. | `src/frontend/lib/domain/edgeRouting.ts:309-316` |
| [`attachmentHeight`](domain/canvasBounds.ts.md#interface-attachmentHeight) | function | ×2 | ×2 |  | `src/frontend/lib/domain/canvasBounds.ts:11-15` |
| [`attachmentName`](domain/canvasAttachments.ts.md#interface-attachmentName) | function | ×2 | ×2 | Title shown on an attachment window; `shownName` is the display name its project gives the file, if any. | `src/frontend/lib/domain/canvasAttachments.ts:27-30` |
| [`bendPoint`](domain/edgeBend.ts.md#interface-bendPoint) | constant | ×2 | ×2 | Where a connection with this bend passes. | `src/frontend/lib/domain/edgeBend.ts:26` |
| [`bendPoint`](domain/edgeBend.ts.md#interface-bendPoint) | re-export | ×2 | ×2 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`buildHistoryFile`](domain/historyFile.ts.md#interface-buildHistoryFile) | function | ×2 | ×2 |  | `src/frontend/lib/domain/historyFile.ts:12-14` |
| [`cameraToOffset`](domain/viewport.ts.md#interface-cameraToOffset) | function | ×2 | ×3 | Screen offset of the world origin for a camera centered on `centerX/centerY`. | `src/frontend/lib/domain/viewport.ts:18-23` |
| [`defaultArchitectureEntry`](domain/architecturePaths.ts.md#interface-defaultArchitectureEntry) | constant | ×2 | ×3 | The entry a window opens without a file: the first system, else the first entry that has a view. | `src/frontend/lib/domain/architecturePaths.ts:9-10` |
| [`factoryNoticesLabel`](domain/factoryNotices.ts.md#interface-factoryNoticesLabel) | function | ×2 | ×2 | The one line of `notices` closed: a single one's title, else their number and the newest that needs attention, or the… | `src/frontend/lib/domain/factoryNotices.ts:133-136` |
| [`factoryNoticesOf`](domain/factoryNotices.ts.md#interface-factoryNoticesOf) | function | ×2 | ×3 | The notices of an injection by the factory's tool server; null for any other injection. | `src/frontend/lib/domain/factoryNotices.ts:122-125` |
| [`filePreviewOf`](domain/threads.ts.md#interface-filePreviewOf) | function | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:390-394` |
| [`firstNamedModel`](domain/threads.ts.md#interface-firstNamedModel) | function | ×2 | ×2 | A harness's first model that names a model, else its first. | `src/frontend/lib/domain/threads.ts:319-321` |
| [`hasWaveSummary`](domain/factoryNotices.ts.md#interface-hasWaveSummary) | function | ×2 | ×3 | Whether the notice's body is a merged wave's summary, written for the user. | `src/frontend/lib/domain/factoryNotices.ts:128-130` |
| [`injectedContextLabel`](domain/threads.ts.md#interface-injectedContextLabel) | function | ×2 | ×2 | The one line an injected context shows. | `src/frontend/lib/domain/threads.ts:497-500` |
| [`inkBounds`](domain/canvasBounds.ts.md#interface-inkBounds) | function | ×2 | ×2 |  | `src/frontend/lib/domain/canvasBounds.ts:17-23` |
| [`isRejecting`](domain/severities.ts.md#interface-isRejecting) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/severities.ts:10` |
| [`isSeeThrough`](domain/diagramGeometry.ts.md#interface-isSeeThrough) | constant | ×2 | ×2 | Whether what lies under the shape shows through it and can be pressed there. | `src/frontend/lib/domain/diagramGeometry.ts:119` |
| [`nestedCallDepths`](domain/threads.ts.md#interface-nestedCallDepths) | function | ×2 | ×2 | Each nested call's depth below the row's own call: 0 for a call the row's tool made itself. | `src/frontend/lib/domain/threads.ts:519-523` |
| [`nestedCallState`](domain/threads.ts.md#interface-nestedCallState) | function | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:513-516` |
| [`newestWidgets`](domain/threads.ts.md#interface-newestWidgets) | function | ×2 | ×2 | The newest version of every widget, by id. | `src/frontend/lib/domain/threads.ts:437-440` |
| [`offsetToCamera`](domain/viewport.ts.md#interface-offsetToCamera) | function | ×2 | ×3 |  | `src/frontend/lib/domain/viewport.ts:25-31` |
| [`plotTitleOf`](domain/threads.ts.md#interface-plotTitleOf) | function | ×2 | ×2 | The name of the plot a part's content shows, null for any other content. | `src/frontend/lib/domain/threads.ts:380-382` |
| [`polylineMidpoint`](domain/edgeRouting.ts.md#interface-polylineMidpoint) | function | ×2 | ×2 | The point halfway along a polyline. | `src/frontend/lib/domain/edgeRouting.ts:294-306` |
| [`poolMessageOf`](domain/threads.ts.md#interface-poolMessageOf) | function | ×2 | ×2 | A message of another agent as people read it: its sender, and its Markdown without the ids; null for any other… | `src/frontend/lib/domain/threads.ts:482-494` |
| [`sessionRowId`](domain/threads.ts.md#interface-sessionRowId) | constant | ×2 | ×2 | Id of a session's sidebar row. | `src/frontend/lib/domain/threads.ts:23` |
| [`sessionSkillText`](domain/threads.ts.md#interface-sessionSkillText) | function | ×2 | ×2 | `text` with a `$&lt;name>` call of a skill only the session itself offers as `/skill:&lt;name>`, how the harness expands it. | `src/frontend/lib/domain/threads.ts:242-245` |
| [`shellRunOf`](domain/threads.ts.md#interface-shellRunOf) | function | ×2 | ×2 | The run a `shell` part's content holds; null for content without a command. | `src/frontend/lib/domain/threads.ts:362-372` |
| [`shownFiles`](domain/threads.ts.md#interface-shownFiles) | function | ×2 | ×2 | The files the agent showed, each with its newest title. | `src/frontend/lib/domain/threads.ts:443-446` |
| [`threadTurnKey`](domain/threads.ts.md#interface-threadTurnKey) | function | ×2 | ×3 | The key of the turn that `firstItem` opens: a turn starts at each user item, or at the transcript's first item. | `src/frontend/lib/domain/threads.ts:210-212` |
| [`widgetErrorOf`](domain/threads.ts.md#interface-widgetErrorOf) | function | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:415-419` |
| [`widgetOf`](domain/threads.ts.md#interface-widgetOf) | function | ×2 | ×3 | The widget version a part's content holds, null for any other content. | `src/frontend/lib/domain/threads.ts:429-434` |
| [`writtenNoteOf`](domain/threads.ts.md#interface-writtenNoteOf) | function | ×2 | ×2 | The zettelkasten note a part's content says was written, null for any other content. | `src/frontend/lib/domain/threads.ts:399-404` |
| [`ArchitectureTreeEntry`](../../c4/wire.ts.md#interface-TreeEntry) | re-export | ×1 | ×3 | from src/c4/wire.ts | `src/frontend/lib/domain/architecture.ts:8` |
| [`AttachmentKind`](domain/canvasDocument.ts.md#interface-AttachmentKind) | type | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:59` |
| [`BRAINSTORM_DIFF_TYPE`](domain/brainstorm.ts.md#interface-BRAINSTORM_DIFF_TYPE) | constant | ×1 | ×1 | The Pi custom message type of the diff the supervisor received at a turn. | `src/frontend/lib/domain/brainstorm.ts:71` |
| [`BackendConfig`](domain/types.ts.md#interface-BackendConfig) | type | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:150` |
| [`BrainstormDetails`](domain/brainstorm.ts.md#interface-BrainstormDetails) | type | ×1 | ×2 | The `brainstorm.details` answer: loads the parts that `settledPlans` names. | `src/frontend/lib/domain/brainstorm.ts:66` |
| [`BrainstormIdea`](domain/brainstorm.ts.md#interface-BrainstormIdea) | type | ×1 | ×2 |  | `src/frontend/lib/domain/brainstorm.ts:44` |
| [`BrainstormPlan`](domain/brainstorm.ts.md#interface-BrainstormPlan) | type | ×1 | ×4 |  | `src/frontend/lib/domain/brainstorm.ts:47` |
| [`BrainstormPlanPart`](domain/brainstorm.ts.md#interface-BrainstormPlanPart) | type | ×1 | ×1 | What hangs under one ended plan. | `src/frontend/lib/domain/brainstorm.ts:61-64` |
| [`BrainstormQuestion`](domain/brainstorm.ts.md#interface-BrainstormQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:45` |
| [`BranchChild`](domain/histories.ts.md#interface-BranchChild) | type | ×1 | ×1 |  | `src/frontend/lib/domain/histories.ts:12` |
| [`CANVAS_ASPECT`](domain/canvasDocument.ts.md#interface-CANVAS_ASPECT) | constant | ×1 | ×2 | Height / width of a nested canvas window. | `src/frontend/lib/domain/canvasDocument.ts:11` |
| [`CODEMODE_TOOL`](domain/threads.ts.md#interface-CODEMODE_TOOL) | constant | ×1 | ×2 | Pi's tool that runs a JavaScript script, whose tool calls are the call's nested calls. | `src/frontend/lib/domain/threads.ts:503` |
| [`COLLECTION_KIND`](domain/canvasDocument.ts.md#interface-COLLECTION_KIND) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:136-143` |
| [`CORNER_RADIUS`](domain/edgeRouting.ts.md#interface-CORNER_RADIUS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/edgeRouting.ts:318` |
| [`CanvasSnapshot`](domain/canvasDocument.ts.md#interface-CanvasSnapshot) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:160-163` |
| [`ChatHistoriesResponse`](domain/histories.ts.md#interface-ChatHistoriesResponse) | type | ×1 | ×1 |  | `src/frontend/lib/domain/histories.ts:7` |
| [`ChatHistory`](domain/histories.ts.md#interface-ChatHistory) | type | ×1 | ×2 | A saved chat as `GET /chat-histories/&lt;file>` returns it, with the revision it was read at. | `src/frontend/lib/domain/histories.ts:15` |
| [`DIFF_RECORDS`](domain/brainstorm.ts.md#interface-DIFF_RECORDS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:76` |
| [`DirectoryPage`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-DirectoryPage) | re-export | ×1 | ×2 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/domain/repoMap.ts:2` |
| [`EDITABLE_FIELDS`](domain/brainstorm.ts.md#interface-EDITABLE_FIELDS) | constant | ×1 | ×3 | The title field and text fields a card edits, per record. | `src/frontend/lib/domain/brainstorm.ts:85-98` |
| [`ExplorerEvent`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-ExplorerEvent) | re-export | ×1 | ×3 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/domain/repoMap.ts:2` |
| [`FACTORY_TIERS`](domain/factory.ts.md#interface-FACTORY_TIERS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:40` |
| [`FactoryActionName`](factory-answers/action-names.ts.md#interface-FactoryActionName) | re-export | ×1 | ×2 | from src/frontend/lib/factory-answers/action-names.ts | `src/frontend/lib/domain/factory.ts:15` |
| [`FactoryAnswerAction`](domain/factoryAnswers.ts.md#interface-FactoryAnswerAction) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factoryAnswers.ts:26` |
| [`FactoryConfig`](domain/factory.ts.md#interface-FactoryConfig) | interface | ×1 | ×2 | `config.get`: whether the repo has a `factory.yaml`. | `src/frontend/lib/domain/factory.ts:65-67` |
| [`FactoryModelList`](domain/factory.ts.md#interface-FactoryModelList) | interface | ×1 | ×2 | `models.get` and `models.set`: the `provider/model` ids, the only ones a task may use. | `src/frontend/lib/domain/factory.ts:29-31` |
| [`FactoryOrchestrator`](domain/factory.ts.md#interface-FactoryOrchestrator) | type | ×1 | ×1 | A wave's orchestrator; `wave`, its wave's id, is its key. | `src/frontend/lib/domain/factory.ts:153` |
| [`FactoryPlan`](domain/factory.ts.md#interface-FactoryPlan) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:173` |
| [`FactoryPlanSpecification`](domain/factory.ts.md#interface-FactoryPlanSpecification) | type | ×1 | ×1 | `cost` is in dollars, `waves` are tags, oldest first. | `src/frontend/lib/domain/factory.ts:175` |
| [`FactoryPlanWave`](domain/factory.ts.md#interface-FactoryPlanWave) | type | ×1 | ×3 | `cost` is in dollars. | `src/frontend/lib/domain/factory.ts:177` |
| [`FactoryPromotion`](domain/factory.ts.md#interface-FactoryPromotion) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:19` |
| [`FactoryReleaseStatus`](domain/factory.ts.md#interface-FactoryReleaseStatus) | type | ×1 | ×6 |  | `src/frontend/lib/domain/factory.ts:20` |
| [`FactoryRepoAdd`](domain/factory.ts.md#interface-FactoryRepoAdd) | interface | ×1 | ×1 | `repos.add`: the repo it registered (the primary checkout of the path given) and every registered one. | `src/frontend/lib/domain/factory.ts:23-26` |
| [`FactoryRepoSettings`](domain/factory.ts.md#interface-FactoryRepoSettings) | interface | ×1 | ×6 | `settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`. | `src/frontend/lib/domain/factory.ts:54-59` |
| [`FactoryResolvedSettings`](domain/factory.ts.md#interface-FactoryResolvedSettings) | type | ×1 | ×1 | A repo's settings over the defaults. | `src/frontend/lib/domain/factory.ts:49` |
| [`FactoryRoles`](domain/factory.ts.md#interface-FactoryRoles) | type | ×1 | ×2 | The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default. | `src/frontend/lib/domain/factory.ts:46` |
| [`FactoryTaskAction`](domain/factory.ts.md#interface-FactoryTaskAction) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:17` |
| [`FactoryTaskCommand`](domain/factory.ts.md#interface-FactoryTaskCommand) | type | ×1 | ×3 | The `tasks.&lt;command>` actions that take the task id alone. | `src/frontend/lib/domain/factory.ts:118` |
| [`FactoryTaskOverrides`](domain/factory.ts.md#interface-FactoryTaskOverrides) | type | ×1 | ×1 | Settings over the repo's for one new task. | `src/frontend/lib/domain/factory.ts:106` |
| [`FactoryTaskRemoval`](domain/factory.ts.md#interface-FactoryTaskRemoval) | interface | ×1 | ×1 | `tasks.remove`; `dropped` names the work that `force` discarded. | `src/frontend/lib/domain/factory.ts:121-124` |
| [`FactoryTaskStart`](domain/factory.ts.md#interface-FactoryTaskStart) | interface | ×1 | ×3 |  | `src/frontend/lib/domain/factory.ts:108-115` |
| [`FactoryTier`](domain/factory.ts.md#interface-FactoryTier) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:36` |
| [`FactoryTimeline`](domain/factory.ts.md#interface-FactoryTimeline) | interface | ×1 | ×1 | `tasks.timeline`: the entries after `since`, `next` the cursor for the following read. | `src/frontend/lib/domain/factory.ts:135-138` |
| [`FactoryWaveList`](domain/factory.ts.md#interface-FactoryWaveList) | type | ×1 | ×2 | `waves.list`; `brainstorm` is null outside a factory session. | `src/frontend/lib/domain/factory.ts:155` |
| [`FactoryWaveMessage`](domain/factory.ts.md#interface-FactoryWaveMessage) | interface | ×1 | ×1 | `waves.message`; `question` is the orchestrator's question the message answered, null when none was open. | `src/frontend/lib/domain/factory.ts:180-183` |
| [`FactoryWaveReview`](domain/factory.ts.md#interface-FactoryWaveReview) | type | ×1 | ×3 | A review of a wave's whole diff. | `src/frontend/lib/domain/factory.ts:145` |
| [`FactoryWaveTask`](domain/factory.ts.md#interface-FactoryWaveTask) | type | ×1 | ×1 | A declared task of a wave; `taskId` is set once it started, its state is `pending` before. | `src/frontend/lib/domain/factory.ts:143` |
| [`FileInterface`](../../../packages/memory-store/ts/repo_map/notes/types.ts.md#interface-FileInterface) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/notes/types.ts | `src/frontend/lib/domain/repoMap.ts:2` |
| [`Frequency`](domain/schedules.ts.md#interface-Frequency) | type | ×1 | ×2 |  | `src/frontend/lib/domain/schedules.ts:11` |
| [`ImportedFrom`](domain/threads.ts.md#interface-ImportedFrom) | type | ×1 | ×0 | The original session file (absolute `path`); `continuable` false: the thread can only be read. | `src/frontend/lib/domain/threads.ts:230` |
| [`Interruption`](domain/threads.ts.md#interface-Interruption) | type | ×1 | ×1 | What a stop answers: the messages that waited, and why the turn still runs if it could not be stopped. | `src/frontend/lib/domain/threads.ts:78` |
| [`KanbanCard`](domain/projects.ts.md#interface-KanbanCard) | type | ×1 | ×4 |  | `src/frontend/lib/domain/projects.ts:19` |
| [`KanbanColumnId`](domain/projects.ts.md#interface-KanbanColumnId) | type | ×1 | ×12 |  | `src/frontend/lib/domain/projects.ts:17` |
| [`LatexPrimitive`](domain/latex.ts.md#interface-LatexPrimitive) | type | ×1 | ×4 | One slide of a template set: `id` is `&lt;group>/&lt;name>`, `text` the frame to insert, `preview` the version of its preview… | `src/frontend/lib/domain/latex.ts:42` |
| [`MONTH_DAYS`](domain/schedules.ts.md#interface-MONTH_DAYS) | constant | ×1 | ×1 | The days every month has: cron skips the months without a 29th, 30th or 31st. | `src/frontend/lib/domain/schedules.ts:38` |
| [`MaybeKnown`](domain/factory.ts.md#interface-MaybeKnown) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:205` |
| [`Overrule`](domain/decisions.ts.md#interface-Overrule) | type | ×1 | ×2 |  | `src/frontend/lib/domain/decisions.ts:6` |
| [`OverruleRequest`](domain/decisions.ts.md#interface-OverruleRequest) | type | ×1 | ×1 | `session` as the entry shows it: the entries live in the factory, listed per session. | `src/frontend/lib/domain/decisions.ts:11` |
| [`ProcessExit`](domain/threads.ts.md#interface-ProcessExit) | interface | ×1 | ×4 | How a background process ended. | `src/frontend/lib/domain/threads.ts:451-458` |
| [`ReasoningLevels`](domain/types.ts.md#interface-ReasoningLevels) | type | ×1 | ×1 | Ordered `reasoning_effort` values the model accepts, `none` = off, empty = can't reason. | `src/frontend/lib/domain/types.ts:142` |
| [`RouteEnds`](domain/edgeRouting.ts.md#interface-RouteEnds) | interface | ×1 | ×1 | Two cards a route joins. | `src/frontend/lib/domain/edgeRouting.ts:116` |
| [`RouteInput`](domain/edgeRouting.ts.md#interface-RouteInput) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/edgeRouting.ts:44-48` |
| [`RouterName`](domain/edgeRouting.ts.md#interface-RouterName) | type | ×1 | ×2 | "settled" routes whole diagrams, "quick" the few connections a drag moves, which must not wait behind a whole diagram. | `src/frontend/lib/domain/edgeRouting.ts:54` |
| [`RunningKernel`](domain/jupyter.ts.md#interface-RunningKernel) | type | ×1 | ×1 | The kernel running for one notebook path. | `src/frontend/lib/domain/jupyter.ts:13` |
| [`SEVERITY_NAMES`](domain/severities.ts.md#interface-SEVERITY_NAMES) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/severities.ts:8` |
| [`ScheduleDraft`](domain/schedules.ts.md#interface-ScheduleDraft) | interface | ×1 | ×4 | What the form holds; only the fields of its `frequency` count. | `src/frontend/lib/domain/schedules.ts:14-28` |
| [`SearchIndex`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-SearchIndex) | re-export | ×1 | ×2 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/domain/repoMap.ts:2` |
| [`SelectionSource`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-SelectionSource) | re-export | ×1 | ×2 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/domain/repoMap.ts:2` |
| [`ShapeFill`](domain/canvasDocument.ts.md#interface-ShapeFill) | type | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:76` |
| [`ShellRun`](domain/threads.ts.md#interface-ShellRun) | interface | ×1 | ×2 | A finished `!` or `!!` run; `context`: its output is for the agent too, `contextPending` until the next message took it… | `src/frontend/lib/domain/threads.ts:351-359` |
| [`SynctexClickedSource`](domain/latex.ts.md#interface-SynctexClickedSource) | type | ×1 | ×1 | The source of a double-clicked spot in the PDF, with the 0-based UTF-8 byte `column` of the clicked character, 0 when… | `src/frontend/lib/domain/latex.ts:25` |
| [`SynctexSource`](domain/latex.ts.md#interface-SynctexSource) | type | ×1 | ×1 | The source of a spot in the PDF: the file's absolute `path` and the 1-based `line`. | `src/frontend/lib/domain/latex.ts:22` |
| [`SynctexView`](domain/latex.ts.md#interface-SynctexView) | type | ×1 | ×1 | The PDF spot of a source line: 1-based `page`, `x`, `y` in PDF points from its top-left corner and the line's `words`… | `src/frontend/lib/domain/latex.ts:28` |
| [`TERMINAL_UI_PART_TOOL`](domain/threads.ts.md#interface-TERMINAL_UI_PART_TOOL) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/threads.ts:448` |
| [`TEXT_DEFAULT_HEIGHT`](domain/canvasDocument.ts.md#interface-TEXT_DEFAULT_HEIGHT) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:13` |
| [`TEXT_DEFAULT_WIDTH`](domain/canvasDocument.ts.md#interface-TEXT_DEFAULT_WIDTH) | constant | ×1 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:12` |
| [`TemplateSetInfo`](domain/latex.ts.md#interface-TemplateSetInfo) | type | ×1 | ×1 | A template set a new presentation can start from, shown as `label`. | `src/frontend/lib/domain/latex.ts:39` |
| [`ThinkingLevel`](domain/threads.ts.md#interface-ThinkingLevel) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:30` |
| [`ThreadActivity`](domain/threads.ts.md#interface-ThreadActivity) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:45` |
| [`ThreadClientFrame`](domain/threads.ts.md#interface-ThreadClientFrame) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:269-271` |
| [`ThreadConfiguration`](domain/threads.ts.md#interface-ThreadConfiguration) | type | ×1 | ×1 | What a thread was started with and what that means now; `agent` is as at the start, `issues` are today's. | `src/frontend/lib/domain/threads.ts:99` |
| [`ThreadServerFrame`](domain/threads.ts.md#interface-ThreadServerFrame) | type | ×1 | ×5 |  | `src/frontend/lib/domain/threads.ts:273-292` |
| [`ToolCallProgress`](domain/types.ts.md#interface-ToolCallProgress) | interface | ×1 | ×2 | `tool_progress` SSE payload: the updated stages of a running tool. | `src/frontend/lib/domain/types.ts:84-87` |
| [`ToolCallResult`](domain/types.ts.md#interface-ToolCallResult) | interface | ×1 | ×2 | `tool_result` SSE payload; it carries no arguments or status. | `src/frontend/lib/domain/types.ts:97-105` |
| [`ToolCallStarted`](domain/types.ts.md#interface-ToolCallStarted) | interface | ×1 | ×2 | `tool_call` SSE payload: the call the model made, before it runs. | `src/frontend/lib/domain/types.ts:90-94` |
| [`ToolResult`](domain/threads.ts.md#interface-ToolResult) | interface | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:136-148` |
| [`ToolSource`](domain/types.ts.md#interface-ToolSource) | interface | ×1 | ×1 | A cited source, without the evidence text that only the model sees. | `src/frontend/lib/domain/types.ts:36-40` |
| [`Topic`](domain/memory.ts.md#interface-Topic) | type | ×1 | ×1 | A topic with its facts. | `src/frontend/lib/domain/memory.ts:13` |
| [`TurnResult`](domain/threads.ts.md#interface-TurnResult) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:32` |
| [`UsageBreakdownView`](domain/usageReport.ts.md#interface-UsageBreakdownView) | type | ×1 | ×1 |  | `src/frontend/lib/domain/usageReport.ts:7` |
| [`UsageMetricView`](domain/usageReport.ts.md#interface-UsageMetricView) | type | ×1 | ×1 |  | `src/frontend/lib/domain/usageReport.ts:6` |
| [`WireContextFold`](domain/threads.ts.md#interface-WireContextFold) | type | ×1 | ×1 | A fold of the transcript items `from` to `to`, both included. | `src/frontend/lib/domain/threads.ts:37` |
| [`Worktree`](domain/files.ts.md#interface-Worktree) | type | ×1 | ×10 |  | `src/frontend/lib/domain/files.ts:44` |
| [`applyCanvasMutations`](domain/canvasDocument.ts.md#interface-applyCanvasMutations) | function | ×1 | ×3 | Copy of `document` with the upserts and deletes applied in order; unaffected collections stay the same arrays. | `src/frontend/lib/domain/canvasDocument.ts:166-182` |
| [`bendThrough`](domain/edgeBend.ts.md#interface-bendThrough) | constant | ×1 | ×3 | The bend that makes a connection pass level with `point`. | `src/frontend/lib/domain/edgeBend.ts:29` |
| [`bendThrough`](domain/edgeBend.ts.md#interface-bendThrough) | re-export | ×1 | ×3 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`branchSyncTitle`](domain/threads.ts.md#interface-branchSyncTitle) | function | ×1 | ×1 | One line for the user on the factory's message about changes it merged into the thread's branch. | `src/frontend/lib/domain/threads.ts:526-533` |
| [`browserTimezone`](domain/schedules.ts.md#interface-browserTimezone) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:42` |
| [`choiceOnServedHarness`](domain/threads.ts.md#interface-choiceOnServedHarness) | function | ×1 | ×1 | A stored model choice as Pi serves it: one on the retired Claude harness becomes Pi's `anthropic/&lt;slug>`, any other is… | `src/frontend/lib/domain/threads.ts:338-345` |
| [`dayAndTime`](domain/schedules.ts.md#interface-dayAndTime) | function | ×1 | ×4 | `Today 08:00`, `Tomorrow 08:00`, `Mon 08:00` within six days, else `12 May 08:00`, on this browser's clocks. | `src/frontend/lib/domain/schedules.ts:92-102` |
| [`diffEntities`](domain/canvasDocument.ts.md#interface-diffEntities) | function | ×1 | ×1 | The entities that differ between two lists, ignoring those `same` calls equal. Changed and new ones come first in… | `src/frontend/lib/domain/canvasDocument.ts:332-349` |
| [`displayName`](domain/projects.ts.md#interface-displayName) | function | ×1 | ×1 | The display name project `slug` gives its file `path`, undefined when it has none. | `src/frontend/lib/domain/projects.ts:32-34` |
| [`draftOf`](domain/schedules.ts.md#interface-draftOf) | function | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:55-73` |
| [`drawingOf`](domain/canvasDocument.ts.md#interface-drawingOf) | function | ×1 | ×3 | The strokes and shapes in `ids`, with the connections that lead from one of these shapes to another. | `src/frontend/lib/domain/canvasDocument.ts:196-202` |
| [`edgeAttachments`](domain/edgeRouting.ts.md#interface-edgeAttachments) | function | ×1 | ×2 | Unrouted ends for every edge, keyed by edge id: edges sharing a card side get their own point on it. An edge with an… | `src/frontend/lib/domain/edgeRouting.ts:240-273` |
| [`formatKnown`](domain/factory.ts.md#interface-formatKnown) | function | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:207-209` |
| [`frameHeight`](domain/canvasBounds.ts.md#interface-frameHeight) | function | ×1 | ×1 | Image frames store no height: their bounds assume the fallback aspect | `src/frontend/lib/domain/canvasBounds.ts:7-9` |
| [`historyChanges`](domain/canvasDocument.ts.md#interface-historyChanges) | function | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:365-372` |
| [`inkAndNotesInView`](domain/canvasBounds.ts.md#interface-inkAndNotesInView) | function | ×1 | ×1 | The strokes and text notes of `document` that `view` shows any part of. | `src/frontend/lib/domain/canvasBounds.ts:26-37` |
| [`isBrowserTool`](domain/threads.ts.md#interface-isBrowserTool) | constant | ×1 | ×3 |  | `src/frontend/lib/domain/threads.ts:153` |
| [`isClearOfCards`](domain/edgeRouting.ts.md#interface-isClearOfCards) | function | ×1 | ×1 | Whether no segment of a right-angled route runs through a card. | `src/frontend/lib/domain/edgeRouting.ts:145-154` |
| [`isHtmlPath`](domain/fileContent.ts.md#interface-isHtmlPath) | function | ×1 | ×1 |  | `src/frontend/lib/domain/fileContent.ts:10-12` |
| [`isModelSetByPlace`](domain/threads.ts.md#interface-isModelSetByPlace) | function | ×1 | ×1 | Whether the model is set by a place the user's most recently used model does not override: project, agent or thread. | `src/frontend/lib/domain/threads.ts:111-113` |
| [`isNewFileIn`](domain/files.ts.md#interface-isNewFileIn) | function | ×1 | ×1 | Whether `path` lies below one of `folders` without being in their listed trees yet: a file created since they were… | `src/frontend/lib/domain/files.ts:36-39` |
| [`isPathOfProject`](domain/workbench.ts.md#interface-isPathOfProject) | function | ×1 | ×1 | Whether renaming the project `slug` moves the file at `path`: a stored, architecture or workbench file of it. | `src/frontend/lib/domain/workbench.ts:49-51` |
| [`isShownState`](domain/factory.ts.md#interface-isShownState) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:87` |
| [`jsonEqual`](domain/canvasDocument.ts.md#interface-jsonEqual) | function | ×1 | ×7 | Whether two values are the same JSON. Key order does not count: the server returns stored entities with reordered keys. | `src/frontend/lib/domain/canvasDocument.ts:316-326` |
| [`keyPairs`](domain/pairs.ts.md#interface-keyPairs) | function | ×1 | ×2 | A key per pair that survives the delete of an earlier pair and the replacement of one of its two messages. | `src/frontend/lib/domain/pairs.ts:32-45` |
| [`loadRouter`](domain/edgeRouting.ts.md#interface-loadRouter) | function | ×1 | ×1 | Starts the settled router ahead of its first request; resolves false if it cannot route. | `src/frontend/lib/domain/edgeRouting.ts:70-73` |
| [`newScheduleDraft`](domain/schedules.ts.md#interface-newScheduleDraft) | function | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:49-53` |
| [`omitKey`](domain/canvasDocument.ts.md#interface-omitKey) | function | ×1 | ×1 | Copy of `value` without `key`; the type stays that of `value`. | `src/frontend/lib/domain/canvasDocument.ts:245-247` |
| [`orthogonalRoute`](domain/edgeRouting.ts.md#interface-orthogonalRoute) | function | ×1 | ×1 | The unrouted elbow between two attach points: a Z between facing sides, whose middle lane `bend` shifts, else an L.… | `src/frontend/lib/domain/edgeRouting.ts:324-344` |
| [`pdfFileNameOf`](domain/latex.ts.md#interface-pdfFileNameOf) | function | ×1 | ×1 | The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`. | `src/frontend/lib/domain/latex.ts:48-50` |
| [`processExitOf`](domain/threads.ts.md#interface-processExitOf) | function | ×1 | ×2 | The end a `processExit` part's content holds; null for any other content. | `src/frontend/lib/domain/threads.ts:461-465` |
| [`readSeverity`](domain/severities.ts.md#interface-readSeverity) | function | ×1 | ×1 | The severity a name stands for, a former one included; null for a name that is none. | `src/frontend/lib/domain/severities.ts:16-18` |
| [`reframeCamera`](domain/viewport.ts.md#interface-reframeCamera) | function | ×1 | ×1 | Carries a view across a frame resize and a host zoom `factor`, keeping the world point at the frame's center centered. | `src/frontend/lib/domain/viewport.ts:70-74` |
| [`relocatedProjectPath`](domain/workbench.ts.md#interface-relocatedProjectPath) | function | ×1 | ×1 | `path`, a file or a workbench folder of project `oldSlug`, as it is named once the project is `newSlug`; any other path… | `src/frontend/lib/domain/workbench.ts:41-46` |
| [`relocatedWorkbenchPath`](domain/workbench.ts.md#interface-relocatedWorkbenchPath) | function | ×1 | ×1 | Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself. Only a path below… | `src/frontend/lib/domain/workbench.ts:27-38` |
| [`requestRoutes`](domain/edgeRouting.ts.md#interface-requestRoutes) | function | ×1 | ×1 | Routes in the background, in the order asked; null when routing is unavailable or failed. | `src/frontend/lib/domain/edgeRouting.ts:61-65` |
| [`restoreHistory`](domain/canvasDocument.ts.md#interface-restoreHistory) | function | ×1 | ×2 | Undoes or redoes a recorded delta on the live document. A change whose entity was edited since is skipped; removed… | `src/frontend/lib/domain/canvasDocument.ts:378-412` |
| [`roundedPath`](domain/edgeRouting.ts.md#interface-roundedPath) | function | ×1 | ×2 | A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment. | `src/frontend/lib/domain/edgeRouting.ts:276-291` |
| [`scheduleOf`](domain/schedules.ts.md#interface-scheduleOf) | function | ×1 | ×1 | The schedule a draft stands for, null while a field it needs is empty. | `src/frontend/lib/domain/schedules.ts:76-89` |
| [`serializeCanvasDoc`](domain/canvasDocument.ts.md#interface-serializeCanvasDoc) | function | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:303-305` |
| [`severityCountLabel`](domain/severities.ts.md#interface-severityCountLabel) | constant | ×1 | ×1 | How many findings of a severity, e.g. "2 critical". | `src/frontend/lib/domain/severities.ts:21` |
| [`sidePoint`](domain/diagramGeometry.ts.md#interface-sidePoint) | function | ×1 | ×1 | The point on `side` of `box`, `share` of the way along it. | `src/frontend/lib/domain/diagramGeometry.ts:46-53` |
| [`steppedRoute`](domain/edgeRouting.ts.md#interface-steppedRoute) | function | ×1 | ×1 | A right-angled route from the right side of `source` to the left side of `target` that steps past the cards in between. | `src/frontend/lib/domain/edgeRouting.ts:188-204` |
| [`stretchedRoute`](domain/edgeRouting.ts.md#interface-stretchedRoute) | function | ×1 | ×1 | A right-angled route after its cards moved: still attached and right-angled, but ignoring cards in the way. | `src/frontend/lib/domain/edgeRouting.ts:119-142` |
| [`threadAgentName`](domain/threads.ts.md#interface-threadAgentName) | function | ×1 | ×1 | The agent a thread's header names: its agent's stored name, else `Coding`; null where neither is true (a role or an… | `src/frontend/lib/domain/threads.ts:105-108` |
| [`withDrawing`](domain/canvasDocument.ts.md#interface-withDrawing) | function | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:204-211` |
| [`withoutToolHeading`](domain/fileContent.ts.md#interface-withoutToolHeading) | function | ×1 | ×1 | A diagram tool's document without its heading, for a view that has no room for it. | `src/frontend/lib/domain/fileContent.ts:50-52` |
| [`zoomCamera`](domain/viewport.ts.md#interface-zoomCamera) | function | ×1 | ×2 | Scale the camera by `factor`. A "cursor" anchor keeps the world point under `cursor` fixed on screen. | `src/frontend/lib/domain/viewport.ts:42-58` |

**`Attachment`** · `src/frontend/lib/domain/types.ts:14-33` · interface · ×25 files · ×117 uses

```ts
export interface Attachment
```

**`Point`** · `src/frontend/lib/domain/edgeBend.ts:4` · interface · ×25 files · ×87 uses

```ts
export interface Point
```

**`Point`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×24 files · ×86 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](domain/edgeBend.ts.md#interface-Point)

**`ThreadSummary`** · `src/frontend/lib/domain/threads.ts:227` · type · ×21 files · ×49 uses

```ts
export type ThreadSummary
```

A thread as lists and headers show it.
- `role` is null for a plain coding thread
- `harnessSessionId` is the harness's own id of the session, null until the harness started it
- `isSupervisor`: it started a factory wave
- `imported` is set for a thread made from an old Pi or OMP session

**`ThreadItem`** · `src/frontend/lib/domain/threads.ts:185-207` · type · ×19 files · ×98 uses

```ts
export type ThreadItem
```

One item of a transcript as every agent view shows it, whatever harness ran the thread.

**`CanvasDocument`** · `src/frontend/lib/domain/canvasDocument.ts:107-116` · interface · ×16 files · ×58 uses

```ts
export interface CanvasDocument
```

**`formatDuration`** · `src/frontend/lib/domain/factory.ts:237-244` · function · ×14 files · ×29 uses

```ts
export function formatDuration(ms: MaybeKnown): string
```

`42s`, `12m 34s`, `1h 5m`.

**`Message`** · `src/frontend/lib/domain/types.ts:120-129` · type · ×13 files · ×106 uses

```ts
export type Message
```

**`formatCost`** · `src/frontend/lib/domain/factory.ts:214-216` · function · ×13 files · ×21 uses

```ts
export function formatCost(dollars: MaybeKnown): string
```

`$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two.

**`FactoryTask`** · `src/frontend/lib/domain/factory.ts:98` · type · ×12 files · ×36 uses

```ts
export type FactoryTask
```

A row of `tasks.list`.

**`ModelRef`** · `src/frontend/lib/domain/threads.ts:81` · type · ×12 files · ×27 uses

```ts
export type ModelRef
```

The model a thread runs; `thinking` is null for the harness's own level.

**`ProjectListItem`** · `src/frontend/lib/domain/projects.ts:27` · type · ×11 files · ×19 uses

```ts
export type ProjectListItem
```

`file_names` holds the display names the project gives its files, by path. `folder` is its folder on disk:
`linked_root`, what the user linked, else the mount named like its slug.

**`ThreadWorkspace`** · `src/frontend/lib/domain/threads.ts:264` · type · ×11 files · ×32 uses

```ts
export type ThreadWorkspace
```

The factory workspace a thread works in; `follow_up` is what the backend does next by itself.

**`CanvasShape`** · `src/frontend/lib/domain/canvasDocument.ts:85-95` · interface · ×10 files · ×47 uses

```ts
export interface CanvasShape
```

A labelled shape of a diagram, part of the export.

**`FactoryWaveRow`** · `src/frontend/lib/domain/factory.ts:157` · type · ×10 files · ×24 uses

```ts
export type FactoryWaveRow
```

A row of part `waveRows` of `waves.list`; the factory always sends the fields its published type leaves optional.

**`ProjectDocument`** · `src/frontend/lib/domain/projects.ts:12-15` · type · ×10 files · ×31 uses

```ts
export type ProjectDocument
```

A project file; `name` is its display name, else its file name.
A folder entry (`mime` "inode/directory", a promoted LaTeX project) carries its file tree in `children`, null for a file.
A PDF's extraction, listed in a project, names the PDF's path in `extraction_of`.

**`TakenBackMessage`** · `src/frontend/lib/domain/threads.ts:75` · type · ×10 files · ×12 uses

```ts
export type TakenBackMessage
```

A waiting message taken off the queue, to change and send again.

**`ModelsResponse`** · `src/frontend/lib/domain/types.ts:139` · type · ×9 files · ×25 uses

```ts
export type ModelsResponse
```

**`Rect`** · `src/frontend/lib/domain/edgeBend.ts:6-9` · interface · ×9 files · ×19 uses

```ts
export interface Rect extends Point
```

**`Rect`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×9 files · ×19 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](domain/edgeBend.ts.md#interface-Rect)

**`RootDiffFiles`** · `src/frontend/lib/domain/files.ts:55` · type · ×9 files · ×13 uses

```ts
export type RootDiffFiles
```

The changed files of a working tree; a file's line counts are null without a text diff.

**`Harness`** · `src/frontend/lib/domain/threads.ts:51` · type · ×8 files · ×11 uses

```ts
export type Harness
```

An agent program such as Pi and what it can do; `available` false: it cannot start threads now.

**`ThreadCommand`** · `src/frontend/lib/domain/threads.ts:236` · type · ×8 files · ×18 uses

```ts
export type ThreadCommand
```

A command of the harness or its extensions, such as Pi's `/compact`; `description` is empty when it has none.

**`ThreadId`** · `src/frontend/lib/domain/threads.ts:19` · type · ×8 files · ×70 uses

```ts
export type ThreadId
```

**`BrainstormRef`** · `src/frontend/lib/domain/brainstorm.ts:68` · type · ×7 files · ×7 uses

```ts
export type BrainstormRef
```

The repository and store of a session's brainstorm.

**`ChatRequest`** · `src/frontend/lib/domain/types.ts:135-137` · type · ×7 files · ×13 uses

```ts
export type ChatRequest
```

The request of `POST /api/chat`. The server ignores tools it does not offer; no `tools` means a tool-free completion.

**`ConnectionLine`** · `src/frontend/lib/domain/diagramGeometry.ts:16-24` · interface · ×7 files · ×8 uses

```ts
export interface ConnectionLine
```

A drawn connection: its SVG path, where its label sits and where its arrow head points.

**`ContextBreakdown`** · `src/frontend/lib/domain/threads.ts:57` · type · ×7 files · ×14 uses

```ts
export type ContextBreakdown
```

Where the thread's context tokens go; `estimated` parts are not measured.

**`EdgeStyle`** · `src/frontend/lib/domain/edgeRouting.ts:10` · type · ×7 files · ×9 uses

```ts
export type EdgeStyle
```

How connections are drawn: a preference of the window or canvas hosting the graph.

**`FileTreeNode`** · `src/frontend/lib/domain/files.ts:13` · type · ×7 files · ×20 uses

```ts
export type FileTreeNode
```

A file-root node; a root node's `mount` is the registered mount, its `path` differs when one of its worktrees is shown.

**`Json`** · `src/frontend/lib/domain/threads.ts:28` · type · ×7 files · ×16 uses

```ts
export type Json
```

**`OutgoingImage`** · `src/frontend/lib/domain/threads.ts:254` · type · ×7 files · ×9 uses

```ts
export type OutgoingImage
```

An image the user attaches to a message, its bytes base64-encoded.

**`ThreadImage`** · `src/frontend/lib/domain/threads.ts:122-127` · interface · ×7 files · ×14 uses

```ts
export interface ThreadImage
```

An image a transcript item shows, `url` under `/api/threads`.

**`Usage`** · `src/frontend/lib/domain/types.ts:8-12` · type · ×7 files · ×18 uses

```ts
export type Usage
```

`Usage` and `Message` are type aliases, not interfaces: only those fit the schema's loose dicts of a saved chat

**`architectureSlug`** · `src/frontend/lib/domain/architecturePaths.ts:5` · constant · ×7 files · ×7 uses

```ts
export const architectureSlug
```

**`parseHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:4-10` · function · ×7 files · ×11 uses

```ts
export function parseHistoryFile(historyFile: string): { slug: string | null; filename: string }
```

A bare filename has no slug.

**`CanvasConnection`** · `src/frontend/lib/domain/canvasDocument.ts:98-105` · interface · ×6 files · ×10 uses

```ts
export interface CanvasConnection
```

An arrow that stays attached to the shapes `from` and `to`.

**`DiffStart`** · `src/frontend/lib/domain/files.ts:10` · type · ×6 files · ×7 uses

```ts
export type DiffStart
```

What a branch's diff starts from: its target branch, or the commit its task or workspace started on.

**`OpenSecretRequest`** · `src/frontend/lib/domain/threads.ts:295` · type · ×6 files · ×9 uses

```ts
export type OpenSecretRequest
```

A secret or passkey an agent asked for, open until the user answers or declines it. For a passkey `name` is the host of the page that asks.

**`PlotFigure`** · `src/frontend/lib/domain/types.ts:43-47` · interface · ×6 files · ×9 uses

```ts
export interface PlotFigure
```

Plotly figure JSON as `fig.to_json()` writes it.

**`architectureSource`** · `src/frontend/lib/domain/architecturePaths.ts:7` · constant · ×6 files · ×6 uses

```ts
export const architectureSource
```

`graph/<slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace.

**`formatTokens`** · `src/frontend/lib/domain/factory.ts:219-221` · function · ×6 files · ×14 uses

```ts
export function formatTokens(count: MaybeKnown): string
```

`950`, `48.2k`, `3.14M`.

**`isArchitecturePath`** · `src/frontend/lib/domain/architecturePaths.ts:4` · constant · ×6 files · ×8 uses

```ts
export const isArchitecturePath
```

**`isTurnInProgress`** · `src/frontend/lib/domain/threads.ts:119` · constant · ×6 files · ×9 uses

```ts
export const isTurnInProgress
```

A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up.

**`workbenchKindOf`** · `src/frontend/lib/domain/workbench.ts:10-15` · function · ×6 files · ×10 uses

```ts
export function workbenchKindOf(path: string): WorkbenchKind | null
```

**`ArchitectureOperation`** · `src/frontend/lib/domain/architecture.ts:21` · type · ×5 files · ×7 uses

```ts
export type ArchitectureOperation
```

**`ArchitectureWorkspace`** · `src/frontend/lib/domain/architecture.ts:16-19` · type · ×5 files · ×13 uses

```ts
export type ArchitectureWorkspace
```

`created`: per operation, the element id or new file path it created.

**`CANVAS_LOOK`** · `src/frontend/lib/domain/diagramGeometry.ts:10` · constant · ×5 files · ×9 uses

```ts
export const CANVAS_LOOK: DiagramLook
```

Canvases are always hand-drawn, graphs let the user choose.

**`DiagramLook`** · `src/frontend/lib/domain/diagramGeometry.ts:7` · type · ×5 files · ×19 uses

```ts
export type DiagramLook
```

How diagrams are drawn: with hand-traced outlines and handwriting, or exact.

**`ModelProvider`** · `src/frontend/lib/domain/types.ts:146` · type · ×5 files · ×16 uses

```ts
export type ModelProvider
```

**`NestedToolCall`** · `src/frontend/lib/domain/threads.ts:156-164` · interface · ×5 files · ×7 uses

```ts
export interface NestedToolCall
```

A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept.

**`OffsetCamera`** · `src/frontend/lib/domain/viewport.ts:61` · interface · ×5 files · ×8 uses

```ts
export interface OffsetCamera
```

Shows world point `p` at screen point `p * scale + (x, y)`.

**`PasskeyApprovalAnswer`** · `src/frontend/lib/domain/threads.ts:296` · type · ×5 files · ×7 uses

```ts
export type PasskeyApprovalAnswer
```

**`PendingMessage`** · `src/frontend/lib/domain/threads.ts:54` · type · ×5 files · ×9 uses

```ts
export type PendingMessage
```

A message to a running thread that the agent has not read yet.

**`Subagent`** · `src/frontend/lib/domain/threads.ts:257` · type · ×5 files · ×9 uses

```ts
export type Subagent
```

A subagent a thread started; a completed one has a report.

**`TASK_STATE_LABELS`** · `src/frontend/lib/domain/factory.ts:74-85` · constant · ×5 files · ×5 uses

```ts
export const TASK_STATE_LABELS: Record<FactoryShownState, string>
```

**`ThreadWorkspaceState`** · `src/frontend/lib/domain/threads.ts:261` · type · ×5 files · ×21 uses

```ts
export type ThreadWorkspaceState
```

A thread's factory workspace, null when it has none, and its preview.

**`ToolCallRecord`** · `src/frontend/lib/domain/types.ts:108-118` · interface · ×5 files · ×11 uses

```ts
export interface ToolCallRecord
```

A tool call the model made mid-answer. It belongs to that assistant message and is no pair of its own.

**`attachmentTraits`** · `src/frontend/lib/domain/canvasAttachments.ts:18-24` · constant · ×5 files · ×5 uses

```ts
export const attachmentTraits: Record<AttachmentKind, AttachmentTraits>
```

**`canvasEntityId`** · `src/frontend/lib/domain/canvasDocument.ts:188-190` · function · ×5 files · ×10 uses

```ts
export function canvasEntityId(): string
```

**`fileContentOf`** · `src/frontend/lib/domain/fileContent.ts:127-136` · function · ×5 files · ×5 uses

```ts
export function fileContentOf(path: string, text: string): FileContent
```

**`modelRefFor`** · `src/frontend/lib/domain/threads.ts:307-310` · function · ×5 files · ×6 uses

```ts
export function modelRefFor(harness: Harness, model: Model, thinking: string | null): ModelRef
```

`model` of `harness` at the level nearest to `thinking` (medium when null) it offers, null for a model without reasoning.

**`selectableHarnesses`** · `src/frontend/lib/domain/threads.ts:326-328` · function · ×5 files · ×6 uses

```ts
export function selectableHarnesses(harnesses: Harness[]): Harness[]
```

The harnesses a thread may start on or switch to: available, with models, and without a system prompt or tools of their own.

**`AgentChoice`** · `src/frontend/lib/domain/threads.ts:93` · type · ×4 files · ×9 uses

```ts
export type AgentChoice
```

An agent a new thread can start with; `source` may hold values this client does not know.

**`BrainstormGraphNode`** · `src/frontend/lib/domain/brainstorm.ts:52` · type · ×4 files · ×23 uses

```ts
export type BrainstormGraphNode
```

**`BrainstormItem`** · `src/frontend/lib/domain/brainstorm.ts:40-43` · type · ×4 files · ×7 uses

```ts
export type BrainstormItem<R extends BrainstormRecordName>
```

An item of record `R`. Record fields are optional: an item written before a field existed lacks it.

**`BranchChanges`** · `src/frontend/lib/domain/files.ts:52` · type · ×4 files · ×6 uses

```ts
export type BranchChanges
```

A branch's changes against its `DiffStart`.

**`BranchMeta`** · `src/frontend/lib/domain/histories.ts:10` · type · ×4 files · ×9 uses

```ts
export type BranchMeta
```

Empty for a chat that cannot be read; `qa_count` is null when its messages are malformed.

**`CanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:58` · type · ×4 files · ×8 uses

```ts
export type CanvasAttachment
```

A live window on a file or nested canvas, not part of the export.

**`CanvasFrame`** · `src/frontend/lib/domain/canvasDocument.ts:16-23` · interface · ×4 files · ×4 uses

```ts
export interface CanvasFrame
```

A page or image that is part of the artwork and so of the export.

**`DiagramColor`** · `src/frontend/lib/domain/canvasDocument.ts:78` · type · ×4 files · ×10 uses

```ts
export type DiagramColor
```

**`DiffStatus`** · `src/frontend/lib/domain/files.ts:49` · type · ×4 files · ×8 uses

```ts
export type DiffStatus
```

**`FactoryTimelineEntry`** · `src/frontend/lib/domain/factory.ts:132` · type · ×4 files · ×8 uses

```ts
export type FactoryTimelineEntry
```

**`FactoryUsage`** · `src/frontend/lib/domain/factory.ts:95` · type · ×4 files · ×8 uses

```ts
export type FactoryUsage
```

`input` is uncached input tokens; `cost` is dollars rounded to cents.

**`ModelDefaults`** · `src/frontend/lib/domain/types.ts:144` · type · ×4 files · ×11 uses

```ts
export type ModelDefaults
```

**`PI_HARNESS`** · `src/frontend/lib/domain/threads.ts:313` · constant · ×4 files · ×7 uses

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

**`TexProject`** · `src/frontend/lib/domain/latex.ts:19` · type · ×4 files · ×6 uses

```ts
export type TexProject
```

The LaTeX project a file belongs to.

- `root` is the `.tex` that builds, null when none was found; `folder` holds it
- `candidates` are the root `.tex` files to choose from when `root` is null (empty for non-`.tex` files)

**`ThreadBranches`** · `src/frontend/lib/domain/threads.ts:87` · type · ×4 files · ×5 uses

```ts
export type ThreadBranches
```

The branches a new thread can start from, `current` preselected.

**`ThreadDefaults`** · `src/frontend/lib/domain/threads.ts:84` · type · ×4 files · ×5 uses

```ts
export type ThreadDefaults
```

What a new thread starts on without a model pick; `modelPlace` is the place whose settings chose the model.

**`ThreadStatus`** · `src/frontend/lib/domain/threads.ts:116` · type · ×4 files · ×9 uses

```ts
export type ThreadStatus
```

`waiting`: a dialog or secret request is open.

**`ThreadUsage`** · `src/frontend/lib/domain/threads.ts:72` · type · ×4 files · ×8 uses

```ts
export type ThreadUsage
```

The thread's token and cost sums; `costUsd` is null when the harness reports none.

**`TopicNode`** · `src/frontend/lib/domain/memory.ts:7` · type · ×4 files · ×14 uses

```ts
export type TopicNode
```

A topic in the tree: `path` is slash-separated from the top (`coding/python`), `descriptor` its one-line description.

**`TurnId`** · `src/frontend/lib/domain/threads.ts:20` · type · ×4 files · ×9 uses

```ts
export type TurnId
```

**`UiPart`** · `src/frontend/lib/domain/threads.ts:215` · type · ×4 files · ×12 uses

```ts
export type UiPart
```

Tool output for people, which the agent never reads; `at` is an ISO time.

**`centre`** · `src/frontend/lib/domain/edgeBend.ts:11` · constant · ×4 files · ×4 uses

```ts
export const centre
```

**`centre`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](domain/edgeBend.ts.md#interface-centre)

**`emptyCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:184-186` · function · ×4 files · ×4 uses

```ts
export function emptyCanvasDoc(): CanvasDocument
```

**`formatAge`** · `src/frontend/lib/domain/factory.ts:226-234` · function · ×4 files · ×5 uses

```ts
export function formatAge(at: string, nowMs: number): string
```

How long ago `at` was, in the largest unit that fits: `5min`, `3h`, `2d` or `4w`; "" for an unreadable time.

**`opensInWorkbench`** · `src/frontend/lib/domain/workbench.ts:18-21` · function · ×4 files · ×7 uses

```ts
export function opensInWorkbench(path: string, available: readonly WorkbenchKind[] = WORKBENCH_KINDS): boolean
```

Takes a storage key or disk path and the kinds that can open. Notes (`note/<name>`) stay in the document editor.

**`parseCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:291-301` · function · ×4 files · ×4 uses

```ts
export function parseCanvasDoc(text: string): CanvasDocument
```

Reads a saved canvas, adding missing stroke ids and note sizes; blank text is a new, empty one. Throws for anything else
that is no version 1 canvas, and for one of the earliest shape.

**`readOneAtATime`** · `src/frontend/lib/domain/readOneAtATime.ts:4-19` · function · ×4 files · ×4 uses

```ts
export function readOneAtATime<T>(read: () => Promise<T>): () => Promise<T>
```

`read` one at a time: a call's answer is from a read begun after it, so what changed meanwhile is in it.

**`ArchitectureView`** · `src/frontend/lib/domain/architecture.ts:9` · re-export · ×3 files · ×5 uses

Defined in [`src/c4/wire.ts`](../../c4/wire.ts.md#interface-ViewPayload)

**`ArchitectureViewNode`** · `src/frontend/lib/domain/architecture.ts:7` · re-export · ×3 files · ×3 uses

Defined in [`src/c4/wire.ts`](../../c4/wire.ts.md#interface-NodePayload)

**`Brainstorm`** · `src/frontend/lib/domain/brainstorm.ts:55-59` · type · ×3 files · ×17 uses

```ts
export type Brainstorm
```

The `brainstorm.get` answer, also part of `waves.list`.

**`BrainstormDecision`** · `src/frontend/lib/domain/brainstorm.ts:46` · type · ×3 files · ×12 uses

```ts
export type BrainstormDecision
```

**`CanvasDrawing`** · `src/frontend/lib/domain/canvasDocument.ts:193` · type · ×3 files · ×7 uses

```ts
export type CanvasDrawing
```

What is drawn on a canvas and gets selected, erased and handed to another canvas together.

**`Capability`** · `src/frontend/lib/domain/threads.ts:29` · type · ×3 files · ×4 uses

```ts
export type Capability
```

**`ContextUsage`** · `src/frontend/lib/domain/threads.ts:43` · type · ×3 files · ×4 uses

```ts
export type ContextUsage
```

**`DecidedEntry`** · `src/frontend/lib/domain/decisions.ts:8` · type · ×3 files · ×8 uses

```ts
export type DecidedEntry
```

**`DialogRequest`** · `src/frontend/lib/domain/threads.ts:44` · type · ×3 files · ×4 uses

```ts
export type DialogRequest
```

**`EngineEvent`** · `src/frontend/lib/domain/threads.ts:46` · type · ×3 files · ×5 uses

```ts
export type EngineEvent
```

**`FALLBACK_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:9` · constant · ×3 files · ×4 uses

```ts
export const FALLBACK_ASPECT
```

Height / width of an image or PDF until its real aspect is measured.

**`FactoryAgentRow`** · `src/frontend/lib/domain/factory.ts:150` · type · ×3 files · ×10 uses

```ts
export type FactoryAgentRow
```

A row of the agents table; `agent` is null before a launch is recorded.

**`FactoryWaveDetail`** · `src/frontend/lib/domain/factory.ts:166-171` · interface · ×3 files · ×4 uses

```ts
export interface FactoryWaveDetail extends Omit<FactoryWave, "tasks">
```

`waves.get` answers `{ wave: FactoryWaveDetail }`.

**`KernelSpecs`** · `src/frontend/lib/domain/jupyter.ts:10` · type · ×3 files · ×6 uses

```ts
export type KernelSpecs
```

`default`: the spec a notebook opens with when it names none.

**`MapGraph`** · `src/frontend/lib/domain/repoMap.ts:2` · re-export · ×3 files · ×5 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-MapGraph)

**`NodePage`** · `src/frontend/lib/domain/repoMap.ts:2` · re-export · ×3 files · ×7 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-NodePage)

**`NoticeAction`** · `src/frontend/lib/domain/threads.ts:34` · type · ×3 files · ×2 uses

```ts
export type NoticeAction
```

**`PLOT_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:377` · constant · ×3 files · ×3 uses

```ts
export const PLOT_UI_PART_TOOL
```

**`PiCatalog`** · `src/frontend/lib/domain/types.ts:148` · type · ×3 files · ×8 uses

```ts
export type PiCatalog
```

**`PiView`** · `src/frontend/lib/domain/types.ts:160-163` · type · ×3 files · ×4 uses

```ts
export type PiView
```

What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null
until its first message creates one.

**`ProviderUsageReport`** · `src/frontend/lib/domain/types.ts:152` · type · ×3 files · ×8 uses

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

**`SKILL_CALL`** · `src/frontend/lib/domain/threads.ts:239` · constant · ×3 files · ×3 uses

```ts
export const SKILL_CALL
```

Matches a text that opens with `$<name>`, whether or not a skill has that name.

**`ScheduledTask`** · `src/frontend/lib/domain/schedules.ts:6` · type · ×3 files · ×21 uses

```ts
export type ScheduledTask
```

**`SendMode`** · `src/frontend/lib/domain/threads.ts:251` · type · ×3 files · ×3 uses

```ts
export type SendMode
```

`prompt` starts a turn, `steer` goes into the running one, `followUp` waits for it to end.

**`Severity`** · `src/frontend/lib/domain/severities.ts:6` · type · ×3 files · ×3 uses

```ts
export type Severity
```

**`ShortenedOutput`** · `src/frontend/lib/domain/threads.ts:130-134` · interface · ×3 files · ×3 uses

```ts
export interface ShortenedOutput
```

Where the whole of a shortened tool output is read (`fetchToolOutput`), and how long it is.

**`SkillSummary`** · `src/frontend/lib/domain/threads.ts:248` · type · ×3 files · ×2 uses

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

**`ThreadContextFold`** · `src/frontend/lib/domain/threads.ts:173-182` · type · ×3 files · ×2 uses

```ts
export type ThreadContextFold
```

A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first.

**`ThreadSearchResult`** · `src/frontend/lib/domain/threads.ts:233` · type · ×3 files · ×2 uses

```ts
export type ThreadSearchResult
```

The hits of a search in one thread; a hit's `itemId` is null when the engine names no item.

**`ToolStatusLine`** · `src/frontend/lib/domain/threads.ts:60` · type · ×3 files · ×6 uses

```ts
export type ToolStatusLine
```

A status line a tool server set on a thread.

**`TranscriptItem`** · `src/frontend/lib/domain/threads.ts:40-42` · type · ×3 files · ×14 uses

```ts
export type TranscriptItem
```

The engine's item as the backend sends it: a long tool output shortened, then `outputChars` tells how long it is.

**`ViewportSize`** · `src/frontend/lib/domain/viewport.ts:4-7` · interface · ×3 files · ×6 uses

```ts
export interface ViewportSize
```

**`WorkbenchKind`** · `src/frontend/lib/domain/workbench.ts:4` · type · ×3 files · ×3 uses

```ts
export type WorkbenchKind
```

**`WorkspacePreview`** · `src/frontend/lib/domain/threads.ts:267` · type · ×3 files · ×7 uses

```ts
export type WorkspacePreview
```

A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the whole window.

**`codemodeScriptOf`** · `src/frontend/lib/domain/threads.ts:506-509` · function · ×3 files · ×3 uses

```ts
export function codemodeScriptOf(toolName: string, args: unknown): string | null
```

The script of a codemode call; null for any other call or arguments without a script.

**`compactStateLabel`** · `src/frontend/lib/domain/factory.ts:90-92` · function · ×3 files · ×4 uses

```ts
export function compactStateLabel(state: string): string
```

A task state's words in lower case for compact views; text that names no task state stays as it is.

**`connectionEnds`** · `src/frontend/lib/domain/diagramGeometry.ts:66-96` · function · ×3 files · ×3 uses

```ts
export function connectionEnds(shapes: readonly CanvasShape[], connections: readonly CanvasConnection[]): Map<string, ConnectionEnds>
```

Where every connection meets its shapes. Several on one side share it evenly, in the order of the shapes they lead to.

**`connectionLine`** · `src/frontend/lib/domain/diagramGeometry.ts:99-116` · function · ×3 files · ×3 uses

```ts
export function connectionLine({ start, end }: ConnectionEnds): ConnectionLine
```

A line in right angles, straight between ends that lie on one axis.

**`contentBounds`** · `src/frontend/lib/domain/canvasBounds.ts:40-50` · function · ×3 files · ×3 uses

```ts
export function contentBounds(document: CanvasDocument, ink = inkBounds(document.strokes)): Bounds | null
```

Null for an empty canvas. `ink` takes bounds of its strokes that are already known.

**`isFolderNode`** · `src/frontend/lib/domain/files.ts:23` · constant · ×3 files · ×8 uses

```ts
export const isFolderNode
```

Whether a tree node can hold others; a folder that was not listed yet has no `children`.

**`mountOf`** · `src/frontend/lib/domain/files.ts:15` · constant · ×3 files · ×7 uses

```ts
export const mountOf
```

**`pairMessages`** · `src/frontend/lib/domain/pairs.ts:15-22` · function · ×3 files · ×4 uses

```ts
export function pairMessages(messages: Message[]): Pair[]
```

A missing assistant reply is padded with an empty one.

**`parseFactoryAnswer`** · `src/frontend/lib/domain/factoryAnswers.ts:161-166` · function · ×3 files · ×3 uses

```ts
export function parseFactoryAnswer<A extends FactoryAnswerAction>(action: A, value: unknown, waveListParts: readonly WavesListPart[] = WAVES_LIST_FULL_PARTS): ParsedAnswer<FactoryAnswers[A]>
```

Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a `waves.list` call named.

**`piCustomText`** · `src/frontend/lib/domain/threads.ts:536-540` · function · ×3 files · ×3 uses

```ts
export function piCustomText(content: unknown): string
```

The text of a Pi custom message's `content`: a string, or the text blocks of a block list.

**`shapeAt`** · `src/frontend/lib/domain/diagramGeometry.ts:122-131` · function · ×3 files · ×4 uses

```ts
export function shapeAt(shapes: readonly CanvasShape[], { x, y }: Point, margin = 0): CanvasShape | undefined
```

The topmost shape under a point, `margin` around it included; a see-through one yields to a smaller shape it surrounds.

**`waveStageLabel`** · `src/frontend/lib/domain/factory.ts:197-200` · function · ×3 files · ×3 uses

```ts
export function waveStageLabel(wave: Pick<FactoryWave, "stage" | "reason" | "interrupted">): string
```

A wave's stage in words: "interrupted" replaces it, a blocked wave's reason follows it.

**`withoutDrawn`** · `src/frontend/lib/domain/canvasDocument.ts:214-221` · function · ×3 files · ×4 uses

```ts
export function withoutDrawn(doc: CanvasDocument, ids: ReadonlySet<string>): CanvasDocument
```

Removes the drawn entities in `ids`; a shape takes its connections with it.

**`zoomOffsetCamera`** · `src/frontend/lib/domain/viewport.ts:64-67` · function · ×3 files · ×3 uses

```ts
export function zoomOffsetCamera(camera: OffsetCamera, scale: number, from: Point, to: Point = from): OffsetCamera
```

Zooms to `scale`, bringing the world point shown at `from` to `to`.

**`A4_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:7` · constant · ×2 files · ×2 uses

```ts
export const A4_ASPECT
```

**`A4_WIDTH`** · `src/frontend/lib/domain/canvasDocument.ts:6` · constant · ×2 files · ×2 uses

```ts
export const A4_WIDTH
```

**`AgentIssue`** · `src/frontend/lib/domain/threads.ts:90` · type · ×2 files · ×2 uses

```ts
export type AgentIssue
```

Why an agent does not work as described; `text` is ready to show. It never blocks a start.

**`ArchitectureElement`** · `src/frontend/lib/domain/architecture.ts:6` · re-export · ×2 files · ×3 uses

Defined in [`src/c4/wire.ts`](../../c4/wire.ts.md#interface-ElementPayload)

**`AttachmentPatch`** · `src/frontend/lib/domain/canvasDocument.ts:61` · type · ×2 files · ×3 uses

```ts
export type AttachmentPatch
```

**`BrainstormFields`** · `src/frontend/lib/domain/brainstorm.ts:21-38` · interface · ×2 files · ×3 uses

```ts
export interface BrainstormFields extends Record<BrainstormRecordName, object>
```

The fields per record the frontend reads. `from` holds the ids of parent items; only links between specifications order plans.

- decision: answers the questions its `from` names
- plan: `factory_plans` is non-empty once the plan started
- specification: an empty `repo` is the brainstorm's repo; what it waits for is in `Brainstorm.work`

**`BrainstormPoint`** · `src/frontend/lib/domain/brainstorm.ts:49` · type · ×2 files · ×11 uses

```ts
export type BrainstormPoint
```

**`BrainstormSpecification`** · `src/frontend/lib/domain/brainstorm.ts:48` · type · ×2 files · ×3 uses

```ts
export type BrainstormSpecification
```

**`CANVAS_COLLECTIONS`** · `src/frontend/lib/domain/canvasDocument.ts:121` · constant · ×2 files · ×2 uses

```ts
export const CANVAS_COLLECTIONS
```

The document's entity arrays, in the order mutations are derived in.

**`CODING_AGENT_NAME`** · `src/frontend/lib/domain/threads.ts:102` · constant · ×2 files · ×4 uses

```ts
export const CODING_AGENT_NAME
```

The name clients show where no agent was chosen.

**`CanvasAcceptedBatch`** · `src/frontend/lib/domain/canvasDocument.ts:154-158` · interface · ×2 files · ×6 uses

```ts
export interface CanvasAcceptedBatch
```

**`CanvasMutation`** · `src/frontend/lib/domain/canvasDocument.ts:146-152` · interface · ×2 files · ×7 uses

```ts
export interface CanvasMutation
```

One canvas change: upsert sets `value` on entity `id`, delete omits it.

**`CanvasText`** · `src/frontend/lib/domain/canvasDocument.ts:64-73` · interface · ×2 files · ×3 uses

```ts
export interface CanvasText
```

A note in a resizable box, part of the export.

**`ConfigForm`** · `src/frontend/lib/domain/factory.ts:62` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](factory-answers/answers.ts.md#interface-ConfigForm)

**`Cursor`** · `src/frontend/lib/domain/threads.ts:26` · type · ×2 files · ×1 uses

```ts
export type Cursor
```

Opaque resume point of an event stream: subscribing with it replays every event after it.

**`DIAGRAM_COLORS`** · `src/frontend/lib/domain/canvasDocument.ts:77` · constant · ×2 files · ×2 uses

```ts
export const DIAGRAM_COLORS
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

**`EditResult`** · `src/frontend/lib/domain/memory.ts:24` · type · ×2 files · ×2 uses

```ts
export type EditResult
```

Outcome of one edit, in batch order; `id` is the new fact's id of an add.

**`EditableRecordKind`** · `src/frontend/lib/domain/brainstorm.ts:12` · type · ×2 files · ×4 uses

```ts
export type EditableRecordKind
```

The records a card edits; plan notes are only shown.

**`FactoryAnswers`** · `src/frontend/lib/domain/factoryAnswers.ts:12-25` · interface · ×2 files · ×3 uses

```ts
export interface FactoryAnswers
```

The checked answer of each action. `scripts/sync-factory-answers.sh` generates the check tables from it: run it after a change.

**`FactoryInsights`** · `src/frontend/lib/domain/factoryAnswers.ts:10` · type · ×2 files · ×6 uses

```ts
export type FactoryInsights
```

**`FactoryNotice`** · `src/frontend/lib/domain/factoryNotices.ts:12-23` · interface · ×2 files · ×6 uses

```ts
export interface FactoryNotice
```

**`FactoryPreview`** · `src/frontend/lib/domain/factory.ts:126` · type · ×2 files · ×4 uses

```ts
export type FactoryPreview
```

**`FactoryRoundTrigger`** · `src/frontend/lib/domain/factory.ts:129` · type · ×2 files · ×2 uses

```ts
export type FactoryRoundTrigger
```

What opened a round.

**`FactoryScout`** · `src/frontend/lib/domain/factory.ts:151` · type · ×2 files · ×2 uses

```ts
export type FactoryScout
```

**`FactoryShownState`** · `src/frontend/lib/domain/factory.ts:72` · type · ×2 files · ×8 uses

```ts
export type FactoryShownState
```

A task's state as shown: `starting` while the factory has none yet.

**`FactoryTaskDetail`** · `src/frontend/lib/domain/factory.ts:99` · type · ×2 files · ×3 uses

```ts
export type FactoryTaskDetail
```

**`FactoryTimelineData`** · `src/frontend/lib/domain/factory.ts:130` · type · ×2 files · ×5 uses

```ts
export type FactoryTimelineData
```

**`FactoryWave`** · `src/frontend/lib/domain/factory.ts:147` · type · ×2 files · ×2 uses

```ts
export type FactoryWave
```

Tasks on one branch, reviewed and merged as a whole.

**`FactoryWaveListParts`** · `src/frontend/lib/domain/factory.ts:159-161` · type · ×2 files · ×5 uses

```ts
export type FactoryWaveListParts
```

`waves.list` read with `parts`: only the parts asked for are there.

**`FileState`** · `src/frontend/lib/domain/repoMap.ts:2` · re-export · ×2 files · ×3 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](../../../packages/memory-store/ts/repo_map/notes/types.ts.md#interface-FileState)

**`FormChange`** · `src/frontend/lib/domain/factory.ts:62` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](factory-answers/answers.ts.md#interface-FormChange)

**`INHERITED_MODEL`** · `src/frontend/lib/domain/threads.ts:316` · constant · ×2 files · ×2 uses

```ts
export const INHERITED_MODEL
```

The model id a harness lists for its own pick, which names no model.

**`ImageRef`** · `src/frontend/lib/domain/threads.ts:31` · type · ×2 files · ×2 uses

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

**`MIN_SHAPE_HEIGHT`** · `src/frontend/lib/domain/canvasDocument.ts:82` · constant · ×2 files · ×3 uses

```ts
export const MIN_SHAPE_HEIGHT
```

**`MIN_SHAPE_WIDTH`** · `src/frontend/lib/domain/canvasDocument.ts:81` · constant · ×2 files · ×3 uses

```ts
export const MIN_SHAPE_WIDTH
```

Resizing makes a shape no smaller.

**`Model`** · `src/frontend/lib/domain/threads.ts:48` · type · ×2 files · ×1 uses

```ts
export type Model
```

**`NestedCallState`** · `src/frontend/lib/domain/threads.ts:511` · type · ×2 files · ×3 uses

```ts
export type NestedCallState
```

**`NestedCanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:40-44` · type · ×2 files · ×3 uses

```ts
export type NestedCanvasAttachment
```

**`NoticeLevel`** · `src/frontend/lib/domain/threads.ts:33` · type · ×2 files · ×1 uses

```ts
export type NoticeLevel
```

**`PREVIEW_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:376` · constant · ×2 files · ×3 uses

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

**`PromptMeta`** · `src/frontend/lib/domain/types.ts:154` · type · ×2 files · ×3 uses

```ts
export type PromptMeta
```

**`Routes`** · `src/frontend/lib/domain/edgeRouting.ts:51` · type · ×2 files · ×6 uses

```ts
export type Routes
```

Routes by connection id; a connection that cannot be routed is missing.

**`SHELL_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:348` · constant · ×2 files · ×2 uses

```ts
export const SHELL_UI_PART_TOOL
```

The tool name of the part a `!` or `!!` run of a thread records.

**`ShapeKind`** · `src/frontend/lib/domain/canvasDocument.ts:75` · type · ×2 files · ×5 uses

```ts
export type ShapeKind
```

**`ShownField`** · `src/frontend/lib/domain/factory.ts:62` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](factory-answers/answers.ts.md#interface-ShownField)

**`Side`** · `src/frontend/lib/domain/edgeRouting.ts:12` · type · ×2 files · ×2 uses

```ts
export type Side
```

**`SubagentReport`** · `src/frontend/lib/domain/threads.ts:258` · type · ×2 files · ×2 uses

```ts
export type SubagentReport
```

**`TaskDefinition`** · `src/frontend/lib/domain/schedules.ts:7` · type · ×2 files · ×3 uses

```ts
export type TaskDefinition
```

**`TaskRun`** · `src/frontend/lib/domain/schedules.ts:8` · type · ×2 files · ×2 uses

```ts
export type TaskRun
```

**`ToolNotice`** · `src/frontend/lib/domain/threads.ts:63-69` · interface · ×2 files · ×2 uses

```ts
export interface ToolNotice
```

A tool server's notice; `id` is unique per notice.

**`TopicEdit`** · `src/frontend/lib/domain/memory.ts:16-21` · type · ×2 files · ×2 uses

```ts
export type TopicEdit
```

One edit of a batch; `expect` on update is the text last seen, a different stored text fails with `conflict`.

**`TopicFact`** · `src/frontend/lib/domain/memory.ts:10` · type · ×2 files · ×2 uses

```ts
export type TopicFact
```

A fact of a topic; `at`, `by` and `why` belong to its last change.

**`UsageGranularity`** · `src/frontend/lib/domain/usageReport.ts:5` · type · ×2 files · ×3 uses

```ts
export type UsageGranularity
```

**`UsageReport`** · `src/frontend/lib/domain/usageReport.ts:9-38` · interface · ×2 files · ×7 uses

```ts
export interface UsageReport
```

**`UsageTimeRange`** · `src/frontend/lib/domain/usageReport.ts:4` · type · ×2 files · ×4 uses

```ts
export type UsageTimeRange
```

**`WIDGET_ERROR_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:406` · constant · ×2 files · ×2 uses

```ts
export const WIDGET_ERROR_UI_PART_TOOL
```

**`WIDGET_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:375` · constant · ×2 files · ×3 uses

```ts
export const WIDGET_UI_PART_TOOL
```

The tool whose parts are widgets: HTML pages the agent shows the user.

**`WORKBENCH_KINDS`** · `src/frontend/lib/domain/workbench.ts:6` · constant · ×2 files · ×2 uses

```ts
export const WORKBENCH_KINDS: readonly WorkbenchKind[]
```

**`WorktreeList`** · `src/frontend/lib/domain/files.ts:47` · type · ×2 files · ×2 uses

```ts
export type WorktreeList
```

A mount's worktrees; `is_clone`: the mount holds a `.git` folder, only clones have worktrees.

**`ZETTELKASTEN_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:396` · constant · ×2 files · ×2 uses

```ts
export const ZETTELKASTEN_UI_PART_TOOL
```

**`ZoomAnchor`** · `src/frontend/lib/domain/viewport.ts:15` · type · ×2 files · ×2 uses

```ts
export type ZoomAnchor
```

**`arrowHeadPath`** · `src/frontend/lib/domain/edgeRouting.ts:309-316` · function · ×2 files · ×2 uses

```ts
export function arrowHeadPath(tip: Point, from: Point): string
```

Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side.

**`attachmentHeight`** · `src/frontend/lib/domain/canvasBounds.ts:11-15` · function · ×2 files · ×2 uses

```ts
export function attachmentHeight(attachment: CanvasAttachment): number
```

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

**`filePreviewOf`** · `src/frontend/lib/domain/threads.ts:390-394` · function · ×2 files · ×3 uses

```ts
export function filePreviewOf(content: unknown): ShownFilePreview | null
```

**`firstNamedModel`** · `src/frontend/lib/domain/threads.ts:319-321` · function · ×2 files · ×2 uses

```ts
export function firstNamedModel(harness: Harness): Model | undefined
```

A harness's first model that names a model, else its first.

**`hasWaveSummary`** · `src/frontend/lib/domain/factoryNotices.ts:128-130` · function · ×2 files · ×3 uses

```ts
export function hasWaveSummary(notice: FactoryNotice): boolean
```

Whether the notice's body is a merged wave's summary, written for the user.

**`injectedContextLabel`** · `src/frontend/lib/domain/threads.ts:497-500` · function · ×2 files · ×2 uses

```ts
export function injectedContextLabel(item: InjectedContextItem): string
```

The one line an injected context shows.

**`inkBounds`** · `src/frontend/lib/domain/canvasBounds.ts:17-23` · function · ×2 files · ×2 uses

```ts
export function inkBounds(strokes: readonly StrokeData[]): Bounds | null
```

**`isRejecting`** · `src/frontend/lib/domain/severities.ts:10` · constant · ×2 files · ×2 uses

```ts
export const isRejecting
```

**`isSeeThrough`** · `src/frontend/lib/domain/diagramGeometry.ts:119` · constant · ×2 files · ×2 uses

```ts
export const isSeeThrough
```

Whether what lies under the shape shows through it and can be pressed there.

**`nestedCallDepths`** · `src/frontend/lib/domain/threads.ts:519-523` · function · ×2 files · ×2 uses

```ts
export function nestedCallDepths(calls: readonly NestedToolCall[]): Map<string, number>
```

Each nested call's depth below the row's own call: 0 for a call the row's tool made itself.

**`nestedCallState`** · `src/frontend/lib/domain/threads.ts:513-516` · function · ×2 files · ×2 uses

```ts
export function nestedCallState(call: NestedToolCall): NestedCallState
```

**`newestWidgets`** · `src/frontend/lib/domain/threads.ts:437-440` · function · ×2 files · ×2 uses

```ts
export function newestWidgets(parts: readonly UiPart[]): Map<string, ThreadWidget>
```

The newest version of every widget, by id.

**`offsetToCamera`** · `src/frontend/lib/domain/viewport.ts:25-31` · function · ×2 files · ×3 uses

```ts
export function offsetToCamera(offset: Point, scale: number, viewport: ViewportSize): InfiniteViewportCamera
```

**`plotTitleOf`** · `src/frontend/lib/domain/threads.ts:380-382` · function · ×2 files · ×2 uses

```ts
export function plotTitleOf(content: unknown): string | null
```

The name of the plot a part's content shows, null for any other content.

**`polylineMidpoint`** · `src/frontend/lib/domain/edgeRouting.ts:294-306` · function · ×2 files · ×2 uses

```ts
export function polylineMidpoint(points: readonly Point[]): Point
```

The point halfway along a polyline.

**`poolMessageOf`** · `src/frontend/lib/domain/threads.ts:482-494` · function · ×2 files · ×2 uses

```ts
export function poolMessageOf(item: InjectedContextItem): { label: string; markdown: string } | null
```

A message of another agent as people read it: its sender, and its Markdown without the ids; null for any other injection.

**`sessionRowId`** · `src/frontend/lib/domain/threads.ts:23` · constant · ×2 files · ×2 uses

```ts
export const sessionRowId
```

Id of a session's sidebar row.

**`sessionSkillText`** · `src/frontend/lib/domain/threads.ts:242-245` · function · ×2 files · ×2 uses

```ts
export function sessionSkillText(text: string, commands: readonly Pick<ThreadCommand, "name">[]): string
```

`text` with a `$<name>` call of a skill only the session itself offers as `/skill:<name>`, how the harness expands it.

**`shellRunOf`** · `src/frontend/lib/domain/threads.ts:362-372` · function · ×2 files · ×2 uses

```ts
export function shellRunOf(content: unknown): ShellRun | null
```

The run a `shell` part's content holds; null for content without a command.

**`shownFiles`** · `src/frontend/lib/domain/threads.ts:443-446` · function · ×2 files · ×2 uses

```ts
export function shownFiles(parts: readonly UiPart[]): ShownFilePreview[]
```

The files the agent showed, each with its newest title.

**`threadTurnKey`** · `src/frontend/lib/domain/threads.ts:210-212` · function · ×2 files · ×3 uses

```ts
export function threadTurnKey(firstItem: ThreadItem): string
```

The key of the turn that `firstItem` opens: a turn starts at each user item, or at the transcript's first item.

**`widgetErrorOf`** · `src/frontend/lib/domain/threads.ts:415-419` · function · ×2 files · ×2 uses

```ts
export function widgetErrorOf(content: unknown): ThreadWidgetError | null
```

**`widgetOf`** · `src/frontend/lib/domain/threads.ts:429-434` · function · ×2 files · ×3 uses

```ts
export function widgetOf(content: unknown): ThreadWidget | null
```

The widget version a part's content holds, null for any other content.

**`writtenNoteOf`** · `src/frontend/lib/domain/threads.ts:399-404` · function · ×2 files · ×2 uses

```ts
export function writtenNoteOf(content: unknown): { name: string; title: string; summary: string } | null
```

The zettelkasten note a part's content says was written, null for any other content.

**`ArchitectureTreeEntry`** · `src/frontend/lib/domain/architecture.ts:8` · re-export · ×1 files · ×3 uses

Defined in [`src/c4/wire.ts`](../../c4/wire.ts.md#interface-TreeEntry)

**`AttachmentKind`** · `src/frontend/lib/domain/canvasDocument.ts:59` · type · ×1 files · ×2 uses

```ts
export type AttachmentKind
```

**`BRAINSTORM_DIFF_TYPE`** · `src/frontend/lib/domain/brainstorm.ts:71` · constant · ×1 files · ×1 uses

```ts
export const BRAINSTORM_DIFF_TYPE
```

The Pi custom message type of the diff the supervisor received at a turn.

**`BackendConfig`** · `src/frontend/lib/domain/types.ts:150` · type · ×1 files · ×1 uses

```ts
export type BackendConfig
```

**`BrainstormDetails`** · `src/frontend/lib/domain/brainstorm.ts:66` · type · ×1 files · ×2 uses

```ts
export type BrainstormDetails
```

The `brainstorm.details` answer: loads the parts that `settledPlans` names.

**`BrainstormIdea`** · `src/frontend/lib/domain/brainstorm.ts:44` · type · ×1 files · ×2 uses

```ts
export type BrainstormIdea
```

**`BrainstormPlan`** · `src/frontend/lib/domain/brainstorm.ts:47` · type · ×1 files · ×4 uses

```ts
export type BrainstormPlan
```

**`BrainstormPlanPart`** · `src/frontend/lib/domain/brainstorm.ts:61-64` · type · ×1 files · ×1 uses

```ts
export type BrainstormPlanPart
```

What hangs under one ended plan.

**`BrainstormQuestion`** · `src/frontend/lib/domain/brainstorm.ts:45` · type · ×1 files · ×1 uses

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

**`CODEMODE_TOOL`** · `src/frontend/lib/domain/threads.ts:503` · constant · ×1 files · ×2 uses

```ts
export const CODEMODE_TOOL
```

Pi's tool that runs a JavaScript script, whose tool calls are the call's nested calls.

**`COLLECTION_KIND`** · `src/frontend/lib/domain/canvasDocument.ts:136-143` · constant · ×1 files · ×1 uses

```ts
export const COLLECTION_KIND: Record<CanvasCollection, CanvasEntityKind>
```

**`CORNER_RADIUS`** · `src/frontend/lib/domain/edgeRouting.ts:318` · constant · ×1 files · ×1 uses

```ts
export const CORNER_RADIUS
```

**`CanvasSnapshot`** · `src/frontend/lib/domain/canvasDocument.ts:160-163` · interface · ×1 files · ×2 uses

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

**`DIFF_RECORDS`** · `src/frontend/lib/domain/brainstorm.ts:76` · constant · ×1 files · ×1 uses

```ts
export const DIFF_RECORDS
```

**`DirectoryPage`** · `src/frontend/lib/domain/repoMap.ts:2` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-DirectoryPage)

**`EDITABLE_FIELDS`** · `src/frontend/lib/domain/brainstorm.ts:85-98` · constant · ×1 files · ×3 uses

```ts
export const EDITABLE_FIELDS: EditableFields
```

The title field and text fields a card edits, per record.

**`ExplorerEvent`** · `src/frontend/lib/domain/repoMap.ts:2` · re-export · ×1 files · ×3 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-ExplorerEvent)

**`FACTORY_TIERS`** · `src/frontend/lib/domain/factory.ts:40` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_TIERS
```

**`FactoryActionName`** · `src/frontend/lib/domain/factory.ts:15` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/factory-answers/action-names.ts`](factory-answers/action-names.ts.md#interface-FactoryActionName)

**`FactoryAnswerAction`** · `src/frontend/lib/domain/factoryAnswers.ts:26` · type · ×1 files · ×1 uses

```ts
export type FactoryAnswerAction
```

**`FactoryConfig`** · `src/frontend/lib/domain/factory.ts:65-67` · interface · ×1 files · ×2 uses

```ts
export interface FactoryConfig
```

`config.get`: whether the repo has a `factory.yaml`.

**`FactoryModelList`** · `src/frontend/lib/domain/factory.ts:29-31` · interface · ×1 files · ×2 uses

```ts
export interface FactoryModelList
```

`models.get` and `models.set`: the `provider/model` ids, the only ones a task may use.

**`FactoryOrchestrator`** · `src/frontend/lib/domain/factory.ts:153` · type · ×1 files · ×1 uses

```ts
export type FactoryOrchestrator
```

A wave's orchestrator; `wave`, its wave's id, is its key.

**`FactoryPlan`** · `src/frontend/lib/domain/factory.ts:173` · type · ×1 files · ×1 uses

```ts
export type FactoryPlan
```

**`FactoryPlanSpecification`** · `src/frontend/lib/domain/factory.ts:175` · type · ×1 files · ×1 uses

```ts
export type FactoryPlanSpecification
```

`cost` is in dollars, `waves` are tags, oldest first.

**`FactoryPlanWave`** · `src/frontend/lib/domain/factory.ts:177` · type · ×1 files · ×3 uses

```ts
export type FactoryPlanWave
```

`cost` is in dollars.

**`FactoryPromotion`** · `src/frontend/lib/domain/factory.ts:19` · type · ×1 files · ×1 uses

```ts
export type FactoryPromotion
```

**`FactoryReleaseStatus`** · `src/frontend/lib/domain/factory.ts:20` · type · ×1 files · ×6 uses

```ts
export type FactoryReleaseStatus
```

**`FactoryRepoAdd`** · `src/frontend/lib/domain/factory.ts:23-26` · interface · ×1 files · ×1 uses

```ts
export interface FactoryRepoAdd
```

`repos.add`: the repo it registered (the primary checkout of the path given) and every registered one.

**`FactoryRepoSettings`** · `src/frontend/lib/domain/factory.ts:54-59` · interface · ×1 files · ×6 uses

```ts
export interface FactoryRepoSettings
```

`settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`.

**`FactoryResolvedSettings`** · `src/frontend/lib/domain/factory.ts:49` · type · ×1 files · ×1 uses

```ts
export type FactoryResolvedSettings
```

A repo's settings over the defaults.

**`FactoryRoles`** · `src/frontend/lib/domain/factory.ts:46` · type · ×1 files · ×2 uses

```ts
export type FactoryRoles
```

The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default.

**`FactoryTaskAction`** · `src/frontend/lib/domain/factory.ts:17` · type · ×1 files · ×1 uses

```ts
export type FactoryTaskAction
```

**`FactoryTaskCommand`** · `src/frontend/lib/domain/factory.ts:118` · type · ×1 files · ×3 uses

```ts
export type FactoryTaskCommand
```

The `tasks.<command>` actions that take the task id alone.

**`FactoryTaskOverrides`** · `src/frontend/lib/domain/factory.ts:106` · type · ×1 files · ×1 uses

```ts
export type FactoryTaskOverrides
```

Settings over the repo's for one new task.

**`FactoryTaskRemoval`** · `src/frontend/lib/domain/factory.ts:121-124` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTaskRemoval
```

`tasks.remove`; `dropped` names the work that `force` discarded.

**`FactoryTaskStart`** · `src/frontend/lib/domain/factory.ts:108-115` · interface · ×1 files · ×3 uses

```ts
export interface FactoryTaskStart
```

**`FactoryTier`** · `src/frontend/lib/domain/factory.ts:36` · type · ×1 files · ×1 uses

```ts
export type FactoryTier
```

**`FactoryTimeline`** · `src/frontend/lib/domain/factory.ts:135-138` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTimeline
```

`tasks.timeline`: the entries after `since`, `next` the cursor for the following read.

**`FactoryWaveList`** · `src/frontend/lib/domain/factory.ts:155` · type · ×1 files · ×2 uses

```ts
export type FactoryWaveList
```

`waves.list`; `brainstorm` is null outside a factory session.

**`FactoryWaveMessage`** · `src/frontend/lib/domain/factory.ts:180-183` · interface · ×1 files · ×1 uses

```ts
export interface FactoryWaveMessage
```

`waves.message`; `question` is the orchestrator's question the message answered, null when none was open.

**`FactoryWaveReview`** · `src/frontend/lib/domain/factory.ts:145` · type · ×1 files · ×3 uses

```ts
export type FactoryWaveReview
```

A review of a wave's whole diff.

**`FactoryWaveTask`** · `src/frontend/lib/domain/factory.ts:143` · type · ×1 files · ×1 uses

```ts
export type FactoryWaveTask
```

A declared task of a wave; `taskId` is set once it started, its state is `pending` before.

**`FileInterface`** · `src/frontend/lib/domain/repoMap.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](../../../packages/memory-store/ts/repo_map/notes/types.ts.md#interface-FileInterface)

**`Frequency`** · `src/frontend/lib/domain/schedules.ts:11` · type · ×1 files · ×2 uses

```ts
export type Frequency
```

**`ImportedFrom`** · `src/frontend/lib/domain/threads.ts:230` · type · ×1 files · ×0 uses

```ts
export type ImportedFrom
```

The original session file (absolute `path`); `continuable` false: the thread can only be read.

**`Interruption`** · `src/frontend/lib/domain/threads.ts:78` · type · ×1 files · ×1 uses

```ts
export type Interruption
```

What a stop answers: the messages that waited, and why the turn still runs if it could not be stopped.

**`KanbanCard`** · `src/frontend/lib/domain/projects.ts:19` · type · ×1 files · ×4 uses

```ts
export type KanbanCard
```

**`KanbanColumnId`** · `src/frontend/lib/domain/projects.ts:17` · type · ×1 files · ×12 uses

```ts
export type KanbanColumnId
```

**`LatexPrimitive`** · `src/frontend/lib/domain/latex.ts:42` · type · ×1 files · ×4 uses

```ts
export type LatexPrimitive
```

One slide of a template set: `id` is `<group>/<name>`, `text` the frame to insert, `preview` the version of its preview image, null without one.

**`MONTH_DAYS`** · `src/frontend/lib/domain/schedules.ts:38` · constant · ×1 files · ×1 uses

```ts
export const MONTH_DAYS
```

The days every month has: cron skips the months without a 29th, 30th or 31st.

**`MaybeKnown`** · `src/frontend/lib/domain/factory.ts:205` · type · ×1 files · ×1 uses

```ts
export type MaybeKnown
```

**`Overrule`** · `src/frontend/lib/domain/decisions.ts:6` · type · ×1 files · ×2 uses

```ts
export type Overrule
```

**`OverruleRequest`** · `src/frontend/lib/domain/decisions.ts:11` · type · ×1 files · ×1 uses

```ts
export type OverruleRequest
```

`session` as the entry shows it: the entries live in the factory, listed per session.

**`ProcessExit`** · `src/frontend/lib/domain/threads.ts:451-458` · interface · ×1 files · ×4 uses

```ts
export interface ProcessExit
```

How a background process ended.

**`ReasoningLevels`** · `src/frontend/lib/domain/types.ts:142` · type · ×1 files · ×1 uses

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

**`ScheduleDraft`** · `src/frontend/lib/domain/schedules.ts:14-28` · interface · ×1 files · ×4 uses

```ts
export interface ScheduleDraft
```

What the form holds; only the fields of its `frequency` count.

**`SearchIndex`** · `src/frontend/lib/domain/repoMap.ts:2` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-SearchIndex)

**`SelectionSource`** · `src/frontend/lib/domain/repoMap.ts:2` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-SelectionSource)

**`ShapeFill`** · `src/frontend/lib/domain/canvasDocument.ts:76` · type · ×1 files · ×1 uses

```ts
export type ShapeFill
```

**`ShellRun`** · `src/frontend/lib/domain/threads.ts:351-359` · interface · ×1 files · ×2 uses

```ts
export interface ShellRun
```

A finished `!` or `!!` run; `context`: its output is for the agent too, `contextPending` until the next message took it along.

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

**`TERMINAL_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:448` · constant · ×1 files · ×2 uses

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

**`ThinkingLevel`** · `src/frontend/lib/domain/threads.ts:30` · type · ×1 files · ×0 uses

```ts
export type ThinkingLevel
```

**`ThreadActivity`** · `src/frontend/lib/domain/threads.ts:45` · type · ×1 files · ×1 uses

```ts
export type ThreadActivity
```

**`ThreadClientFrame`** · `src/frontend/lib/domain/threads.ts:269-271` · type · ×1 files · ×1 uses

```ts
export type ThreadClientFrame
```

**`ThreadConfiguration`** · `src/frontend/lib/domain/threads.ts:99` · type · ×1 files · ×1 uses

```ts
export type ThreadConfiguration
```

What a thread was started with and what that means now; `agent` is as at the start, `issues` are today's.

**`ThreadServerFrame`** · `src/frontend/lib/domain/threads.ts:273-292` · type · ×1 files · ×5 uses

```ts
export type ThreadServerFrame
```

**`ToolCallProgress`** · `src/frontend/lib/domain/types.ts:84-87` · interface · ×1 files · ×2 uses

```ts
export interface ToolCallProgress
```

`tool_progress` SSE payload: the updated stages of a running tool.

**`ToolCallResult`** · `src/frontend/lib/domain/types.ts:97-105` · interface · ×1 files · ×2 uses

```ts
export interface ToolCallResult
```

`tool_result` SSE payload; it carries no arguments or status.

**`ToolCallStarted`** · `src/frontend/lib/domain/types.ts:90-94` · interface · ×1 files · ×2 uses

```ts
export interface ToolCallStarted
```

`tool_call` SSE payload: the call the model made, before it runs.

**`ToolResult`** · `src/frontend/lib/domain/threads.ts:136-148` · interface · ×1 files · ×0 uses

```ts
export interface ToolResult
```

**`ToolSource`** · `src/frontend/lib/domain/types.ts:36-40` · interface · ×1 files · ×1 uses

```ts
export interface ToolSource
```

A cited source, without the evidence text that only the model sees.

**`Topic`** · `src/frontend/lib/domain/memory.ts:13` · type · ×1 files · ×1 uses

```ts
export type Topic
```

A topic with its facts.

**`TurnResult`** · `src/frontend/lib/domain/threads.ts:32` · type · ×1 files · ×1 uses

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

**`WireContextFold`** · `src/frontend/lib/domain/threads.ts:37` · type · ×1 files · ×1 uses

```ts
export type WireContextFold
```

A fold of the transcript items `from` to `to`, both included.

**`Worktree`** · `src/frontend/lib/domain/files.ts:44` · type · ×1 files · ×10 uses

```ts
export type Worktree
```

**`applyCanvasMutations`** · `src/frontend/lib/domain/canvasDocument.ts:166-182` · function · ×1 files · ×3 uses

```ts
export function applyCanvasMutations(document: CanvasDocument, mutations: CanvasMutation[]): CanvasDocument
```

Copy of `document` with the upserts and deletes applied in order; unaffected collections stay the same arrays.

**`bendThrough`** · `src/frontend/lib/domain/edgeBend.ts:29` · constant · ×1 files · ×3 uses

```ts
export const bendThrough
```

The bend that makes a connection pass level with `point`.

**`bendThrough`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](domain/edgeBend.ts.md#interface-bendThrough)

**`branchSyncTitle`** · `src/frontend/lib/domain/threads.ts:526-533` · function · ×1 files · ×1 uses

```ts
export function branchSyncTitle(text: string): string
```

One line for the user on the factory's message about changes it merged into the thread's branch.

**`browserTimezone`** · `src/frontend/lib/domain/schedules.ts:42` · constant · ×1 files · ×1 uses

```ts
export const browserTimezone
```

**`choiceOnServedHarness`** · `src/frontend/lib/domain/threads.ts:338-345` · function · ×1 files · ×1 uses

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

**`diffEntities`** · `src/frontend/lib/domain/canvasDocument.ts:332-349` · function · ×1 files · ×1 uses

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

**`drawingOf`** · `src/frontend/lib/domain/canvasDocument.ts:196-202` · function · ×1 files · ×3 uses

```ts
export function drawingOf({ strokes, shapes, connections }: CanvasDrawing, ids: ReadonlySet<string>): CanvasDrawing
```

The strokes and shapes in `ids`, with the connections that lead from one of these shapes to another.

**`edgeAttachments`** · `src/frontend/lib/domain/edgeRouting.ts:240-273` · function · ×1 files · ×2 uses

```ts
export function edgeAttachments(cards: readonly RouteCard[], edges: ReadonlyArray<Pick<RouteEdge, "id" | "source" | "target">>): Map<string, EdgeAttachment>
```

Unrouted ends for every edge, keyed by edge id: edges sharing a card side get their own point on it. An edge with an
endpoint missing from `cards` is omitted.

**`formatKnown`** · `src/frontend/lib/domain/factory.ts:207-209` · function · ×1 files · ×1 uses

```ts
export function formatKnown(value: MaybeKnown, format: (known: number) => string): string
```

**`frameHeight`** · `src/frontend/lib/domain/canvasBounds.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function frameHeight(frame: CanvasFrame): number
```

Image frames store no height: their bounds assume the fallback aspect

**`historyChanges`** · `src/frontend/lib/domain/canvasDocument.ts:365-372` · function · ×1 files · ×2 uses

```ts
export function historyChanges(before: CanvasDocument, after: CanvasDocument): CanvasHistoryChange[]
```

**`inkAndNotesInView`** · `src/frontend/lib/domain/canvasBounds.ts:26-37` · function · ×1 files · ×1 uses

```ts
export function inkAndNotesInView({ strokes, texts }: CanvasDocument, view: Bounds): Pick<CanvasDocument, "strokes" | "texts">
```

The strokes and text notes of `document` that `view` shows any part of.

**`isBrowserTool`** · `src/frontend/lib/domain/threads.ts:153` · constant · ×1 files · ×3 uses

```ts
export const isBrowserTool
```

**`isClearOfCards`** · `src/frontend/lib/domain/edgeRouting.ts:145-154` · function · ×1 files · ×1 uses

```ts
export function isClearOfCards(route: readonly Point[], cards: readonly Rect[]): boolean
```

Whether no segment of a right-angled route runs through a card.

**`isHtmlPath`** · `src/frontend/lib/domain/fileContent.ts:10-12` · function · ×1 files · ×1 uses

```ts
export function isHtmlPath(path: string): boolean
```

**`isModelSetByPlace`** · `src/frontend/lib/domain/threads.ts:111-113` · function · ×1 files · ×1 uses

```ts
export function isModelSetByPlace({ modelPlace }: ThreadDefaults): boolean
```

Whether the model is set by a place the user's most recently used model does not override: project, agent or thread.

**`isNewFileIn`** · `src/frontend/lib/domain/files.ts:36-39` · function · ×1 files · ×1 uses

```ts
export function isNewFileIn(folders: ListedFolder[], path: string): boolean
```

Whether `path` lies below one of `folders` without being in their listed trees yet: a file created since they were listed.
A file the tree hides on purpose (ignored, build output) counts as new every time.

**`isPathOfProject`** · `src/frontend/lib/domain/workbench.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function isPathOfProject(path: string, slug: string): boolean
```

Whether renaming the project `slug` moves the file at `path`: a stored, architecture or workbench file of it.

**`isShownState`** · `src/frontend/lib/domain/factory.ts:87` · constant · ×1 files · ×1 uses

```ts
export const isShownState
```

**`jsonEqual`** · `src/frontend/lib/domain/canvasDocument.ts:316-326` · function · ×1 files · ×7 uses

```ts
export function jsonEqual(a: unknown, b: unknown): boolean
```

Whether two values are the same JSON. Key order does not count: the server returns stored entities with reordered keys.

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

**`newScheduleDraft`** · `src/frontend/lib/domain/schedules.ts:49-53` · function · ×1 files · ×1 uses

```ts
export function newScheduleDraft(now: number): ScheduleDraft
```

**`omitKey`** · `src/frontend/lib/domain/canvasDocument.ts:245-247` · function · ×1 files · ×1 uses

```ts
export function omitKey<T extends object>(value: T, key: string): T
```

Copy of `value` without `key`; the type stays that of `value`.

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

**`processExitOf`** · `src/frontend/lib/domain/threads.ts:461-465` · function · ×1 files · ×2 uses

```ts
export function processExitOf(content: unknown): ProcessExit | null
```

The end a `processExit` part's content holds; null for any other content.

**`readSeverity`** · `src/frontend/lib/domain/severities.ts:16-18` · function · ×1 files · ×1 uses

```ts
export function readSeverity(name: unknown): Severity | null
```

The severity a name stands for, a former one included; null for a name that is none.

**`reframeCamera`** · `src/frontend/lib/domain/viewport.ts:70-74` · function · ×1 files · ×1 uses

```ts
export function reframeCamera(offset: Point, scale: number, previous: ViewportSize, next: ViewportSize, factor = 1): { offset: Point, scale: number }
```

Carries a view across a frame resize and a host zoom `factor`, keeping the world point at the frame's center centered.

**`relocatedProjectPath`** · `src/frontend/lib/domain/workbench.ts:41-46` · function · ×1 files · ×1 uses

```ts
export function relocatedProjectPath(path: string, oldSlug: string, newSlug: string): string
```

`path`, a file or a workbench folder of project `oldSlug`, as it is named once the project is `newSlug`; any other path stays.

**`relocatedWorkbenchPath`** · `src/frontend/lib/domain/workbench.ts:27-38` · function · ×1 files · ×1 uses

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

**`restoreHistory`** · `src/frontend/lib/domain/canvasDocument.ts:378-412` · function · ×1 files · ×2 uses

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

**`serializeCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:303-305` · function · ×1 files · ×1 uses

```ts
export function serializeCanvasDoc(doc: CanvasDocument): string
```

**`severityCountLabel`** · `src/frontend/lib/domain/severities.ts:21` · constant · ×1 files · ×1 uses

```ts
export const severityCountLabel
```

How many findings of a severity, e.g. "2 critical".

**`sidePoint`** · `src/frontend/lib/domain/diagramGeometry.ts:46-53` · function · ×1 files · ×1 uses

```ts
export function sidePoint(box: Rect, side: Side, share: number, gap: number): Point
```

The point on `side` of `box`, `share` of the way along it.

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

**`threadAgentName`** · `src/frontend/lib/domain/threads.ts:105-108` · function · ×1 files · ×1 uses

```ts
export function threadAgentName(summary: ThreadSummary): string | null
```

The agent a thread's header names: its agent's stored name, else `Coding`; null where neither is true (a role or an imported thread).

**`withDrawing`** · `src/frontend/lib/domain/canvasDocument.ts:204-211` · function · ×1 files · ×2 uses

```ts
export function withDrawing(doc: CanvasDocument, { strokes, shapes, connections }: CanvasDrawing): CanvasDocument
```

**`withoutToolHeading`** · `src/frontend/lib/domain/fileContent.ts:50-52` · function · ×1 files · ×1 uses

```ts
export function withoutToolHeading(text: string): string
```

A diagram tool's document without its heading, for a view that has no room for it.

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
