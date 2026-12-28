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
| [`edgeBend.ts`](domain/edgeBend.ts.md)                   | Where a connection's saved bend lies between its two cards, and the reverse; edgeRouting.ts passes all of it on to the… |
| [`edgeRouting.ts`](domain/edgeRouting.ts.md)             | Geometry of connection lines in diagrams, and the requests that have them routed around cards in the background |
| [`edgeRoutingWorker.ts`](domain/edgeRoutingWorker.ts.md) | The web worker that routes connections with libavoid (WebAssembly): right-angled routes that keep clear of every card a… |
| [`factory.ts`](domain/factory.ts.md)                     | Types of everything the agent factory answers, plus the shared figure formats and state words of its views |
| [`factoryAnswers.ts`](domain/factoryAnswers.ts.md)       | Checks the agent factory's answers before views use them, turning an unknown shape into one problem line |
| [`factoryNotices.ts`](domain/factoryNotices.ts.md)       | Reads the factory's notices out of the text its tool server wakes a thread with, which is written for the agent. |
| [`fileContent.ts`](domain/fileContent.ts.md)             | What kind of content a file's text is, decided from its path and text alone, so every view shows a file as the same… |
| [`files.ts`](domain/files.ts.md)                         | Types of browsed folders, worktrees, git and branch changes, and the check whether a file is new since a listing |
| [`histories.ts`](domain/histories.ts.md)                 | Types of saved chats and their branches as the chat history API returns them |
| [`historyFile.ts`](domain/historyFile.ts.md)             | Splits and builds the identifier of a saved chat: its file name, preceded by the project's slug for a project chat |
| [`jupyter.ts`](domain/jupyter.ts.md)                     | Types of the notebook kernel API: the Python environments on offer and the kernel running for a notebook |
| [`latex.ts`](domain/latex.ts.md)                         | Types of the LaTeX API: builds, projects, source-to-PDF jumps, slide templates and pasted images |
| [`memory.ts`](domain/memory.ts.md)                       | Types of the user memory: topics, the facts stored in them and the edits a person can make |
| [`memoryTool.ts`](domain/memoryTool.ts.md)               | Turns an agent's memory tool call into the readable summary and change lines shown in a transcript |
| [`pairs.ts`](domain/pairs.ts.md)                         | Groups chat messages into question and answer pairs and gives each pair a key that stays stable across edits |
| [`projects.ts`](domain/projects.ts.md)                   | Types of projects, their files and kanban cards, and the lookup of a file's display name within a project |
| [`schedules.ts`](domain/schedules.ts.md)                 | Scheduled tasks as their form shows them: the choices of a person ("Weekdays at 08:00") to and from the backend's… |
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
| [`Attachment`](domain/types.ts.md#interface-Attachment) | interface | ×26 | ×106 |  | `src/frontend/lib/domain/types.ts:19-38` |
| [`Point`](domain/edgeBend.ts.md#interface-Point) | interface | ×22 | ×75 |  | `src/frontend/lib/domain/edgeBend.ts:5` |
| [`Point`](domain/edgeBend.ts.md#interface-Point) | re-export | ×21 | ×71 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`ThreadSummary`](domain/threads.ts.md#interface-ThreadSummary) | type | ×19 | ×57 | A thread as lists and headers show it; `role` is null or absent for a plain coding thread. `harnessSessionId` is the… | `src/frontend/lib/domain/threads.ts:236` |
| [`ThreadItem`](domain/threads.ts.md#interface-ThreadItem) | type | ×17 | ×97 | The engine-neutral transcript item every agent view renders (contract thread-view). | `src/frontend/lib/domain/threads.ts:199-222` |
| [`formatCost`](domain/factory.ts.md#interface-formatCost) | function | ×16 | ×25 | `$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two. | `src/frontend/lib/domain/factory.ts:264-266` |
| [`CanvasDocument`](domain/canvasDocument.ts.md#interface-CanvasDocument) | interface | ×15 | ×51 |  | `src/frontend/lib/domain/canvasDocument.ts:78-85` |
| [`formatDuration`](domain/factory.ts.md#interface-formatDuration) | function | ×15 | ×32 | `42s`, `12m 34s`, `1h 5m`. | `src/frontend/lib/domain/factory.ts:277-284` |
| [`Message`](domain/types.ts.md#interface-Message) | type | ×13 | ×83 |  | `src/frontend/lib/domain/types.ts:153-160` |
| [`FactoryTask`](domain/factory.ts.md#interface-FactoryTask) | type | ×12 | ×40 | A task as a list shows it: a row of `tasks.list`, all its parser checks. The whole tasks an older factory lists are… | `src/frontend/lib/domain/factory.ts:116` |
| [`ModelRef`](domain/threads.ts.md#interface-ModelRef) | type | ×11 | ×21 | The model a thread runs: harness, model id and thinking level. | `src/frontend/lib/domain/threads.ts:92` |
| [`ProjectDocument`](domain/projects.ts.md#interface-ProjectDocument) | type | ×10 | ×31 | A project file; `name` is its display name, else its file name. A folder entry (`mime` "inode/directory", a promoted… | `src/frontend/lib/domain/projects.ts:13-16` |
| [`ModelsResponse`](domain/types.ts.md#interface-ModelsResponse) | type | ×9 | ×25 |  | `src/frontend/lib/domain/types.ts:173` |
| [`ProjectListItem`](domain/projects.ts.md#interface-ProjectListItem) | type | ×9 | ×16 | A listed project; `file_names` holds the display names it gives its files, by path (a file shown under its own name has… | `src/frontend/lib/domain/projects.ts:28` |
| [`TakenBackMessage`](domain/threads.ts.md#interface-TakenBackMessage) | type | ×9 | ×9 | A waiting message taken off the queue, to change and send again. | `src/frontend/lib/domain/threads.ts:89` |
| [`BrainstormRef`](domain/brainstorm.ts.md#interface-BrainstormRef) | type | ×8 | ×9 | The repository and store of a session's brainstorm. | `src/frontend/lib/domain/brainstorm.ts:93` |
| [`Harness`](domain/threads.ts.md#interface-Harness) | type | ×8 | ×10 | An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it… | `src/frontend/lib/domain/threads.ts:62` |
| [`OutgoingImage`](domain/threads.ts.md#interface-OutgoingImage) | type | ×8 | ×11 | An image the user attaches to a message, its bytes base64-encoded. | `src/frontend/lib/domain/threads.ts:264` |
| [`PlotFigure`](domain/types.ts.md#interface-PlotFigure) | interface | ×8 | ×12 | Plotly figure JSON exactly as `fig.to_json()` writes it; Plotly validates the interior. | `src/frontend/lib/domain/types.ts:49-53` |
| [`ThreadWorkspace`](domain/threads.ts.md#interface-ThreadWorkspace) | type | ×8 | ×26 | The factory workspace a thread works in: its branch, folder and state, the conflict, landing and review it has, what… | `src/frontend/lib/domain/threads.ts:270` |
| [`Usage`](domain/types.ts.md#interface-Usage) | type | ×8 | ×20 | `Usage` and `Message` are type aliases, not interfaces: only those fit the schema's loose dicts of a saved chat | `src/frontend/lib/domain/types.ts:13-17` |
| [`isArchitecturePath`](domain/architecturePaths.ts.md#interface-isArchitecturePath) | constant | ×8 | ×11 | Any `.c4` source in a project's workspace, nested folders included: `graph/&lt;slug>/backend/api.c4`. | `src/frontend/lib/domain/architecturePaths.ts:6` |
| [`ContextBreakdown`](domain/threads.ts.md#interface-ContextBreakdown) | type | ×7 | ×14 | Where the thread's context tokens go (`GET /threads/{id}/context-breakdown`); `estimated` parts are not measured. | `src/frontend/lib/domain/threads.ts:68` |
| [`EdgeStyle`](domain/edgeRouting.ts.md#interface-EdgeStyle) | type | ×7 | ×9 | How connections are drawn: a preference of the window or canvas hosting the graph. | `src/frontend/lib/domain/edgeRouting.ts:15` |
| [`Json`](domain/threads.ts.md#interface-Json) | type | ×7 | ×16 |  | `src/frontend/lib/domain/threads.ts:39` |
| [`RootDiffFiles`](domain/files.ts.md#interface-RootDiffFiles) | type | ×7 | ×12 |  | `src/frontend/lib/domain/files.ts:60` |
| [`ThreadId`](domain/threads.ts.md#interface-ThreadId) | type | ×7 | ×63 |  | `src/frontend/lib/domain/threads.ts:33` |
| [`architectureSlug`](domain/architecturePaths.ts.md#interface-architectureSlug) | constant | ×7 | ×7 | `graph/&lt;slug>/backend/api.c4` -> `&lt;slug>`. | `src/frontend/lib/domain/architecturePaths.ts:8` |
| [`formatTokens`](domain/factory.ts.md#interface-formatTokens) | function | ×7 | ×15 | `950`, `48.2k`, `3.1M`. | `src/frontend/lib/domain/factory.ts:269-274` |
| [`workbenchKindOf`](domain/workbench.ts.md#interface-workbenchKindOf) | function | ×7 | ×11 | The workbench kind of the file at `path` by its extension: `.tex .bib .sty .cls` LaTeX, `.md` Markdown, else null. | `src/frontend/lib/domain/workbench.ts:11-16` |
| [`ChatRequest`](domain/types.ts.md#interface-ChatRequest) | type | ×6 | ×12 | The chat stream's request (`POST /api/chat`). Narrowed from the schema: fields the backend defaults stay optional,… | `src/frontend/lib/domain/types.ts:169-171` |
| [`CheckpointId`](domain/threads.ts.md#interface-CheckpointId) | type | ×6 | ×6 |  | `src/frontend/lib/domain/threads.ts:35` |
| [`DiffStart`](domain/files.ts.md#interface-DiffStart) | type | ×6 | ×7 | What a branch's diff starts from: its target branch, or the commit its task or workspace started on. | `src/frontend/lib/domain/files.ts:11` |
| [`FileTreeNode`](domain/files.ts.md#interface-FileTreeNode) | type | ×6 | ×20 | A file-root node; a root node's `mount` is the registered mount, its `path` differs when one of its worktrees is shown. | `src/frontend/lib/domain/files.ts:14` |
| [`Rect`](domain/edgeBend.ts.md#interface-Rect) | interface | ×6 | ×15 |  | `src/frontend/lib/domain/edgeBend.ts:7-10` |
| [`Rect`](domain/edgeBend.ts.md#interface-Rect) | re-export | ×6 | ×15 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`ThreadImage`](domain/threads.ts.md#interface-ThreadImage) | interface | ×6 | ×10 | An image a transcript item shows, `url` under `/api/threads`. | `src/frontend/lib/domain/threads.ts:132-137` |
| [`ToolCallRecord`](domain/types.ts.md#interface-ToolCallRecord) | interface | ×6 | ×17 | A tool invocation the model made on its own, rendered as its own chat element. Unlike a QA pair it has no user turn: it… | `src/frontend/lib/domain/types.ts:118-130` |
| [`architectureSource`](domain/architecturePaths.ts.md#interface-architectureSource) | constant | ×6 | ×6 | `graph/&lt;slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace. | `src/frontend/lib/domain/architecturePaths.ts:10` |
| [`attachmentTraits`](domain/canvasAttachments.ts.md#interface-attachmentTraits) | constant | ×6 | ×6 | Everything that differs between attachment kinds, in one place. | `src/frontend/lib/domain/canvasAttachments.ts:19-25` |
| [`fileContentOf`](domain/fileContent.ts.md#interface-fileContentOf) | function | ×6 | ×6 |  | `src/frontend/lib/domain/fileContent.ts:54-61` |
| [`parseFactoryAnswer`](domain/factoryAnswers.ts.md#interface-parseFactoryAnswer) | function | ×6 | ×6 | Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a… | `src/frontend/lib/domain/factoryAnswers.ts:921-926` |
| [`parseHistoryFile`](domain/historyFile.ts.md#interface-parseHistoryFile) | function | ×6 | ×8 | Split `slug/filename` (project chat) into parts. A bare filename has no slug. | `src/frontend/lib/domain/historyFile.ts:2-8` |
| [`ArchitectureOperation`](domain/architecture.ts.md#interface-ArchitectureOperation) | type | ×5 | ×7 |  | `src/frontend/lib/domain/architecture.ts:97-118` |
| [`ArchitectureWorkspace`](domain/architecture.ts.md#interface-ArchitectureWorkspace) | type | ×5 | ×13 | `created`: per operation, the element id or new file path it created; the backend always sends it. | `src/frontend/lib/domain/architecture.ts:92-95` |
| [`Ask`](domain/decisions.ts.md#interface-Ask) | type | ×5 | ×12 | A structured ask; `answer` and `delivery` are null while it is open. | `src/frontend/lib/domain/decisions.ts:10` |
| [`BrainstormSpecification`](domain/brainstorm.ts.md#interface-BrainstormSpecification) | type | ×5 | ×9 |  | `src/frontend/lib/domain/brainstorm.ts:61` |
| [`CanvasAttachment`](domain/canvasDocument.ts.md#interface-CanvasAttachment) | type | ×5 | ×9 |  | `src/frontend/lib/domain/canvasDocument.ts:61` |
| [`CanvasFrame`](domain/canvasDocument.ts.md#interface-CanvasFrame) | interface | ×5 | ×5 |  | `src/frontend/lib/domain/canvasDocument.ts:20-27` |
| [`FactoryBoardWave`](domain/factory.ts.md#interface-FactoryBoardWave) | type | ×5 | ×16 | A row of the board's waves, with the fields the row of an older factory lacks. | `src/frontend/lib/domain/factory.ts:205` |
| [`ModelProvider`](domain/types.ts.md#interface-ModelProvider) | type | ×5 | ×16 |  | `src/frontend/lib/domain/types.ts:180` |
| [`NestedToolCall`](domain/threads.ts.md#interface-NestedToolCall) | interface | ×5 | ×7 | A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept. | `src/frontend/lib/domain/threads.ts:166-174` |
| [`PendingMessage`](domain/threads.ts.md#interface-PendingMessage) | type | ×5 | ×7 | A message sent as `steer` or `queue` (a follow-up) that the harness has not read yet. | `src/frontend/lib/domain/threads.ts:65` |
| [`SendMode`](domain/threads.ts.md#interface-SendMode) | type | ×5 | ×4 | `prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end. | `src/frontend/lib/domain/threads.ts:261` |
| [`ThreadWorkspaceState`](domain/threads.ts.md#interface-ThreadWorkspaceState) | type | ×5 | ×14 | A thread's factory workspace (`workspace` null: it has none) and its live preview (contract thread-workspaces). | `src/frontend/lib/domain/threads.ts:267` |
| [`TopicNode`](domain/memory.ts.md#interface-TopicNode) | type | ×5 | ×15 | A topic in the tree: `path` is slash-separated from the top (`coding/python`), `descriptor` its one-line description. | `src/frontend/lib/domain/memory.ts:11` |
| [`UiPart`](domain/threads.ts.md#interface-UiPart) | type | ×5 | ×13 | Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread"). `at` is an… | `src/frontend/lib/domain/threads.ts:228` |
| [`isTurnInProgress`](domain/threads.ts.md#interface-isTurnInProgress) | constant | ×5 | ×6 | A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up. | `src/frontend/lib/domain/threads.ts:129` |
| [`modelRefFor`](domain/threads.ts.md#interface-modelRefFor) | function | ×5 | ×7 | `model` of `harness` at `thinking` (medium when none), clamped to the model's ladder; null for a model without… | `src/frontend/lib/domain/threads.ts:316-319` |
| [`selectableHarnesses`](domain/threads.ts.md#interface-selectableHarnesses) | function | ×5 | ×6 | Harnesses a thread may start on or switch to: bare, available, with models. | `src/frontend/lib/domain/threads.ts:336-338` |
| [`AgentChoice`](domain/threads.ts.md#interface-AgentChoice) | type | ×4 | ×9 | An agent a new thread can start with (contract thread-agents); `source` may hold values this client does not know. | `src/frontend/lib/domain/threads.ts:103` |
| [`Brainstorm`](domain/brainstorm.ts.md#interface-Brainstorm) | type | ×4 | ×18 | The factory's `brainstorm.get` answer with each log's items narrowed to their record's fields and its graph's tokens… | `src/frontend/lib/domain/brainstorm.ts:76-83` |
| [`BrainstormItem`](domain/brainstorm.ts.md#interface-BrainstormItem) | type | ×4 | ×7 | An item of record `R`: meta always, record fields only when the factory wrote them (an old item lacks newer ones). | `src/frontend/lib/domain/brainstorm.ts:53-56` |
| [`BranchChanges`](domain/files.ts.md#interface-BranchChanges) | type | ×4 | ×5 | A branch's changes against where it branched off its target (a factory task's, a thread workspace's). | `src/frontend/lib/domain/files.ts:55` |
| [`BranchMeta`](domain/histories.ts.md#interface-BranchMeta) | type | ×4 | ×10 | `qa_count` is null when the chat's messages are malformed. | `src/frontend/lib/domain/histories.ts:11` |
| [`Checkpoint`](domain/threads.ts.md#interface-Checkpoint) | type | ×4 | ×8 | The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one. | `src/frontend/lib/domain/threads.ts:83` |
| [`DiffStatus`](domain/files.ts.md#interface-DiffStatus) | type | ×4 | ×8 |  | `src/frontend/lib/domain/files.ts:52` |
| [`FALLBACK_ASPECT`](domain/canvasDocument.ts.md#interface-FALLBACK_ASPECT) | constant | ×4 | ×5 |  | `src/frontend/lib/domain/canvasDocument.ts:10` |
| [`FactoryTimelineEntry`](domain/factory.ts.md#interface-FactoryTimelineEntry) | type | ×4 | ×8 | One entry of a task's timeline, discriminated on `kind`. | `src/frontend/lib/domain/factory.ts:166-168` |
| [`FactoryUsage`](domain/factory.ts.md#interface-FactoryUsage) | type | ×4 | ×8 | Tokens and dollars (rounded to cents) of model calls; `input` is uncached input tokens. | `src/frontend/lib/domain/factory.ts:110` |
| [`FactoryWaveDetail`](domain/factory.ts.md#interface-FactoryWaveDetail) | interface | ×4 | ×6 | `waves.get` answers `{ wave: FactoryWaveDetail }`. | `src/frontend/lib/domain/factory.ts:213-218` |
| [`FactoryWaveRow`](domain/factory.ts.md#interface-FactoryWaveRow) | type | ×4 | ×9 | A wave as one line of a listing, part `waveRows` of `waves.list`. | `src/frontend/lib/domain/factory.ts:203` |
| [`ModelDefaults`](domain/types.ts.md#interface-ModelDefaults) | type | ×4 | ×11 |  | `src/frontend/lib/domain/types.ts:178` |
| [`OpenSecretRequest`](domain/threads.ts.md#interface-OpenSecretRequest) | type | ×4 | ×5 | A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the… | `src/frontend/lib/domain/threads.ts:303` |
| [`PI_HARNESS`](domain/threads.ts.md#interface-PI_HARNESS) | constant | ×4 | ×8 | The engine's id of Pi as gigachad runs it: bare, loading only what the thread's role lists. | `src/frontend/lib/domain/threads.ts:322` |
| [`RootFile`](domain/files.ts.md#interface-RootFile) | type | ×4 | ×8 |  | `src/frontend/lib/domain/files.ts:8` |
| [`RouteCard`](domain/edgeRouting.ts.md#interface-RouteCard) | interface | ×4 | ×14 |  | `src/frontend/lib/domain/edgeRouting.ts:19-24` |
| [`TASK_STATE_LABELS`](domain/factory.ts.md#interface-TASK_STATE_LABELS) | constant | ×4 | ×5 |  | `src/frontend/lib/domain/factory.ts:89-100` |
| [`TexProject`](domain/latex.ts.md#interface-TexProject) | type | ×4 | ×6 | The LaTeX project a file belongs to. | `src/frontend/lib/domain/latex.ts:24` |
| [`ThreadUsage`](domain/threads.ts.md#interface-ThreadUsage) | type | ×4 | ×9 | The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none. | `src/frontend/lib/domain/threads.ts:86` |
| [`ToolStatusLine`](domain/threads.ts.md#interface-ToolStatusLine) | type | ×4 | ×7 | A tool server's status line set now on a thread (`GET /threads/{id}/tool-status`); a cleared line is absent. | `src/frontend/lib/domain/threads.ts:71` |
| [`TurnId`](domain/threads.ts.md#interface-TurnId) | type | ×4 | ×11 |  | `src/frontend/lib/domain/threads.ts:34` |
| [`canvasEntityId`](domain/canvasDocument.ts.md#interface-canvasEntityId) | function | ×4 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:154-156` |
| [`centre`](domain/edgeBend.ts.md#interface-centre) | constant | ×4 | ×4 |  | `src/frontend/lib/domain/edgeBend.ts:12` |
| [`centre`](domain/edgeBend.ts.md#interface-centre) | re-export | ×4 | ×4 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`opensInWorkbench`](domain/workbench.ts.md#interface-opensInWorkbench) | function | ×4 | ×5 | Whether storage key or disk path `path` opens in the workbench: a `.tex .bib .sty .cls` or `.md` file, except notes… | `src/frontend/lib/domain/workbench.ts:19-21` |
| [`parseCanvasDoc`](domain/canvasDocument.ts.md#interface-parseCanvasDoc) | function | ×4 | ×4 | Parse and migrate a saved canvas; blank text is a new, empty one. Throws for anything else that is no version 1 canvas,… | `src/frontend/lib/domain/canvasDocument.ts:234-244` |
| [`waveStageLabel`](domain/factory.ts.md#interface-waveStageLabel) | function | ×4 | ×4 | A wave's stage as the board and a Pi tab show it: interrupted over the stage, a blocked wave's reason after it. | `src/frontend/lib/domain/factory.ts:245-248` |
| [`A4_ASPECT`](domain/canvasDocument.ts.md#interface-A4_ASPECT) | constant | ×3 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:9` |
| [`ArchitectureView`](domain/architecture.ts.md#interface-ArchitectureView) | interface | ×3 | ×5 |  | `src/frontend/lib/domain/architecture.ts:46-59` |
| [`ArchitectureViewNode`](domain/architecture.ts.md#interface-ArchitectureViewNode) | interface | ×3 | ×3 |  | `src/frontend/lib/domain/architecture.ts:22-33` |
| [`AskAnswerChoice`](domain/decisions.ts.md#interface-AskAnswerChoice) | type | ×3 | ×4 | Exactly one: an option's index, or the owner's own non-empty text (the backend refuses anything else). | `src/frontend/lib/domain/decisions.ts:13` |
| [`BrainstormDecision`](domain/brainstorm.ts.md#interface-BrainstormDecision) | type | ×3 | ×12 |  | `src/frontend/lib/domain/brainstorm.ts:59` |
| [`BrainstormGraphNode`](domain/brainstorm.ts.md#interface-BrainstormGraphNode) | type | ×3 | ×51 |  | `src/frontend/lib/domain/brainstorm.ts:73` |
| [`BrainstormPoint`](domain/brainstorm.ts.md#interface-BrainstormPoint) | type | ×3 | ×12 |  | `src/frontend/lib/domain/brainstorm.ts:62` |
| [`CanvasMutation`](domain/canvasDocument.ts.md#interface-CanvasMutation) | interface | ×3 | ×8 | One canvas change: upsert sets `value` on entity `id`, delete omits it. | `src/frontend/lib/domain/canvasDocument.ts:111-117` |
| [`Capability`](domain/threads.ts.md#interface-Capability) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:40` |
| [`ContextUsage`](domain/threads.ts.md#interface-ContextUsage) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:54` |
| [`EditResult`](domain/memory.ts.md#interface-EditResult) | type | ×3 | ×3 | Outcome of one edit, in batch order; `id` is the new fact's id of an add. | `src/frontend/lib/domain/memory.ts:28` |
| [`EngineEvent`](domain/threads.ts.md#interface-EngineEvent) | type | ×3 | ×5 |  | `src/frontend/lib/domain/threads.ts:57` |
| [`FactoryAgentRow`](domain/factory.ts.md#interface-FactoryAgentRow) | type | ×3 | ×6 | One agent of the agents table; its tier is its launch's (`agent`), null before one is recorded. | `src/frontend/lib/domain/factory.ts:195` |
| [`FactoryTaskDetail`](domain/factory.ts.md#interface-FactoryTaskDetail) | type | ×3 | ×5 | `tasks.get`: the whole task, also a row of it. | `src/frontend/lib/domain/factory.ts:118` |
| [`KernelSpecs`](domain/jupyter.ts.md#interface-KernelSpecs) | type | ×3 | ×6 | `default`: the spec a notebook opens with when it names none. | `src/frontend/lib/domain/jupyter.ts:11` |
| [`NoticeAction`](domain/threads.ts.md#interface-NoticeAction) | type | ×3 | ×2 |  | `src/frontend/lib/domain/threads.ts:45` |
| [`PLOT_UI_PART_TOOL`](domain/threads.ts.md#interface-PLOT_UI_PART_TOOL) | constant | ×3 | ×3 |  | `src/frontend/lib/domain/threads.ts:391` |
| [`PiCatalog`](domain/types.ts.md#interface-PiCatalog) | type | ×3 | ×8 |  | `src/frontend/lib/domain/types.ts:182` |
| [`PiView`](domain/types.ts.md#interface-PiView) | type | ×3 | ×4 | What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null… | `src/frontend/lib/domain/types.ts:195-197` |
| [`ProviderUsageReport`](domain/types.ts.md#interface-ProviderUsageReport) | type | ×3 | ×7 |  | `src/frontend/lib/domain/types.ts:186` |
| [`RIGHTWARD_ROUTING`](domain/edgeRouting.ts.md#interface-RIGHTWARD_ROUTING) | constant | ×3 | ×3 | Of a left-to-right diagram with narrow gaps between its columns; its layout sizes those gaps by these. | `src/frontend/lib/domain/edgeRouting.ts:47` |
| [`SKILL_CALL`](domain/threads.ts.md#interface-SKILL_CALL) | constant | ×3 | ×3 | A text opening with a skill call, `$&lt;name>`; whether a skill has that name is for the library or the session to say. | `src/frontend/lib/domain/threads.ts:249` |
| [`ScheduledTask`](domain/schedules.ts.md#interface-ScheduledTask) | type | ×3 | ×22 |  | `src/frontend/lib/domain/schedules.ts:7` |
| [`ShortenedOutput`](domain/threads.ts.md#interface-ShortenedOutput) | interface | ×3 | ×3 | Where the whole of a shortened tool output is read (`fetchToolOutput`), and how long it is. | `src/frontend/lib/domain/threads.ts:140-144` |
| [`SkillSummary`](domain/threads.ts.md#interface-SkillSummary) | type | ×3 | ×2 | A skill of the user's library, called as `$&lt;name>`. | `src/frontend/lib/domain/threads.ts:258` |
| [`StoredImage`](domain/latex.ts.md#interface-StoredImage) | type | ×3 | ×9 | A pasted image stored on disk: its absolute `path`, its `placeholder_path` (image folder and file name) relative to the… | `src/frontend/lib/domain/latex.ts:36` |
| [`ThreadCommand`](domain/threads.ts.md#interface-ThreadCommand) | type | ×3 | ×2 | Narrowed: the schema allows a null `description`, the command menu expects text. | `src/frontend/lib/domain/threads.ts:246` |
| [`ThreadContextFold`](domain/threads.ts.md#interface-ThreadContextFold) | type | ×3 | ×2 | A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first. | `src/frontend/lib/domain/threads.ts:185-196` |
| [`ThreadDefaults`](domain/threads.ts.md#interface-ThreadDefaults) | type | ×3 | ×3 | What a new thread starts on without a model pick: the place resolver's one default, shaped like a `ModelRef`. | `src/frontend/lib/domain/threads.ts:95` |
| [`ThreadSearchResult`](domain/threads.ts.md#interface-ThreadSearchResult) | type | ×3 | ×3 | Narrowed: the schema allows a hit without an `itemId` (the engine names no item), the search UI expects one. | `src/frontend/lib/domain/threads.ts:242` |
| [`ThreadStatus`](domain/threads.ts.md#interface-ThreadStatus) | type | ×3 | ×7 | `waiting`: a dialog or secret request is open. | `src/frontend/lib/domain/threads.ts:126` |
| [`Topic`](domain/memory.ts.md#interface-Topic) | type | ×3 | ×3 | A topic with its facts. | `src/frontend/lib/domain/memory.ts:17` |
| [`TopicEdit`](domain/memory.ts.md#interface-TopicEdit) | type | ×3 | ×3 | One edit of a batch; `expect` on update is the text last seen, a different stored text fails with `conflict`. | `src/frontend/lib/domain/memory.ts:20-25` |
| [`TranscriptItem`](domain/threads.ts.md#interface-TranscriptItem) | type | ×3 | ×14 | The engine's item as the backend sends it: a long tool output shortened, then `outputChars` tells how long it is. | `src/frontend/lib/domain/threads.ts:51-53` |
| [`ViewportSize`](domain/viewport.ts.md#interface-ViewportSize) | interface | ×3 | ×6 |  | `src/frontend/lib/domain/viewport.ts:3-6` |
| [`WorkspacePreview`](domain/threads.ts.md#interface-WorkspacePreview) | type | ×3 | ×6 | A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the… | `src/frontend/lib/domain/threads.ts:273` |
| [`compactStateLabel`](domain/factory.ts.md#interface-compactStateLabel) | function | ×3 | ×4 | A task state's words in lower case for compact views; text that names no task state stays as it is. | `src/frontend/lib/domain/factory.ts:105-107` |
| [`emptyCanvasDoc`](domain/canvasDocument.ts.md#interface-emptyCanvasDoc) | function | ×3 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:150-152` |
| [`mountOf`](domain/files.ts.md#interface-mountOf) | constant | ×3 | ×8 | Registered path of a file-root node: its mount when set, else its own path. | `src/frontend/lib/domain/files.ts:17` |
| [`pairMessages`](domain/pairs.ts.md#interface-pairMessages) | function | ×3 | ×4 | Pair user/assistant messages, padding a missing assistant reply with an empty one. | `src/frontend/lib/domain/pairs.ts:14-21` |
| [`piCustomText`](domain/threads.ts.md#interface-piCustomText) | function | ×3 | ×3 | The text of a Pi custom message's `content`: a string, or the text blocks of a block list. | `src/frontend/lib/domain/threads.ts:553-557` |
| [`A4_WIDTH`](domain/canvasDocument.ts.md#interface-A4_WIDTH) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:8` |
| [`AgentIssue`](domain/threads.ts.md#interface-AgentIssue) | type | ×2 | ×2 | Why an agent does not work as described; `text` is ready to show. It never blocks a start. | `src/frontend/lib/domain/threads.ts:100` |
| [`ArchitectureElement`](domain/architecture.ts.md#interface-ArchitectureElement) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/architecture.ts:11-20` |
| [`AttachmentPatch`](domain/canvasDocument.ts.md#interface-AttachmentPatch) | type | ×2 | ×3 | Fields a placed attachment window may change. | `src/frontend/lib/domain/canvasDocument.ts:65` |
| [`BrainstormFields`](domain/brainstorm.ts.md#interface-BrainstormFields) | interface | ×2 | ×3 | The fields per record, the factory's items narrowed to what the frontend reads. Refs are item ids; `from` (parent ids)… | `src/frontend/lib/domain/brainstorm.ts:34-51` |
| [`BrainstormGraphTokens`](domain/brainstorm.ts.md#interface-BrainstormGraphTokens) | type | ×2 | ×2 | A graph node's tokens; `cacheRead` and `cacheWrite` absent from an older factory (unknown). | `src/frontend/lib/domain/brainstorm.ts:72` |
| [`BrainstormIdea`](domain/brainstorm.ts.md#interface-BrainstormIdea) | type | ×2 | ×4 |  | `src/frontend/lib/domain/brainstorm.ts:57` |
| [`CANVAS_COLLECTIONS`](domain/canvasDocument.ts.md#interface-CANVAS_COLLECTIONS) | constant | ×2 | ×2 | The document's id-keyed entity arrays. Order is the order mutations are derived in. | `src/frontend/lib/domain/canvasDocument.ts:90` |
| [`CODING_AGENT_NAME`](domain/threads.ts.md#interface-CODING_AGENT_NAME) | constant | ×2 | ×4 | The name clients show where no agent was chosen. | `src/frontend/lib/domain/threads.ts:112` |
| [`CanvasAcceptedBatch`](domain/canvasDocument.ts.md#interface-CanvasAcceptedBatch) | interface | ×2 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:119-123` |
| [`CanvasText`](domain/canvasDocument.ts.md#interface-CanvasText) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:67-76` |
| [`ConfigForm`](factory-answers/answers.ts.md#interface-ConfigForm) | re-export | ×2 | ×5 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:77` |
| [`Cursor`](domain/threads.ts.md#interface-Cursor) | type | ×2 | ×1 | Opaque resume point of an event stream: subscribing with it replays every event after it. | `src/frontend/lib/domain/threads.ts:37` |
| [`DecidedEntry`](domain/decisions.ts.md#interface-DecidedEntry) | type | ×2 | ×8 | A decision taken without the owner; `id` is `recorded:&lt;uuid>` or `factory:&lt;key>`. | `src/frontend/lib/domain/decisions.ts:18` |
| [`DialogRequest`](domain/threads.ts.md#interface-DialogRequest) | type | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:55` |
| [`DirectoryListing`](domain/files.ts.md#interface-DirectoryListing) | type | ×2 | ×2 | Subdirectories of `path` on the backend host; `parent` is null at the filesystem root. | `src/frontend/lib/domain/files.ts:45` |
| [`EdgeAttachment`](domain/edgeRouting.ts.md#interface-EdgeAttachment) | interface | ×2 | ×4 |  | `src/frontend/lib/domain/edgeRouting.ts:221-224` |
| [`EditableRecordKind`](domain/brainstorm.ts.md#interface-EditableRecordKind) | type | ×2 | ×4 | The records a card edits; plan notes are only shown. | `src/frontend/lib/domain/brainstorm.ts:23` |
| [`FactoryAnswers`](domain/factoryAnswers.ts.md#interface-FactoryAnswers) | interface | ×2 | ×2 | What each action's parser returns. | `src/frontend/lib/domain/factoryAnswers.ts:29-33` |
| [`FactoryNotice`](domain/factoryNotices.ts.md#interface-FactoryNotice) | interface | ×2 | ×6 |  | `src/frontend/lib/domain/factoryNotices.ts:15-26` |
| [`FactoryPlan`](domain/factory.ts.md#interface-FactoryPlan) | type | ×2 | ×3 | `plans.get {plan: &lt;store>}`. | `src/frontend/lib/domain/factory.ts:221` |
| [`FactoryPreview`](domain/factory.ts.md#interface-FactoryPreview) | type | ×2 | ×4 |  | `src/frontend/lib/domain/factory.ts:147` |
| [`FactoryRoundTrigger`](domain/factory.ts.md#interface-FactoryRoundTrigger) | type | ×2 | ×2 | What opened a round; `hooks` only in rounds an older factory stored. | `src/frontend/lib/domain/factory.ts:150` |
| [`FactoryTier`](domain/factory.ts.md#interface-FactoryTier) | type | ×2 | ×2 |  | `src/frontend/lib/domain/factory.ts:51` |
| [`FactoryTimelineData`](domain/factory.ts.md#interface-FactoryTimelineData) | type | ×2 | ×5 | `data` of each timeline entry kind, with the values only an older factory stored. | `src/frontend/lib/domain/factory.ts:157-161` |
| [`FactoryWave`](domain/factory.ts.md#interface-FactoryWave) | type | ×2 | ×2 | A wave as every client sees it: tasks on one branch, reviewed and merged as a whole. | `src/frontend/lib/domain/factory.ts:183` |
| [`FormChange`](factory-answers/answers.ts.md#interface-FormChange) | re-export | ×2 | ×2 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:77` |
| [`INHERITED_MODEL`](domain/threads.ts.md#interface-INHERITED_MODEL) | constant | ×2 | ×2 | The model id a harness lists for "its own pick" (Pi's default): names no model, so it is never offered or chosen by… | `src/frontend/lib/domain/threads.ts:325` |
| [`ImageRef`](domain/threads.ts.md#interface-ImageRef) | type | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:42` |
| [`KernelSpecInfo`](domain/jupyter.ts.md#interface-KernelSpecInfo) | type | ×2 | ×2 | One kernel environment the backend offers for a notebook; `needs_ipykernel`: starting a kernel in it installs ipykernel… | `src/frontend/lib/domain/jupyter.ts:8` |
| [`LatexBuild`](domain/latex.ts.md#interface-LatexBuild) | type | ×2 | ×3 | `pdf_path`: the newest PDF on disk, from an earlier build when this one failed, null when none exists. | `src/frontend/lib/domain/latex.ts:15` |
| [`LatexIssue`](domain/latex.ts.md#interface-LatexIssue) | type | ×2 | ×2 | A TeX error: `file` (absolute) and `line` are null when the log names none. | `src/frontend/lib/domain/latex.ts:12` |
| [`LatexTemplates`](domain/latex.ts.md#interface-LatexTemplates) | type | ×2 | ×4 | The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty. | `src/frontend/lib/domain/latex.ts:45` |
| [`MEMORY_TOOL_NAMES`](domain/memoryTool.ts.md#interface-MEMORY_TOOL_NAMES) | constant | ×2 | ×2 | The memory tools' names; the backend expands the chat's `memory` toggle into these. | `src/frontend/lib/domain/memoryTool.ts:7` |
| [`Model`](domain/threads.ts.md#interface-Model) | type | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:59` |
| [`NestedCallState`](domain/threads.ts.md#interface-NestedCallState) | type | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:527` |
| [`NestedCanvasAttachment`](domain/canvasDocument.ts.md#interface-NestedCanvasAttachment) | type | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:44-48` |
| [`NoticeLevel`](domain/threads.ts.md#interface-NoticeLevel) | type | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:44` |
| [`PREVIEW_UI_PART_TOOL`](domain/threads.ts.md#interface-PREVIEW_UI_PART_TOOL) | constant | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:390` |
| [`Pair`](domain/pairs.ts.md#interface-Pair) | interface | ×2 | ×5 | One question and its answer. Messages alternate user, assistant, so a pair starts at an even message index. | `src/frontend/lib/domain/pairs.ts:4-11` |
| [`ProjectData`](domain/projects.ts.md#interface-ProjectData) | type | ×2 | ×11 |  | `src/frontend/lib/domain/projects.ts:22` |
| [`PromptMeta`](domain/types.ts.md#interface-PromptMeta) | type | ×2 | ×5 |  | `src/frontend/lib/domain/types.ts:188` |
| [`Routes`](domain/edgeRouting.ts.md#interface-Routes) | type | ×2 | ×6 | Routes by connection id; a connection that cannot be routed is missing. | `src/frontend/lib/domain/edgeRouting.ts:57` |
| [`SHELL_UI_PART_TOOL`](domain/threads.ts.md#interface-SHELL_UI_PART_TOOL) | constant | ×2 | ×2 | The tool name of the UI-only part a thread's `!`/`!!` run records. | `src/frontend/lib/domain/threads.ts:362` |
| [`ShownField`](factory-answers/answers.ts.md#interface-ShownField) | re-export | ×2 | ×7 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:77` |
| [`TaskDefinition`](domain/schedules.ts.md#interface-TaskDefinition) | type | ×2 | ×3 |  | `src/frontend/lib/domain/schedules.ts:8` |
| [`TaskRun`](domain/schedules.ts.md#interface-TaskRun) | type | ×2 | ×3 |  | `src/frontend/lib/domain/schedules.ts:9` |
| [`ThreadBranches`](domain/threads.ts.md#interface-ThreadBranches) | type | ×2 | ×4 | The branches a new thread can start from, `current` preselected. | `src/frontend/lib/domain/threads.ts:97` |
| [`ToolNotice`](domain/threads.ts.md#interface-ToolNotice) | interface | ×2 | ×2 | A tool server's notice as the `tool_notice` frame relays it; `id` is unique per notice. | `src/frontend/lib/domain/threads.ts:74-80` |
| [`TopicFact`](domain/memory.ts.md#interface-TopicFact) | type | ×2 | ×4 | A fact of a topic; `at`, `by` and `why` belong to its last change. | `src/frontend/lib/domain/memory.ts:14` |
| [`UsageGranularity`](domain/usageReport.ts.md#interface-UsageGranularity) | type | ×2 | ×3 |  | `src/frontend/lib/domain/usageReport.ts:5` |
| [`UsageReport`](domain/usageReport.ts.md#interface-UsageReport) | interface | ×2 | ×7 |  | `src/frontend/lib/domain/usageReport.ts:9-54` |
| [`UsageTimeRange`](domain/usageReport.ts.md#interface-UsageTimeRange) | type | ×2 | ×4 |  | `src/frontend/lib/domain/usageReport.ts:4` |
| [`WIDGET_ERROR_UI_PART_TOOL`](domain/threads.ts.md#interface-WIDGET_ERROR_UI_PART_TOOL) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:420` |
| [`WIDGET_UI_PART_TOOL`](domain/threads.ts.md#interface-WIDGET_UI_PART_TOOL) | constant | ×2 | ×3 | The tool whose UI-only parts are widgets: HTML pages the agent shows the user. | `src/frontend/lib/domain/threads.ts:389` |
| [`WorktreeList`](domain/files.ts.md#interface-WorktreeList) | type | ×2 | ×2 | A mount's worktrees; `is_clone`: the mount holds a `.git` folder, only clones have worktrees. | `src/frontend/lib/domain/files.ts:50` |
| [`ZoomAnchor`](domain/viewport.ts.md#interface-ZoomAnchor) | type | ×2 | ×2 |  | `src/frontend/lib/domain/viewport.ts:14` |
| [`applyCanvasMutations`](domain/canvasDocument.ts.md#interface-applyCanvasMutations) | function | ×2 | ×4 | Apply upserts and deletes in order to a copy of `document`, touching only affected collections. | `src/frontend/lib/domain/canvasDocument.ts:132-148` |
| [`attachmentName`](domain/canvasAttachments.ts.md#interface-attachmentName) | function | ×2 | ×2 | Title shown on an attachment window; `shownName` is the display name its project gives the file, if any. | `src/frontend/lib/domain/canvasAttachments.ts:28-31` |
| [`bendPoint`](domain/edgeBend.ts.md#interface-bendPoint) | constant | ×2 | ×2 | Where a connection with this bend passes: off the midpoint between the card centres, along the normal of the line… | `src/frontend/lib/domain/edgeBend.ts:27` |
| [`bendPoint`](domain/edgeBend.ts.md#interface-bendPoint) | re-export | ×2 | ×2 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`buildHistoryFile`](domain/historyFile.ts.md#interface-buildHistoryFile) | function | ×2 | ×2 | Inverse of `parseHistoryFile`. | `src/frontend/lib/domain/historyFile.ts:11-13` |
| [`cameraToOffset`](domain/viewport.ts.md#interface-cameraToOffset) | function | ×2 | ×3 | Screen offset of the world origin for a camera centered on `centerX/centerY`. | `src/frontend/lib/domain/viewport.ts:17-22` |
| [`codemodeScriptOf`](domain/threads.ts.md#interface-codemodeScriptOf) | function | ×2 | ×2 | The script of a codemode call; null for any other call or arguments without a script. | `src/frontend/lib/domain/threads.ts:522-525` |
| [`defaultArchitectureEntry`](domain/architecturePaths.ts.md#interface-defaultArchitectureEntry) | constant | ×2 | ×3 | The entry a window opens without a file: the first system, else the first entry that has a view. | `src/frontend/lib/domain/architecturePaths.ts:12-13` |
| [`factoryNoticesLabel`](domain/factoryNotices.ts.md#interface-factoryNoticesLabel) | function | ×2 | ×2 | The one line of `notices` closed: a single one's title, else their number and the newest that needs attention, or the… | `src/frontend/lib/domain/factoryNotices.ts:137-140` |
| [`factoryNoticesOf`](domain/factoryNotices.ts.md#interface-factoryNoticesOf) | function | ×2 | ×3 | The notices of an injection by the factory's tool server; null for any other injection. | `src/frontend/lib/domain/factoryNotices.ts:126-129` |
| [`filePreviewOf`](domain/threads.ts.md#interface-filePreviewOf) | function | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:404-408` |
| [`firstNamedModel`](domain/threads.ts.md#interface-firstNamedModel) | function | ×2 | ×2 | A harness's first model that names a model, else its first. | `src/frontend/lib/domain/threads.ts:328-330` |
| [`hasWaveSummary`](domain/factoryNotices.ts.md#interface-hasWaveSummary) | function | ×2 | ×3 | Whether the notice's body is a merged wave's summary, written for the user. | `src/frontend/lib/domain/factoryNotices.ts:132-134` |
| [`injectedContextLabel`](domain/threads.ts.md#interface-injectedContextLabel) | function | ×2 | ×2 | The one line an injected context shows: an ended process's name and how it ended, a message's sender, any other… | `src/frontend/lib/domain/threads.ts:513-516` |
| [`isFolderNode`](domain/files.ts.md#interface-isFolderNode) | constant | ×2 | ×7 | Whether a tree node can hold others; a folder that was not listed yet has no `children`. | `src/frontend/lib/domain/files.ts:26` |
| [`isModelSetByPlace`](domain/threads.ts.md#interface-isModelSetByPlace) | function | ×2 | ×2 | Whether the model is set by a place the user's most recently used model does not override: project, agent or thread. | `src/frontend/lib/domain/threads.ts:121-123` |
| [`nestedCallDepths`](domain/threads.ts.md#interface-nestedCallDepths) | function | ×2 | ×2 | Each nested call's depth below the row's own call: 0 for a call the row's tool made itself. | `src/frontend/lib/domain/threads.ts:536-540` |
| [`nestedCallState`](domain/threads.ts.md#interface-nestedCallState) | function | ×2 | ×2 | How a nested call ended: no result means it never finished (contract codemode-calls). | `src/frontend/lib/domain/threads.ts:530-533` |
| [`newestWidgets`](domain/threads.ts.md#interface-newestWidgets) | function | ×2 | ×2 | The newest version of every widget, by id. | `src/frontend/lib/domain/threads.ts:451-454` |
| [`offsetToCamera`](domain/viewport.ts.md#interface-offsetToCamera) | function | ×2 | ×3 | Inverse of `cameraToOffset` at a given scale. | `src/frontend/lib/domain/viewport.ts:25-31` |
| [`plotTitleOf`](domain/threads.ts.md#interface-plotTitleOf) | function | ×2 | ×2 | The name of the plot a part's content shows, null for any other content; the figure is read apart (`fetchThreadPlot`). | `src/frontend/lib/domain/threads.ts:394-396` |
| [`polylineMidpoint`](domain/edgeRouting.ts.md#interface-polylineMidpoint) | function | ×2 | ×2 | The point halfway along a polyline. | `src/frontend/lib/domain/edgeRouting.ts:302-314` |
| [`poolMessageOf`](domain/threads.ts.md#interface-poolMessageOf) | function | ×2 | ×2 | A message of another agent as people read it: who sent it, and its Markdown without the heading of ids; null for any… | `src/frontend/lib/domain/threads.ts:498-510` |
| [`shellRunOf`](domain/threads.ts.md#interface-shellRunOf) | function | ×2 | ×2 | The run a `shell` part's content holds; null for content without a command. | `src/frontend/lib/domain/threads.ts:376-386` |
| [`shownFiles`](domain/threads.ts.md#interface-shownFiles) | function | ×2 | ×2 | The files the agent showed, each with its newest title. | `src/frontend/lib/domain/threads.ts:457-460` |
| [`threadAgentName`](domain/threads.ts.md#interface-threadAgentName) | function | ×2 | ×2 | The agent a thread's header names: its agent's stored name, else `Coding`; null where neither is true (a role or an… | `src/frontend/lib/domain/threads.ts:115-118` |
| [`widgetErrorOf`](domain/threads.ts.md#interface-widgetErrorOf) | function | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:429-433` |
| [`widgetOf`](domain/threads.ts.md#interface-widgetOf) | function | ×2 | ×3 | The widget version a part's content holds, null for any other content. | `src/frontend/lib/domain/threads.ts:443-448` |
| [`ArchitectureTreeEntry`](domain/architecture.ts.md#interface-ArchitectureTreeEntry) | interface | ×1 | ×3 | How a source file is listed, from what it declares: a system declares one top-level element (`backend/backend.c4`), a… | `src/frontend/lib/domain/architecture.ts:76-82` |
| [`AttachmentKind`](domain/canvasDocument.ts.md#interface-AttachmentKind) | type | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:62` |
| [`BRAINSTORM_DIFF_TYPE`](domain/brainstorm.ts.md#interface-BRAINSTORM_DIFF_TYPE) | constant | ×1 | ×1 | The Pi custom message type of the diff the supervisor received at a turn. | `src/frontend/lib/domain/brainstorm.ts:99` |
| [`BackendConfig`](domain/types.ts.md#interface-BackendConfig) | type | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:184` |
| [`BrainstormDetails`](domain/brainstorm.ts.md#interface-BrainstormDetails) | type | ×1 | ×2 | The factory's `brainstorm.details` answer with its parts narrowed. | `src/frontend/lib/domain/brainstorm.ts:91` |
| [`BrainstormPlan`](domain/brainstorm.ts.md#interface-BrainstormPlan) | type | ×1 | ×4 |  | `src/frontend/lib/domain/brainstorm.ts:60` |
| [`BrainstormPlanPart`](domain/brainstorm.ts.md#interface-BrainstormPlanPart) | type | ×1 | ×1 | What hangs under one ended plan, narrowed like `Brainstorm`. | `src/frontend/lib/domain/brainstorm.ts:85-89` |
| [`BrainstormQuestion`](domain/brainstorm.ts.md#interface-BrainstormQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:58` |
| [`BranchChild`](domain/histories.ts.md#interface-BranchChild) | type | ×1 | ×1 |  | `src/frontend/lib/domain/histories.ts:13` |
| [`CANVAS_ASPECT`](domain/canvasDocument.ts.md#interface-CANVAS_ASPECT) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:11` |
| [`CODEMODE_TOOL`](domain/threads.ts.md#interface-CODEMODE_TOOL) | constant | ×1 | ×2 | The tool of Pi's codemode: its call runs a JavaScript script (`{ code }`) whose calls are the call's nested calls. | `src/frontend/lib/domain/threads.ts:519` |
| [`COLLECTION_KIND`](domain/canvasDocument.ts.md#interface-COLLECTION_KIND) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:103-108` |
| [`CORNER_RADIUS`](domain/edgeRouting.ts.md#interface-CORNER_RADIUS) | constant | ×1 | ×1 | Orthogonal connector, like a flowchart: leave each card perpendicular to its side. Facing sides give a Z whose middle… | `src/frontend/lib/domain/edgeRouting.ts:329` |
| [`CanvasSnapshot`](domain/canvasDocument.ts.md#interface-CanvasSnapshot) | interface | ×1 | ×2 | A canonical materialized canvas: every entity carries a stable `id`. | `src/frontend/lib/domain/canvasDocument.ts:126-129` |
| [`ChatHistoriesResponse`](domain/histories.ts.md#interface-ChatHistoriesResponse) | type | ×1 | ×1 |  | `src/frontend/lib/domain/histories.ts:8` |
| [`ChatHistory`](domain/histories.ts.md#interface-ChatHistory) | type | ×1 | ×2 | A saved chat as `GET /chat-histories/&lt;file>` returns it, with the revision it was read at. | `src/frontend/lib/domain/histories.ts:16` |
| [`DIFF_RECORDS`](domain/brainstorm.ts.md#interface-DIFF_RECORDS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:104` |
| [`EDITABLE_FIELDS`](domain/brainstorm.ts.md#interface-EDITABLE_FIELDS) | constant | ×1 | ×3 | The one table of what a card edits: its title field and its text fields. | `src/frontend/lib/domain/brainstorm.ts:113-126` |
| [`FACTORY_REPO`](domain/factory.ts.md#interface-FACTORY_REPO) | constant | ×1 | ×2 | The factory's own repository: `release.status` and `release.promote` compare and promote its master. | `src/frontend/lib/domain/factory.ts:30` |
| [`FACTORY_TIERS`](domain/factory.ts.md#interface-FACTORY_TIERS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:55` |
| [`FactoryActionName`](factory-answers/action-names.ts.md#interface-FactoryActionName) | re-export | ×1 | ×2 | from src/frontend/lib/factory-answers/action-names.ts | `src/frontend/lib/domain/factory.ts:24` |
| [`FactoryConfig`](domain/factory.ts.md#interface-FactoryConfig) | interface | ×1 | ×2 | `config.get`: whether the repo has a `factory.yaml`. | `src/frontend/lib/domain/factory.ts:80-82` |
| [`FactoryInsights`](domain/factoryAnswers.ts.md#interface-FactoryInsights) | type | ×1 | ×5 | The `insights` answer; `standstills` is absent in the answer of a release before it, which the published type does not… | `src/frontend/lib/domain/factoryAnswers.ts:27` |
| [`FactoryModelList`](domain/factory.ts.md#interface-FactoryModelList) | interface | ×1 | ×2 | `models.get` and `models.set`: the user's factory models (`provider/model` ids), the only ones a task may use. | `src/frontend/lib/domain/factory.ts:44-46` |
| [`FactoryOrchestrator`](domain/factory.ts.md#interface-FactoryOrchestrator) | type | ×1 | ×1 | A wave's orchestrator; `wave` (its wave's id) is its key. | `src/frontend/lib/domain/factory.ts:197` |
| [`FactoryPlanSpecification`](domain/factory.ts.md#interface-FactoryPlanSpecification) | type | ×1 | ×1 | A specification of a plan with what it cost (dollars) and its waves' tags, oldest first. | `src/frontend/lib/domain/factory.ts:223` |
| [`FactoryPlanWave`](domain/factory.ts.md#interface-FactoryPlanWave) | type | ×1 | ×3 | A declared wave of a plan; `cost` in dollars. | `src/frontend/lib/domain/factory.ts:225` |
| [`FactoryPromotion`](domain/factory.ts.md#interface-FactoryPromotion) | type | ×1 | ×1 | A promotion of the factory's release to its master's head (`release.promote`, `ReleaseStatus.lastPromotion`). | `src/frontend/lib/domain/factory.ts:33` |
| [`FactoryReleaseStatus`](domain/factory.ts.md#interface-FactoryReleaseStatus) | type | ×1 | ×2 | `release.status`: the release the factory runs against its master, what runs, the last promotion. | `src/frontend/lib/domain/factory.ts:35` |
| [`FactoryRepoAdd`](domain/factory.ts.md#interface-FactoryRepoAdd) | interface | ×1 | ×1 | `repos.add`: the repo it registered (the primary checkout of the path given) and every registered one. | `src/frontend/lib/domain/factory.ts:38-41` |
| [`FactoryRepoSettings`](domain/factory.ts.md#interface-FactoryRepoSettings) | interface | ×1 | ×6 | `settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`. | `src/frontend/lib/domain/factory.ts:69-74` |
| [`FactoryResolvedSettings`](domain/factory.ts.md#interface-FactoryResolvedSettings) | type | ×1 | ×2 | A repo's settings over the defaults, with `preview`, which only gigachad reads. | `src/frontend/lib/domain/factory.ts:64` |
| [`FactoryRoles`](domain/factory.ts.md#interface-FactoryRoles) | type | ×1 | ×2 | The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default. | `src/frontend/lib/domain/factory.ts:61` |
| [`FactoryShownState`](domain/factory.ts.md#interface-FactoryShownState) | type | ×1 | ×6 | A task's state as shown: one of the factory's, or `starting` (none yet), `interrupted` or `unknown`. | `src/frontend/lib/domain/factory.ts:87` |
| [`FactoryTaskAction`](domain/factory.ts.md#interface-FactoryTaskAction) | type | ×1 | ×1 | The task actions the core would accept for a task now, as `FactoryTask.actions` lists them. | `src/frontend/lib/domain/factory.ts:27` |
| [`FactoryTaskCommand`](domain/factory.ts.md#interface-FactoryTaskCommand) | type | ×1 | ×3 | Transitions the core takes with the task id alone (`tasks.&lt;command>`). | `src/frontend/lib/domain/factory.ts:139` |
| [`FactoryTaskOverrides`](domain/factory.ts.md#interface-FactoryTaskOverrides) | type | ×1 | ×2 | Settings over the repo's stored ones for one new task. | `src/frontend/lib/domain/factory.ts:126` |
| [`FactoryTaskRemoval`](domain/factory.ts.md#interface-FactoryTaskRemoval) | interface | ×1 | ×1 | `tasks.remove`: the removed id and, under `force`, what work it dropped. | `src/frontend/lib/domain/factory.ts:142-145` |
| [`FactoryTaskStart`](domain/factory.ts.md#interface-FactoryTaskStart) | interface | ×1 | ×3 | The params of `tasks.start`. | `src/frontend/lib/domain/factory.ts:129-136` |
| [`FactoryTaskState`](domain/factory.ts.md#interface-FactoryTaskState) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:84` |
| [`FactoryTierModels`](domain/factory.ts.md#interface-FactoryTierModels) | type | ×1 | ×2 | The model (`provider/model`) of each tier. | `src/frontend/lib/domain/factory.ts:58` |
| [`FactoryTimeline`](domain/factory.ts.md#interface-FactoryTimeline) | interface | ×1 | ×1 | `tasks.timeline`: the entries after `since`, `next` the cursor for the following read. | `src/frontend/lib/domain/factory.ts:171-174` |
| [`FactoryWaveList`](domain/factory.ts.md#interface-FactoryWaveList) | type | ×1 | ×2 | `waves.list`; `brainstorm` is null outside a factory session. | `src/frontend/lib/domain/factory.ts:201` |
| [`FactoryWaveListParts`](domain/factory.ts.md#interface-FactoryWaveListParts) | type | ×1 | ×4 | `waves.list` read with `parts`: only the parts asked for are there. | `src/frontend/lib/domain/factory.ts:207` |
| [`FactoryWaveMessage`](domain/factory.ts.md#interface-FactoryWaveMessage) | interface | ×1 | ×1 | `waves.message {id: &lt;wave id>, text}`: `question` is the orchestrator's open question it answers, null when none was… | `src/frontend/lib/domain/factory.ts:228-231` |
| [`FactoryWaveReview`](domain/factory.ts.md#interface-FactoryWaveReview) | type | ×1 | ×3 | One review of a wave's whole diff; its model is `agent.model`. | `src/frontend/lib/domain/factory.ts:181` |
| [`FactoryWaveStage`](domain/factory.ts.md#interface-FactoryWaveStage) | type | ×1 | ×1 | Where a wave is: a rejected wave is `blocked` with reason `rejected`. | `src/frontend/lib/domain/factory.ts:177` |
| [`FactoryWaveTask`](domain/factory.ts.md#interface-FactoryWaveTask) | type | ×1 | ×1 | One declared task of a wave and, once started, its task (`taskId`) and state (`pending` before the start). | `src/frontend/lib/domain/factory.ts:179` |
| [`Frequency`](domain/schedules.ts.md#interface-Frequency) | type | ×1 | ×2 |  | `src/frontend/lib/domain/schedules.ts:12` |
| [`ImportedFrom`](domain/threads.ts.md#interface-ImportedFrom) | type | ×1 | ×0 | The original session file (absolute `path`); `continuable` false: the engine refused it, so no engine action works on… | `src/frontend/lib/domain/threads.ts:239` |
| [`KanbanCard`](domain/projects.ts.md#interface-KanbanCard) | type | ×1 | ×4 |  | `src/frontend/lib/domain/projects.ts:20` |
| [`KanbanColumnId`](domain/projects.ts.md#interface-KanbanColumnId) | type | ×1 | ×11 |  | `src/frontend/lib/domain/projects.ts:18` |
| [`LatexPrimitive`](domain/latex.ts.md#interface-LatexPrimitive) | type | ×1 | ×4 | One slide primitive of a template set: `id` is `&lt;group>/&lt;name>`, `group_label` the group's heading, `summary` a… | `src/frontend/lib/domain/latex.ts:42` |
| [`MEMORY_MCP_PREFIX`](domain/memoryTool.ts.md#interface-MEMORY_MCP_PREFIX) | constant | ×1 | ×1 | How Pi names the memory MCP server's tools: `mcp__&lt;server>__&lt;tool>`. | `src/frontend/lib/domain/memoryTool.ts:10` |
| [`MONTH_DAYS`](domain/schedules.ts.md#interface-MONTH_DAYS) | constant | ×1 | ×1 | The days every month has: cron skips the months without a 29th, 30th or 31st. | `src/frontend/lib/domain/schedules.ts:39` |
| [`MaybeKnown`](domain/factory.ts.md#interface-MaybeKnown) | type | ×1 | ×1 | A cost, time or token count as the factory answers it: null or absent while unknown. | `src/frontend/lib/domain/factory.ts:254` |
| [`MemoryOpLine`](domain/memoryTool.ts.md#interface-MemoryOpLine) | interface | ×1 | ×1 | One op of an `apply_memory_ops` call: `marker` (`+`, `~`, `−`, `write_doc`, `describe`), `ref` the id or path it names. | `src/frontend/lib/domain/memoryTool.ts:15-19` |
| [`Overrule`](domain/decisions.ts.md#interface-Overrule) | type | ×1 | ×2 |  | `src/frontend/lib/domain/decisions.ts:15` |
| [`OverruleRequest`](domain/decisions.ts.md#interface-OverruleRequest) | type | ×1 | ×1 | `decider` as the entry shows it: the store needs it for `factory:` ids it does not hold yet. | `src/frontend/lib/domain/decisions.ts:21` |
| [`ProcessExit`](domain/threads.ts.md#interface-ProcessExit) | interface | ×1 | ×4 | A background process's end as its `processExit` part records it (contract engine-choice, "A background process that… | `src/frontend/lib/domain/threads.ts:466-473` |
| [`ReasoningLevels`](domain/types.ts.md#interface-ReasoningLevels) | type | ×1 | ×1 | Ordered `reasoning_effort` values the model accepts, `none` = off, empty = can't reason. | `src/frontend/lib/domain/types.ts:176` |
| [`RouteEnds`](domain/edgeRouting.ts.md#interface-RouteEnds) | interface | ×1 | ×1 | Two cards a route joins. | `src/frontend/lib/domain/edgeRouting.ts:122` |
| [`RouteInput`](domain/edgeRouting.ts.md#interface-RouteInput) | interface | ×1 | ×2 | What to route: every connection around every card, all in one go. | `src/frontend/lib/domain/edgeRouting.ts:50-54` |
| [`RouterName`](domain/edgeRouting.ts.md#interface-RouterName) | type | ×1 | ×2 | "settled" routes whole diagrams, "quick" the few connections a drag moves, which must not wait behind a whole diagram. | `src/frontend/lib/domain/edgeRouting.ts:60` |
| [`RunningKernel`](domain/jupyter.ts.md#interface-RunningKernel) | type | ×1 | ×1 | The kernel the backend runs for one notebook path. | `src/frontend/lib/domain/jupyter.ts:14` |
| [`SandboxOutputRecord`](domain/types.ts.md#interface-SandboxOutputRecord) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:139-144` |
| [`SandboxToolResultRecord`](domain/types.ts.md#interface-SandboxToolResultRecord) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:146-151` |
| [`ScheduleDraft`](domain/schedules.ts.md#interface-ScheduleDraft) | interface | ×1 | ×4 | What the form holds; only the fields of its `frequency` count. | `src/frontend/lib/domain/schedules.ts:15-29` |
| [`ShellRun`](domain/threads.ts.md#interface-ShellRun) | interface | ×1 | ×2 | A `!`/`!!` run as its `shell` UI-only part records it (contract pi-tab-threads, "Shell commands"). | `src/frontend/lib/domain/threads.ts:365-373` |
| [`Side`](domain/edgeRouting.ts.md#interface-Side) | type | ×1 | ×1 |  | `src/frontend/lib/domain/edgeRouting.ts:17` |
| [`SynctexClickedSource`](domain/latex.ts.md#interface-SynctexClickedSource) | type | ×1 | ×1 | The source spot SyncTeX finds for a double-clicked spot in the PDF, with the 0-based UTF-8 byte `column` of the clicked… | `src/frontend/lib/domain/latex.ts:30` |
| [`SynctexSource`](domain/latex.ts.md#interface-SynctexSource) | type | ×1 | ×1 | The source spot SyncTeX finds for a spot in the PDF: the absolute `path` of the source file and its 1-based `line`. | `src/frontend/lib/domain/latex.ts:27` |
| [`SynctexView`](domain/latex.ts.md#interface-SynctexView) | type | ×1 | ×1 | The PDF spot SyncTeX finds for a source line: 1-based `page`, `x`, `y` in PDF points from its top-left corner and the… | `src/frontend/lib/domain/latex.ts:33` |
| [`TERMINAL_UI_PART_TOOL`](domain/threads.ts.md#interface-TERMINAL_UI_PART_TOOL) | constant | ×1 | ×2 | The tool name of the UI-only parts of the `terminal` tool, among them each ended background process's `processExit`… | `src/frontend/lib/domain/threads.ts:463` |
| [`TEXT_DEFAULT_HEIGHT`](domain/canvasDocument.ts.md#interface-TEXT_DEFAULT_HEIGHT) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:13` |
| [`TEXT_DEFAULT_WIDTH`](domain/canvasDocument.ts.md#interface-TEXT_DEFAULT_WIDTH) | constant | ×1 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:12` |
| [`TemplateSetInfo`](domain/latex.ts.md#interface-TemplateSetInfo) | type | ×1 | ×1 | A template set a new presentation can start from: `name` goes to the create request, `label` is what the file type… | `src/frontend/lib/domain/latex.ts:39` |
| [`ThinkingLevel`](domain/threads.ts.md#interface-ThinkingLevel) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:41` |
| [`ThreadActivity`](domain/threads.ts.md#interface-ThreadActivity) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:56` |
| [`ThreadClientFrame`](domain/threads.ts.md#interface-ThreadClientFrame) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:275-277` |
| [`ThreadConfiguration`](domain/threads.ts.md#interface-ThreadConfiguration) | type | ×1 | ×2 | A thread's record and what it resolves to now; `agent` is the record's, `issues` are today's. | `src/frontend/lib/domain/threads.ts:109` |
| [`ThreadServerFrame`](domain/threads.ts.md#interface-ThreadServerFrame) | type | ×1 | ×5 |  | `src/frontend/lib/domain/threads.ts:279-300` |
| [`ToolCallProgress`](domain/types.ts.md#interface-ToolCallProgress) | interface | ×1 | ×3 | `tool_progress` SSE payload: an updated timeline for a running tool. | `src/frontend/lib/domain/types.ts:91-94` |
| [`ToolCallResult`](domain/types.ts.md#interface-ToolCallResult) | interface | ×1 | ×3 | `tool_result` SSE payload: every field is always present on the wire. It carries no arguments or status, so the browser… | `src/frontend/lib/domain/types.ts:105-113` |
| [`ToolCallStarted`](domain/types.ts.md#interface-ToolCallStarted) | interface | ×1 | ×3 | `tool_call` SSE payload: the call the model made, before it runs. | `src/frontend/lib/domain/types.ts:97-101` |
| [`ToolResult`](domain/threads.ts.md#interface-ToolResult) | interface | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:146-158` |
| [`ToolSource`](domain/types.ts.md#interface-ToolSource) | interface | ×1 | ×1 | A cited source as it reaches the browser: the backend strips the model-only evidence `content` from every source before… | `src/frontend/lib/domain/types.ts:42-46` |
| [`TurnResult`](domain/threads.ts.md#interface-TurnResult) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:43` |
| [`UsageBreakdownView`](domain/usageReport.ts.md#interface-UsageBreakdownView) | type | ×1 | ×1 |  | `src/frontend/lib/domain/usageReport.ts:7` |
| [`UsageMetricView`](domain/usageReport.ts.md#interface-UsageMetricView) | type | ×1 | ×1 |  | `src/frontend/lib/domain/usageReport.ts:6` |
| [`WireContextFold`](domain/threads.ts.md#interface-WireContextFold) | type | ×1 | ×1 | A fold as the wire carries it, `from` / `to` being transcript item ids, an inclusive range; `ThreadContextFold` names… | `src/frontend/lib/domain/threads.ts:48` |
| [`Worktree`](domain/files.ts.md#interface-Worktree) | type | ×1 | ×4 |  | `src/frontend/lib/domain/files.ts:47` |
| [`ZETTELKASTEN_UI_PART_TOOL`](domain/threads.ts.md#interface-ZETTELKASTEN_UI_PART_TOOL) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:410` |
| [`arrowHeadPath`](domain/edgeRouting.ts.md#interface-arrowHeadPath) | function | ×1 | ×1 | Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side. | `src/frontend/lib/domain/edgeRouting.ts:317-324` |
| [`bendThrough`](domain/edgeBend.ts.md#interface-bendThrough) | constant | ×1 | ×3 | The bend that makes a connection pass `point`'s projection onto the normal: the inverse of `bendPoint`. | `src/frontend/lib/domain/edgeBend.ts:30` |
| [`bendThrough`](domain/edgeBend.ts.md#interface-bendThrough) | re-export | ×1 | ×3 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`branchSyncTitle`](domain/threads.ts.md#interface-branchSyncTitle) | function | ×1 | ×1 | One line for the user on a `factory-sync` message, whose wording agent-factory owns (`syncMessage`, `conflictText`). | `src/frontend/lib/domain/threads.ts:543-550` |
| [`browserTimezone`](domain/schedules.ts.md#interface-browserTimezone) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:43` |
| [`choiceOnServedHarness`](domain/threads.ts.md#interface-choiceOnServedHarness) | function | ×1 | ×1 | A stored model choice as Pi serves it: a choice on the retired Claude harness becomes Pi's listed `anthropic/&lt;slug>`. | `src/frontend/lib/domain/threads.ts:350-357` |
| [`dayAndTime`](domain/schedules.ts.md#interface-dayAndTime) | function | ×1 | ×4 | `Today 08:00`, `Tomorrow 08:00`, `Mon 08:00` within six days, else `12 May 08:00`, on this browser's clocks. | `src/frontend/lib/domain/schedules.ts:93-103` |
| [`diffEntities`](domain/canvasDocument.ts.md#interface-diffEntities) | function | ×1 | ×1 | Per-entity delta between two id-keyed lists. Unchanged references and entities `same` calls equal are ignored. Upserts… | `src/frontend/lib/domain/canvasDocument.ts:277-294` |
| [`displayName`](domain/projects.ts.md#interface-displayName) | function | ×1 | ×1 | The display name project `slug` gives its file `path`, undefined when it has none. | `src/frontend/lib/domain/projects.ts:34-36` |
| [`draftOf`](domain/schedules.ts.md#interface-draftOf) | function | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:56-74` |
| [`edgeAttachments`](domain/edgeRouting.ts.md#interface-edgeAttachments) | function | ×1 | ×2 | Slot points for every edge, keyed by edge id. An edge with an endpoint missing from `cards` is omitted. | `src/frontend/lib/domain/edgeRouting.ts:248-281` |
| [`formatKnown`](domain/factory.ts.md#interface-formatKnown) | function | ×1 | ×1 | `format(value)`, or `UNKNOWN_MARK` for an unknown value. | `src/frontend/lib/domain/factory.ts:257-259` |
| [`historyChanges`](domain/canvasDocument.ts.md#interface-historyChanges) | function | ×1 | ×2 | Per-entity delta between two docs, matched by id. | `src/frontend/lib/domain/canvasDocument.ts:313-320` |
| [`isBrowserTool`](domain/threads.ts.md#interface-isBrowserTool) | constant | ×1 | ×3 |  | `src/frontend/lib/domain/threads.ts:163` |
| [`isClearOfCards`](domain/edgeRouting.ts.md#interface-isClearOfCards) | function | ×1 | ×1 | Whether no segment of a right-angled route runs through a card. | `src/frontend/lib/domain/edgeRouting.ts:151-160` |
| [`isNewFileIn`](domain/files.ts.md#interface-isNewFileIn) | function | ×1 | ×1 | Whether `path` lies below one of `folders` without being in their listed trees yet: a file created since they were… | `src/frontend/lib/domain/files.ts:39-42` |
| [`keyPairs`](domain/pairs.ts.md#interface-keyPairs) | function | ×1 | ×2 | A key per pair that survives the delete of an earlier pair and the replacement of one of its messages (a streamed… | `src/frontend/lib/domain/pairs.ts:34-47` |
| [`loadRouter`](domain/edgeRouting.ts.md#interface-loadRouter) | function | ×1 | ×1 | Starts the settled router once; resolves false if it cannot route, leaving connections unrouted. | `src/frontend/lib/domain/edgeRouting.ts:76-79` |
| [`memoryToolView`](domain/memoryTool.ts.md#interface-memoryToolView) | function | ×1 | ×1 | The summary and op lines of a memory tool call; null for another tool or arguments that cannot be read. | `src/frontend/lib/domain/memoryTool.ts:51-70` |
| [`newScheduleDraft`](domain/schedules.ts.md#interface-newScheduleDraft) | function | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:50-54` |
| [`omitKey`](domain/canvasDocument.ts.md#interface-omitKey) | function | ×1 | ×1 | Copy of `value` without `key`; the type stays that of `value` since the key may be a legacy field. | `src/frontend/lib/domain/canvasDocument.ts:182-184` |
| [`orthogonalRoute`](domain/edgeRouting.ts.md#interface-orthogonalRoute) | function | ×1 | ×1 | The unrouted elbow between two attach points; `axis` is the way a Z's middle lane slides, null for an L. | `src/frontend/lib/domain/edgeRouting.ts:332-352` |
| [`pdfFileNameOf`](domain/latex.ts.md#interface-pdfFileNameOf) | function | ×1 | ×1 | The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`. | `src/frontend/lib/domain/latex.ts:48-50` |
| [`processExitOf`](domain/threads.ts.md#interface-processExitOf) | function | ×1 | ×2 | The end a `processExit` part's content holds; null for any other content. | `src/frontend/lib/domain/threads.ts:476-480` |
| [`reframeCamera`](domain/viewport.ts.md#interface-reframeCamera) | function | ×1 | ×1 | Carry a view across a frame resize and an optional host zoom `factor`. The world point at the frame center stays… | `src/frontend/lib/domain/viewport.ts:63-67` |
| [`relocatedProjectPath`](domain/workbench.ts.md#interface-relocatedProjectPath) | function | ×1 | ×1 | `path`, a file or a workbench folder of project `oldSlug`, as it is named once the project is `newSlug`; any other path… | `src/frontend/lib/domain/workbench.ts:43-48` |
| [`relocatedWorkbenchPath`](domain/workbench.ts.md#interface-relocatedWorkbenchPath) | function | ×1 | ×1 | Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself. | `src/frontend/lib/domain/workbench.ts:29-40` |
| [`requestRoutes`](domain/edgeRouting.ts.md#interface-requestRoutes) | function | ×1 | ×1 | Routes in the background, in the order asked; null when routing is unavailable or failed. A router's worker starts with… | `src/frontend/lib/domain/edgeRouting.ts:67-71` |
| [`restoreHistory`](domain/canvasDocument.ts.md#interface-restoreHistory) | function | ×1 | ×2 | Replay a recorded delta onto the live doc. A change is skipped when its entity was edited since (no longer equals the… | `src/frontend/lib/domain/canvasDocument.ts:326-360` |
| [`roundedPath`](domain/edgeRouting.ts.md#interface-roundedPath) | function | ×1 | ×2 | A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment. | `src/frontend/lib/domain/edgeRouting.ts:284-299` |
| [`scheduleOf`](domain/schedules.ts.md#interface-scheduleOf) | function | ×1 | ×1 | The schedule a draft stands for, null while a field it needs is empty. | `src/frontend/lib/domain/schedules.ts:77-90` |
| [`serializeCanvasDoc`](domain/canvasDocument.ts.md#interface-serializeCanvasDoc) | function | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:246-248` |
| [`sessionSkillText`](domain/threads.ts.md#interface-sessionSkillText) | function | ×1 | ×1 | `text` with a `$&lt;name>` call of a skill only the session itself offers as `/skill:&lt;name>`, how the harness expands it. | `src/frontend/lib/domain/threads.ts:252-255` |
| [`steppedRoute`](domain/edgeRouting.ts.md#interface-steppedRoute) | function | ×1 | ×1 | A right-angled route from the right side of `source` to the left side of `target` that steps past the columns in… | `src/frontend/lib/domain/edgeRouting.ts:194-210` |
| [`stretchedRoute`](domain/edgeRouting.ts.md#interface-stretchedRoute) | function | ×1 | ×1 | A right-angled route whose cards moved: its ends stay attached and its segments right-angled, cards in the way are… | `src/frontend/lib/domain/edgeRouting.ts:125-148` |
| [`withoutToolHeading`](domain/fileContent.ts.md#interface-withoutToolHeading) | function | ×1 | ×1 | A diagram tool's document without its heading, for a view that has no room for it. | `src/frontend/lib/domain/fileContent.ts:45-47` |
| [`writtenNoteOf`](domain/threads.ts.md#interface-writtenNoteOf) | function | ×1 | ×1 | The zettelkasten note a part's content says was written, null for any other content. | `src/frontend/lib/domain/threads.ts:413-418` |
| [`zoomCamera`](domain/viewport.ts.md#interface-zoomCamera) | function | ×1 | ×2 | Scale the camera by `factor`. A "cursor" anchor keeps the world point under `cursor` fixed on screen. | `src/frontend/lib/domain/viewport.ts:42-58` |

**`Attachment`** · `src/frontend/lib/domain/types.ts:19-38` · interface · ×26 files · ×106 uses

```ts
export interface Attachment
```

**`Point`** · `src/frontend/lib/domain/edgeBend.ts:5` · interface · ×22 files · ×75 uses

```ts
export interface Point
```

**`Point`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×21 files · ×71 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](domain/edgeBend.ts.md#interface-Point)

**`ThreadSummary`** · `src/frontend/lib/domain/threads.ts:236` · type · ×19 files · ×57 uses

```ts
export type ThreadSummary
```

A thread as lists and headers show it; `role` is null or absent for a plain coding thread.
`harnessSessionId` is the harness's own id of the session (Pi's, Claude's), null or absent until the harness started it; the factory files a
thread's work under it. `isSupervisor`: it started a factory wave.
`imported` is set for a thread made from an old Pi or OMP session (contract imported-threads): its old history comes from `/history`.

**`ThreadItem`** · `src/frontend/lib/domain/threads.ts:199-222` · type · ×17 files · ×97 uses

```ts
export type ThreadItem
```

The engine-neutral transcript item every agent view renders (contract thread-view).

**`formatCost`** · `src/frontend/lib/domain/factory.ts:264-266` · function · ×16 files · ×25 uses

```ts
export function formatCost(dollars: MaybeKnown): string
```

`$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two.

**`CanvasDocument`** · `src/frontend/lib/domain/canvasDocument.ts:78-85` · interface · ×15 files · ×51 uses

```ts
export interface CanvasDocument
```

**`formatDuration`** · `src/frontend/lib/domain/factory.ts:277-284` · function · ×15 files · ×32 uses

```ts
export function formatDuration(ms: MaybeKnown): string
```

`42s`, `12m 34s`, `1h 5m`.

**`Message`** · `src/frontend/lib/domain/types.ts:153-160` · type · ×13 files · ×83 uses

```ts
export type Message
```

**`FactoryTask`** · `src/frontend/lib/domain/factory.ts:116` · type · ×12 files · ×40 uses

```ts
export type FactoryTask
```

A task as a list shows it: a row of `tasks.list`, all its parser checks. The whole tasks an older factory lists are rows too.
What it lacks (branch, session, last message) is in `FactoryTaskDetail`.

**`ModelRef`** · `src/frontend/lib/domain/threads.ts:92` · type · ×11 files · ×21 uses

```ts
export type ModelRef
```

The model a thread runs: harness, model id and thinking level.

**`ProjectDocument`** · `src/frontend/lib/domain/projects.ts:13-16` · type · ×10 files · ×31 uses

```ts
export type ProjectDocument
```

A project file; `name` is its display name, else its file name.
A folder entry (`mime` "inode/directory", a promoted LaTeX project) carries its file tree in `children`, null for a file.
A PDF's extraction, listed in a project, names the PDF's path in `extraction_of`.

**`ModelsResponse`** · `src/frontend/lib/domain/types.ts:173` · type · ×9 files · ×25 uses

```ts
export type ModelsResponse
```

**`ProjectListItem`** · `src/frontend/lib/domain/projects.ts:28` · type · ×9 files · ×16 uses

```ts
export type ProjectListItem
```

A listed project; `file_names` holds the display names it gives its files, by path (a file shown under its own name has none).
`folder` is its folder on disk: `linked_root`, what the user linked, else the mount named like its slug.

**`TakenBackMessage`** · `src/frontend/lib/domain/threads.ts:89` · type · ×9 files · ×9 uses

```ts
export type TakenBackMessage
```

A waiting message taken off the queue, to change and send again.

**`BrainstormRef`** · `src/frontend/lib/domain/brainstorm.ts:93` · type · ×8 files · ×9 uses

```ts
export type BrainstormRef
```

The repository and store of a session's brainstorm.

**`Harness`** · `src/frontend/lib/domain/threads.ts:62` · type · ×8 files · ×10 uses

```ts
export type Harness
```

An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it cannot start threads now.

**`OutgoingImage`** · `src/frontend/lib/domain/threads.ts:264` · type · ×8 files · ×11 uses

```ts
export type OutgoingImage
```

An image the user attaches to a message, its bytes base64-encoded.

**`PlotFigure`** · `src/frontend/lib/domain/types.ts:49-53` · interface · ×8 files · ×12 uses

```ts
export interface PlotFigure
```

Plotly figure JSON exactly as `fig.to_json()` writes it; Plotly validates the interior.

**`ThreadWorkspace`** · `src/frontend/lib/domain/threads.ts:270` · type · ×8 files · ×26 uses

```ts
export type ThreadWorkspace
```

The factory workspace a thread works in: its branch, folder and state, the conflict, landing and review it has, what the backend does next by itself (`follow_up`).

**`Usage`** · `src/frontend/lib/domain/types.ts:13-17` · type · ×8 files · ×20 uses

```ts
export type Usage
```

`Usage` and `Message` are type aliases, not interfaces: only those fit the schema's loose dicts of a saved chat

**`isArchitecturePath`** · `src/frontend/lib/domain/architecturePaths.ts:6` · constant · ×8 files · ×11 uses

```ts
export const isArchitecturePath
```

Any `.c4` source in a project's workspace, nested folders included: `graph/<slug>/backend/api.c4`.

**`ContextBreakdown`** · `src/frontend/lib/domain/threads.ts:68` · type · ×7 files · ×14 uses

```ts
export type ContextBreakdown
```

Where the thread's context tokens go (`GET /threads/{id}/context-breakdown`); `estimated` parts are not measured.

**`EdgeStyle`** · `src/frontend/lib/domain/edgeRouting.ts:15` · type · ×7 files · ×9 uses

```ts
export type EdgeStyle
```

How connections are drawn: a preference of the window or canvas hosting the graph.

**`Json`** · `src/frontend/lib/domain/threads.ts:39` · type · ×7 files · ×16 uses

```ts
export type Json
```

**`RootDiffFiles`** · `src/frontend/lib/domain/files.ts:60` · type · ×7 files · ×12 uses

```ts
export type RootDiffFiles
```

**`ThreadId`** · `src/frontend/lib/domain/threads.ts:33` · type · ×7 files · ×63 uses

```ts
export type ThreadId
```

**`architectureSlug`** · `src/frontend/lib/domain/architecturePaths.ts:8` · constant · ×7 files · ×7 uses

```ts
export const architectureSlug
```

`graph/<slug>/backend/api.c4` -> `<slug>`.

**`formatTokens`** · `src/frontend/lib/domain/factory.ts:269-274` · function · ×7 files · ×15 uses

```ts
export function formatTokens(count: MaybeKnown): string
```

`950`, `48.2k`, `3.1M`.

**`workbenchKindOf`** · `src/frontend/lib/domain/workbench.ts:11-16` · function · ×7 files · ×11 uses

```ts
export function workbenchKindOf(path: string): WorkbenchKind | null
```

The workbench kind of the file at `path` by its extension: `.tex .bib .sty .cls` LaTeX, `.md` Markdown, else null.

**`ChatRequest`** · `src/frontend/lib/domain/types.ts:169-171` · type · ×6 files · ×12 uses

```ts
export type ChatRequest
```

The chat stream's request (`POST /api/chat`). Narrowed from the schema: fields the backend defaults stay optional, prior
messages are role and content pairs, and the server ignores tools it does not offer; empty or absent `tools` means a tool-free completion.

**`CheckpointId`** · `src/frontend/lib/domain/threads.ts:35` · type · ×6 files · ×6 uses

```ts
export type CheckpointId
```

**`DiffStart`** · `src/frontend/lib/domain/files.ts:11` · type · ×6 files · ×7 uses

```ts
export type DiffStart
```

What a branch's diff starts from: its target branch, or the commit its task or workspace started on.

**`FileTreeNode`** · `src/frontend/lib/domain/files.ts:14` · type · ×6 files · ×20 uses

```ts
export type FileTreeNode
```

A file-root node; a root node's `mount` is the registered mount, its `path` differs when one of its worktrees is shown.

**`Rect`** · `src/frontend/lib/domain/edgeBend.ts:7-10` · interface · ×6 files · ×15 uses

```ts
export interface Rect extends Point
```

**`Rect`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×6 files · ×15 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](domain/edgeBend.ts.md#interface-Rect)

**`ThreadImage`** · `src/frontend/lib/domain/threads.ts:132-137` · interface · ×6 files · ×10 uses

```ts
export interface ThreadImage
```

An image a transcript item shows, `url` under `/api/threads`.

**`ToolCallRecord`** · `src/frontend/lib/domain/types.ts:118-130` · interface · ×6 files · ×17 uses

```ts
export interface ToolCallRecord
```

A tool invocation the model made on its own, rendered as its own chat element.
 Unlike a QA pair it has no user turn: it is produced mid-answer and belongs to the
 assistant message it interrupted, so pair indexing and branching stay untouched.

**`architectureSource`** · `src/frontend/lib/domain/architecturePaths.ts:10` · constant · ×6 files · ×6 uses

```ts
export const architectureSource
```

`graph/<slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace.

**`attachmentTraits`** · `src/frontend/lib/domain/canvasAttachments.ts:19-25` · constant · ×6 files · ×6 uses

```ts
export const attachmentTraits: Record<AttachmentKind, AttachmentTraits>
```

Everything that differs between attachment kinds, in one place.

**`fileContentOf`** · `src/frontend/lib/domain/fileContent.ts:54-61` · function · ×6 files · ×6 uses

```ts
export function fileContentOf(path: string, text: string): FileContent
```

**`parseFactoryAnswer`** · `src/frontend/lib/domain/factoryAnswers.ts:921-926` · function · ×6 files · ×6 uses

```ts
export function parseFactoryAnswer<A extends FactoryAnswerAction>(action: A, value: unknown, waveListParts?: readonly WavesListPart[]): ParsedAnswer<FactoryAnswers[A]>
```

Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a `waves.list` call named.

**`parseHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:2-8` · function · ×6 files · ×8 uses

```ts
export function parseHistoryFile(historyFile: string): { slug: string | null; filename: string }
```

Split `slug/filename` (project chat) into parts. A bare filename has no slug.

**`ArchitectureOperation`** · `src/frontend/lib/domain/architecture.ts:97-118` · type · ×5 files · ×7 uses

```ts
export type ArchitectureOperation
```

**`ArchitectureWorkspace`** · `src/frontend/lib/domain/architecture.ts:92-95` · type · ×5 files · ×13 uses

```ts
export type ArchitectureWorkspace
```

`created`: per operation, the element id or new file path it created; the backend always sends it.

**`Ask`** · `src/frontend/lib/domain/decisions.ts:10` · type · ×5 files · ×12 uses

```ts
export type Ask
```

A structured ask; `answer` and `delivery` are null while it is open.

**`BrainstormSpecification`** · `src/frontend/lib/domain/brainstorm.ts:61` · type · ×5 files · ×9 uses

```ts
export type BrainstormSpecification
```

**`CanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:61` · type · ×5 files · ×9 uses

```ts
export type CanvasAttachment
```

**`CanvasFrame`** · `src/frontend/lib/domain/canvasDocument.ts:20-27` · interface · ×5 files · ×5 uses

```ts
export interface CanvasFrame
```

**`FactoryBoardWave`** · `src/frontend/lib/domain/factory.ts:205` · type · ×5 files · ×16 uses

```ts
export type FactoryBoardWave
```

A row of the board's waves, with the fields the row of an older factory lacks.

**`ModelProvider`** · `src/frontend/lib/domain/types.ts:180` · type · ×5 files · ×16 uses

```ts
export type ModelProvider
```

**`NestedToolCall`** · `src/frontend/lib/domain/threads.ts:166-174` · interface · ×5 files · ×7 uses

```ts
export interface NestedToolCall
```

A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept.

**`PendingMessage`** · `src/frontend/lib/domain/threads.ts:65` · type · ×5 files · ×7 uses

```ts
export type PendingMessage
```

A message sent as `steer` or `queue` (a follow-up) that the harness has not read yet.

**`SendMode`** · `src/frontend/lib/domain/threads.ts:261` · type · ×5 files · ×4 uses

```ts
export type SendMode
```

`prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end.

**`ThreadWorkspaceState`** · `src/frontend/lib/domain/threads.ts:267` · type · ×5 files · ×14 uses

```ts
export type ThreadWorkspaceState
```

A thread's factory workspace (`workspace` null: it has none) and its live preview (contract thread-workspaces).

**`TopicNode`** · `src/frontend/lib/domain/memory.ts:11` · type · ×5 files · ×15 uses

```ts
export type TopicNode
```

A topic in the tree: `path` is slash-separated from the top (`coding/python`), `descriptor` its one-line description.

**`UiPart`** · `src/frontend/lib/domain/threads.ts:228` · type · ×5 files · ×13 uses

```ts
export type UiPart
```

Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread").
`at` is an ISO time.

**`isTurnInProgress`** · `src/frontend/lib/domain/threads.ts:129` · constant · ×5 files · ×6 uses

```ts
export const isTurnInProgress
```

A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up.

**`modelRefFor`** · `src/frontend/lib/domain/threads.ts:316-319` · function · ×5 files · ×7 uses

```ts
export function modelRefFor(harness: Harness, model: Model, thinking: string | null): ModelRef
```

`model` of `harness` at `thinking` (medium when none), clamped to the model's ladder; null for a model without reasoning.

**`selectableHarnesses`** · `src/frontend/lib/domain/threads.ts:336-338` · function · ×5 files · ×6 uses

```ts
export function selectableHarnesses(harnesses: Harness[]): Harness[]
```

Harnesses a thread may start on or switch to: bare, available, with models.

**`AgentChoice`** · `src/frontend/lib/domain/threads.ts:103` · type · ×4 files · ×9 uses

```ts
export type AgentChoice
```

An agent a new thread can start with (contract thread-agents); `source` may hold values this client does not know.

**`Brainstorm`** · `src/frontend/lib/domain/brainstorm.ts:76-83` · type · ×4 files · ×18 uses

```ts
export type Brainstorm
```

The factory's `brainstorm.get` answer with each log's items narrowed to their record's fields and its graph's tokens widened.

**`BrainstormItem`** · `src/frontend/lib/domain/brainstorm.ts:53-56` · type · ×4 files · ×7 uses

```ts
export type BrainstormItem<R extends BrainstormRecordName>
```

An item of record `R`: meta always, record fields only when the factory wrote them (an old item lacks newer ones).

**`BranchChanges`** · `src/frontend/lib/domain/files.ts:55` · type · ×4 files · ×5 uses

```ts
export type BranchChanges
```

A branch's changes against where it branched off its target (a factory task's, a thread workspace's).

**`BranchMeta`** · `src/frontend/lib/domain/histories.ts:11` · type · ×4 files · ×10 uses

```ts
export type BranchMeta
```

`qa_count` is null when the chat's messages are malformed.

**`Checkpoint`** · `src/frontend/lib/domain/threads.ts:83` · type · ×4 files · ×8 uses

```ts
export type Checkpoint
```

The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one.

**`DiffStatus`** · `src/frontend/lib/domain/files.ts:52` · type · ×4 files · ×8 uses

```ts
export type DiffStatus
```

**`FALLBACK_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:10` · constant · ×4 files · ×5 uses

```ts
export const FALLBACK_ASPECT
```

**`FactoryTimelineEntry`** · `src/frontend/lib/domain/factory.ts:166-168` · type · ×4 files · ×8 uses

```ts
export type FactoryTimelineEntry
```

One entry of a task's timeline, discriminated on `kind`.

**`FactoryUsage`** · `src/frontend/lib/domain/factory.ts:110` · type · ×4 files · ×8 uses

```ts
export type FactoryUsage
```

Tokens and dollars (rounded to cents) of model calls; `input` is uncached input tokens.

**`FactoryWaveDetail`** · `src/frontend/lib/domain/factory.ts:213-218` · interface · ×4 files · ×6 uses

```ts
export interface FactoryWaveDetail extends Omit<FactoryWave, "tasks">
```

`waves.get` answers `{ wave: FactoryWaveDetail }`.

**`FactoryWaveRow`** · `src/frontend/lib/domain/factory.ts:203` · type · ×4 files · ×9 uses

```ts
export type FactoryWaveRow
```

A wave as one line of a listing, part `waveRows` of `waves.list`.

**`ModelDefaults`** · `src/frontend/lib/domain/types.ts:178` · type · ×4 files · ×11 uses

```ts
export type ModelDefaults
```

**`OpenSecretRequest`** · `src/frontend/lib/domain/threads.ts:303` · type · ×4 files · ×5 uses

```ts
export type OpenSecretRequest
```

A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the engine's).

**`PI_HARNESS`** · `src/frontend/lib/domain/threads.ts:322` · constant · ×4 files · ×8 uses

```ts
export const PI_HARNESS
```

The engine's id of Pi as gigachad runs it: bare, loading only what the thread's role lists.

**`RootFile`** · `src/frontend/lib/domain/files.ts:8` · type · ×4 files · ×8 uses

```ts
export type RootFile
```

**`RouteCard`** · `src/frontend/lib/domain/edgeRouting.ts:19-24` · interface · ×4 files · ×14 uses

```ts
export interface RouteCard extends Rect
```

**`TASK_STATE_LABELS`** · `src/frontend/lib/domain/factory.ts:89-100` · constant · ×4 files · ×5 uses

```ts
export const TASK_STATE_LABELS: Record<FactoryShownState, string>
```

**`TexProject`** · `src/frontend/lib/domain/latex.ts:24` · type · ×4 files · ×6 uses

```ts
export type TexProject
```

The LaTeX project a file belongs to.

- `folder` is the project folder (the root's folder), the chat and the rebuild watch are keyed by it
- `root` is the `.tex` that builds, null when no rule found one
- `candidates` are the root `.tex` files a picker offers when `root` is null (empty for non-`.tex` files)

**`ThreadUsage`** · `src/frontend/lib/domain/threads.ts:86` · type · ×4 files · ×9 uses

```ts
export type ThreadUsage
```

The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none.

**`ToolStatusLine`** · `src/frontend/lib/domain/threads.ts:71` · type · ×4 files · ×7 uses

```ts
export type ToolStatusLine
```

A tool server's status line set now on a thread (`GET /threads/{id}/tool-status`); a cleared line is absent.

**`TurnId`** · `src/frontend/lib/domain/threads.ts:34` · type · ×4 files · ×11 uses

```ts
export type TurnId
```

**`canvasEntityId`** · `src/frontend/lib/domain/canvasDocument.ts:154-156` · function · ×4 files · ×6 uses

```ts
export function canvasEntityId(): string
```

**`centre`** · `src/frontend/lib/domain/edgeBend.ts:12` · constant · ×4 files · ×4 uses

```ts
export const centre
```

**`centre`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](domain/edgeBend.ts.md#interface-centre)

**`opensInWorkbench`** · `src/frontend/lib/domain/workbench.ts:19-21` · function · ×4 files · ×5 uses

```ts
export function opensInWorkbench(path: string): boolean
```

Whether storage key or disk path `path` opens in the workbench: a `.tex .bib .sty .cls` or `.md` file, except notes (`note/<name>`), which stay in the document editor.

**`parseCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:234-244` · function · ×4 files · ×4 uses

```ts
export function parseCanvasDoc(text: string): CanvasDocument
```

Parse and migrate a saved canvas; blank text is a new, empty one.
Throws for anything else that is no version 1 canvas, like `canonical_snapshot` in `src/lib/content/canvas_store.py`: shown as empty, the next save would overwrite it.

**`waveStageLabel`** · `src/frontend/lib/domain/factory.ts:245-248` · function · ×4 files · ×4 uses

```ts
export function waveStageLabel(wave: Pick<FactoryWave, "stage" | "reason" | "interrupted">): string
```

A wave's stage as the board and a Pi tab show it: interrupted over the stage, a blocked wave's reason after it.

**`A4_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:9` · constant · ×3 files · ×3 uses

```ts
export const A4_ASPECT
```

**`ArchitectureView`** · `src/frontend/lib/domain/architecture.ts:46-59` · interface · ×3 files · ×5 uses

```ts
export interface ArchitectureView
```

**`ArchitectureViewNode`** · `src/frontend/lib/domain/architecture.ts:22-33` · interface · ×3 files · ×3 uses

```ts
export interface ArchitectureViewNode
```

**`AskAnswerChoice`** · `src/frontend/lib/domain/decisions.ts:13` · type · ×3 files · ×4 uses

```ts
export type AskAnswerChoice
```

Exactly one: an option's index, or the owner's own non-empty text (the backend refuses anything else).

**`BrainstormDecision`** · `src/frontend/lib/domain/brainstorm.ts:59` · type · ×3 files · ×12 uses

```ts
export type BrainstormDecision
```

**`BrainstormGraphNode`** · `src/frontend/lib/domain/brainstorm.ts:73` · type · ×3 files · ×51 uses

```ts
export type BrainstormGraphNode
```

**`BrainstormPoint`** · `src/frontend/lib/domain/brainstorm.ts:62` · type · ×3 files · ×12 uses

```ts
export type BrainstormPoint
```

**`CanvasMutation`** · `src/frontend/lib/domain/canvasDocument.ts:111-117` · interface · ×3 files · ×8 uses

```ts
export interface CanvasMutation
```

One canvas change: upsert sets `value` on entity `id`, delete omits it.

**`Capability`** · `src/frontend/lib/domain/threads.ts:40` · type · ×3 files · ×4 uses

```ts
export type Capability
```

**`ContextUsage`** · `src/frontend/lib/domain/threads.ts:54` · type · ×3 files · ×4 uses

```ts
export type ContextUsage
```

**`EditResult`** · `src/frontend/lib/domain/memory.ts:28` · type · ×3 files · ×3 uses

```ts
export type EditResult
```

Outcome of one edit, in batch order; `id` is the new fact's id of an add.

**`EngineEvent`** · `src/frontend/lib/domain/threads.ts:57` · type · ×3 files · ×5 uses

```ts
export type EngineEvent
```

**`FactoryAgentRow`** · `src/frontend/lib/domain/factory.ts:195` · type · ×3 files · ×6 uses

```ts
export type FactoryAgentRow
```

One agent of the agents table; its tier is its launch's (`agent`), null before one is recorded.

**`FactoryTaskDetail`** · `src/frontend/lib/domain/factory.ts:118` · type · ×3 files · ×5 uses

```ts
export type FactoryTaskDetail
```

`tasks.get`: the whole task, also a row of it.

**`KernelSpecs`** · `src/frontend/lib/domain/jupyter.ts:11` · type · ×3 files · ×6 uses

```ts
export type KernelSpecs
```

`default`: the spec a notebook opens with when it names none.

**`NoticeAction`** · `src/frontend/lib/domain/threads.ts:45` · type · ×3 files · ×2 uses

```ts
export type NoticeAction
```

**`PLOT_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:391` · constant · ×3 files · ×3 uses

```ts
export const PLOT_UI_PART_TOOL
```

**`PiCatalog`** · `src/frontend/lib/domain/types.ts:182` · type · ×3 files · ×8 uses

```ts
export type PiCatalog
```

**`PiView`** · `src/frontend/lib/domain/types.ts:195-197` · type · ×3 files · ×4 uses

```ts
export type PiView
```

What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null until its
first message creates one. Legacy: a tab naming a Pi session from before agent threads (`sessionId`), read only until that
session is imported as a thread.

**`ProviderUsageReport`** · `src/frontend/lib/domain/types.ts:186` · type · ×3 files · ×7 uses

```ts
export type ProviderUsageReport
```

**`RIGHTWARD_ROUTING`** · `src/frontend/lib/domain/edgeRouting.ts:47` · constant · ×3 files · ×3 uses

```ts
export const RIGHTWARD_ROUTING: RoutingStyle
```

Of a left-to-right diagram with narrow gaps between its columns; its layout sizes those gaps by these.

**`SKILL_CALL`** · `src/frontend/lib/domain/threads.ts:249` · constant · ×3 files · ×3 uses

```ts
export const SKILL_CALL
```

A text opening with a skill call, `$<name>`; whether a skill has that name is for the library or the session to say.

**`ScheduledTask`** · `src/frontend/lib/domain/schedules.ts:7` · type · ×3 files · ×22 uses

```ts
export type ScheduledTask
```

**`ShortenedOutput`** · `src/frontend/lib/domain/threads.ts:140-144` · interface · ×3 files · ×3 uses

```ts
export interface ShortenedOutput
```

Where the whole of a shortened tool output is read (`fetchToolOutput`), and how long it is.

**`SkillSummary`** · `src/frontend/lib/domain/threads.ts:258` · type · ×3 files · ×2 uses

```ts
export type SkillSummary
```

A skill of the user's library, called as `$<name>`.

**`StoredImage`** · `src/frontend/lib/domain/latex.ts:36` · type · ×3 files · ×9 uses

```ts
export type StoredImage
```

A pasted image stored on disk: its absolute `path`, its `placeholder_path` (image folder and file name) relative to the folder it is stored under, the `reference` line to insert into the open file and the `changed` absolute paths of other files the paste rewrote (the root when `graphicx` was added).

**`ThreadCommand`** · `src/frontend/lib/domain/threads.ts:246` · type · ×3 files · ×2 uses

```ts
export type ThreadCommand
```

Narrowed: the schema allows a null `description`, the command menu expects text.

**`ThreadContextFold`** · `src/frontend/lib/domain/threads.ts:185-196` · type · ×3 files · ×2 uses

```ts
export type ThreadContextFold
```

A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first.

**`ThreadDefaults`** · `src/frontend/lib/domain/threads.ts:95` · type · ×3 files · ×3 uses

```ts
export type ThreadDefaults
```

What a new thread starts on without a model pick: the place resolver's one default, shaped like a `ModelRef`.

**`ThreadSearchResult`** · `src/frontend/lib/domain/threads.ts:242` · type · ×3 files · ×3 uses

```ts
export type ThreadSearchResult
```

Narrowed: the schema allows a hit without an `itemId` (the engine names no item), the search UI expects one.

**`ThreadStatus`** · `src/frontend/lib/domain/threads.ts:126` · type · ×3 files · ×7 uses

```ts
export type ThreadStatus
```

`waiting`: a dialog or secret request is open.

**`Topic`** · `src/frontend/lib/domain/memory.ts:17` · type · ×3 files · ×3 uses

```ts
export type Topic
```

A topic with its facts.

**`TopicEdit`** · `src/frontend/lib/domain/memory.ts:20-25` · type · ×3 files · ×3 uses

```ts
export type TopicEdit
```

One edit of a batch; `expect` on update is the text last seen, a different stored text fails with `conflict`.

**`TranscriptItem`** · `src/frontend/lib/domain/threads.ts:51-53` · type · ×3 files · ×14 uses

```ts
export type TranscriptItem
```

The engine's item as the backend sends it: a long tool output shortened, then `outputChars` tells how long it is.

**`ViewportSize`** · `src/frontend/lib/domain/viewport.ts:3-6` · interface · ×3 files · ×6 uses

```ts
export interface ViewportSize
```

**`WorkspacePreview`** · `src/frontend/lib/domain/threads.ts:273` · type · ×3 files · ×6 uses

```ts
export type WorkspacePreview
```

A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the whole window.

**`compactStateLabel`** · `src/frontend/lib/domain/factory.ts:105-107` · function · ×3 files · ×4 uses

```ts
export function compactStateLabel(state: string): string
```

A task state's words in lower case for compact views; text that names no task state stays as it is.

**`emptyCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:150-152` · function · ×3 files · ×3 uses

```ts
export function emptyCanvasDoc(): CanvasDocument
```

**`mountOf`** · `src/frontend/lib/domain/files.ts:17` · constant · ×3 files · ×8 uses

```ts
export const mountOf
```

Registered path of a file-root node: its mount when set, else its own path.

**`pairMessages`** · `src/frontend/lib/domain/pairs.ts:14-21` · function · ×3 files · ×4 uses

```ts
export function pairMessages(messages: Message[]): Pair[]
```

Pair user/assistant messages, padding a missing assistant reply with an empty one.

**`piCustomText`** · `src/frontend/lib/domain/threads.ts:553-557` · function · ×3 files · ×3 uses

```ts
export function piCustomText(content: unknown): string
```

The text of a Pi custom message's `content`: a string, or the text blocks of a block list.

**`A4_WIDTH`** · `src/frontend/lib/domain/canvasDocument.ts:8` · constant · ×2 files · ×2 uses

```ts
export const A4_WIDTH
```

**`AgentIssue`** · `src/frontend/lib/domain/threads.ts:100` · type · ×2 files · ×2 uses

```ts
export type AgentIssue
```

Why an agent does not work as described; `text` is ready to show. It never blocks a start.

**`ArchitectureElement`** · `src/frontend/lib/domain/architecture.ts:11-20` · interface · ×2 files · ×3 uses

```ts
export interface ArchitectureElement
```

**`AttachmentPatch`** · `src/frontend/lib/domain/canvasDocument.ts:65` · type · ×2 files · ×3 uses

```ts
export type AttachmentPatch
```

Fields a placed attachment window may change.

**`BrainstormFields`** · `src/frontend/lib/domain/brainstorm.ts:34-51` · interface · ×2 files · ×3 uses

```ts
export interface BrainstormFields extends Record<BrainstormRecordName, object>
```

The fields per record, the factory's items narrowed to what the frontend reads. Refs are item ids; `from` (parent ids) links
records, only links between specifications order plans. Extends the record names so a record the factory adds fails the type check until it is named here.

- decision: answers the questions its `from` names
- plan: `factory_plans` non-empty once the plan started; its `after` is a leftover of older factories
- specification: `repo` empty = the brainstorm's repo; the factory's `after` lines name the specifications it waits
  for, read them as links from `Brainstorm.work`

**`BrainstormGraphTokens`** · `src/frontend/lib/domain/brainstorm.ts:72` · type · ×2 files · ×2 uses

```ts
export type BrainstormGraphTokens
```

A graph node's tokens; `cacheRead` and `cacheWrite` absent from an older factory (unknown).

**`BrainstormIdea`** · `src/frontend/lib/domain/brainstorm.ts:57` · type · ×2 files · ×4 uses

```ts
export type BrainstormIdea
```

**`CANVAS_COLLECTIONS`** · `src/frontend/lib/domain/canvasDocument.ts:90` · constant · ×2 files · ×2 uses

```ts
export const CANVAS_COLLECTIONS
```

The document's id-keyed entity arrays. Order is the order mutations are derived in.

**`CODING_AGENT_NAME`** · `src/frontend/lib/domain/threads.ts:112` · constant · ×2 files · ×4 uses

```ts
export const CODING_AGENT_NAME
```

The name clients show where no agent was chosen.

**`CanvasAcceptedBatch`** · `src/frontend/lib/domain/canvasDocument.ts:119-123` · interface · ×2 files · ×6 uses

```ts
export interface CanvasAcceptedBatch
```

**`CanvasText`** · `src/frontend/lib/domain/canvasDocument.ts:67-76` · interface · ×2 files · ×3 uses

```ts
export interface CanvasText
```

**`ConfigForm`** · `src/frontend/lib/domain/factory.ts:77` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](factory-answers/answers.ts.md#interface-ConfigForm)

**`Cursor`** · `src/frontend/lib/domain/threads.ts:37` · type · ×2 files · ×1 uses

```ts
export type Cursor
```

Opaque resume point of an event stream: subscribing with it replays every event after it.

**`DecidedEntry`** · `src/frontend/lib/domain/decisions.ts:18` · type · ×2 files · ×8 uses

```ts
export type DecidedEntry
```

A decision taken without the owner; `id` is `recorded:<uuid>` or `factory:<key>`.

**`DialogRequest`** · `src/frontend/lib/domain/threads.ts:55` · type · ×2 files · ×2 uses

```ts
export type DialogRequest
```

**`DirectoryListing`** · `src/frontend/lib/domain/files.ts:45` · type · ×2 files · ×2 uses

```ts
export type DirectoryListing
```

Subdirectories of `path` on the backend host; `parent` is null at the filesystem root.

**`EdgeAttachment`** · `src/frontend/lib/domain/edgeRouting.ts:221-224` · interface · ×2 files · ×4 uses

```ts
export interface EdgeAttachment
```

**`EditableRecordKind`** · `src/frontend/lib/domain/brainstorm.ts:23` · type · ×2 files · ×4 uses

```ts
export type EditableRecordKind
```

The records a card edits; plan notes are only shown.

**`FactoryAnswers`** · `src/frontend/lib/domain/factoryAnswers.ts:29-33` · interface · ×2 files · ×2 uses

```ts
export interface FactoryAnswers
```

What each action's parser returns.

**`FactoryNotice`** · `src/frontend/lib/domain/factoryNotices.ts:15-26` · interface · ×2 files · ×6 uses

```ts
export interface FactoryNotice
```

**`FactoryPlan`** · `src/frontend/lib/domain/factory.ts:221` · type · ×2 files · ×3 uses

```ts
export type FactoryPlan
```

`plans.get {plan: <store>}`.

**`FactoryPreview`** · `src/frontend/lib/domain/factory.ts:147` · type · ×2 files · ×4 uses

```ts
export type FactoryPreview
```

**`FactoryRoundTrigger`** · `src/frontend/lib/domain/factory.ts:150` · type · ×2 files · ×2 uses

```ts
export type FactoryRoundTrigger
```

What opened a round; `hooks` only in rounds an older factory stored.

**`FactoryTier`** · `src/frontend/lib/domain/factory.ts:51` · type · ×2 files · ×2 uses

```ts
export type FactoryTier
```

**`FactoryTimelineData`** · `src/frontend/lib/domain/factory.ts:157-161` · type · ×2 files · ×5 uses

```ts
export type FactoryTimelineData
```

`data` of each timeline entry kind, with the values only an older factory stored.

**`FactoryWave`** · `src/frontend/lib/domain/factory.ts:183` · type · ×2 files · ×2 uses

```ts
export type FactoryWave
```

A wave as every client sees it: tasks on one branch, reviewed and merged as a whole.

**`FormChange`** · `src/frontend/lib/domain/factory.ts:77` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](factory-answers/answers.ts.md#interface-FormChange)

**`INHERITED_MODEL`** · `src/frontend/lib/domain/threads.ts:325` · constant · ×2 files · ×2 uses

```ts
export const INHERITED_MODEL
```

The model id a harness lists for "its own pick" (Pi's default): names no model, so it is never offered or chosen by itself.

**`ImageRef`** · `src/frontend/lib/domain/threads.ts:42` · type · ×2 files · ×2 uses

```ts
export type ImageRef
```

**`KernelSpecInfo`** · `src/frontend/lib/domain/jupyter.ts:8` · type · ×2 files · ×2 uses

```ts
export type KernelSpecInfo
```

One kernel environment the backend offers for a notebook; `needs_ipykernel`: starting a kernel in it installs ipykernel first.

**`LatexBuild`** · `src/frontend/lib/domain/latex.ts:15` · type · ×2 files · ×3 uses

```ts
export type LatexBuild
```

`pdf_path`: the newest PDF on disk, from an earlier build when this one failed, null when none exists.

**`LatexIssue`** · `src/frontend/lib/domain/latex.ts:12` · type · ×2 files · ×2 uses

```ts
export type LatexIssue
```

A TeX error: `file` (absolute) and `line` are null when the log names none.

**`LatexTemplates`** · `src/frontend/lib/domain/latex.ts:45` · type · ×2 files · ×4 uses

```ts
export type LatexTemplates
```

The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty.

**`MEMORY_TOOL_NAMES`** · `src/frontend/lib/domain/memoryTool.ts:7` · constant · ×2 files · ×2 uses

```ts
export const MEMORY_TOOL_NAMES
```

The memory tools' names; the backend expands the chat's `memory` toggle into these.

**`Model`** · `src/frontend/lib/domain/threads.ts:59` · type · ×2 files · ×1 uses

```ts
export type Model
```

**`NestedCallState`** · `src/frontend/lib/domain/threads.ts:527` · type · ×2 files · ×3 uses

```ts
export type NestedCallState
```

**`NestedCanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:44-48` · type · ×2 files · ×3 uses

```ts
export type NestedCanvasAttachment
```

**`NoticeLevel`** · `src/frontend/lib/domain/threads.ts:44` · type · ×2 files · ×1 uses

```ts
export type NoticeLevel
```

**`PREVIEW_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:390` · constant · ×2 files · ×3 uses

```ts
export const PREVIEW_UI_PART_TOOL
```

**`Pair`** · `src/frontend/lib/domain/pairs.ts:4-11` · interface · ×2 files · ×5 uses

```ts
export interface Pair
```

One question and its answer. Messages alternate user, assistant, so a pair starts at an even message index.

**`ProjectData`** · `src/frontend/lib/domain/projects.ts:22` · type · ×2 files · ×11 uses

```ts
export type ProjectData
```

**`PromptMeta`** · `src/frontend/lib/domain/types.ts:188` · type · ×2 files · ×5 uses

```ts
export type PromptMeta
```

**`Routes`** · `src/frontend/lib/domain/edgeRouting.ts:57` · type · ×2 files · ×6 uses

```ts
export type Routes
```

Routes by connection id; a connection that cannot be routed is missing.

**`SHELL_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:362` · constant · ×2 files · ×2 uses

```ts
export const SHELL_UI_PART_TOOL
```

The tool name of the UI-only part a thread's `!`/`!!` run records.

**`ShownField`** · `src/frontend/lib/domain/factory.ts:77` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](factory-answers/answers.ts.md#interface-ShownField)

**`TaskDefinition`** · `src/frontend/lib/domain/schedules.ts:8` · type · ×2 files · ×3 uses

```ts
export type TaskDefinition
```

**`TaskRun`** · `src/frontend/lib/domain/schedules.ts:9` · type · ×2 files · ×3 uses

```ts
export type TaskRun
```

**`ThreadBranches`** · `src/frontend/lib/domain/threads.ts:97` · type · ×2 files · ×4 uses

```ts
export type ThreadBranches
```

The branches a new thread can start from, `current` preselected.

**`ToolNotice`** · `src/frontend/lib/domain/threads.ts:74-80` · interface · ×2 files · ×2 uses

```ts
export interface ToolNotice
```

A tool server's notice as the `tool_notice` frame relays it; `id` is unique per notice.

**`TopicFact`** · `src/frontend/lib/domain/memory.ts:14` · type · ×2 files · ×4 uses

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

**`WIDGET_ERROR_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:420` · constant · ×2 files · ×2 uses

```ts
export const WIDGET_ERROR_UI_PART_TOOL
```

**`WIDGET_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:389` · constant · ×2 files · ×3 uses

```ts
export const WIDGET_UI_PART_TOOL
```

The tool whose UI-only parts are widgets: HTML pages the agent shows the user.

**`WorktreeList`** · `src/frontend/lib/domain/files.ts:50` · type · ×2 files · ×2 uses

```ts
export type WorktreeList
```

A mount's worktrees; `is_clone`: the mount holds a `.git` folder, only clones have worktrees.

**`ZoomAnchor`** · `src/frontend/lib/domain/viewport.ts:14` · type · ×2 files · ×2 uses

```ts
export type ZoomAnchor
```

**`applyCanvasMutations`** · `src/frontend/lib/domain/canvasDocument.ts:132-148` · function · ×2 files · ×4 uses

```ts
export function applyCanvasMutations(document: CanvasDocument, mutations: CanvasMutation[]): CanvasDocument
```

Apply upserts and deletes in order to a copy of `document`, touching only affected collections.

**`attachmentName`** · `src/frontend/lib/domain/canvasAttachments.ts:28-31` · function · ×2 files · ×2 uses

```ts
export function attachmentName(attachment: CanvasAttachment, shownName?: string): string
```

Title shown on an attachment window; `shownName` is the display name its project gives the file, if any.

**`bendPoint`** · `src/frontend/lib/domain/edgeBend.ts:27` · constant · ×2 files · ×2 uses

```ts
export const bendPoint
```

Where a connection with this bend passes: off the midpoint between the card centres, along the normal of the line joining them.

**`bendPoint`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](domain/edgeBend.ts.md#interface-bendPoint)

**`buildHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:11-13` · function · ×2 files · ×2 uses

```ts
export function buildHistoryFile(filename: string, slug: string | null): string
```

Inverse of `parseHistoryFile`.

**`cameraToOffset`** · `src/frontend/lib/domain/viewport.ts:17-22` · function · ×2 files · ×3 uses

```ts
export function cameraToOffset(camera: InfiniteViewportCamera, viewport: ViewportSize): Point
```

Screen offset of the world origin for a camera centered on `centerX/centerY`.

**`codemodeScriptOf`** · `src/frontend/lib/domain/threads.ts:522-525` · function · ×2 files · ×2 uses

```ts
export function codemodeScriptOf(toolName: string, args: unknown): string | null
```

The script of a codemode call; null for any other call or arguments without a script.

**`defaultArchitectureEntry`** · `src/frontend/lib/domain/architecturePaths.ts:12-13` · constant · ×2 files · ×3 uses

```ts
export const defaultArchitectureEntry
```

The entry a window opens without a file: the first system, else the first entry that has a view.

**`factoryNoticesLabel`** · `src/frontend/lib/domain/factoryNotices.ts:137-140` · function · ×2 files · ×2 uses

```ts
export function factoryNoticesLabel(notices: readonly FactoryNotice[]): string
```

The one line of `notices` closed: a single one's title, else their number and the newest that needs attention, or the newest.

**`factoryNoticesOf`** · `src/frontend/lib/domain/factoryNotices.ts:126-129` · function · ×2 files · ×3 uses

```ts
export function factoryNoticesOf({ source, text }: Pick<InjectedContextItem, "source" | "text">): FactoryNotice[] | null
```

The notices of an injection by the factory's tool server; null for any other injection.

**`filePreviewOf`** · `src/frontend/lib/domain/threads.ts:404-408` · function · ×2 files · ×3 uses

```ts
export function filePreviewOf(content: unknown): ShownFilePreview | null
```

**`firstNamedModel`** · `src/frontend/lib/domain/threads.ts:328-330` · function · ×2 files · ×2 uses

```ts
export function firstNamedModel(harness: Harness): Model | undefined
```

A harness's first model that names a model, else its first.

**`hasWaveSummary`** · `src/frontend/lib/domain/factoryNotices.ts:132-134` · function · ×2 files · ×3 uses

```ts
export function hasWaveSummary(notice: FactoryNotice): boolean
```

Whether the notice's body is a merged wave's summary, written for the user.

**`injectedContextLabel`** · `src/frontend/lib/domain/threads.ts:513-516` · function · ×2 files · ×2 uses

```ts
export function injectedContextLabel(item: InjectedContextItem): string
```

The one line an injected context shows: an ended process's name and how it ended, a message's sender, any other injection's summary.

**`isFolderNode`** · `src/frontend/lib/domain/files.ts:26` · constant · ×2 files · ×7 uses

```ts
export const isFolderNode
```

Whether a tree node can hold others; a folder that was not listed yet has no `children`.

**`isModelSetByPlace`** · `src/frontend/lib/domain/threads.ts:121-123` · function · ×2 files · ×2 uses

```ts
export function isModelSetByPlace({ modelPlace }: ThreadDefaults): boolean
```

Whether the model is set by a place the user's most recently used model does not override: project, agent or thread.

**`nestedCallDepths`** · `src/frontend/lib/domain/threads.ts:536-540` · function · ×2 files · ×2 uses

```ts
export function nestedCallDepths(calls: readonly NestedToolCall[]): Map<string, number>
```

Each nested call's depth below the row's own call: 0 for a call the row's tool made itself.

**`nestedCallState`** · `src/frontend/lib/domain/threads.ts:530-533` · function · ×2 files · ×2 uses

```ts
export function nestedCallState(call: NestedToolCall): NestedCallState
```

How a nested call ended: no result means it never finished (contract codemode-calls).

**`newestWidgets`** · `src/frontend/lib/domain/threads.ts:451-454` · function · ×2 files · ×2 uses

```ts
export function newestWidgets(parts: readonly UiPart[]): Map<string, ThreadWidget>
```

The newest version of every widget, by id.

**`offsetToCamera`** · `src/frontend/lib/domain/viewport.ts:25-31` · function · ×2 files · ×3 uses

```ts
export function offsetToCamera(offset: Point, scale: number, viewport: ViewportSize): InfiniteViewportCamera
```

Inverse of `cameraToOffset` at a given scale.

**`plotTitleOf`** · `src/frontend/lib/domain/threads.ts:394-396` · function · ×2 files · ×2 uses

```ts
export function plotTitleOf(content: unknown): string | null
```

The name of the plot a part's content shows, null for any other content; the figure is read apart (`fetchThreadPlot`).

**`polylineMidpoint`** · `src/frontend/lib/domain/edgeRouting.ts:302-314` · function · ×2 files · ×2 uses

```ts
export function polylineMidpoint(points: readonly Point[]): Point
```

The point halfway along a polyline.

**`poolMessageOf`** · `src/frontend/lib/domain/threads.ts:498-510` · function · ×2 files · ×2 uses

```ts
export function poolMessageOf(item: InjectedContextItem): { label: string; markdown: string } | null
```

A message of another agent as people read it: who sent it, and its Markdown without the heading of ids; null for any other injection.

**`shellRunOf`** · `src/frontend/lib/domain/threads.ts:376-386` · function · ×2 files · ×2 uses

```ts
export function shellRunOf(content: unknown): ShellRun | null
```

The run a `shell` part's content holds; null for content without a command.

**`shownFiles`** · `src/frontend/lib/domain/threads.ts:457-460` · function · ×2 files · ×2 uses

```ts
export function shownFiles(parts: readonly UiPart[]): ShownFilePreview[]
```

The files the agent showed, each with its newest title.

**`threadAgentName`** · `src/frontend/lib/domain/threads.ts:115-118` · function · ×2 files · ×2 uses

```ts
export function threadAgentName(summary: ThreadSummary): string | null
```

The agent a thread's header names: its agent's stored name, else `Coding`; null where neither is true (a role or an imported thread).

**`widgetErrorOf`** · `src/frontend/lib/domain/threads.ts:429-433` · function · ×2 files · ×2 uses

```ts
export function widgetErrorOf(content: unknown): ThreadWidgetError | null
```

**`widgetOf`** · `src/frontend/lib/domain/threads.ts:443-448` · function · ×2 files · ×3 uses

```ts
export function widgetOf(content: unknown): ThreadWidget | null
```

The widget version a part's content holds, null for any other content.

**`ArchitectureTreeEntry`** · `src/frontend/lib/domain/architecture.ts:76-82` · interface · ×1 files · ×3 uses

```ts
export interface ArchitectureTreeEntry
```

How a source file is listed, from what it declares: a system declares one
top-level element (`backend/backend.c4`), a module one element extending
another file's (`backend/api.c4`), a view file only views.

**`AttachmentKind`** · `src/frontend/lib/domain/canvasDocument.ts:62` · type · ×1 files · ×2 uses

```ts
export type AttachmentKind
```

**`BRAINSTORM_DIFF_TYPE`** · `src/frontend/lib/domain/brainstorm.ts:99` · constant · ×1 files · ×1 uses

```ts
export const BRAINSTORM_DIFF_TYPE
```

The Pi custom message type of the diff the supervisor received at a turn.

**`BackendConfig`** · `src/frontend/lib/domain/types.ts:184` · type · ×1 files · ×1 uses

```ts
export type BackendConfig
```

**`BrainstormDetails`** · `src/frontend/lib/domain/brainstorm.ts:91` · type · ×1 files · ×2 uses

```ts
export type BrainstormDetails
```

The factory's `brainstorm.details` answer with its parts narrowed.

**`BrainstormPlan`** · `src/frontend/lib/domain/brainstorm.ts:60` · type · ×1 files · ×4 uses

```ts
export type BrainstormPlan
```

**`BrainstormPlanPart`** · `src/frontend/lib/domain/brainstorm.ts:85-89` · type · ×1 files · ×1 uses

```ts
export type BrainstormPlanPart
```

What hangs under one ended plan, narrowed like `Brainstorm`.

**`BrainstormQuestion`** · `src/frontend/lib/domain/brainstorm.ts:58` · type · ×1 files · ×1 uses

```ts
export type BrainstormQuestion
```

**`BranchChild`** · `src/frontend/lib/domain/histories.ts:13` · type · ×1 files · ×1 uses

```ts
export type BranchChild
```

**`CANVAS_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:11` · constant · ×1 files · ×2 uses

```ts
export const CANVAS_ASPECT
```

**`CODEMODE_TOOL`** · `src/frontend/lib/domain/threads.ts:519` · constant · ×1 files · ×2 uses

```ts
export const CODEMODE_TOOL
```

The tool of Pi's codemode: its call runs a JavaScript script (`{ code }`) whose calls are the call's nested calls.

**`COLLECTION_KIND`** · `src/frontend/lib/domain/canvasDocument.ts:103-108` · constant · ×1 files · ×1 uses

```ts
export const COLLECTION_KIND: Record<CanvasCollection, CanvasEntityKind>
```

**`CORNER_RADIUS`** · `src/frontend/lib/domain/edgeRouting.ts:329` · constant · ×1 files · ×1 uses

```ts
export const CORNER_RADIUS
```

Orthogonal connector, like a flowchart: leave each card perpendicular to its
side. Facing sides give a Z whose middle lane `bend` shifts along the axis;
perpendicular sides give a single L. Corners are rounded.

**`CanvasSnapshot`** · `src/frontend/lib/domain/canvasDocument.ts:126-129` · interface · ×1 files · ×2 uses

```ts
export interface CanvasSnapshot
```

A canonical materialized canvas: every entity carries a stable `id`.

**`ChatHistoriesResponse`** · `src/frontend/lib/domain/histories.ts:8` · type · ×1 files · ×1 uses

```ts
export type ChatHistoriesResponse
```

**`ChatHistory`** · `src/frontend/lib/domain/histories.ts:16` · type · ×1 files · ×2 uses

```ts
export type ChatHistory
```

A saved chat as `GET /chat-histories/<file>` returns it, with the revision it was read at.

**`DIFF_RECORDS`** · `src/frontend/lib/domain/brainstorm.ts:104` · constant · ×1 files · ×1 uses

```ts
export const DIFF_RECORDS
```

**`EDITABLE_FIELDS`** · `src/frontend/lib/domain/brainstorm.ts:113-126` · constant · ×1 files · ×3 uses

```ts
export const EDITABLE_FIELDS: EditableFields
```

The one table of what a card edits: its title field and its text fields.

**`FACTORY_REPO`** · `src/frontend/lib/domain/factory.ts:30` · constant · ×1 files · ×2 uses

```ts
export const FACTORY_REPO
```

The factory's own repository: `release.status` and `release.promote` compare and promote its master.

**`FACTORY_TIERS`** · `src/frontend/lib/domain/factory.ts:55` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_TIERS
```

**`FactoryActionName`** · `src/frontend/lib/domain/factory.ts:24` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/factory-answers/action-names.ts`](factory-answers/action-names.ts.md#interface-FactoryActionName)

**`FactoryConfig`** · `src/frontend/lib/domain/factory.ts:80-82` · interface · ×1 files · ×2 uses

```ts
export interface FactoryConfig
```

`config.get`: whether the repo has a `factory.yaml`.

**`FactoryInsights`** · `src/frontend/lib/domain/factoryAnswers.ts:27` · type · ×1 files · ×5 uses

```ts
export type FactoryInsights
```

The `insights` answer; `standstills` is absent in the answer of a release before it, which the published type does not say.

**`FactoryModelList`** · `src/frontend/lib/domain/factory.ts:44-46` · interface · ×1 files · ×2 uses

```ts
export interface FactoryModelList
```

`models.get` and `models.set`: the user's factory models (`provider/model` ids), the only ones a task may use.

**`FactoryOrchestrator`** · `src/frontend/lib/domain/factory.ts:197` · type · ×1 files · ×1 uses

```ts
export type FactoryOrchestrator
```

A wave's orchestrator; `wave` (its wave's id) is its key.

**`FactoryPlanSpecification`** · `src/frontend/lib/domain/factory.ts:223` · type · ×1 files · ×1 uses

```ts
export type FactoryPlanSpecification
```

A specification of a plan with what it cost (dollars) and its waves' tags, oldest first.

**`FactoryPlanWave`** · `src/frontend/lib/domain/factory.ts:225` · type · ×1 files · ×3 uses

```ts
export type FactoryPlanWave
```

A declared wave of a plan; `cost` in dollars.

**`FactoryPromotion`** · `src/frontend/lib/domain/factory.ts:33` · type · ×1 files · ×1 uses

```ts
export type FactoryPromotion
```

A promotion of the factory's release to its master's head (`release.promote`, `ReleaseStatus.lastPromotion`).

**`FactoryReleaseStatus`** · `src/frontend/lib/domain/factory.ts:35` · type · ×1 files · ×2 uses

```ts
export type FactoryReleaseStatus
```

`release.status`: the release the factory runs against its master, what runs, the last promotion.

**`FactoryRepoAdd`** · `src/frontend/lib/domain/factory.ts:38-41` · interface · ×1 files · ×1 uses

```ts
export interface FactoryRepoAdd
```

`repos.add`: the repo it registered (the primary checkout of the path given) and every registered one.

**`FactoryRepoSettings`** · `src/frontend/lib/domain/factory.ts:69-74` · interface · ×1 files · ×6 uses

```ts
export interface FactoryRepoSettings
```

`settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`.

**`FactoryResolvedSettings`** · `src/frontend/lib/domain/factory.ts:64` · type · ×1 files · ×2 uses

```ts
export type FactoryResolvedSettings
```

A repo's settings over the defaults, with `preview`, which only gigachad reads.

**`FactoryRoles`** · `src/frontend/lib/domain/factory.ts:61` · type · ×1 files · ×2 uses

```ts
export type FactoryRoles
```

The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default.

**`FactoryShownState`** · `src/frontend/lib/domain/factory.ts:87` · type · ×1 files · ×6 uses

```ts
export type FactoryShownState
```

A task's state as shown: one of the factory's, or `starting` (none yet), `interrupted` or `unknown`.

**`FactoryTaskAction`** · `src/frontend/lib/domain/factory.ts:27` · type · ×1 files · ×1 uses

```ts
export type FactoryTaskAction
```

The task actions the core would accept for a task now, as `FactoryTask.actions` lists them.

**`FactoryTaskCommand`** · `src/frontend/lib/domain/factory.ts:139` · type · ×1 files · ×3 uses

```ts
export type FactoryTaskCommand
```

Transitions the core takes with the task id alone (`tasks.<command>`).

**`FactoryTaskOverrides`** · `src/frontend/lib/domain/factory.ts:126` · type · ×1 files · ×2 uses

```ts
export type FactoryTaskOverrides
```

Settings over the repo's stored ones for one new task.

**`FactoryTaskRemoval`** · `src/frontend/lib/domain/factory.ts:142-145` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTaskRemoval
```

`tasks.remove`: the removed id and, under `force`, what work it dropped.

**`FactoryTaskStart`** · `src/frontend/lib/domain/factory.ts:129-136` · interface · ×1 files · ×3 uses

```ts
export interface FactoryTaskStart
```

The params of `tasks.start`.

**`FactoryTaskState`** · `src/frontend/lib/domain/factory.ts:84` · type · ×1 files · ×1 uses

```ts
export type FactoryTaskState
```

**`FactoryTierModels`** · `src/frontend/lib/domain/factory.ts:58` · type · ×1 files · ×2 uses

```ts
export type FactoryTierModels
```

The model (`provider/model`) of each tier.

**`FactoryTimeline`** · `src/frontend/lib/domain/factory.ts:171-174` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTimeline
```

`tasks.timeline`: the entries after `since`, `next` the cursor for the following read.

**`FactoryWaveList`** · `src/frontend/lib/domain/factory.ts:201` · type · ×1 files · ×2 uses

```ts
export type FactoryWaveList
```

`waves.list`; `brainstorm` is null outside a factory session.

**`FactoryWaveListParts`** · `src/frontend/lib/domain/factory.ts:207` · type · ×1 files · ×4 uses

```ts
export type FactoryWaveListParts
```

`waves.list` read with `parts`: only the parts asked for are there.

**`FactoryWaveMessage`** · `src/frontend/lib/domain/factory.ts:228-231` · interface · ×1 files · ×1 uses

```ts
export interface FactoryWaveMessage
```

`waves.message {id: <wave id>, text}`: `question` is the orchestrator's open question it answers, null when none was open.

**`FactoryWaveReview`** · `src/frontend/lib/domain/factory.ts:181` · type · ×1 files · ×3 uses

```ts
export type FactoryWaveReview
```

One review of a wave's whole diff; its model is `agent.model`.

**`FactoryWaveStage`** · `src/frontend/lib/domain/factory.ts:177` · type · ×1 files · ×1 uses

```ts
export type FactoryWaveStage
```

Where a wave is: a rejected wave is `blocked` with reason `rejected`.

**`FactoryWaveTask`** · `src/frontend/lib/domain/factory.ts:179` · type · ×1 files · ×1 uses

```ts
export type FactoryWaveTask
```

One declared task of a wave and, once started, its task (`taskId`) and state (`pending` before the start).

**`Frequency`** · `src/frontend/lib/domain/schedules.ts:12` · type · ×1 files · ×2 uses

```ts
export type Frequency
```

**`ImportedFrom`** · `src/frontend/lib/domain/threads.ts:239` · type · ×1 files · ×0 uses

```ts
export type ImportedFrom
```

The original session file (absolute `path`); `continuable` false: the engine refused it, so no engine action works on the thread.

**`KanbanCard`** · `src/frontend/lib/domain/projects.ts:20` · type · ×1 files · ×4 uses

```ts
export type KanbanCard
```

**`KanbanColumnId`** · `src/frontend/lib/domain/projects.ts:18` · type · ×1 files · ×11 uses

```ts
export type KanbanColumnId
```

**`LatexPrimitive`** · `src/frontend/lib/domain/latex.ts:42` · type · ×1 files · ×4 uses

```ts
export type LatexPrimitive
```

One slide primitive of a template set: `id` is `<group>/<name>`, `group_label` the group's heading, `summary` a one-line plain-text description, `text` the frame to insert, `preview` the version of its preview image, null without one.

**`MEMORY_MCP_PREFIX`** · `src/frontend/lib/domain/memoryTool.ts:10` · constant · ×1 files · ×1 uses

```ts
export const MEMORY_MCP_PREFIX
```

How Pi names the memory MCP server's tools: `mcp__<server>__<tool>`.

**`MONTH_DAYS`** · `src/frontend/lib/domain/schedules.ts:39` · constant · ×1 files · ×1 uses

```ts
export const MONTH_DAYS
```

The days every month has: cron skips the months without a 29th, 30th or 31st.

**`MaybeKnown`** · `src/frontend/lib/domain/factory.ts:254` · type · ×1 files · ×1 uses

```ts
export type MaybeKnown
```

A cost, time or token count as the factory answers it: null or absent while unknown.

**`MemoryOpLine`** · `src/frontend/lib/domain/memoryTool.ts:15-19` · interface · ×1 files · ×1 uses

```ts
export interface MemoryOpLine
```

One op of an `apply_memory_ops` call: `marker` (`+`, `~`, `−`, `write_doc`, `describe`), `ref` the id or path it names.

**`Overrule`** · `src/frontend/lib/domain/decisions.ts:15` · type · ×1 files · ×2 uses

```ts
export type Overrule
```

**`OverruleRequest`** · `src/frontend/lib/domain/decisions.ts:21` · type · ×1 files · ×1 uses

```ts
export type OverruleRequest
```

`decider` as the entry shows it: the store needs it for `factory:` ids it does not hold yet.

**`ProcessExit`** · `src/frontend/lib/domain/threads.ts:466-473` · interface · ×1 files · ×4 uses

```ts
export interface ProcessExit
```

A background process's end as its `processExit` part records it (contract engine-choice, "A background process that ended").

**`ReasoningLevels`** · `src/frontend/lib/domain/types.ts:176` · type · ×1 files · ×1 uses

```ts
export type ReasoningLevels
```

Ordered `reasoning_effort` values the model accepts, `none` = off, empty = can't reason.

**`RouteEnds`** · `src/frontend/lib/domain/edgeRouting.ts:122` · interface · ×1 files · ×1 uses

```ts
export interface RouteEnds
```

Two cards a route joins.

**`RouteInput`** · `src/frontend/lib/domain/edgeRouting.ts:50-54` · interface · ×1 files · ×2 uses

```ts
export interface RouteInput
```

What to route: every connection around every card, all in one go.

**`RouterName`** · `src/frontend/lib/domain/edgeRouting.ts:60` · type · ×1 files · ×2 uses

```ts
export type RouterName
```

"settled" routes whole diagrams, "quick" the few connections a drag moves, which must not wait behind a whole diagram.

**`RunningKernel`** · `src/frontend/lib/domain/jupyter.ts:14` · type · ×1 files · ×1 uses

```ts
export type RunningKernel
```

The kernel the backend runs for one notebook path.

**`SandboxOutputRecord`** · `src/frontend/lib/domain/types.ts:139-144` · interface · ×1 files · ×1 uses

```ts
export interface SandboxOutputRecord
```

**`SandboxToolResultRecord`** · `src/frontend/lib/domain/types.ts:146-151` · interface · ×1 files · ×1 uses

```ts
export interface SandboxToolResultRecord
```

**`ScheduleDraft`** · `src/frontend/lib/domain/schedules.ts:15-29` · interface · ×1 files · ×4 uses

```ts
export interface ScheduleDraft
```

What the form holds; only the fields of its `frequency` count.

**`ShellRun`** · `src/frontend/lib/domain/threads.ts:365-373` · interface · ×1 files · ×2 uses

```ts
export interface ShellRun
```

A `!`/`!!` run as its `shell` UI-only part records it (contract pi-tab-threads, "Shell commands").

**`Side`** · `src/frontend/lib/domain/edgeRouting.ts:17` · type · ×1 files · ×1 uses

```ts
export type Side
```

**`SynctexClickedSource`** · `src/frontend/lib/domain/latex.ts:30` · type · ×1 files · ×1 uses

```ts
export type SynctexClickedSource
```

The source spot SyncTeX finds for a double-clicked spot in the PDF, with the 0-based UTF-8 byte `column` of the clicked character in its line (0 when unknown), what Neovim's cursor takes.

**`SynctexSource`** · `src/frontend/lib/domain/latex.ts:27` · type · ×1 files · ×1 uses

```ts
export type SynctexSource
```

The source spot SyncTeX finds for a spot in the PDF: the absolute `path` of the source file and its 1-based `line`.

**`SynctexView`** · `src/frontend/lib/domain/latex.ts:33` · type · ×1 files · ×1 uses

```ts
export type SynctexView
```

The PDF spot SyncTeX finds for a source line: 1-based `page`, `x`, `y` in PDF points from its top-left corner and the line's `words` to find on the page.

**`TERMINAL_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:463` · constant · ×1 files · ×2 uses

```ts
export const TERMINAL_UI_PART_TOOL
```

The tool name of the UI-only parts of the `terminal` tool, among them each ended background process's `processExit` part.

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

A template set a new presentation can start from: `name` goes to the create request, `label` is what the file type choice shows.

**`ThinkingLevel`** · `src/frontend/lib/domain/threads.ts:41` · type · ×1 files · ×0 uses

```ts
export type ThinkingLevel
```

**`ThreadActivity`** · `src/frontend/lib/domain/threads.ts:56` · type · ×1 files · ×1 uses

```ts
export type ThreadActivity
```

**`ThreadClientFrame`** · `src/frontend/lib/domain/threads.ts:275-277` · type · ×1 files · ×1 uses

```ts
export type ThreadClientFrame
```

**`ThreadConfiguration`** · `src/frontend/lib/domain/threads.ts:109` · type · ×1 files · ×2 uses

```ts
export type ThreadConfiguration
```

A thread's record and what it resolves to now; `agent` is the record's, `issues` are today's.

**`ThreadServerFrame`** · `src/frontend/lib/domain/threads.ts:279-300` · type · ×1 files · ×5 uses

```ts
export type ThreadServerFrame
```

**`ToolCallProgress`** · `src/frontend/lib/domain/types.ts:91-94` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallProgress
```

`tool_progress` SSE payload: an updated timeline for a running tool.

**`ToolCallResult`** · `src/frontend/lib/domain/types.ts:105-113` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallResult
```

`tool_result` SSE payload: every field is always present on the wire. It carries no
 arguments or status, so the browser keeps the arguments it already has and derives status.

**`ToolCallStarted`** · `src/frontend/lib/domain/types.ts:97-101` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallStarted
```

`tool_call` SSE payload: the call the model made, before it runs.

**`ToolResult`** · `src/frontend/lib/domain/threads.ts:146-158` · interface · ×1 files · ×0 uses

```ts
export interface ToolResult
```

**`ToolSource`** · `src/frontend/lib/domain/types.ts:42-46` · interface · ×1 files · ×1 uses

```ts
export interface ToolSource
```

A cited source as it reaches the browser: the backend strips the model-only evidence
 `content` from every source before emitting the result event.

**`TurnResult`** · `src/frontend/lib/domain/threads.ts:43` · type · ×1 files · ×1 uses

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

**`WireContextFold`** · `src/frontend/lib/domain/threads.ts:48` · type · ×1 files · ×1 uses

```ts
export type WireContextFold
```

A fold as the wire carries it, `from` / `to` being transcript item ids, an inclusive range; `ThreadContextFold` names them otherwise.

**`Worktree`** · `src/frontend/lib/domain/files.ts:47` · type · ×1 files · ×4 uses

```ts
export type Worktree
```

**`ZETTELKASTEN_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:410` · constant · ×1 files · ×1 uses

```ts
export const ZETTELKASTEN_UI_PART_TOOL
```

**`arrowHeadPath`** · `src/frontend/lib/domain/edgeRouting.ts:317-324` · function · ×1 files · ×1 uses

```ts
export function arrowHeadPath(tip: Point, from: Point): string
```

Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side.

**`bendThrough`** · `src/frontend/lib/domain/edgeBend.ts:30` · constant · ×1 files · ×3 uses

```ts
export const bendThrough
```

The bend that makes a connection pass `point`'s projection onto the normal: the inverse of `bendPoint`.

**`bendThrough`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](domain/edgeBend.ts.md#interface-bendThrough)

**`branchSyncTitle`** · `src/frontend/lib/domain/threads.ts:543-550` · function · ×1 files · ×1 uses

```ts
export function branchSyncTitle(text: string): string
```

One line for the user on a `factory-sync` message, whose wording agent-factory owns (`syncMessage`, `conflictText`).

**`browserTimezone`** · `src/frontend/lib/domain/schedules.ts:43` · constant · ×1 files · ×1 uses

```ts
export const browserTimezone
```

**`choiceOnServedHarness`** · `src/frontend/lib/domain/threads.ts:350-357` · function · ×1 files · ×1 uses

```ts
export function choiceOnServedHarness(choice: ModelRef, harnesses: Harness[]): ModelRef | null
```

A stored model choice as Pi serves it: a choice on the retired Claude harness becomes Pi's listed `anthropic/<slug>`.

- Its thinking is kept when the Pi model offers it, else dropped
- Null when Pi lists no such model; any other choice is returned unchanged

**`dayAndTime`** · `src/frontend/lib/domain/schedules.ts:93-103` · function · ×1 files · ×4 uses

```ts
export function dayAndTime(iso: string, now: number): string
```

`Today 08:00`, `Tomorrow 08:00`, `Mon 08:00` within six days, else `12 May 08:00`, on this browser's clocks.

**`diffEntities`** · `src/frontend/lib/domain/canvasDocument.ts:277-294` · function · ×1 files · ×1 uses

```ts
export function diffEntities<T extends { id: string }>(
  before: readonly T[],
  after: readonly T[],
  same: (a: T, b: T) => boolean = jsonEqual,
): EntityChange<T>[]
```

Per-entity delta between two id-keyed lists. Unchanged references and entities `same` calls equal are ignored.
Upserts and new entities come first in `after` order, deletions follow in `before` order.

**`displayName`** · `src/frontend/lib/domain/projects.ts:34-36` · function · ×1 files · ×1 uses

```ts
export function displayName(projects: ProjectDisplayNames[], slug: string | null | undefined, path: string): string | undefined
```

The display name project `slug` gives its file `path`, undefined when it has none.

**`draftOf`** · `src/frontend/lib/domain/schedules.ts:56-74` · function · ×1 files · ×1 uses

```ts
export function draftOf(schedule: Schedule, now: number): ScheduleDraft
```

**`edgeAttachments`** · `src/frontend/lib/domain/edgeRouting.ts:248-281` · function · ×1 files · ×2 uses

```ts
export function edgeAttachments(cards: readonly RouteCard[], edges: ReadonlyArray<Pick<RouteEdge, "id" | "source" | "target">>): Map<string, EdgeAttachment>
```

Slot points for every edge, keyed by edge id. An edge with an endpoint
missing from `cards` is omitted.

**`formatKnown`** · `src/frontend/lib/domain/factory.ts:257-259` · function · ×1 files · ×1 uses

```ts
export function formatKnown(value: MaybeKnown, format: (known: number) => string): string
```

`format(value)`, or `UNKNOWN_MARK` for an unknown value.

**`historyChanges`** · `src/frontend/lib/domain/canvasDocument.ts:313-320` · function · ×1 files · ×2 uses

```ts
export function historyChanges(before: CanvasDocument, after: CanvasDocument): CanvasHistoryChange[]
```

Per-entity delta between two docs, matched by id.

**`isBrowserTool`** · `src/frontend/lib/domain/threads.ts:163` · constant · ×1 files · ×3 uses

```ts
export const isBrowserTool
```

**`isClearOfCards`** · `src/frontend/lib/domain/edgeRouting.ts:151-160` · function · ×1 files · ×1 uses

```ts
export function isClearOfCards(route: readonly Point[], cards: readonly Rect[]): boolean
```

Whether no segment of a right-angled route runs through a card.

**`isNewFileIn`** · `src/frontend/lib/domain/files.ts:39-42` · function · ×1 files · ×1 uses

```ts
export function isNewFileIn(folders: ListedFolder[], path: string): boolean
```

Whether `path` lies below one of `folders` without being in their listed trees yet: a file created since they were listed.
A file the tree hides on purpose (ignored, build output) counts as new every time.

**`keyPairs`** · `src/frontend/lib/domain/pairs.ts:34-47` · function · ×1 files · ×2 uses

```ts
export function keyPairs(pairs: readonly Pair[], previous?: PairKeys): PairKeys
```

A key per pair that survives the delete of an earlier pair and the replacement of one of its messages (a streamed answer,
a toggled attachment): a pair keeps the key of the earlier pair that shares a message with it, else it takes a new one.

**`loadRouter`** · `src/frontend/lib/domain/edgeRouting.ts:76-79` · function · ×1 files · ×1 uses

```ts
export function loadRouter(): Promise<boolean>
```

Starts the settled router once; resolves false if it cannot route, leaving connections unrouted.

**`memoryToolView`** · `src/frontend/lib/domain/memoryTool.ts:51-70` · function · ×1 files · ×1 uses

```ts
export function memoryToolView(name: string, args: unknown): MemoryToolView | null
```

The summary and op lines of a memory tool call; null for another tool or arguments that cannot be read.

**`newScheduleDraft`** · `src/frontend/lib/domain/schedules.ts:50-54` · function · ×1 files · ×1 uses

```ts
export function newScheduleDraft(now: number): ScheduleDraft
```

**`omitKey`** · `src/frontend/lib/domain/canvasDocument.ts:182-184` · function · ×1 files · ×1 uses

```ts
export function omitKey<T extends object>(value: T, key: string): T
```

Copy of `value` without `key`; the type stays that of `value` since the key may be a legacy field.

**`orthogonalRoute`** · `src/frontend/lib/domain/edgeRouting.ts:332-352` · function · ×1 files · ×1 uses

```ts
export function orthogonalRoute(from: AttachPoint, to: AttachPoint, bend: number)
```

The unrouted elbow between two attach points; `axis` is the way a Z's middle lane slides, null for an L.

**`pdfFileNameOf`** · `src/frontend/lib/domain/latex.ts:48-50` · function · ×1 files · ×1 uses

```ts
export function pdfFileNameOf(root: string): string
```

The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`.

**`processExitOf`** · `src/frontend/lib/domain/threads.ts:476-480` · function · ×1 files · ×2 uses

```ts
export function processExitOf(content: unknown): ProcessExit | null
```

The end a `processExit` part's content holds; null for any other content.

**`reframeCamera`** · `src/frontend/lib/domain/viewport.ts:63-67` · function · ×1 files · ×1 uses

```ts
export function reframeCamera(offset: Point, scale: number, previous: ViewportSize, next: ViewportSize, factor = 1): { offset: Point, scale: number }
```

Carry a view across a frame resize and an optional host zoom `factor`. The world
point at the frame center stays centered, so an embedded canvas magnifies with its
host while still showing the same view.

**`relocatedProjectPath`** · `src/frontend/lib/domain/workbench.ts:43-48` · function · ×1 files · ×1 uses

```ts
export function relocatedProjectPath(path: string, oldSlug: string, newSlug: string): string
```

`path`, a file or a workbench folder of project `oldSlug`, as it is named once the project is `newSlug`; any other path stays.

**`relocatedWorkbenchPath`** · `src/frontend/lib/domain/workbench.ts:29-40` · function · ×1 files · ×1 uses

```ts
export function relocatedWorkbenchPath(path: string, oldSlug: string, newSlug: string): string
```

Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself.

- A project's workbench files live under `<root>/workbench/<kind>/<slug>/<stem>/`, a project rename moves that folder
- Only a path at or below a `<stem>` folder of that shape (or a `<slug>` folder plus one segment, indistinguishable from a folder entry) changes, so a root or file merely named like the folders stays

**`requestRoutes`** · `src/frontend/lib/domain/edgeRouting.ts:67-71` · function · ×1 files · ×1 uses

```ts
export function requestRoutes(name: RouterName, input: RouteInput): Promise<Routes | null>
```

Routes in the background, in the order asked; null when routing is unavailable or failed. A router's worker starts with its first request.

**`restoreHistory`** · `src/frontend/lib/domain/canvasDocument.ts:326-360` · function · ×1 files · ×2 uses

```ts
export function restoreHistory(doc: CanvasDocument, changes: CanvasHistoryChange[], direction: "undo" | "redo"): CanvasDocument
```

Replay a recorded delta onto the live doc. A change is skipped when its entity was edited since
(no longer equals the expected state), and removed entities return at their recorded index.

**`roundedPath`** · `src/frontend/lib/domain/edgeRouting.ts:284-299` · function · ×1 files · ×2 uses

```ts
export function roundedPath(points: readonly Point[], radius: number): string
```

A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment.

**`scheduleOf`** · `src/frontend/lib/domain/schedules.ts:77-90` · function · ×1 files · ×1 uses

```ts
export function scheduleOf(draft: ScheduleDraft): Schedule | null
```

The schedule a draft stands for, null while a field it needs is empty.

**`serializeCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:246-248` · function · ×1 files · ×1 uses

```ts
export function serializeCanvasDoc(doc: CanvasDocument): string
```

**`sessionSkillText`** · `src/frontend/lib/domain/threads.ts:252-255` · function · ×1 files · ×1 uses

```ts
export function sessionSkillText(text: string, commands: readonly Pick<ThreadCommand, "name">[]): string
```

`text` with a `$<name>` call of a skill only the session itself offers as `/skill:<name>`, how the harness expands it.

**`steppedRoute`** · `src/frontend/lib/domain/edgeRouting.ts:194-210` · function · ×1 files · ×1 uses

```ts
export function steppedRoute(source: Rect, target: Rect, cards: readonly Rect[]): Point[]
```

A right-angled route from the right side of `source` to the left side of `target` that steps past the columns in between.

Routes to one target share their last turn and stretch. `cards` are all of the diagram's, `source` and `target` among them.

**`stretchedRoute`** · `src/frontend/lib/domain/edgeRouting.ts:125-148` · function · ×1 files · ×1 uses

```ts
export function stretchedRoute(route: Point[], before: RouteEnds, after: RouteEnds): Point[]
```

A right-angled route whose cards moved: its ends stay attached and its segments right-angled, cards in the way are ignored.

**`withoutToolHeading`** · `src/frontend/lib/domain/fileContent.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function withoutToolHeading(text: string): string
```

A diagram tool's document without its heading, for a view that has no room for it.

**`writtenNoteOf`** · `src/frontend/lib/domain/threads.ts:413-418` · function · ×1 files · ×1 uses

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
