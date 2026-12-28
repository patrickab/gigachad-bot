# `src/frontend/lib`

The web frontend's shared code below its screens: backend access, data types, settings, file and drawing helpers.

Desktop, phone and share pages all build on this code, so that a file path, a pen stroke, a saved setting or a backend error does not need its own handling in each feature. The data layer in `client` is the way to the backend, except that the notebook editor, Neovim and the terminal open their own connections at addresses it gives them; `domain` names most of what it returns and the rules views agree on, and `platform` hides whether the app runs in a browser or in the Linux desktop app. The files directly in this directory are helpers that several screens need, such as running a chat turn, exporting a canvas as an image or parsing a diff.

Every page that uses the data layer installs the adapter from `clientSetup.ts` before its first request through it; the root layout's inline scripts (`app/layout.tsx`) show the stored theme and ask the backend for the theme stylesheet before that, finding the backend by the same rules as the adapter. The adapter gives the data layer the backend address, browser storage and page signals, takes the address chosen in the desktop app from `platform`, and hands requests and stream messages to `perf` for the performance records. Screens then call or subscribe through `client`, which types most of its answers with `domain`. It keeps one shared copy of values that several views show, such as the project and document lists, and, while a view subscribes to one, keeps its old value when reading it again fails; other calls, such as loading a saved chat, ask the backend each time. Two flows shared by several screens sit on top: `chatTurn.ts` streams a model's reply into a message, writing a streaming failure into that message instead of throwing unless the caller takes the failure over, and saves a chat behind turns another device stored meanwhile, or refuses when that would change them; `workbenchLead.ts` writes the lines that tell a document chat's agent which file it is about.

## Boundaries

- Pages, features, components, contexts and hooks of the frontend may all import from here, but `client` only through its entry `@/lib/client`
- The data layer in `client` must not import `utils.ts`; outside tests the linter refuses the path `@/lib/utils` there, but it does not catch a relative path
- `client` does not use window, document, localStorage or the desktop app itself: it reaches them through the adapter from `clientSetup.ts`
- `factory-answers` is a copy of what the agent factory package publishes, written from the same checkout by `scripts/sync-factory-answers.sh`, so that the frontend does not depend on the package

## Where to change

- Call a new backend route or keep its answer current in every view: `src/frontend/lib/client`, `src/frontend/lib/domain`
- Read a new or changed answer of the agent factory: `src/frontend/lib/client/state/factoryReads.ts`, `src/frontend/lib/domain/factoryAnswers.ts`, `src/frontend/lib/factory-answers`
- Show the result of a new chat tool: `src/frontend/lib/toolCalls.ts`
- Change how the app finds its backend address: `src/frontend/lib/clientSetup.ts`, `src/frontend/lib/platform`
- Change how handwriting looks on screen and in exported images: `src/frontend/lib/canvasExport.ts`, `src/frontend/lib/drawing.ts`
- Open a new file type or change how a file is shown by its extension: `src/frontend/lib/domain/workbench.ts`, `src/frontend/lib/paths.ts`

## Parent

- [`src/frontend/`](../frontend.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`client/`](lib/client.md)                        | The web frontend's data layer: the shared code through which screens read, change and follow backend data. |
| [`domain/`](lib/domain.md)                        | The web frontend's shared vocabulary: types of what the backend answers, and the display-free rules all views agree on. |
| [`factory-answers/`](lib/factory-answers.md)      | The frontend's local copy of what the agent factory publishes: its actions, answer types, sample data and shared texts. |
| [`perf/`](lib/perf.md)                            | Measures what the user waits for in the web app and sends the timings to the backend as performance records. |
| [`platform/`](lib/platform.md)                    | Hides the differences between web browser and Linux desktop app from the rest of the frontend. |
| [`settings/`](lib/settings.md)                    | Defines the app's settings and stores them: per user on the server, or per browser on the device. |
| [`theme/`](lib/theme.md)                          | ? |
| [`ambientCanvas.ts`](lib/ambientCanvas.ts.md)     | Shares the canvas of the app's animated background with windows that show the same picture |
| [`answerSegments.ts`](lib/answerSegments.ts.md)   | Splits a stored chat answer into the model's reasoning and its answer text, in the order they were written. |
| [`canvasExport.ts`](lib/canvasExport.ts.md)       | Draws a canvas's ink, text and images into a PNG or JPEG image for export and screenshots |
| [`canvasRender.ts`](lib/canvasRender.ts.md)       | Turns a saved canvas document into a JPEG to attach to a chat, and places its images for PDF export and screenshots |
| [`chatTurn.ts`](lib/chatTurn.ts.md)               | Runs one turn of the plain chat: builds the model's history, streams the reply, and saves without losing others' turns. |
| [`clientSetup.ts`](lib/clientSetup.ts.md)         | Tells the data layer where the backend is and how to reach browser storage and page signals |
| [`copyText.ts`](lib/copyText.ts.md)               | Copies text to the clipboard, also on pages served over plain http |
| [`diff.ts`](lib/diff.ts.md)                       | Parses unified patches into numbered lines for every diff view, inline or side by side |
| [`download.ts`](lib/download.ts.md)               | Saves a generated file such as a PDF or Markdown to the user's device, in browser and desktop app |
| [`drawing.ts`](lib/drawing.ts.md)                 | Freehand ink shared by every canvas: stroke data, outlines, bounds, colours and stored precision |
| [`fileLinks.ts`](lib/fileLinks.ts.md)             | Recognises local file paths in agent answers and turns them into links that open the file |
| [`findInPage.ts`](lib/findInPage.ts.md)           | Finds text in what the page shows, for the find bar (components/ui/FindBar). |
| [`fuzzy.ts`](lib/fuzzy.ts.md)                     | Fuzzy matching and ranking for the file pickers: scores how well a name or path fits typed letters |
| [`hostHandoff.ts`](lib/hostHandoff.ts.md)         | The hand-over of a composer from one host's gigachad to another's, when the user switches hosts in it. |
| [`latexBuildQueue.ts`](lib/latexBuildQueue.ts.md) | Queue that runs LaTeX builds one at a time and merges requests made meanwhile into one more build |
| [`models.ts`](lib/models.ts.md)                   | Helpers for model selectors: translate model ids, name models and group the catalog for every model picker. |
| [`palette.ts`](lib/palette.ts.md)                 | Gives code that cannot use CSS, such as canvas drawing and exports, the active theme's colours |
| [`pathTree.ts`](lib/pathTree.ts.md)               | Turns a flat list of file paths into a folder tree that opens where the paths first branch |
| [`paths.ts`](lib/paths.ts.md)                     | Path helpers for the whole frontend: split, shorten, compare and classify file paths. |
| [`pointer.ts`](lib/pointer.ts.md)                 | Helpers that follow a pointer drag until release, on a drag handle or on the whole window |
| [`retryImport.ts`](lib/retryImport.ts.md)         | Retries loading a lazy code chunk, so a rebuild or deploy does not break a page that is open. |
| [`storage.ts`](lib/storage.ts.md)                 | Safe access to browser storage that never throws, even when storage is blocked, full or missing |
| [`store.ts`](lib/store.ts.md)                     | Minimal shared store: one value outside React that tells its subscribers when it is replaced |
| [`themeTransition.ts`](lib/themeTransition.ts.md) | Plays the animated colour change when the theme switches, one switch at a time for the whole page |
| [`toolCalls.ts`](lib/toolCalls.ts.md)             | Reads a chat's tool calls into the data each renderer shows: sources, plots, diagrams, mind maps |
| [`utils.ts`](lib/utils.ts.md)                     | Small helpers used across the interface: class names, keyboard checks, error texts, elapsed times and short counts |
| [`workbenchLead.ts`](lib/workbenchLead.ts.md)     | Writes the opening lines that tell a document chat's agent which file it is about, and when to add them |

## Imports from

- [`packages/harness-bridge/src/`](../../packages/harness-bridge/src.md)
- [`src/frontend/hooks/`](hooks.md)
- [`src/frontend/packages/chat-ui/src/`](packages/chat-ui/src.md)

## Imported by

- [`src/frontend/`](../frontend.md)
- [`src/frontend/app/`](app.md)
- [`src/frontend/app/_components/`](app/_components.md)
- [`src/frontend/app/m/`](app/m.md)
- [`src/frontend/app/m/file/`](app/m/file.md)
- [`src/frontend/app/present/`](app/present.md)
- [`src/frontend/app/share/`](app/share.md)
- [`src/frontend/components/content/`](components/content.md)
- [`src/frontend/components/content/markdown/`](components/content/markdown.md)
- [`src/frontend/components/content/passages/`](components/content/passages.md)
- [`src/frontend/components/content/pdf/`](components/content/pdf.md)
- [`src/frontend/components/diagram/`](components/diagram.md)
- [`src/frontend/components/ui/`](components/ui.md)
- [`src/frontend/components/ui/file-tree/`](components/ui/file-tree.md)
- [`src/frontend/components/ui/snap-view/`](components/ui/snap-view.md)
- [`src/frontend/contexts/`](contexts.md)
- [`src/frontend/features/ambient/`](features/ambient.md)
- [`src/frontend/features/chat/`](features/chat.md)
- [`src/frontend/features/chat/messages/`](features/chat/messages.md)
- [`src/frontend/features/conversation/`](features/conversation.md)
- [`src/frontend/features/conversation/composer/`](features/conversation/composer.md)
- [`src/frontend/features/conversation/preview/`](features/conversation/preview.md)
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
- [`src/frontend/features/factory/panel/`](features/factory/panel.md)
- [`src/frontend/features/factory/panel/planGraph/`](features/factory/panel/planGraph.md)
- [`src/frontend/features/factory/panel/setup/`](features/factory/panel/setup.md)
- [`src/frontend/features/latex/`](features/latex.md)
- [`src/frontend/features/latex/present/`](features/latex/present.md)
- [`src/frontend/features/memory/`](features/memory.md)
- [`src/frontend/features/mobile/`](features/mobile.md)
- [`src/frontend/features/mobile/canvas/`](features/mobile/canvas.md)
- [`src/frontend/features/mobile/chat/`](features/mobile/chat.md)
- [`src/frontend/features/mobile/factory/`](features/mobile/factory.md)
- [`src/frontend/features/mobile/files/`](features/mobile/files.md)
- [`src/frontend/features/mobile/new/`](features/mobile/new.md)
- [`src/frontend/features/mobile/review/`](features/mobile/review.md)
- [`src/frontend/features/mobile/sessions/`](features/mobile/sessions.md)
- [`src/frontend/features/mobile/thread/`](features/mobile/thread.md)
- [`src/frontend/features/mobile/workbench/`](features/mobile/workbench.md)
- [`src/frontend/features/navigation/`](features/navigation.md)
- [`src/frontend/features/notebook/`](features/notebook.md)
- [`src/frontend/features/pi/`](features/pi.md)
- [`src/frontend/features/pi/factory/`](features/pi/factory.md)
- [`src/frontend/features/pi/findings/`](features/pi/findings.md)
- [`src/frontend/features/plugins/`](features/plugins.md)
- [`src/frontend/features/projects/`](features/projects.md)
- [`src/frontend/features/schedules/`](features/schedules.md)
- [`src/frontend/features/settings/`](features/settings.md)
- [`src/frontend/features/sharing/`](features/sharing.md)
- [`src/frontend/features/sign-in/`](features/sign-in.md)
- [`src/frontend/features/store/`](features/store.md)
- [`src/frontend/features/threads/`](features/threads.md)
- [`src/frontend/features/workbench/`](features/workbench.md)
- [`src/frontend/features/zettelkasten/`](features/zettelkasten.md)
- [`src/frontend/hooks/`](hooks.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cn`](lib/utils.ts.md#interface-cn) | function | ×153 | ×439 |  | `src/frontend/lib/utils.ts:8-10` |
| [`errorMessage`](lib/utils.ts.md#interface-errorMessage) | function | ×63 | ×88 | Message of `cause` when it is an `Error` with a non-empty message, else `fallback`. | `src/frontend/lib/utils.ts:34-36` |
| [`describeError`](lib/utils.ts.md#interface-describeError) | function | ×53 | ×69 | Message of an `Error`, else the string form of `error`. | `src/frontend/lib/utils.ts:29-31` |
| [`baseName`](lib/paths.ts.md#interface-baseName) | function | ×47 | ×76 | Return the last segment of a slash-separated path. | `src/frontend/lib/paths.ts:2-5` |
| [`cancelInteraction`](lib/perf/interactions.ts.md#interface-cancelInteraction) | re-export | ×35 | ×60 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:17` |
| [`cancelInteraction`](lib/perf/interactions.ts.md#interface-cancelInteraction) | function | ×35 | ×60 | Drop a running `name`, e.g. of a picker closed before its preview came. | `src/frontend/lib/perf/interactions.ts:153-155` |
| [`interactionPainted`](lib/perf/interactions.ts.md#interface-interactionPainted) | re-export | ×26 | ×43 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:17` |
| [`interactionPainted`](lib/perf/interactions.ts.md#interface-interactionPainted) | function | ×26 | ×43 | Record `step` of a running `name` after the next paint, once; call it from an effect that committed the step's content. | `src/frontend/lib/perf/interactions.ts:114-123` |
| [`Attachment`](lib/domain/types.ts.md#interface-Attachment) | interface | ×23 | ×102 |  | `src/frontend/lib/domain/types.ts:19-38` |
| [`Point`](lib/domain/edgeBend.ts.md#interface-Point) | interface | ×22 | ×75 |  | `src/frontend/lib/domain/edgeBend.ts:5` |
| [`Point`](lib/domain/edgeBend.ts.md#interface-Point) | re-export | ×21 | ×71 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`ApiError`](lib/client/http/request.ts.md#interface-ApiError) | class | ×20 | ×28 | Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and `detail`… | `src/frontend/lib/client/http/request.ts:21-26` |
| [`ApiError`](lib/client/http/request.ts.md#interface-ApiError) | re-export | ×20 | ×28 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/index.ts:11` |
| [`callFactory`](lib/client/api/factory.ts.md#interface-callFactory) | function | ×20 | ×34 | Run the core's action `action` with `params` and answer its result as is. A refusal throws `ApiError` with the core's… | `src/frontend/lib/client/api/factory.ts:20-30` |
| [`callFactory`](lib/client/api/factory.ts.md#interface-callFactory) | re-export | ×20 | ×34 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:11` |
| [`startInteraction`](lib/perf/interactions.ts.md#interface-startInteraction) | re-export | ×20 | ×29 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:17` |
| [`startInteraction`](lib/perf/interactions.ts.md#interface-startInteraction) | function | ×20 | ×29 | Start `name` at the press being handled, else now, in place of a running one; `key` tells two targets apart. | `src/frontend/lib/perf/interactions.ts:91-100` |
| [`LiveThreadState`](lib/client/state/liveThread.ts.md#interface-LiveThreadState) | re-export | ×19 | ×63 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:26` |
| [`LiveThreadState`](lib/client/state/liveThread.ts.md#interface-LiveThreadState) | interface | ×19 | ×63 |  | `src/frontend/lib/client/state/liveThread.ts:65-76` |
| [`DEVICE_SETTINGS`](lib/settings/deviceSettings.ts.md#interface-DEVICE_SETTINGS) | constant | ×18 | ×29 |  | `src/frontend/lib/settings/deviceSettings.ts:64-99` |
| [`isModKey`](lib/utils.ts.md#interface-isModKey) | function | ×17 | ×17 | True when Ctrl or Cmd is held, the platform-neutral shortcut modifier. | `src/frontend/lib/utils.ts:46-48` |
| [`formatCost`](lib/domain/factory.ts.md#interface-formatCost) | function | ×16 | ×25 | `$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two. | `src/frontend/lib/domain/factory.ts:264-266` |
| [`liveThread`](lib/client/state/liveThread.ts.md#interface-liveThread) | re-export | ×16 | ×20 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:26` |
| [`liveThread`](lib/client/state/liveThread.ts.md#interface-liveThread) | function | ×16 | ×20 | The thread's live state, shared by every view of it. | `src/frontend/lib/client/state/liveThread.ts:125-132` |
| [`CanvasDocument`](lib/domain/canvasDocument.ts.md#interface-CanvasDocument) | interface | ×15 | ×51 |  | `src/frontend/lib/domain/canvasDocument.ts:78-85` |
| [`createStore`](lib/store.ts.md#interface-createStore) | function | ×15 | ×19 |  | `src/frontend/lib/store.ts:8-22` |
| [`formatDuration`](lib/domain/factory.ts.md#interface-formatDuration) | function | ×15 | ×32 | `42s`, `12m 34s`, `1h 5m`. | `src/frontend/lib/domain/factory.ts:277-284` |
| [`isInside`](lib/paths.ts.md#interface-isInside) | function | ×15 | ×25 | Whether `path` is `root` or below it, `/a/foobar` is not inside `/a/foo`. | `src/frontend/lib/paths.ts:85-88` |
| [`isRecord`](lib/utils.ts.md#interface-isRecord) | function | ×14 | ×43 | True for a plain object (not null, not an array), its values typed `V`: the shape check before reading parsed JSON. | `src/frontend/lib/utils.ts:80-82` |
| [`dirName`](lib/paths.ts.md#interface-dirName) | function | ×13 | ×20 | Return everything before the last slash, or "" when there is none. | `src/frontend/lib/paths.ts:8-11` |
| [`FactoryTask`](lib/domain/factory.ts.md#interface-FactoryTask) | type | ×12 | ×40 | A task as a list shows it: a row of `tasks.list`, all its parser checks. The whole tasks an older factory lists are… | `src/frontend/lib/domain/factory.ts:116` |
| [`ThreadItem`](lib/domain/threads.ts.md#interface-ThreadItem) | re-export | ×12 | ×61 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`ThreadItem`](lib/domain/threads.ts.md#interface-ThreadItem) | type | ×12 | ×61 | The engine-neutral transcript item every agent view renders (contract thread-view). | `src/frontend/lib/domain/threads.ts:199-222` |
| [`ThreadSummary`](lib/domain/threads.ts.md#interface-ThreadSummary) | type | ×12 | ×22 | A thread as lists and headers show it; `role` is null or absent for a plain coding thread. `harnessSessionId` is the… | `src/frontend/lib/domain/threads.ts:236` |
| [`useDeviceSetting`](lib/settings/deviceSettings.ts.md#interface-useDeviceSetting) | function | ×12 | ×15 | One device setting's value and its setter, in sync across components and tabs. | `src/frontend/lib/settings/deviceSettings.ts:117-121` |
| [`useUserSetting`](lib/settings/userSettings.ts.md#interface-useUserSetting) | function | ×12 | ×18 | One setting's value for the user and its setter; re-renders when it changes. | `src/frontend/lib/settings/userSettings.ts:222-225` |
| [`StrokeData`](lib/drawing.ts.md#interface-StrokeData) | interface | ×11 | ×30 |  | `src/frontend/lib/drawing.ts:6-16` |
| [`fileViewerRawUrl`](lib/client/urls.ts.md#interface-fileViewerRawUrl) | re-export | ×11 | ×14 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:6` |
| [`fileViewerRawUrl`](lib/client/urls.ts.md#interface-fileViewerRawUrl) | function | ×11 | ×14 | Direct URL to a file's raw bytes (images, PDFs), usable as an `&lt;img>`/PDF src; a new `version` makes the browser read a… | `src/frontend/lib/client/urls.ts:52-55` |
| [`kindOf`](lib/paths.ts.md#interface-kindOf) | function | ×11 | ×14 | How a file is shown: image and PDF from the raw URL, markdown rendered, anything else as text. | `src/frontend/lib/paths.ts:60-66` |
| [`loadFileViewerText`](lib/client/api/fileroots.ts.md#interface-loadFileViewerText) | function | ×11 | ×18 | Read a file's text content (markdown / unknown-treated-as-text). | `src/frontend/lib/client/api/fileroots.ts:83-86` |
| [`loadFileViewerText`](lib/client/api/fileroots.ts.md#interface-loadFileViewerText) | re-export | ×11 | ×18 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:11` |
| [`platform`](lib/platform/index.ts.md#interface-platform) | constant | ×11 | ×22 |  | `src/frontend/lib/platform/index.ts:52` |
| [`shortPath`](lib/paths.ts.md#interface-shortPath) | function | ×11 | ×19 | `path` with a home directory shown as `~`. | `src/frontend/lib/paths.ts:14-16` |
| [`readStorage`](lib/storage.ts.md#interface-readStorage) | function | ×10 | ×11 | `localStorage.getItem(key)`, null when storage is unavailable. | `src/frontend/lib/storage.ts:9-15` |
| [`AgentType`](lib/factory-answers/answers.ts.md#interface-AgentType) | type | ×9 | ×22 |  | `src/frontend/lib/factory-answers/answers.ts:715` |
| [`Message`](lib/domain/types.ts.md#interface-Message) | type | ×9 | ×65 |  | `src/frontend/lib/domain/types.ts:153-160` |
| [`SessionRow`](lib/client/state/sessionRows.ts.md#interface-SessionRow) | re-export | ×9 | ×49 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`SessionRow`](lib/client/state/sessionRows.ts.md#interface-SessionRow) | interface | ×9 | ×49 | One row of a session list: a thread. | `src/frontend/lib/client/state/sessionRows.ts:32-40` |
| [`BrainstormRef`](lib/domain/brainstorm.ts.md#interface-BrainstormRef) | type | ×8 | ×9 | The repository and store of a session's brainstorm. | `src/frontend/lib/domain/brainstorm.ts:93` |
| [`ModelRef`](lib/domain/threads.ts.md#interface-ModelRef) | type | ×8 | ×19 | The model a thread runs: harness, model id and thinking level. | `src/frontend/lib/domain/threads.ts:92` |
| [`ProjectDocument`](lib/domain/projects.ts.md#interface-ProjectDocument) | type | ×8 | ×17 | A project file; `name` is its display name, else its file name. A folder entry (`mime` "inode/directory", a promoted… | `src/frontend/lib/domain/projects.ts:13-16` |
| [`ProjectListItem`](lib/domain/projects.ts.md#interface-ProjectListItem) | type | ×8 | ×15 | A listed project; `file_names` holds the display names it gives its files, by path (a file shown under its own name has… | `src/frontend/lib/domain/projects.ts:28` |
| [`ThreadSummary`](lib/domain/threads.ts.md#interface-ThreadSummary) | re-export | ×8 | ×14 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`ThreadWorkspace`](lib/domain/threads.ts.md#interface-ThreadWorkspace) | type | ×8 | ×26 | The factory workspace a thread works in: its branch, folder and state, the conflict, landing and review it has, what… | `src/frontend/lib/domain/threads.ts:270` |
| [`WorkGraph`](lib/factory-answers/answers.ts.md#interface-WorkGraph) | type | ×8 | ×15 |  | `src/frontend/lib/factory-answers/answers.ts:711` |
| [`isDiskPath`](lib/paths.ts.md#interface-isDiskPath) | constant | ×8 | ×12 | Disk paths are absolute, a stored key like `project/notes.md` is not and gets its change events from the sync feed. | `src/frontend/lib/paths.ts:74` |
| [`isEditableTarget`](lib/utils.ts.md#interface-isEditableTarget) | function | ×8 | ×8 | True when `target` takes typed text: an input, a textarea, a contenteditable element, and a select with `includeSelect`. | `src/frontend/lib/utils.ts:39-43` |
| [`isTerminalKeyEvent`](lib/utils.ts.md#interface-isTerminalKeyEvent) | function | ×8 | ×8 | True for key events typed into a terminal (`data-terminal`: Neovim, the shell), which owns every key while focused. | `src/frontend/lib/utils.ts:24-26` |
| [`EdgeStyle`](lib/domain/edgeRouting.ts.md#interface-EdgeStyle) | type | ×7 | ×9 | How connections are drawn: a preference of the window or canvas hosting the graph. | `src/frontend/lib/domain/edgeRouting.ts:15` |
| [`FACTORY_VIEWS`](lib/client/state/factoryViews.ts.md#interface-FACTORY_VIEWS) | re-export | ×7 | ×13 | from src/frontend/lib/client/state/factoryViews.ts | `src/frontend/lib/client/index.ts:24` |
| [`FACTORY_VIEWS`](lib/client/state/factoryViews.ts.md#interface-FACTORY_VIEWS) | constant | ×7 | ×13 |  | `src/frontend/lib/client/state/factoryViews.ts:43-75` |
| [`ModelRef`](lib/domain/threads.ts.md#interface-ModelRef) | re-export | ×7 | ×17 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`ModelsResponse`](lib/domain/types.ts.md#interface-ModelsResponse) | type | ×7 | ×16 |  | `src/frontend/lib/domain/types.ts:173` |
| [`TakenBackMessage`](lib/domain/threads.ts.md#interface-TakenBackMessage) | re-export | ×7 | ×8 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`TakenBackMessage`](lib/domain/threads.ts.md#interface-TakenBackMessage) | type | ×7 | ×8 | A waiting message taken off the queue, to change and send again. | `src/frontend/lib/domain/threads.ts:89` |
| [`Transcript`](lib/client/state/threadTypes.ts.md#interface-Transcript) | interface | ×7 | ×12 |  | `src/frontend/lib/client/state/threadTypes.ts:17-24` |
| [`formatTokens`](lib/domain/factory.ts.md#interface-formatTokens) | function | ×7 | ×15 | `950`, `48.2k`, `3.1M`. | `src/frontend/lib/domain/factory.ts:269-274` |
| [`projectDocumentsResource`](lib/client/state/resources.ts.md#interface-projectDocumentsResource) | re-export | ×7 | ×7 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`projectDocumentsResource`](lib/client/state/resources.ts.md#interface-projectDocumentsResource) | constant | ×7 | ×7 | The files each project lists, by project slug, none for a project that no longer exists. | `src/frontend/lib/client/state/resources.ts:134-142` |
| [`refresh`](lib/client/state/resource.ts.md#interface-refresh) | re-export | ×7 | ×7 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:27` |
| [`refresh`](lib/client/state/resource.ts.md#interface-refresh) | function | ×7 | ×7 | `invalidate` `resource`, resolving once a value subscribers see is read again. A failed read keeps that value. | `src/frontend/lib/client/state/resource.ts:210-214` |
| [`relativeIn`](lib/paths.ts.md#interface-relativeIn) | function | ×7 | ×8 | `path` relative to the directory `base` when below it, else unchanged. | `src/frontend/lib/paths.ts:91-94` |
| [`sendToThread`](lib/client/api/threads.ts.md#interface-sendToThread) | function | ×7 | ×9 |  | `src/frontend/lib/client/api/threads.ts:158-160` |
| [`sendToThread`](lib/client/api/threads.ts.md#interface-sendToThread) | re-export | ×7 | ×9 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`workbenchKindOf`](lib/domain/workbench.ts.md#interface-workbenchKindOf) | function | ×7 | ×11 | The workbench kind of the file at `path` by its extension: `.tex .bib .sty .cls` LaTeX, `.md` Markdown, else null. | `src/frontend/lib/domain/workbench.ts:11-16` |
| [`writeRootFile`](lib/client/api/fileroots.ts.md#interface-writeRootFile) | function | ×7 | ×7 | Write a mounted file. | `src/frontend/lib/client/api/fileroots.ts:77-80` |
| [`writeRootFile`](lib/client/api/fileroots.ts.md#interface-writeRootFile) | re-export | ×7 | ×7 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:11` |
| [`writeStorage`](lib/storage.ts.md#interface-writeStorage) | function | ×7 | ×8 | `localStorage.setItem(key, value)`, silently skipped when storage is unavailable or full. | `src/frontend/lib/storage.ts:18-24` |
| [`FileTreeNode`](lib/domain/files.ts.md#interface-FileTreeNode) | type | ×6 | ×20 | A file-root node; a root node's `mount` is the registered mount, its `path` differs when one of its worktrees is shown. | `src/frontend/lib/domain/files.ts:14` |
| [`OutgoingImage`](lib/domain/threads.ts.md#interface-OutgoingImage) | re-export | ×6 | ×10 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`OutgoingImage`](lib/domain/threads.ts.md#interface-OutgoingImage) | type | ×6 | ×10 | An image the user attaches to a message, its bytes base64-encoded. | `src/frontend/lib/domain/threads.ts:264` |
| [`PATH_COLLATOR`](lib/paths.ts.md#interface-PATH_COLLATOR) | constant | ×6 | ×7 | Natural, case-insensitive order for paths and file names ("file2" before "file10"). | `src/frontend/lib/paths.ts:77` |
| [`PatchLine`](lib/diff.ts.md#interface-PatchLine) | interface | ×6 | ×18 |  | `src/frontend/lib/diff.ts:1-6` |
| [`PiRepository`](lib/client/api/pi.ts.md#interface-PiRepository) | type | ×6 | ×21 |  | `src/frontend/lib/client/api/pi.ts:9` |
| [`PiRepository`](lib/client/api/pi.ts.md#interface-PiRepository) | re-export | ×6 | ×21 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:11` |
| [`Rect`](lib/domain/edgeBend.ts.md#interface-Rect) | interface | ×6 | ×15 |  | `src/frontend/lib/domain/edgeBend.ts:7-10` |
| [`Rect`](lib/domain/edgeBend.ts.md#interface-Rect) | re-export | ×6 | ×15 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`RootDiffFiles`](lib/domain/files.ts.md#interface-RootDiffFiles) | type | ×6 | ×10 |  | `src/frontend/lib/domain/files.ts:60` |
| [`Transcript`](lib/client/state/threadTypes.ts.md#interface-Transcript) | re-export | ×6 | ×9 | from src/frontend/lib/client/state/threadTypes.ts | `src/frontend/lib/client/index.ts:31` |
| [`attachmentTraits`](lib/domain/canvasAttachments.ts.md#interface-attachmentTraits) | constant | ×6 | ×6 | Everything that differs between attachment kinds, in one place. | `src/frontend/lib/domain/canvasAttachments.ts:19-25` |
| [`capturePointerDrag`](lib/pointer.ts.md#interface-capturePointerDrag) | function | ×6 | ×9 | Captures the pointer on `handle` and reports its moves until release, cancel or lost capture, then runs `onEnd` once. | `src/frontend/lib/pointer.ts:13-43` |
| [`factoryRead`](lib/client/state/factoryReads.ts.md#interface-factoryRead) | re-export | ×6 | ×6 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:23` |
| [`factoryRead`](lib/client/state/factoryReads.ts.md#interface-factoryRead) | function | ×6 | ×6 | The shared read of a view's declaration: equal action and params give the same one. | `src/frontend/lib/client/state/factoryReads.ts:206-213` |
| [`fileContentOf`](lib/domain/fileContent.ts.md#interface-fileContentOf) | function | ×6 | ×6 |  | `src/frontend/lib/domain/fileContent.ts:54-61` |
| [`inkColor`](lib/drawing.ts.md#interface-inkColor) | function | ×6 | ×9 | Display colour of stored ink. The default pen (stored black) follows the theme's text colour (--ink, as the selected… | `src/frontend/lib/drawing.ts:33-35` |
| [`isArchitecturePath`](lib/domain/architecturePaths.ts.md#interface-isArchitecturePath) | constant | ×6 | ×8 | Any `.c4` source in a project's workspace, nested folders included: `graph/&lt;slug>/backend/api.c4`. | `src/frontend/lib/domain/architecturePaths.ts:6` |
| [`showSurface`](lib/perf/view.ts.md#interface-showSurface) | re-export | ×6 | ×6 | from src/frontend/lib/perf/view.ts | `src/frontend/lib/perf/index.ts:19` |
| [`showSurface`](lib/perf/view.ts.md#interface-showSurface) | function | ×6 | ×6 | Note `surface` as shown, with the `count` of what it lists; call from an effect of the view, returns the release. | `src/frontend/lib/perf/view.ts:21-29` |
| [`BrainstormSpecification`](lib/domain/brainstorm.ts.md#interface-BrainstormSpecification) | type | ×5 | ×9 |  | `src/frontend/lib/domain/brainstorm.ts:61` |
| [`CanvasAttachment`](lib/domain/canvasDocument.ts.md#interface-CanvasAttachment) | type | ×5 | ×9 |  | `src/frontend/lib/domain/canvasDocument.ts:61` |
| [`ChatListing`](lib/client/api/chat.ts.md#interface-ChatListing) | type | ×5 | ×16 | A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take. | `src/frontend/lib/client/api/chat.ts:93` |
| [`ChatListing`](lib/client/api/chat.ts.md#interface-ChatListing) | re-export | ×5 | ×16 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:11` |
| [`ContextBreakdown`](lib/domain/threads.ts.md#interface-ContextBreakdown) | type | ×5 | ×13 | Where the thread's context tokens go (`GET /threads/{id}/context-breakdown`); `estimated` parts are not measured. | `src/frontend/lib/domain/threads.ts:68` |
| [`FactoryBoardWave`](lib/domain/factory.ts.md#interface-FactoryBoardWave) | type | ×5 | ×16 | A row of the board's waves, with the fields the row of an older factory lacks. | `src/frontend/lib/domain/factory.ts:205` |
| [`Harness`](lib/domain/threads.ts.md#interface-Harness) | type | ×5 | ×8 | An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it… | `src/frontend/lib/domain/threads.ts:62` |
| [`PlotFigure`](lib/domain/types.ts.md#interface-PlotFigure) | interface | ×5 | ×7 | Plotly figure JSON exactly as `fig.to_json()` writes it; Plotly validates the interior. | `src/frontend/lib/domain/types.ts:49-53` |
| [`SessionStatus`](lib/client/state/sessionRows.ts.md#interface-SessionStatus) | re-export | ×5 | ×17 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`SessionStatus`](lib/client/state/sessionRows.ts.md#interface-SessionStatus) | interface | ×5 | ×17 | What a row's dot shows. | `src/frontend/lib/client/state/sessionRows.ts:57-72` |
| [`WorkNode`](lib/factory-answers/answers.ts.md#interface-WorkNode) | type | ×5 | ×47 |  | `src/frontend/lib/factory-answers/answers.ts:690-710` |
| [`ZettelkastenEntry`](lib/client/api/zettelkasten.ts.md#interface-ZettelkastenEntry) | type | ×5 | ×11 | A note as the list shows it; `name` identifies it and is what `[[name]]` links to. | `src/frontend/lib/client/api/zettelkasten.ts:6` |
| [`ZettelkastenEntry`](lib/client/api/zettelkasten.ts.md#interface-ZettelkastenEntry) | re-export | ×5 | ×11 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:11` |
| [`architectureSlug`](lib/domain/architecturePaths.ts.md#interface-architectureSlug) | constant | ×5 | ×5 | `graph/&lt;slug>/backend/api.c4` -> `&lt;slug>`. | `src/frontend/lib/domain/architecturePaths.ts:8` |
| [`architectureSource`](lib/domain/architecturePaths.ts.md#interface-architectureSource) | constant | ×5 | ×5 | `graph/&lt;slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace. | `src/frontend/lib/domain/architecturePaths.ts:10` |
| [`browserClientPlatform`](lib/clientSetup.ts.md#interface-browserClientPlatform) | constant | ×5 | ×6 |  | `src/frontend/lib/clientSetup.ts:86-98` |
| [`canvasEndpoint`](lib/client/api/canvases.ts.md#interface-canvasEndpoint) | function | ×5 | ×5 |  | `src/frontend/lib/client/api/canvases.ts:18-20` |
| [`canvasEndpoint`](lib/client/api/canvases.ts.md#interface-canvasEndpoint) | re-export | ×5 | ×5 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:11` |
| [`compactElapsed`](lib/utils.ts.md#interface-compactElapsed) | function | ×5 | ×6 | Compact time from `thenMs` to `nowMs`: "now", "5m", "3h", "2d". | `src/frontend/lib/utils.ts:56-62` |
| [`configureClient`](lib/client/setup.ts.md#interface-configureClient) | function | ×5 | ×6 | Install the platform every request and stream of the layer uses; call once, before the first request. | `src/frontend/lib/client/setup.ts:45-47` |
| [`fetchBytes`](lib/client/http/bytes.ts.md#interface-fetchBytes) | function | ×5 | ×5 | The bytes behind `url`; rejects with `ApiError` on a non-2xx. | `src/frontend/lib/client/http/bytes.ts:13-15` |
| [`fetchBytes`](lib/client/http/bytes.ts.md#interface-fetchBytes) | re-export | ×5 | ×5 | from src/frontend/lib/client/http/bytes.ts | `src/frontend/lib/client/index.ts:7` |
| [`gatewayModelId`](lib/models.ts.md#interface-gatewayModelId) | function | ×5 | ×5 | The gateway's `&lt;provider>/&lt;id>` of a stored selector, mirror of backend `pi_models.gateway_model_id`: `litellm_proxy/x`… | `src/frontend/lib/models.ts:17-23` |
| [`isTurnInProgress`](lib/domain/threads.ts.md#interface-isTurnInProgress) | constant | ×5 | ×6 | A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up. | `src/frontend/lib/domain/threads.ts:129` |
| [`modelRefFor`](lib/domain/threads.ts.md#interface-modelRefFor) | function | ×5 | ×7 | `model` of `harness` at `thinking` (medium when none), clamped to the model's ladder; null for a model without… | `src/frontend/lib/domain/threads.ts:316-319` |
| [`onFileMove`](lib/client/state/fileEvents.ts.md#interface-onFileMove) | re-export | ×5 | ×6 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:25` |
| [`onFileMove`](lib/client/state/fileEvents.ts.md#interface-onFileMove) | function | ×5 | ×6 | Call `listener` for every file moved by this device (`announceFileMove`) or by another one (a `moved_to` change event).… | `src/frontend/lib/client/state/fileEvents.ts:24-33` |
| [`parseHistoryFile`](lib/domain/historyFile.ts.md#interface-parseHistoryFile) | function | ×5 | ×7 | Split `slug/filename` (project chat) into parts. A bare filename has no slug. | `src/frontend/lib/domain/historyFile.ts:2-8` |
| [`pointsBounds`](lib/drawing.ts.md#interface-pointsBounds) | function | ×5 | ×5 | Bounding box of `[x, y, ...]` points, or null when there are none. | `src/frontend/lib/drawing.ts:118-127` |
| [`projectsResource`](lib/client/state/resources.ts.md#interface-projectsResource) | re-export | ×5 | ×8 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`projectsResource`](lib/client/state/resources.ts.md#interface-projectsResource) | constant | ×5 | ×8 | The projects, kept current by `watchDocumentLists`. | `src/frontend/lib/client/state/resources.ts:128` |
| [`readStorageOrMemory`](lib/storage.ts.md#interface-readStorageOrMemory) | function | ×5 | ×5 | The value under `key`: the one this tab could not store, else the stored one. | `src/frontend/lib/storage.ts:49-51` |
| [`selectableHarnesses`](lib/domain/threads.ts.md#interface-selectableHarnesses) | function | ×5 | ×6 | Harnesses a thread may start on or switch to: bare, available, with models. | `src/frontend/lib/domain/threads.ts:336-338` |
| [`setUserSetting`](lib/settings/userSettings.ts.md#interface-setUserSetting) | function | ×5 | ×5 | Changes one setting for the user: shown at once, stored on the server; a failed store reloads the server's value. | `src/frontend/lib/settings/userSettings.ts:165-178` |
| [`strokePath`](lib/drawing.ts.md#interface-strokePath) | function | ×5 | ×7 | Outline path of a committed stroke, cached per stroke object. | `src/frontend/lib/drawing.ts:89-96` |
| [`threadWorkspaceResource`](lib/client/state/threadWorkspace.ts.md#interface-threadWorkspaceResource) | re-export | ×5 | ×10 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:33` |
| [`threadWorkspaceResource`](lib/client/state/threadWorkspace.ts.md#interface-threadWorkspaceResource) | constant | ×5 | ×10 | The workspace and preview of each thread, by its id. | `src/frontend/lib/client/state/threadWorkspace.ts:18-21` |
| [`trimSlash`](lib/paths.ts.md#interface-trimSlash) | function | ×5 | ×14 | `path` without trailing slashes, the root `/` stays. | `src/frontend/lib/paths.ts:80-82` |
| [`writeStorageOrMemory`](lib/storage.ts.md#interface-writeStorageOrMemory) | function | ×5 | ×5 | Store `value` under `key` (null removes it); kept in memory for this tab when `localStorage` refuses it. | `src/frontend/lib/storage.ts:54-61` |
| [`ArchitectureOperation`](lib/domain/architecture.ts.md#interface-ArchitectureOperation) | type | ×4 | ×6 |  | `src/frontend/lib/domain/architecture.ts:97-118` |
| [`ArchitectureWorkspace`](lib/domain/architecture.ts.md#interface-ArchitectureWorkspace) | type | ×4 | ×6 | `created`: per operation, the element id or new file path it created; the backend always sends it. | `src/frontend/lib/domain/architecture.ts:92-95` |
| [`Ask`](lib/domain/decisions.ts.md#interface-Ask) | type | ×4 | ×10 | A structured ask; `answer` and `delivery` are null while it is open. | `src/frontend/lib/domain/decisions.ts:10` |
| [`BrainstormItem`](lib/domain/brainstorm.ts.md#interface-BrainstormItem) | type | ×4 | ×7 | An item of record `R`: meta always, record fields only when the factory wrote them (an old item lacks newer ones). | `src/frontend/lib/domain/brainstorm.ts:53-56` |
| [`CanvasFrame`](lib/domain/canvasDocument.ts.md#interface-CanvasFrame) | interface | ×4 | ×4 |  | `src/frontend/lib/domain/canvasDocument.ts:20-27` |
| [`ChatRequest`](lib/domain/types.ts.md#interface-ChatRequest) | type | ×4 | ×10 | The chat stream's request (`POST /api/chat`). Narrowed from the schema: fields the backend defaults stay optional,… | `src/frontend/lib/domain/types.ts:169-171` |
| [`ConnectionState`](lib/client/streams/connection.ts.md#interface-ConnectionState) | re-export | ×4 | ×6 | from src/frontend/lib/client/streams/connection.ts | `src/frontend/lib/client/index.ts:15` |
| [`ConnectionState`](lib/client/streams/connection.ts.md#interface-ConnectionState) | type | ×4 | ×6 |  | `src/frontend/lib/client/streams/connection.ts:12` |
| [`DiffStart`](lib/domain/files.ts.md#interface-DiffStart) | type | ×4 | ×5 | What a branch's diff starts from: its target branch, or the commit its task or workspace started on. | `src/frontend/lib/domain/files.ts:11` |
| [`DiffStatus`](lib/domain/files.ts.md#interface-DiffStatus) | type | ×4 | ×8 |  | `src/frontend/lib/domain/files.ts:52` |
| [`FALLBACK_ASPECT`](lib/domain/canvasDocument.ts.md#interface-FALLBACK_ASPECT) | constant | ×4 | ×5 |  | `src/frontend/lib/domain/canvasDocument.ts:10` |
| [`FactoryTimelineEntry`](lib/domain/factory.ts.md#interface-FactoryTimelineEntry) | type | ×4 | ×8 | One entry of a task's timeline, discriminated on `kind`. | `src/frontend/lib/domain/factory.ts:166-168` |
| [`FactoryUsage`](lib/domain/factory.ts.md#interface-FactoryUsage) | type | ×4 | ×8 | Tokens and dollars (rounded to cents) of model calls; `input` is uncached input tokens. | `src/frontend/lib/domain/factory.ts:110` |
| [`FactoryWaveDetail`](lib/domain/factory.ts.md#interface-FactoryWaveDetail) | interface | ×4 | ×6 | `waves.get` answers `{ wave: FactoryWaveDetail }`. | `src/frontend/lib/domain/factory.ts:213-218` |
| [`FactoryWaveRow`](lib/domain/factory.ts.md#interface-FactoryWaveRow) | type | ×4 | ×9 | A wave as one line of a listing, part `waveRows` of `waves.list`. | `src/frontend/lib/domain/factory.ts:203` |
| [`Json`](lib/domain/threads.ts.md#interface-Json) | re-export | ×4 | ×7 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`Json`](lib/domain/threads.ts.md#interface-Json) | type | ×4 | ×7 |  | `src/frontend/lib/domain/threads.ts:39` |
| [`PI_HARNESS`](lib/domain/threads.ts.md#interface-PI_HARNESS) | constant | ×4 | ×8 | The engine's id of Pi as gigachad runs it: bare, loading only what the thread's role lists. | `src/frontend/lib/domain/threads.ts:322` |
| [`RouteCard`](lib/domain/edgeRouting.ts.md#interface-RouteCard) | interface | ×4 | ×14 |  | `src/frontend/lib/domain/edgeRouting.ts:19-24` |
| [`TASK_STATE_LABELS`](lib/domain/factory.ts.md#interface-TASK_STATE_LABELS) | constant | ×4 | ×5 |  | `src/frontend/lib/domain/factory.ts:89-100` |
| [`TopicNode`](lib/domain/memory.ts.md#interface-TopicNode) | type | ×4 | ×14 | A topic in the tree: `path` is slash-separated from the top (`coding/python`), `descriptor` its one-line description. | `src/frontend/lib/domain/memory.ts:11` |
| [`Usage`](lib/domain/types.ts.md#interface-Usage) | type | ×4 | ×13 | `Usage` and `Message` are type aliases, not interfaces: only those fit the schema's loose dicts of a saved chat | `src/frontend/lib/domain/types.ts:13-17` |
| [`answerText`](lib/answerSegments.ts.md#interface-answerText) | function | ×4 | ×6 | The answer without its reasoning. While it streams, the beginning of a tag at its end is left out too. | `src/frontend/lib/answerSegments.ts:77-79` |
| [`appPath`](lib/paths.ts.md#interface-appPath) | function | ×4 | ×7 | `path` (with its leading slash) of this app under the base path it is served at. | `src/frontend/lib/paths.ts:31-33` |
| [`attachReference`](lib/client/api/references.ts.md#interface-attachReference) | function | ×4 | ×5 | Attach any document as a live reference, re-read on every send. | `src/frontend/lib/client/api/references.ts:26-32` |
| [`attachReference`](lib/client/api/references.ts.md#interface-attachReference) | re-export | ×4 | ×5 | from src/frontend/lib/client/api/references.ts | `src/frontend/lib/client/index.ts:12` |
| [`canvasEntityId`](lib/domain/canvasDocument.ts.md#interface-canvasEntityId) | function | ×4 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:154-156` |
| [`centre`](lib/domain/edgeBend.ts.md#interface-centre) | constant | ×4 | ×4 |  | `src/frontend/lib/domain/edgeBend.ts:12` |
| [`centre`](lib/domain/edgeBend.ts.md#interface-centre) | re-export | ×4 | ×4 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`configureClient`](lib/client/setup.ts.md#interface-configureClient) | re-export | ×4 | ×4 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:5` |
| [`copyText`](lib/copyText.ts.md#interface-copyText) | function | ×4 | ×4 | Put `text` on the clipboard. | `src/frontend/lib/copyText.ts:5-11` |
| [`extOf`](lib/paths.ts.md#interface-extOf) | function | ×4 | ×4 | Lowercase extension of the file name without the dot, "" for none (dotfiles like ".env" have none). | `src/frontend/lib/paths.ts:53-57` |
| [`fetchThreadBranches`](lib/client/api/threads.ts.md#interface-fetchThreadBranches) | function | ×4 | ×5 | The branches a new thread in `cwd` can start from; null when it gets no workspace of its own. | `src/frontend/lib/client/api/threads.ts:64-66` |
| [`fetchThreadBranches`](lib/client/api/threads.ts.md#interface-fetchThreadBranches) | re-export | ×4 | ×5 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`fileLead`](lib/workbenchLead.ts.md#interface-fileLead) | function | ×4 | ×4 | The line that names the file at `path` to a new session in `cwd`: relative to `cwd` when inside it, else absolute. | `src/frontend/lib/workbenchLead.ts:23-25` |
| [`inkPoint`](lib/drawing.ts.md#interface-inkPoint) | function | ×4 | ×4 | Stored stroke point: x/y to 0.01 units, pressure to 0.001. | `src/frontend/lib/drawing.ts:111-113` |
| [`mediaSource`](lib/client/api/uploads.ts.md#interface-mediaSource) | function | ×4 | ×7 | The source to show an attachment from: the uploaded file while this page has it, else `url`. | `src/frontend/lib/client/api/uploads.ts:60-63` |
| [`mediaSource`](lib/client/api/uploads.ts.md#interface-mediaSource) | re-export | ×4 | ×7 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:11` |
| [`modelsResource`](lib/client/state/resources.ts.md#interface-modelsResource) | re-export | ×4 | ×5 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`modelsResource`](lib/client/state/resources.ts.md#interface-modelsResource) | constant | ×4 | ×5 |  | `src/frontend/lib/client/state/resources.ts:76` |
| [`notesResource`](lib/client/state/resources.ts.md#interface-notesResource) | re-export | ×4 | ×5 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`notesResource`](lib/client/state/resources.ts.md#interface-notesResource) | constant | ×4 | ×5 | Canvases and notes outside any project. | `src/frontend/lib/client/state/resources.ts:131` |
| [`opensInWorkbench`](lib/domain/workbench.ts.md#interface-opensInWorkbench) | function | ×4 | ×5 | Whether storage key or disk path `path` opens in the workbench: a `.tex .bib .sty .cls` or `.md` file, except notes… | `src/frontend/lib/domain/workbench.ts:19-21` |
| [`parseFactoryAnswer`](lib/domain/factoryAnswers.ts.md#interface-parseFactoryAnswer) | function | ×4 | ×4 | Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a… | `src/frontend/lib/domain/factoryAnswers.ts:921-926` |
| [`rankByScore`](lib/fuzzy.ts.md#interface-rankByScore) | function | ×4 | ×4 | The `items` `score` matches, best first. | `src/frontend/lib/fuzzy.ts:44-50` |
| [`readDeviceSetting`](lib/settings/deviceSettings.ts.md#interface-readDeviceSetting) | function | ×4 | ×5 | One device setting's value now, for event handlers that must not act on a rendered value that went stale. | `src/frontend/lib/settings/deviceSettings.ts:107-109` |
| [`rememberLastModel`](lib/settings/userSettings.ts.md#interface-rememberLastModel) | function | ×4 | ×4 | Records `model` as the user's most recently used model (`last_model`); a model already recorded stores nothing. | `src/frontend/lib/settings/userSettings.ts:181-183` |
| [`rootTreeKey`](lib/client/state/resources.ts.md#interface-rootTreeKey) | re-export | ×4 | ×6 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`rootTreeKey`](lib/client/state/resources.ts.md#interface-rootTreeKey) | constant | ×4 | ×6 | The key of `rootTreeResource`; the same folders in another order are the same key. | `src/frontend/lib/client/state/resources.ts:148-149` |
| [`rootTreeResource`](lib/client/state/resources.ts.md#interface-rootTreeResource) | re-export | ×4 | ×6 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`rootTreeResource`](lib/client/state/resources.ts.md#interface-rootTreeResource) | constant | ×4 | ×6 | The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is… | `src/frontend/lib/client/state/resources.ts:152` |
| [`selectorIdOf`](lib/models.ts.md#interface-selectorIdOf) | function | ×4 | ×4 | The catalog's selector id for the gateway's `&lt;provider>/&lt;id>`, that id itself when no catalog entry names it. | `src/frontend/lib/models.ts:31-34` |
| [`servedModel`](lib/models.ts.md#interface-servedModel) | function | ×4 | ×5 | `model` while the catalog loads (undefined or null) or when it serves it, else null: a remembered model may be gone. | `src/frontend/lib/models.ts:101-105` |
| [`splitHighlights`](lib/drawing.ts.md#interface-splitHighlights) | function | ×4 | ×4 | Strokes split into the translucent highlight layer and the pen ink drawn over it. | `src/frontend/lib/drawing.ts:38-40` |
| [`syncCursorReady`](lib/client/streams/changes.ts.md#interface-syncCursorReady) | re-export | ×4 | ×4 | from src/frontend/lib/client/streams/changes.ts | `src/frontend/lib/client/index.ts:14` |
| [`syncCursorReady`](lib/client/streams/changes.ts.md#interface-syncCursorReady) | function | ×4 | ×4 | Resolve once the change feed knows the head it starts from, opening the feed if needed. | `src/frontend/lib/client/streams/changes.ts:109-115` |
| [`uploadFile`](lib/client/api/uploads.ts.md#interface-uploadFile) | function | ×4 | ×5 |  | `src/frontend/lib/client/api/uploads.ts:81-88` |
| [`uploadFile`](lib/client/api/uploads.ts.md#interface-uploadFile) | re-export | ×4 | ×5 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:11` |
| [`waveStageLabel`](lib/domain/factory.ts.md#interface-waveStageLabel) | function | ×4 | ×4 | A wave's stage as the board and a Pi tab show it: interrupted over the stage, a blocked wave's reason after it. | `src/frontend/lib/domain/factory.ts:245-248` |
| [`A4_ASPECT`](lib/domain/canvasDocument.ts.md#interface-A4_ASPECT) | constant | ×3 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:9` |
| [`AgentChoice`](lib/domain/threads.ts.md#interface-AgentChoice) | type | ×3 | ×8 | An agent a new thread can start with (contract thread-agents); `source` may hold values this client does not know. | `src/frontend/lib/domain/threads.ts:103` |
| [`ArchitectureView`](lib/domain/architecture.ts.md#interface-ArchitectureView) | interface | ×3 | ×5 |  | `src/frontend/lib/domain/architecture.ts:46-59` |
| [`ArchitectureViewNode`](lib/domain/architecture.ts.md#interface-ArchitectureViewNode) | interface | ×3 | ×3 |  | `src/frontend/lib/domain/architecture.ts:22-33` |
| [`Bounds`](lib/drawing.ts.md#interface-Bounds) | interface | ×3 | ×9 |  | `src/frontend/lib/drawing.ts:115` |
| [`Brainstorm`](lib/domain/brainstorm.ts.md#interface-Brainstorm) | type | ×3 | ×10 | The factory's `brainstorm.get` answer with each log's items narrowed to their record's fields and its graph's tokens… | `src/frontend/lib/domain/brainstorm.ts:76-83` |
| [`BrainstormDecision`](lib/domain/brainstorm.ts.md#interface-BrainstormDecision) | type | ×3 | ×12 |  | `src/frontend/lib/domain/brainstorm.ts:59` |
| [`BrainstormGraphNode`](lib/domain/brainstorm.ts.md#interface-BrainstormGraphNode) | type | ×3 | ×51 |  | `src/frontend/lib/domain/brainstorm.ts:73` |
| [`BrainstormPoint`](lib/domain/brainstorm.ts.md#interface-BrainstormPoint) | type | ×3 | ×12 |  | `src/frontend/lib/domain/brainstorm.ts:62` |
| [`BrainstormSettledPlan`](lib/factory-answers/answers.ts.md#interface-BrainstormSettledPlan) | type | ×3 | ×4 | An ended plan as its closed row shows it. | `src/frontend/lib/factory-answers/answers.ts:1312-1323` |
| [`BranchMeta`](lib/domain/histories.ts.md#interface-BranchMeta) | type | ×3 | ×8 | `qa_count` is null when the chat's messages are malformed. | `src/frontend/lib/domain/histories.ts:11` |
| [`CheckpointId`](lib/domain/threads.ts.md#interface-CheckpointId) | re-export | ×3 | ×4 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`CheckpointId`](lib/domain/threads.ts.md#interface-CheckpointId) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:35` |
| [`FactoryAgentRow`](lib/domain/factory.ts.md#interface-FactoryAgentRow) | type | ×3 | ×6 | One agent of the agents table; its tier is its launch's (`agent`), null before one is recorded. | `src/frontend/lib/domain/factory.ts:195` |
| [`FactoryTaskDetail`](lib/domain/factory.ts.md#interface-FactoryTaskDetail) | type | ×3 | ×5 | `tasks.get`: the whole task, also a row of it. | `src/frontend/lib/domain/factory.ts:118` |
| [`FindingRef`](lib/client/api/findings.ts.md#interface-FindingRef) | type | ×3 | ×21 |  | `src/frontend/lib/client/api/findings.ts:10` |
| [`FindingRef`](lib/client/api/findings.ts.md#interface-FindingRef) | re-export | ×3 | ×21 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:11` |
| [`FindingsPanel`](lib/client/api/findings.ts.md#interface-FindingsPanel) | type | ×3 | ×11 |  | `src/frontend/lib/client/api/findings.ts:8` |
| [`FindingsPanel`](lib/client/api/findings.ts.md#interface-FindingsPanel) | re-export | ×3 | ×11 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:11` |
| [`Harness`](lib/domain/threads.ts.md#interface-Harness) | re-export | ×3 | ×5 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`InteractionName`](lib/perf/interactions.ts.md#interface-InteractionName) | re-export | ×3 | ×3 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:18` |
| [`InteractionName`](lib/perf/interactions.ts.md#interface-InteractionName) | type | ×3 | ×3 |  | `src/frontend/lib/perf/interactions.ts:13-14` |
| [`Login`](lib/client/api/logins.ts.md#interface-Login) | type | ×3 | ×6 |  | `src/frontend/lib/client/api/logins.ts:7` |
| [`Login`](lib/client/api/logins.ts.md#interface-Login) | re-export | ×3 | ×6 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:11` |
| [`ModelDefaults`](lib/domain/types.ts.md#interface-ModelDefaults) | type | ×3 | ×10 |  | `src/frontend/lib/domain/types.ts:178` |
| [`ModelProvider`](lib/domain/types.ts.md#interface-ModelProvider) | type | ×3 | ×14 |  | `src/frontend/lib/domain/types.ts:180` |
| [`NestedToolCall`](lib/domain/threads.ts.md#interface-NestedToolCall) | interface | ×3 | ×4 | A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept. | `src/frontend/lib/domain/threads.ts:166-174` |
| [`OpenSecretRequest`](lib/domain/threads.ts.md#interface-OpenSecretRequest) | type | ×3 | ×4 | A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the… | `src/frontend/lib/domain/threads.ts:303` |
| [`PLOT_UI_PART_TOOL`](lib/domain/threads.ts.md#interface-PLOT_UI_PART_TOOL) | constant | ×3 | ×3 |  | `src/frontend/lib/domain/threads.ts:391` |
| [`PiView`](lib/domain/types.ts.md#interface-PiView) | type | ×3 | ×4 | What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null… | `src/frontend/lib/domain/types.ts:195-197` |
| [`RIGHTWARD_ROUTING`](lib/domain/edgeRouting.ts.md#interface-RIGHTWARD_ROUTING) | constant | ×3 | ×3 | Of a left-to-right diagram with narrow gaps between its columns; its layout sizes those gaps by these. | `src/frontend/lib/domain/edgeRouting.ts:47` |
| [`ShortenedOutput`](lib/domain/threads.ts.md#interface-ShortenedOutput) | interface | ×3 | ×3 | Where the whole of a shortened tool output is read (`fetchToolOutput`), and how long it is. | `src/frontend/lib/domain/threads.ts:140-144` |
| [`Store`](lib/store.ts.md#interface-Store) | interface | ×3 | ×3 | One value with listeners: `set` replaces it and calls every subscriber before it returns. | `src/frontend/lib/store.ts:2-6` |
| [`Surface`](lib/perf/view.ts.md#interface-Surface) | re-export | ×3 | ×3 | from src/frontend/lib/perf/view.ts | `src/frontend/lib/perf/index.ts:20` |
| [`Surface`](lib/perf/view.ts.md#interface-Surface) | type | ×3 | ×3 |  | `src/frontend/lib/perf/view.ts:7-8` |
| [`TexProject`](lib/domain/latex.ts.md#interface-TexProject) | type | ×3 | ×4 | The LaTeX project a file belongs to. | `src/frontend/lib/domain/latex.ts:24` |
| [`ThreadId`](lib/domain/threads.ts.md#interface-ThreadId) | type | ×3 | ×7 |  | `src/frontend/lib/domain/threads.ts:33` |
| [`ThreadImage`](lib/domain/threads.ts.md#interface-ThreadImage) | re-export | ×3 | ×6 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`ThreadImage`](lib/domain/threads.ts.md#interface-ThreadImage) | interface | ×3 | ×6 | An image a transcript item shows, `url` under `/api/threads`. | `src/frontend/lib/domain/threads.ts:132-137` |
| [`ThreadWorkspaceState`](lib/domain/threads.ts.md#interface-ThreadWorkspaceState) | type | ×3 | ×4 | A thread's factory workspace (`workspace` null: it has none) and its live preview (contract thread-workspaces). | `src/frontend/lib/domain/threads.ts:267` |
| [`Tier`](lib/factory-answers/answers.ts.md#interface-Tier) | type | ×3 | ×4 |  | `src/frontend/lib/factory-answers/answers.ts:196` |
| [`ToolCallRecord`](lib/domain/types.ts.md#interface-ToolCallRecord) | interface | ×3 | ×7 | A tool invocation the model made on its own, rendered as its own chat element. Unlike a QA pair it has no user turn: it… | `src/frontend/lib/domain/types.ts:118-130` |
| [`ViewportSize`](lib/domain/viewport.ts.md#interface-ViewportSize) | interface | ×3 | ×6 |  | `src/frontend/lib/domain/viewport.ts:3-6` |
| [`WorkspacePreview`](lib/domain/threads.ts.md#interface-WorkspacePreview) | type | ×3 | ×6 | A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the… | `src/frontend/lib/domain/threads.ts:273` |
| [`agentsResource`](lib/client/state/resources.ts.md#interface-agentsResource) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`agentsResource`](lib/client/state/resources.ts.md#interface-agentsResource) | constant | ×3 | ×3 | The agents a new thread can start with; a picker reads it on every mount, as the owner's files are edited outside the… | `src/frontend/lib/client/state/resources.ts:82` |
| [`archiveSessionRow`](lib/client/state/sessionRows.ts.md#interface-archiveSessionRow) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`archiveSessionRow`](lib/client/state/sessionRows.ts.md#interface-archiveSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:405-411` |
| [`blobToDataUrl`](lib/utils.ts.md#interface-blobToDataUrl) | function | ×3 | ×3 | Read `blob` as a `data:` URL. | `src/frontend/lib/utils.ts:85-92` |
| [`buildHistory`](lib/chatTurn.ts.md#interface-buildHistory) | function | ×3 | ×3 | The prior messages as the model reads them: hidden attachment text before user turns, answers without their reasoning,… | `src/frontend/lib/chatTurn.ts:49-61` |
| [`claudeApiKeysResource`](lib/client/state/resources.ts.md#interface-claudeApiKeysResource) | re-export | ×3 | ×4 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`claudeApiKeysResource`](lib/client/state/resources.ts.md#interface-claudeApiKeysResource) | constant | ×3 | ×4 | The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only. | `src/frontend/lib/client/state/resources.ts:117` |
| [`compactStateLabel`](lib/domain/factory.ts.md#interface-compactStateLabel) | function | ×3 | ×4 | A task state's words in lower case for compact views; text that names no task state stays as it is. | `src/frontend/lib/domain/factory.ts:105-107` |
| [`createDocument`](lib/client/api/documents.ts.md#interface-createDocument) | function | ×3 | ×3 | Store the new document `name`, rejected with 409 when the name is taken. | `src/frontend/lib/client/api/documents.ts:63-65` |
| [`createDocument`](lib/client/api/documents.ts.md#interface-createDocument) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:11` |
| [`deleteSessionRow`](lib/client/state/sessionRows.ts.md#interface-deleteSessionRow) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`deleteSessionRow`](lib/client/state/sessionRows.ts.md#interface-deleteSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:413-417` |
| [`displayName`](lib/models.ts.md#interface-displayName) | function | ×3 | ×5 |  | `src/frontend/lib/models.ts:46-52` |
| [`emptyCanvasDoc`](lib/domain/canvasDocument.ts.md#interface-emptyCanvasDoc) | function | ×3 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:150-152` |
| [`formatCount`](lib/utils.ts.md#interface-formatCount) | function | ×3 | ×13 | `950`, `11.5k`, `388k`, `1.05M`: three significant digits at most. | `src/frontend/lib/utils.ts:65-70` |
| [`fuzzyPathScore`](lib/fuzzy.ts.md#interface-fuzzyPathScore) | function | ×3 | ×3 | Score of `path` for `query`: a match in `name`, its last segment by default, outranks the same match spread over the… | `src/frontend/lib/fuzzy.ts:37-41` |
| [`interruptThread`](lib/client/api/threads.ts.md#interface-interruptThread) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/threads.ts:171-173` |
| [`interruptThread`](lib/client/api/threads.ts.md#interface-interruptThread) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`isAltOnly`](lib/utils.ts.md#interface-isAltOnly) | function | ×3 | ×4 | True when Alt is the only modifier held, the modifier of the shell's shortcuts (Alt+T, Alt+A). | `src/frontend/lib/utils.ts:51-53` |
| [`listRootFiles`](lib/client/api/fileroots.ts.md#interface-listRootFiles) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/fileroots.ts:10-12` |
| [`listRootFiles`](lib/client/api/fileroots.ts.md#interface-listRootFiles) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:11` |
| [`loadChatHistory`](lib/client/api/chat.ts.md#interface-loadChatHistory) | function | ×3 | ×5 |  | `src/frontend/lib/client/api/chat.ts:51-55` |
| [`loadChatHistory`](lib/client/api/chat.ts.md#interface-loadChatHistory) | re-export | ×3 | ×5 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:11` |
| [`markThreadRead`](lib/client/state/sessionRows.ts.md#interface-markThreadRead) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`markThreadRead`](lib/client/state/sessionRows.ts.md#interface-markThreadRead) | function | ×3 | ×3 | Clear the unread mark of `threadId`, e.g. while it is in view. | `src/frontend/lib/client/state/sessionRows.ts:177-182` |
| [`modelGroups`](lib/models.ts.md#interface-modelGroups) | function | ×3 | ×4 | The served models, one group per provider (Pi's split by Pi provider) in the saved tab order, sorted by display name,… | `src/frontend/lib/models.ts:75-84` |
| [`mountOf`](lib/domain/files.ts.md#interface-mountOf) | constant | ×3 | ×8 | Registered path of a file-root node: its mount when set, else its own path. | `src/frontend/lib/domain/files.ts:17` |
| [`observeThreadSocket`](lib/client/streams/threadSocket.ts.md#interface-observeThreadSocket) | re-export | ×3 | ×3 | from src/frontend/lib/client/streams/threadSocket.ts | `src/frontend/lib/client/index.ts:21` |
| [`observeThreadSocket`](lib/client/streams/threadSocket.ts.md#interface-observeThreadSocket) | function | ×3 | ×3 | Watch the socket's traffic. With `hold` the socket also stays connected while no thread is subscribed. Returns the… | `src/frontend/lib/client/streams/threadSocket.ts:253-263` |
| [`onFileRemoval`](lib/client/state/fileEvents.ts.md#interface-onFileRemoval) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:25` |
| [`onFileRemoval`](lib/client/state/fileEvents.ts.md#interface-onFileRemoval) | function | ×3 | ×3 | Call `listener` with the path (a file or a folder) of everything deleted by this device (`announceFileRemoval`) or by… | `src/frontend/lib/client/state/fileEvents.ts:62-71` |
| [`onResourcesReset`](lib/client/state/resource.ts.md#interface-onResourcesReset) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:27` |
| [`onResourcesReset`](lib/client/state/resource.ts.md#interface-onResourcesReset) | function | ×3 | ×3 | Run `forget` with every `resetResources`, for state kept beside a resource. | `src/frontend/lib/client/state/resource.ts:230-232` |
| [`pairMessages`](lib/domain/pairs.ts.md#interface-pairMessages) | function | ×3 | ×4 | Pair user/assistant messages, padding a missing assistant reply with an empty one. | `src/frontend/lib/domain/pairs.ts:14-21` |
| [`parseCanvasDoc`](lib/domain/canvasDocument.ts.md#interface-parseCanvasDoc) | function | ×3 | ×3 | Parse and migrate a saved canvas; blank text is a new, empty one. Throws for anything else that is no version 1 canvas,… | `src/frontend/lib/domain/canvasDocument.ts:234-244` |
| [`pinSessionRow`](lib/client/state/sessionRows.ts.md#interface-pinSessionRow) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`pinSessionRow`](lib/client/state/sessionRows.ts.md#interface-pinSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:373-389` |
| [`prepareWorkbench`](lib/client/api/workbench.ts.md#interface-prepareWorkbench) | function | ×3 | ×3 | Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back. | `src/frontend/lib/client/api/workbench.ts:16-18` |
| [`prepareWorkbench`](lib/client/api/workbench.ts.md#interface-prepareWorkbench) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:11` |
| [`promptsResource`](lib/client/state/resources.ts.md#interface-promptsResource) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`promptsResource`](lib/client/state/resources.ts.md#interface-promptsResource) | constant | ×3 | ×3 | Resolved system prompt per prompt slug. | `src/frontend/lib/client/state/resources.ts:85` |
| [`readToken`](lib/palette.ts.md#interface-readToken) | function | ×3 | ×6 | The role color as the active stylesheet declares it, else the theme's neutral. | `src/frontend/lib/palette.ts:28-36` |
| [`renameDocument`](lib/client/state/documentChanges.ts.md#interface-renameDocument) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:22` |
| [`renameDocument`](lib/client/state/documentChanges.ts.md#interface-renameDocument) | function | ×3 | ×3 | Rename `path` of project `scope` (a note when empty) and resolve with the renamed document. | `src/frontend/lib/client/state/documentChanges.ts:18-27` |
| [`rewriteImages`](lib/client/urls.ts.md#interface-rewriteImages) | re-export | ×3 | ×3 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:6` |
| [`rewriteImages`](lib/client/urls.ts.md#interface-rewriteImages) | function | ×3 | ×3 | Point MinerU's relative `images/&lt;name>` markdown refs at the per-user library cache, keyed by the PDF's stem. | `src/frontend/lib/client/urls.ts:42-45` |
| [`saveBlob`](lib/download.ts.md#interface-saveBlob) | function | ×3 | ×3 | Save `blob` as `fileName` through an object URL: the `download` attribute of a cross-origin link is ignored. | `src/frontend/lib/download.ts:8-15` |
| [`setStreaming`](lib/perf/index.ts.md#interface-setStreaming) | function | ×3 | ×6 | Note whether an answer streams in the view in front; its frames are counted meanwhile. | `src/frontend/lib/perf/index.ts:34-37` |
| [`streamChatReply`](lib/chatTurn.ts.md#interface-streamChatReply) | function | ×3 | ×3 | Stream the reply to `request` into `answer`. Resolves to whether the backend completed it (`done`). | `src/frontend/lib/chatTurn.ts:119-188` |
| [`trackPointer`](lib/pointer.ts.md#interface-trackPointer) | function | ×3 | ×3 | Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the… | `src/frontend/lib/pointer.ts:46-62` |
| [`watchCheckouts`](lib/client/streams/fileWatch.ts.md#interface-watchCheckouts) | re-export | ×3 | ×3 | from src/frontend/lib/client/streams/fileWatch.ts | `src/frontend/lib/client/index.ts:17` |
| [`watchCheckouts`](lib/client/streams/fileWatch.ts.md#interface-watchCheckouts) | function | ×3 | ×3 | Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its… | `src/frontend/lib/client/streams/fileWatch.ts:200-215` |
| [`watchDocumentLists`](lib/client/state/resources.ts.md#interface-watchDocumentLists) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`watchDocumentLists`](lib/client/state/resources.ts.md#interface-watchDocumentLists) | function | ×3 | ×3 | Keep the document lists and the mount tree current for every tab with one subscription. Returns the unsubscribe. | `src/frontend/lib/client/state/resources.ts:267-331` |
| [`writeBinaryDocument`](lib/client/api/documents.ts.md#interface-writeBinaryDocument) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/documents.ts:78-81` |
| [`writeBinaryDocument`](lib/client/api/documents.ts.md#interface-writeBinaryDocument) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:11` |
| [`A4_WIDTH`](lib/domain/canvasDocument.ts.md#interface-A4_WIDTH) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:8` |
| [`AgentIssue`](lib/domain/threads.ts.md#interface-AgentIssue) | type | ×2 | ×2 | Why an agent does not work as described; `text` is ready to show. It never blocks a start. | `src/frontend/lib/domain/threads.ts:100` |
| [`ApiCredit`](lib/client/api/system.ts.md#interface-ApiCredit) | type | ×2 | ×3 |  | `src/frontend/lib/client/api/system.ts:38` |
| [`ApiCredit`](lib/client/api/system.ts.md#interface-ApiCredit) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`ArchitectureElement`](lib/domain/architecture.ts.md#interface-ArchitectureElement) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/architecture.ts:11-20` |
| [`AskAnswerChoice`](lib/domain/decisions.ts.md#interface-AskAnswerChoice) | type | ×2 | ×3 | Exactly one: an option's index, or the owner's own non-empty text (the backend refuses anything else). | `src/frontend/lib/domain/decisions.ts:13` |
| [`AttachmentPatch`](lib/domain/canvasDocument.ts.md#interface-AttachmentPatch) | type | ×2 | ×3 | Fields a placed attachment window may change. | `src/frontend/lib/domain/canvasDocument.ts:65` |
| [`BrainstormFields`](lib/domain/brainstorm.ts.md#interface-BrainstormFields) | interface | ×2 | ×3 | The fields per record, the factory's items narrowed to what the frontend reads. Refs are item ids; `from` (parent ids)… | `src/frontend/lib/domain/brainstorm.ts:34-51` |
| [`BrainstormGraphTokens`](lib/domain/brainstorm.ts.md#interface-BrainstormGraphTokens) | type | ×2 | ×2 | A graph node's tokens; `cacheRead` and `cacheWrite` absent from an older factory (unknown). | `src/frontend/lib/domain/brainstorm.ts:72` |
| [`BrainstormIdea`](lib/domain/brainstorm.ts.md#interface-BrainstormIdea) | type | ×2 | ×4 |  | `src/frontend/lib/domain/brainstorm.ts:57` |
| [`BrainstormRecordName`](lib/factory-answers/answers.ts.md#interface-BrainstormRecordName) | type | ×2 | ×8 |  | `src/frontend/lib/factory-answers/answers.ts:647` |
| [`BranchChanges`](lib/domain/files.ts.md#interface-BranchChanges) | type | ×2 | ×3 | A branch's changes against where it branched off its target (a factory task's, a thread workspace's). | `src/frontend/lib/domain/files.ts:55` |
| [`BrowserPage`](lib/client/streams/threadBrowser.ts.md#interface-BrowserPage) | re-export | ×2 | ×3 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:20` |
| [`BrowserPage`](lib/client/streams/threadBrowser.ts.md#interface-BrowserPage) | interface | ×2 | ×3 | A page the agent has open in its browser; the stream shows the active one. | `src/frontend/lib/client/streams/threadBrowser.ts:42-47` |
| [`BrowserStatus`](lib/client/streams/threadBrowser.ts.md#interface-BrowserStatus) | re-export | ×2 | ×4 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:20` |
| [`BrowserStatus`](lib/client/streams/threadBrowser.ts.md#interface-BrowserStatus) | interface | ×2 | ×4 | Who controls the browser, as genai-host reports it on open and on every change. | `src/frontend/lib/client/streams/threadBrowser.ts:21-31` |
| [`CAMERA_REVEAL_EVENT`](lib/findInPage.ts.md#interface-CAMERA_REVEAL_EVENT) | constant | ×2 | ×2 | Sent by `revealHit` to whatever clips a hit without scrolling, which may be a surface with a camera of its own. Such a… | `src/frontend/lib/findInPage.ts:19` |
| [`CANVAS_COLLECTIONS`](lib/domain/canvasDocument.ts.md#interface-CANVAS_COLLECTIONS) | constant | ×2 | ×2 | The document's id-keyed entity arrays. Order is the order mutations are derived in. | `src/frontend/lib/domain/canvasDocument.ts:90` |
| [`CODING_AGENT_NAME`](lib/domain/threads.ts.md#interface-CODING_AGENT_NAME) | constant | ×2 | ×4 | The name clients show where no agent was chosen. | `src/frontend/lib/domain/threads.ts:112` |
| [`COMMIT_TITLE_RE`](lib/factory-answers/answers.ts.md#interface-COMMIT_TITLE_RE) | constant | ×2 | ×2 | A conventional commit subject: the form the title of a task or wave must have. | `src/frontend/lib/factory-answers/answers.ts:190` |
| [`CanvasEndpoint`](lib/client/api/canvases.ts.md#interface-CanvasEndpoint) | type | ×2 | ×5 | API path of one canvas's snapshot and `/mutations` routes: the owner's by key, or a share link's (with `/stream`). | `src/frontend/lib/client/api/canvases.ts:16` |
| [`CanvasEndpoint`](lib/client/api/canvases.ts.md#interface-CanvasEndpoint) | re-export | ×2 | ×5 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:11` |
| [`CanvasMutation`](lib/domain/canvasDocument.ts.md#interface-CanvasMutation) | interface | ×2 | ×7 | One canvas change: upsert sets `value` on entity `id`, delete omits it. | `src/frontend/lib/domain/canvasDocument.ts:111-117` |
| [`CanvasText`](lib/domain/canvasDocument.ts.md#interface-CanvasText) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:67-76` |
| [`Capability`](lib/domain/threads.ts.md#interface-Capability) | type | ×2 | ×4 |  | `src/frontend/lib/domain/threads.ts:40` |
| [`ChatBase`](lib/chatTurn.ts.md#interface-ChatBase) | interface | ×2 | ×6 | The chat as this client last read or saved it. | `src/frontend/lib/chatTurn.ts:191` |
| [`ChatContinuedElsewhere`](lib/chatTurn.ts.md#interface-ChatContinuedElsewhere) | class | ×2 | ×2 | The stored chat was continued elsewhere and `messages` changes what was there: nothing was written. | `src/frontend/lib/chatTurn.ts:197-202` |
| [`ConfigForm`](lib/factory-answers/answers.ts.md#interface-ConfigForm) | re-export | ×2 | ×5 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:77` |
| [`ConfigForm`](lib/factory-answers/answers.ts.md#interface-ConfigForm) | interface | ×2 | ×5 |  | `src/frontend/lib/factory-answers/answers.ts:1686-1704` |
| [`DEFAULT_PEN_COLOR`](lib/drawing.ts.md#interface-DEFAULT_PEN_COLOR) | constant | ×2 | ×2 | Stored colour of the default pen, displayed in the theme's text colour. | `src/frontend/lib/drawing.ts:30` |
| [`EdgeAttachment`](lib/domain/edgeRouting.ts.md#interface-EdgeAttachment) | interface | ×2 | ×4 |  | `src/frontend/lib/domain/edgeRouting.ts:221-224` |
| [`EditResult`](lib/domain/memory.ts.md#interface-EditResult) | type | ×2 | ×2 | Outcome of one edit, in batch order; `id` is the new fact's id of an add. | `src/frontend/lib/domain/memory.ts:28` |
| [`EditableRecordKind`](lib/domain/brainstorm.ts.md#interface-EditableRecordKind) | type | ×2 | ×4 | The records a card edits; plan notes are only shown. | `src/frontend/lib/domain/brainstorm.ts:23` |
| [`FactoryNotice`](lib/domain/factoryNotices.ts.md#interface-FactoryNotice) | interface | ×2 | ×6 |  | `src/frontend/lib/domain/factoryNotices.ts:15-26` |
| [`FactoryPlan`](lib/domain/factory.ts.md#interface-FactoryPlan) | type | ×2 | ×3 | `plans.get {plan: &lt;store>}`. | `src/frontend/lib/domain/factory.ts:221` |
| [`FactoryRoundTrigger`](lib/domain/factory.ts.md#interface-FactoryRoundTrigger) | type | ×2 | ×2 | What opened a round; `hooks` only in rounds an older factory stored. | `src/frontend/lib/domain/factory.ts:150` |
| [`FactoryTier`](lib/domain/factory.ts.md#interface-FactoryTier) | type | ×2 | ×2 |  | `src/frontend/lib/domain/factory.ts:51` |
| [`FactoryTimelineData`](lib/domain/factory.ts.md#interface-FactoryTimelineData) | type | ×2 | ×5 | `data` of each timeline entry kind, with the values only an older factory stored. | `src/frontend/lib/domain/factory.ts:157-161` |
| [`FactoryTopic`](lib/client/streams/factoryChanges.ts.md#interface-FactoryTopic) | re-export | ×2 | ×3 | from src/frontend/lib/client/streams/factoryChanges.ts | `src/frontend/lib/client/index.ts:16` |
| [`FactoryTopic`](lib/client/streams/factoryChanges.ts.md#interface-FactoryTopic) | type | ×2 | ×3 | What a notice says changed; a wave goes by the first 8 characters of its id, a task and a session by the whole id. | `src/frontend/lib/client/streams/factoryChanges.ts:25-33` |
| [`FactoryWave`](lib/domain/factory.ts.md#interface-FactoryWave) | type | ×2 | ×2 | A wave as every client sees it: tasks on one branch, reviewed and merged as a whole. | `src/frontend/lib/domain/factory.ts:183` |
| [`FindingHead`](lib/client/api/findings.ts.md#interface-FindingHead) | type | ×2 | ×17 |  | `src/frontend/lib/client/api/findings.ts:11` |
| [`FindingHead`](lib/client/api/findings.ts.md#interface-FindingHead) | re-export | ×2 | ×17 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:11` |
| [`FormChange`](lib/factory-answers/answers.ts.md#interface-FormChange) | re-export | ×2 | ×2 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:77` |
| [`FormChange`](lib/factory-answers/answers.ts.md#interface-FormChange) | interface | ×2 | ×2 | One changed value: `yaml` is a section's text, `value` any other; neither or null takes the key out of the file. | `src/frontend/lib/factory-answers/answers.ts:1680-1684` |
| [`GraphCommit`](lib/factory-answers/answers.ts.md#interface-GraphCommit) | type | ×2 | ×3 | A merged task's commit: git's short hash and its subject line. | `src/frontend/lib/factory-answers/answers.ts:657` |
| [`HostChoice`](lib/client/api/system.ts.md#interface-HostChoice) | type | ×2 | ×3 |  | `src/frontend/lib/client/api/system.ts:123` |
| [`HostChoice`](lib/client/api/system.ts.md#interface-HostChoice) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`IDLE_SESSION_STATUS`](lib/client/state/sessionRows.ts.md#interface-IDLE_SESSION_STATUS) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`IDLE_SESSION_STATUS`](lib/client/state/sessionRows.ts.md#interface-IDLE_SESSION_STATUS) | constant | ×2 | ×2 |  | `src/frontend/lib/client/state/sessionRows.ts:74` |
| [`INHERITED_MODEL`](lib/domain/threads.ts.md#interface-INHERITED_MODEL) | constant | ×2 | ×2 | The model id a harness lists for "its own pick" (Pi's default): names no model, so it is never offered or chosen by… | `src/frontend/lib/domain/threads.ts:325` |
| [`KernelSpecInfo`](lib/domain/jupyter.ts.md#interface-KernelSpecInfo) | type | ×2 | ×2 | One kernel environment the backend offers for a notebook; `needs_ipykernel`: starting a kernel in it installs ipykernel… | `src/frontend/lib/domain/jupyter.ts:8` |
| [`KernelSpecs`](lib/domain/jupyter.ts.md#interface-KernelSpecs) | type | ×2 | ×5 | `default`: the spec a notebook opens with when it names none. | `src/frontend/lib/domain/jupyter.ts:11` |
| [`LatexIssue`](lib/domain/latex.ts.md#interface-LatexIssue) | type | ×2 | ×2 | A TeX error: `file` (absolute) and `line` are null when the log names none. | `src/frontend/lib/domain/latex.ts:12` |
| [`LoginMethod`](lib/client/api/logins.ts.md#interface-LoginMethod) | type | ×2 | ×4 |  | `src/frontend/lib/client/api/logins.ts:8` |
| [`LoginMethod`](lib/client/api/logins.ts.md#interface-LoginMethod) | re-export | ×2 | ×4 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:11` |
| [`MAIN_OPENED_EVENT`](lib/findInPage.ts.md#interface-MAIN_OPENED_EVENT) | constant | ×2 | ×2 | Sent on the window once the user opened something in a tab: they go on there, wherever they opened it from. Not for a… | `src/frontend/lib/findInPage.ts:22` |
| [`MEMORY_TOOL_NAMES`](lib/domain/memoryTool.ts.md#interface-MEMORY_TOOL_NAMES) | constant | ×2 | ×2 | The memory tools' names; the backend expands the chat's `memory` toggle into these. | `src/frontend/lib/domain/memoryTool.ts:7` |
| [`MachineStatus`](lib/client/api/system.ts.md#interface-MachineStatus) | type | ×2 | ×4 |  | `src/frontend/lib/client/api/system.ts:122` |
| [`MachineStatus`](lib/client/api/system.ts.md#interface-MachineStatus) | re-export | ×2 | ×4 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`MapAgentView`](lib/factory-answers/answers.ts.md#interface-MapAgentView) | interface | ×2 | ×3 | `note` only when the map cannot be read: then `parts` is empty. | `src/frontend/lib/factory-answers/answers.ts:1647-1655` |
| [`MapViewPart`](lib/factory-answers/answers.ts.md#interface-MapViewPart) | type | ×2 | ×5 | One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always… | `src/frontend/lib/factory-answers/answers.ts:1645` |
| [`MapViewRole`](lib/factory-answers/answers.ts.md#interface-MapViewRole) | type | ×2 | ×4 |  | `src/frontend/lib/factory-answers/answers.ts:1641` |
| [`NOTICE_REST_MS`](lib/client/streams/pacedRuns.ts.md#interface-NOTICE_REST_MS) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/pacedRuns.ts | `src/frontend/lib/client/index.ts:18` |
| [`NOTICE_REST_MS`](lib/client/streams/pacedRuns.ts.md#interface-NOTICE_REST_MS) | constant | ×2 | ×2 | The least time between the end of a read and the next one a factory notice causes. | `src/frontend/lib/client/streams/pacedRuns.ts:5` |
| [`NestedCallState`](lib/domain/threads.ts.md#interface-NestedCallState) | type | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:527` |
| [`NestedCanvasAttachment`](lib/domain/canvasDocument.ts.md#interface-NestedCanvasAttachment) | type | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:44-48` |
| [`PREVIEW_UI_PART_TOOL`](lib/domain/threads.ts.md#interface-PREVIEW_UI_PART_TOOL) | constant | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:390` |
| [`Pair`](lib/domain/pairs.ts.md#interface-Pair) | interface | ×2 | ×5 | One question and its answer. Messages alternate user, assistant, so a pair starts at an even message index. | `src/frontend/lib/domain/pairs.ts:4-11` |
| [`PatchFile`](lib/diff.ts.md#interface-PatchFile) | interface | ×2 | ×6 | One file of a unified patch: paths from its `---`/`+++` header (absent for a bare hunk list), its numbered lines. | `src/frontend/lib/diff.ts:9-13` |
| [`PendingMessage`](lib/domain/threads.ts.md#interface-PendingMessage) | re-export | ×2 | ×4 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`PendingMessage`](lib/domain/threads.ts.md#interface-PendingMessage) | type | ×2 | ×4 | A message sent as `steer` or `queue` (a follow-up) that the harness has not read yet. | `src/frontend/lib/domain/threads.ts:65` |
| [`PiCatalog`](lib/domain/types.ts.md#interface-PiCatalog) | type | ×2 | ×7 |  | `src/frontend/lib/domain/types.ts:182` |
| [`PiFileScope`](lib/client/api/pi.ts.md#interface-PiFileScope) | type | ×2 | ×4 | Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd). | `src/frontend/lib/client/api/pi.ts:12` |
| [`PiFileScope`](lib/client/api/pi.ts.md#interface-PiFileScope) | re-export | ×2 | ×4 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:11` |
| [`RoleSum`](lib/factory-answers/answers.ts.md#interface-RoleSum) | interface | ×2 | ×3 | Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and… | `src/frontend/lib/factory-answers/answers.ts:821-826` |
| [`RootFile`](lib/domain/files.ts.md#interface-RootFile) | type | ×2 | ×4 |  | `src/frontend/lib/domain/files.ts:8` |
| [`Routes`](lib/domain/edgeRouting.ts.md#interface-Routes) | type | ×2 | ×6 | Routes by connection id; a connection that cannot be routed is missing. | `src/frontend/lib/domain/edgeRouting.ts:57` |
| [`SHELL_UI_PART_TOOL`](lib/domain/threads.ts.md#interface-SHELL_UI_PART_TOOL) | constant | ×2 | ×2 | The tool name of the UI-only part a thread's `!`/`!!` run records. | `src/frontend/lib/domain/threads.ts:362` |
| [`SKILL_CALL`](lib/domain/threads.ts.md#interface-SKILL_CALL) | constant | ×2 | ×2 | A text opening with a skill call, `$&lt;name>`; whether a skill has that name is for the library or the session to say. | `src/frontend/lib/domain/threads.ts:249` |
| [`ScheduledTask`](lib/domain/schedules.ts.md#interface-ScheduledTask) | type | ×2 | ×17 |  | `src/frontend/lib/domain/schedules.ts:7` |
| [`SendMode`](lib/domain/threads.ts.md#interface-SendMode) | re-export | ×2 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`SendMode`](lib/domain/threads.ts.md#interface-SendMode) | type | ×2 | ×2 | `prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end. | `src/frontend/lib/domain/threads.ts:261` |
| [`ShownField`](lib/factory-answers/answers.ts.md#interface-ShownField) | re-export | ×2 | ×7 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:77` |
| [`ShownField`](lib/factory-answers/answers.ts.md#interface-ShownField) | type | ×2 | ×7 | One field: where it stands in the file, how it is shown and what holds while it is not set (null: nothing). | `src/frontend/lib/factory-answers/answers.ts:1677` |
| [`SignInFlow`](lib/client/api/logins.ts.md#interface-SignInFlow) | type | ×2 | ×6 |  | `src/frontend/lib/client/api/logins.ts:9` |
| [`SignInFlow`](lib/client/api/logins.ts.md#interface-SignInFlow) | re-export | ×2 | ×6 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:11` |
| [`StoreItem`](lib/client/api/library.ts.md#interface-StoreItem) | type | ×2 | ×7 |  | `src/frontend/lib/client/api/library.ts:8` |
| [`StoreItem`](lib/client/api/library.ts.md#interface-StoreItem) | re-export | ×2 | ×7 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:11` |
| [`StoreItemDetail`](lib/client/api/library.ts.md#interface-StoreItemDetail) | type | ×2 | ×2 |  | `src/frontend/lib/client/api/library.ts:9` |
| [`StoreItemDetail`](lib/client/api/library.ts.md#interface-StoreItemDetail) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:11` |
| [`StoredImage`](lib/domain/latex.ts.md#interface-StoredImage) | type | ×2 | ×6 | A pasted image stored on disk: its absolute `path`, its `placeholder_path` (image folder and file name) relative to the… | `src/frontend/lib/domain/latex.ts:36` |
| [`TIERS`](lib/factory-answers/answers.ts.md#interface-TIERS) | constant | ×2 | ×2 | The model tiers a project names, the least capable first; `roles` say which role runs on which. `cheap` is no agent's:… | `src/frontend/lib/factory-answers/answers.ts:195` |
| [`ThemeName`](lib/palette.ts.md#interface-ThemeName) | type | ×2 | ×2 |  | `src/frontend/lib/palette.ts:13` |
| [`ThreadDefaults`](lib/domain/threads.ts.md#interface-ThreadDefaults) | type | ×2 | ×2 | What a new thread starts on without a model pick: the place resolver's one default, shaped like a `ModelRef`. | `src/frontend/lib/domain/threads.ts:95` |
| [`Topic`](lib/domain/memory.ts.md#interface-Topic) | type | ×2 | ×2 | A topic with its facts. | `src/frontend/lib/domain/memory.ts:17` |
| [`TopicEdit`](lib/domain/memory.ts.md#interface-TopicEdit) | type | ×2 | ×2 | One edit of a batch; `expect` on update is the text last seen, a different stored text fails with `conflict`. | `src/frontend/lib/domain/memory.ts:20-25` |
| [`TopicFact`](lib/domain/memory.ts.md#interface-TopicFact) | type | ×2 | ×4 | A fact of a topic; `at`, `by` and `why` belong to its last change. | `src/frontend/lib/domain/memory.ts:14` |
| [`WIDGET_ERROR_UI_PART_TOOL`](lib/domain/threads.ts.md#interface-WIDGET_ERROR_UI_PART_TOOL) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:420` |
| [`WIDGET_UI_PART_TOOL`](lib/domain/threads.ts.md#interface-WIDGET_UI_PART_TOOL) | constant | ×2 | ×3 | The tool whose UI-only parts are widgets: HTML pages the agent shows the user. | `src/frontend/lib/domain/threads.ts:389` |
| [`WorkKind`](lib/factory-answers/answers.ts.md#interface-WorkKind) | type | ×2 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:672` |
| [`ZoomAnchor`](lib/domain/viewport.ts.md#interface-ZoomAnchor) | type | ×2 | ×2 |  | `src/frontend/lib/domain/viewport.ts:14` |
| [`abbreviatePath`](lib/paths.ts.md#interface-abbreviatePath) | function | ×2 | ×4 | `path` cut to `&lt;root>&lt;first dir>/.../&lt;last dir>`, e.g. `~/git/.../feat`; paths with fewer than three dirs stay whole. | `src/frontend/lib/paths.ts:19-23` |
| [`activeThemeName`](lib/palette.ts.md#interface-activeThemeName) | function | ×2 | ×2 |  | `src/frontend/lib/palette.ts:22-25` |
| [`addFileRoot`](lib/client/api/fileroots.ts.md#interface-addFileRoot) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/fileroots.ts:46-48` |
| [`addFileRoot`](lib/client/api/fileroots.ts.md#interface-addFileRoot) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:11` |
| [`allDocumentsResource`](lib/client/state/resources.ts.md#interface-allDocumentsResource) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`allDocumentsResource`](lib/client/state/resources.ts.md#interface-allDocumentsResource) | constant | ×2 | ×2 | Every document any project references, the document picker's global list. | `src/frontend/lib/client/state/resources.ts:145` |
| [`announceFileChange`](lib/client/state/fileEvents.ts.md#interface-announceFileChange) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:25` |
| [`announceFileChange`](lib/client/state/fileEvents.ts.md#interface-announceFileChange) | function | ×2 | ×2 | Tell every `onFileChange` listener that the file at `path` changed. The file watcher announces what it sees on disk,… | `src/frontend/lib/client/state/fileEvents.ts:36-38` |
| [`answerAsk`](lib/client/api/decisions.ts.md#interface-answerAsk) | function | ×2 | ×2 | Stores the answer, then delivers it; the returned ask's `delivery` says whether it reached the asker. 409 once answered. | `src/frontend/lib/client/api/decisions.ts:15-18` |
| [`answerAsk`](lib/client/api/decisions.ts.md#interface-answerAsk) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/decisions.ts | `src/frontend/lib/client/index.ts:11` |
| [`apiRoot`](lib/client/urls.ts.md#interface-apiRoot) | re-export | ×2 | ×2 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:6` |
| [`apiRoot`](lib/client/urls.ts.md#interface-apiRoot) | function | ×2 | ×2 | What the backend's root-relative paths (`/api/assets/...`) resolve against: its origin, plus the prefix a proxy serves… | `src/frontend/lib/client/urls.ts:27-29` |
| [`appendAnswerLine`](lib/answerSegments.ts.md#interface-appendAnswerLine) | function | ×2 | ×3 | `content` followed by `line` as answer text: reasoning that was cut off ends first, else the line would count as… | `src/frontend/lib/answerSegments.ts:82-87` |
| [`applyArchitectureOperations`](lib/client/api/architecture.ts.md#interface-applyArchitectureOperations) | function | ×2 | ×3 | `file` is the editing window's source, where top-level elements drawn there are written; null for ops that name their… | `src/frontend/lib/client/api/architecture.ts:24-26` |
| [`applyArchitectureOperations`](lib/client/api/architecture.ts.md#interface-applyArchitectureOperations) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:11` |
| [`applyCanvasMutations`](lib/domain/canvasDocument.ts.md#interface-applyCanvasMutations) | function | ×2 | ×4 | Apply upserts and deletes in order to a copy of `document`, touching only affected collections. | `src/frontend/lib/domain/canvasDocument.ts:132-148` |
| [`architectureResource`](lib/client/state/resources.ts.md#interface-architectureResource) | re-export | ×2 | ×7 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`architectureResource`](lib/client/state/resources.ts.md#interface-architectureResource) | constant | ×2 | ×7 | A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives. | `src/frontend/lib/client/state/resources.ts:167-170` |
| [`archiveThread`](lib/client/api/threads.ts.md#interface-archiveThread) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:187-189` |
| [`archiveThread`](lib/client/api/threads.ts.md#interface-archiveThread) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`attachmentName`](lib/domain/canvasAttachments.ts.md#interface-attachmentName) | function | ×2 | ×2 | Title shown on an attachment window; `shownName` is the display name its project gives the file, if any. | `src/frontend/lib/domain/canvasAttachments.ts:28-31` |
| [`bendPoint`](lib/domain/edgeBend.ts.md#interface-bendPoint) | constant | ×2 | ×2 | Where a connection with this bend passes: off the midpoint between the card centres, along the normal of the line… | `src/frontend/lib/domain/edgeBend.ts:27` |
| [`bendPoint`](lib/domain/edgeBend.ts.md#interface-bendPoint) | re-export | ×2 | ×2 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`buildHistoryFile`](lib/domain/historyFile.ts.md#interface-buildHistoryFile) | function | ×2 | ×2 | Inverse of `parseHistoryFile`. | `src/frontend/lib/domain/historyFile.ts:11-13` |
| [`cameraToOffset`](lib/domain/viewport.ts.md#interface-cameraToOffset) | function | ×2 | ×3 | Screen offset of the world origin for a camera centered on `centerX/centerY`. | `src/frontend/lib/domain/viewport.ts:17-22` |
| [`cascadeDelete`](lib/client/api/chat.ts.md#interface-cascadeDelete) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/chat.ts:86-90` |
| [`cascadeDelete`](lib/client/api/chat.ts.md#interface-cascadeDelete) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:11` |
| [`codemodeScriptOf`](lib/domain/threads.ts.md#interface-codemodeScriptOf) | function | ×2 | ×2 | The script of a codemode call; null for any other call or arguments without a script. | `src/frontend/lib/domain/threads.ts:522-525` |
| [`compactTokens`](lib/utils.ts.md#interface-compactTokens) | function | ×2 | ×4 | `950`, `12k`, `48.2k`: the token figure of a context readout. | `src/frontend/lib/utils.ts:13-15` |
| [`contextTone`](lib/utils.ts.md#interface-contextTone) | function | ×2 | ×2 | Context readout tone, by tokens not share: long contexts get slow, costly and forgetful whatever the window. Bold past… | `src/frontend/lib/utils.ts:18-21` |
| [`createBuildQueue`](lib/latexBuildQueue.ts.md#interface-createBuildQueue) | function | ×2 | ×2 | Run `build` one at a time. The returned trigger resolves once a build that started after the call has finished. | `src/frontend/lib/latexBuildQueue.ts:9-30` |
| [`createFlush`](lib/chatTurn.ts.md#interface-createFlush) | function | ×2 | ×2 | Throttle `onFlush` to one call per FLUSH_MS. `final` runs a pending call at once, without one it does nothing. | `src/frontend/lib/chatTurn.ts:87-103` |
| [`createResource`](lib/client/state/resource.ts.md#interface-createResource) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:27` |
| [`createResource`](lib/client/state/resource.ts.md#interface-createResource) | function | ×2 | ×2 | Share `read`'s result between every caller and subscriber. | `src/frontend/lib/client/state/resource.ts:55-183` |
| [`createThread`](lib/client/state/threadLists.ts.md#interface-createThread) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/threadLists.ts | `src/frontend/lib/client/index.ts:30` |
| [`createThread`](lib/client/state/threadLists.ts.md#interface-createThread) | function | ×2 | ×2 | Start a thread, registered to the current user. | `src/frontend/lib/client/state/threadLists.ts:14-18` |
| [`currentReadMarks`](lib/client/state/sessionRows.ts.md#interface-currentReadMarks) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`currentReadMarks`](lib/client/state/sessionRows.ts.md#interface-currentReadMarks) | function | ×2 | ×3 | Per thread id the `updatedAt` the user last read; the same object until the marks change. | `src/frontend/lib/client/state/sessionRows.ts:154-157` |
| [`defaultArchitectureEntry`](lib/domain/architecturePaths.ts.md#interface-defaultArchitectureEntry) | constant | ×2 | ×3 | The entry a window opens without a file: the first system, else the first entry that has a view. | `src/frontend/lib/domain/architecturePaths.ts:12-13` |
| [`deleteDocument`](lib/client/state/documentChanges.ts.md#interface-deleteDocument) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:22` |
| [`deleteDocument`](lib/client/state/documentChanges.ts.md#interface-deleteDocument) | function | ×2 | ×2 | Delete `path` from project `scope` (the loose notes for ""). | `src/frontend/lib/client/state/documentChanges.ts:12-15` |
| [`deleteThread`](lib/client/api/threads.ts.md#interface-deleteThread) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/threads.ts:191-193` |
| [`deleteThread`](lib/client/api/threads.ts.md#interface-deleteThread) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`factoryNoticesLabel`](lib/domain/factoryNotices.ts.md#interface-factoryNoticesLabel) | function | ×2 | ×2 | The one line of `notices` closed: a single one's title, else their number and the newest that needs attention, or the… | `src/frontend/lib/domain/factoryNotices.ts:137-140` |
| [`factoryNoticesOf`](lib/domain/factoryNotices.ts.md#interface-factoryNoticesOf) | function | ×2 | ×3 | The notices of an injection by the factory's tool server; null for any other injection. | `src/frontend/lib/domain/factoryNotices.ts:126-129` |
| [`fetchLegacySessionItems`](lib/client/api/threads.ts.md#interface-fetchLegacySessionItems) | function | ×2 | ×3 | The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript). | `src/frontend/lib/client/api/threads.ts:141-149` |
| [`fetchLegacySessionItems`](lib/client/api/threads.ts.md#interface-fetchLegacySessionItems) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchPiRepositories`](lib/client/api/pi.ts.md#interface-fetchPiRepositories) | function | ×2 | ×2 | Git checkouts directly under `~/git` a Pi session may start in. | `src/frontend/lib/client/api/pi.ts:17-19` |
| [`fetchPiRepositories`](lib/client/api/pi.ts.md#interface-fetchPiRepositories) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchRootDiffFiles`](lib/client/api/git.ts.md#interface-fetchRootDiffFiles) | function | ×2 | ×2 | Files of the git working tree at a mounted root that differ from HEAD. | `src/frontend/lib/client/api/git.ts:35-39` |
| [`fetchRootDiffFiles`](lib/client/api/git.ts.md#interface-fetchRootDiffFiles) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchThreadCommands`](lib/client/api/threads.ts.md#interface-fetchThreadCommands) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:195-199` |
| [`fetchThreadCommands`](lib/client/api/threads.ts.md#interface-fetchThreadCommands) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchThreadDefaults`](lib/client/api/threads.ts.md#interface-fetchThreadDefaults) | function | ×2 | ×2 | The harness, model and thinking a new coding thread in `cwd`, with `agent` if given, starts on when created without a… | `src/frontend/lib/client/api/threads.ts:53-55` |
| [`fetchThreadDefaults`](lib/client/api/threads.ts.md#interface-fetchThreadDefaults) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`filePreviewOf`](lib/domain/threads.ts.md#interface-filePreviewOf) | function | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:404-408` |
| [`fileRootsEnabledResource`](lib/client/state/resources.ts.md#interface-fileRootsEnabledResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`fileRootsEnabledResource`](lib/client/state/resources.ts.md#interface-fileRootsEnabledResource) | constant | ×2 | ×3 | Whether any file root is mounted. | `src/frontend/lib/client/state/resources.ts:94` |
| [`findSynctexSource`](lib/client/api/latex.ts.md#interface-findSynctexSource) | function | ×2 | ×2 | The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page*… | `src/frontend/lib/client/api/latex.ts:19-22` |
| [`findSynctexSource`](lib/client/api/latex.ts.md#interface-findSynctexSource) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:11` |
| [`firstNamedModel`](lib/domain/threads.ts.md#interface-firstNamedModel) | function | ×2 | ×2 | A harness's first model that names a model, else its first. | `src/frontend/lib/domain/threads.ts:328-330` |
| [`fuzzyScore`](lib/fuzzy.ts.md#interface-fuzzyScore) | function | ×2 | ×2 | Subsequence fuzzy scorer shared by the file pickers; `src/lib/host_files/file_search.py` ranks the same way on the… | `src/frontend/lib/fuzzy.ts:14-34` |
| [`handOutTrace`](lib/perf/interactions.ts.md#interface-handOutTrace) | re-export | ×2 | ×2 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:17` |
| [`handOutTrace`](lib/perf/interactions.ts.md#interface-handOutTrace) | function | ×2 | ×2 | Let the running `name` mark the requests from now on, in place of one started after it. | `src/frontend/lib/perf/interactions.ts:103-111` |
| [`handoffUrl`](lib/hostHandoff.ts.md#interface-handoffUrl) | function | ×2 | ×2 | The address that opens `page` of the gigachad at `origin` with `handoff`. | `src/frontend/lib/hostHandoff.ts:15-17` |
| [`harnessesResource`](lib/client/state/threadLists.ts.md#interface-harnessesResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/threadLists.ts | `src/frontend/lib/client/index.ts:30` |
| [`harnessesResource`](lib/client/state/threadLists.ts.md#interface-harnessesResource) | constant | ×2 | ×3 | Every harness and its models: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/lib/client/state/threadLists.ts:11` |
| [`hasWaveSummary`](lib/domain/factoryNotices.ts.md#interface-hasWaveSummary) | function | ×2 | ×3 | Whether the notice's body is a merged wave's summary, written for the user. | `src/frontend/lib/domain/factoryNotices.ts:132-134` |
| [`hostKey`](lib/client/api/system.ts.md#interface-hostKey) | constant | ×2 | ×5 | Tells hosts of one name apart. | `src/frontend/lib/client/api/system.ts:126` |
| [`hostKey`](lib/client/api/system.ts.md#interface-hostKey) | re-export | ×2 | ×5 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`hostsResource`](lib/client/state/resources.ts.md#interface-hostsResource) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`hostsResource`](lib/client/state/resources.ts.md#interface-hostsResource) | constant | ×2 | ×2 | The hosts of the network; each read asks them again whether they answer. | `src/frontend/lib/client/state/resources.ts:125` |
| [`imageFrameEmbeds`](lib/canvasRender.ts.md#interface-imageFrameEmbeds) | function | ×2 | ×2 | Embed rects of a canvas's image frames. | `src/frontend/lib/canvasRender.ts:8-12` |
| [`injectedContextLabel`](lib/domain/threads.ts.md#interface-injectedContextLabel) | function | ×2 | ×2 | The one line an injected context shows: an ended process's name and how it ended, a message's sender, any other… | `src/frontend/lib/domain/threads.ts:513-516` |
| [`inkOutlinePath`](lib/drawing.ts.md#interface-inkOutlinePath) | function | ×2 | ×2 | SVG outline of a pen or highlighter stroke. | `src/frontend/lib/drawing.ts:80-82` |
| [`isFolderNode`](lib/domain/files.ts.md#interface-isFolderNode) | constant | ×2 | ×7 | Whether a tree node can hold others; a folder that was not listed yet has no `children`. | `src/frontend/lib/domain/files.ts:26` |
| [`isModelSetByPlace`](lib/domain/threads.ts.md#interface-isModelSetByPlace) | function | ×2 | ×2 | Whether the model is set by a place the user's most recently used model does not override: project, agent or thread. | `src/frontend/lib/domain/threads.ts:121-123` |
| [`isNotebookPath`](lib/paths.ts.md#interface-isNotebookPath) | function | ×2 | ×2 | Whether `path` is a notebook the notebook editor opens: an absolute `.ipynb` (kernels and saves need the host path). | `src/frontend/lib/paths.ts:69-71` |
| [`isUnwatched`](lib/perf/requestHeaders.ts.md#interface-isUnwatched) | constant | ×2 | ×2 | A preview (the only app served under a base path) or a browser an agent drives. | `src/frontend/lib/perf/requestHeaders.ts:15` |
| [`listAllChats`](lib/client/api/chat.ts.md#interface-listAllChats) | function | ×2 | ×2 | Every chat of the login, newest first. | `src/frontend/lib/client/api/chat.ts:102-105` |
| [`listAllChats`](lib/client/api/chat.ts.md#interface-listAllChats) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:11` |
| [`loadCanvasSnapshot`](lib/client/api/canvases.ts.md#interface-loadCanvasSnapshot) | function | ×2 | ×2 | Canvas snapshots carry their durable mutation revision for gapless stream resume. | `src/frontend/lib/client/api/canvases.ts:44-48` |
| [`loadCanvasSnapshot`](lib/client/api/canvases.ts.md#interface-loadCanvasSnapshot) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:11` |
| [`loadTexProject`](lib/client/api/latex.ts.md#interface-loadTexProject) | function | ×2 | ×2 | The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates. | `src/frontend/lib/client/api/latex.ts:14-16` |
| [`loadTexProject`](lib/client/api/latex.ts.md#interface-loadTexProject) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:11` |
| [`markZettelkastenNoteRead`](lib/client/api/zettelkasten.ts.md#interface-markZettelkastenNoteRead) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/zettelkasten.ts:19-21` |
| [`markZettelkastenNoteRead`](lib/client/api/zettelkasten.ts.md#interface-markZettelkastenNoteRead) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:11` |
| [`nestedCallDepths`](lib/domain/threads.ts.md#interface-nestedCallDepths) | function | ×2 | ×2 | Each nested call's depth below the row's own call: 0 for a call the row's tool made itself. | `src/frontend/lib/domain/threads.ts:536-540` |
| [`nestedCallState`](lib/domain/threads.ts.md#interface-nestedCallState) | function | ×2 | ×2 | How a nested call ended: no result means it never finished (contract codemode-calls). | `src/frontend/lib/domain/threads.ts:530-533` |
| [`newestWidgets`](lib/domain/threads.ts.md#interface-newestWidgets) | function | ×2 | ×2 | The newest version of every widget, by id. | `src/frontend/lib/domain/threads.ts:451-454` |
| [`observeFactoryChanges`](lib/client/streams/factoryChanges.ts.md#interface-observeFactoryChanges) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/factoryChanges.ts | `src/frontend/lib/client/index.ts:16` |
| [`observeFactoryChanges`](lib/client/streams/factoryChanges.ts.md#interface-observeFactoryChanges) | function | ×2 | ×2 | Run `listener` after factory change notices and after each reopen following a drop, one run at a time. Returns the… | `src/frontend/lib/client/streams/factoryChanges.ts:88-101` |
| [`offsetToCamera`](lib/domain/viewport.ts.md#interface-offsetToCamera) | function | ×2 | ×3 | Inverse of `cameraToOffset` at a given scale. | `src/frontend/lib/domain/viewport.ts:25-31` |
| [`owedLeads`](lib/workbenchLead.ts.md#interface-owedLeads) | constant | ×2 | ×5 |  | `src/frontend/lib/workbenchLead.ts:20` |
| [`pacedRuns`](lib/client/streams/pacedRuns.ts.md#interface-pacedRuns) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/pacedRuns.ts | `src/frontend/lib/client/index.ts:18` |
| [`pacedRuns`](lib/client/streams/pacedRuns.ts.md#interface-pacedRuns) | function | ×2 | ×2 | `run` paced by `restMs`, the least time between the end of a run and the next one, asked anew for each wait. | `src/frontend/lib/client/streams/pacedRuns.ts:16-52` |
| [`parseFiles`](lib/client/api/uploads.ts.md#interface-parseFiles) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/uploads.ts:97-101` |
| [`parseFiles`](lib/client/api/uploads.ts.md#interface-parseFiles) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:11` |
| [`parsePatch`](lib/diff.ts.md#interface-parsePatch) | function | ×2 | ×2 | Display lines of a unified patch with line numbers, every file's lines in order, file headers dropped. | `src/frontend/lib/diff.ts:70-72` |
| [`penPressure`](lib/drawing.ts.md#interface-penPressure) | function | ×2 | ×2 | Pen pressure of a pointer event, with a mid value for mice and pens that report none. | `src/frontend/lib/drawing.ts:99-101` |
| [`piCatalogResource`](lib/client/state/resources.ts.md#interface-piCatalogResource) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`piCatalogResource`](lib/client/state/resources.ts.md#interface-piCatalogResource) | constant | ×2 | ×2 | Models the Pi gateway serves, with each one's context window and thinking ladder. | `src/frontend/lib/client/state/resources.ts:79` |
| [`piCustomText`](lib/domain/threads.ts.md#interface-piCustomText) | function | ×2 | ×2 | The text of a Pi custom message's `content`: a string, or the text blocks of a block list. | `src/frontend/lib/domain/threads.ts:553-557` |
| [`plotTitleOf`](lib/domain/threads.ts.md#interface-plotTitleOf) | function | ×2 | ×2 | The name of the plot a part's content shows, null for any other content; the figure is read apart (`fetchThreadPlot`). | `src/frontend/lib/domain/threads.ts:394-396` |
| [`pointInPolygon`](lib/drawing.ts.md#interface-pointInPolygon) | function | ×2 | ×3 | Ray-casting point-in-polygon test, used by the lasso selection tools. | `src/frontend/lib/drawing.ts:19-27` |
| [`polylineMidpoint`](lib/domain/edgeRouting.ts.md#interface-polylineMidpoint) | function | ×2 | ×2 | The point halfway along a polyline. | `src/frontend/lib/domain/edgeRouting.ts:302-314` |
| [`poolMessageOf`](lib/domain/threads.ts.md#interface-poolMessageOf) | function | ×2 | ×2 | A message of another agent as people read it: who sent it, and its Markdown without the heading of ids; null for any… | `src/frontend/lib/domain/threads.ts:498-510` |
| [`postSideQuestion`](lib/client/api/threads.ts.md#interface-postSideQuestion) | function | ×2 | ×2 | A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. | `src/frontend/lib/client/api/threads.ts:275-278` |
| [`postSideQuestion`](lib/client/api/threads.ts.md#interface-postSideQuestion) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`projectLead`](lib/workbenchLead.ts.md#interface-projectLead) | function | ×2 | ×2 | The line that names a LaTeX project to a new session in `cwd`: its folder (relative to `cwd` when inside it, else… | `src/frontend/lib/workbenchLead.ts:28-31` |
| [`readThreadWorkspaceDiff`](lib/client/api/threadWorkspace.ts.md#interface-readThreadWorkspaceDiff) | function | ×2 | ×2 | The workspace's code, uncommitted changes included, against where its branch left the target; shaped like a factory… | `src/frontend/lib/client/api/threadWorkspace.ts:59-61` |
| [`readThreadWorkspaceDiff`](lib/client/api/threadWorkspace.ts.md#interface-readThreadWorkspaceDiff) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:11` |
| [`readUnsavedEdit`](lib/storage.ts.md#interface-readUnsavedEdit) | function | ×2 | ×4 |  | `src/frontend/lib/storage.ts:69-72` |
| [`refreshProviderUsage`](lib/client/state/resources.ts.md#interface-refreshProviderUsage) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`refreshProviderUsage`](lib/client/state/resources.ts.md#interface-refreshProviderUsage) | function | ×2 | ×3 | Read usage past the server's cache into `providerUsageResource`. | `src/frontend/lib/client/state/resources.ts:120-122` |
| [`refreshRootTree`](lib/client/state/resources.ts.md#interface-refreshRootTree) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`refreshRootTree`](lib/client/state/resources.ts.md#interface-refreshRootTree) | function | ×2 | ×3 | Read the file mount tree again, after this device mounted, unmounted or changed files on disk. | `src/frontend/lib/client/state/resources.ts:198-200` |
| [`removeStorage`](lib/storage.ts.md#interface-removeStorage) | function | ×2 | ×2 | `localStorage.removeItem(key)`, silently skipped when storage is unavailable. | `src/frontend/lib/storage.ts:27-33` |
| [`renderPageToPng`](lib/canvasExport.ts.md#interface-renderPageToPng) | function | ×2 | ×2 | Page region as PNG bytes on white. Embeds are fetched images plus already-decoded canvas images. | `src/frontend/lib/canvasExport.ts:179-193` |
| [`reportWidgetError`](lib/client/api/threads.ts.md#interface-reportWidgetError) | function | ×2 | ×2 | Hand a script error of a shown widget to the thread's agent, with the next message. | `src/frontend/lib/client/api/threads.ts:337-340` |
| [`reportWidgetError`](lib/client/api/threads.ts.md#interface-reportWidgetError) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`resolveLocalFileHref`](lib/fileLinks.ts.md#interface-resolveLocalFileHref) | function | ×2 | ×2 | Absolute path a markdown link or inline code names, null for anything else (URLs, anchors, API paths). | `src/frontend/lib/fileLinks.ts:21-36` |
| [`resourceFamily`](lib/client/state/resource.ts.md#interface-resourceFamily) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:27` |
| [`resourceFamily`](lib/client/state/resource.ts.md#interface-resourceFamily) | function | ×2 | ×2 | One resource per key, created on first use with `options`, e.g. the reasoning levels of each model. | `src/frontend/lib/client/state/resource.ts:193-207` |
| [`retryImport`](lib/retryImport.ts.md#interface-retryImport) | function | ×2 | ×2 | `load()`, called again with backoff when it rejects, up to `ATTEMPTS` times. Rejects with the last error. | `src/frontend/lib/retryImport.ts:8-17` |
| [`retryThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-retryThreadWorkspace) | function | ×2 | ×2 | Merge the workspace again after a failed merge, checks included. | `src/frontend/lib/client/api/threadWorkspace.ts:34-36` |
| [`retryThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-retryThreadWorkspace) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:11` |
| [`revalidateMounts`](lib/client/state/resources.ts.md#interface-revalidateMounts) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`revalidateMounts`](lib/client/state/resources.ts.md#interface-revalidateMounts) | function | ×2 | ×2 | Read every loaded mount tree and every mount's loaded worktrees again, which change without a change event. | `src/frontend/lib/client/state/resources.ts:224-226` |
| [`runThreadCommand`](lib/client/api/threads.ts.md#interface-runThreadCommand) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:206-208` |
| [`runThreadCommand`](lib/client/api/threads.ts.md#interface-runThreadCommand) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`sandboxAssetUrl`](lib/client/urls.ts.md#interface-sandboxAssetUrl) | re-export | ×2 | ×3 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:6` |
| [`sandboxAssetUrl`](lib/client/urls.ts.md#interface-sandboxAssetUrl) | function | ×2 | ×3 |  | `src/frontend/lib/client/urls.ts:72-74` |
| [`saveChat`](lib/client/api/projects.ts.md#interface-saveChat) | function | ×2 | ×2 | Save a chat to `historyFile`: through its project's tab when it belongs to `projectSlug`, as a plain history otherwise.… | `src/frontend/lib/client/api/projects.ts:82-90` |
| [`saveChat`](lib/client/api/projects.ts.md#interface-saveChat) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:11` |
| [`saveOverBase`](lib/chatTurn.ts.md#interface-saveOverBase) | function | ×2 | ×2 | Save `messages`, which this client made from `base`. Resolves to what the file holds now, the next save's base. | `src/frontend/lib/chatTurn.ts:232-249` |
| [`searchChats`](lib/client/api/chat.ts.md#interface-searchChats) | function | ×2 | ×2 | Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats. | `src/frontend/lib/client/api/chat.ts:108-111` |
| [`searchChats`](lib/client/api/chat.ts.md#interface-searchChats) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:11` |
| [`searchSessionThreads`](lib/client/state/sessionRows.ts.md#interface-searchSessionThreads) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`searchSessionThreads`](lib/client/state/sessionRows.ts.md#interface-searchSessionThreads) | function | ×2 | ×2 | Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it. | `src/frontend/lib/client/state/sessionRows.ts:437-440` |
| [`sessionKey`](lib/paths.ts.md#interface-sessionKey) | function | ×2 | ×2 | The `sessionStorage` key of `name` for this app's data. | `src/frontend/lib/paths.ts:43-46` |
| [`sessionRowList`](lib/client/state/sessionRows.ts.md#interface-sessionRowList) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`sessionRowList`](lib/client/state/sessionRows.ts.md#interface-sessionRowList) | function | ×2 | ×2 | The rows of `filter`, newest first. | `src/frontend/lib/client/state/sessionRows.ts:256-270` |
| [`sessionStatus`](lib/client/state/sessionRows.ts.md#interface-sessionStatus) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`sessionStatus`](lib/client/state/sessionRows.ts.md#interface-sessionStatus) | function | ×2 | ×3 | The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change. | `src/frontend/lib/client/state/sessionRows.ts:121-132` |
| [`shellRunOf`](lib/domain/threads.ts.md#interface-shellRunOf) | function | ×2 | ×2 | The run a `shell` part's content holds; null for content without a command. | `src/frontend/lib/domain/threads.ts:376-386` |
| [`shownFiles`](lib/domain/threads.ts.md#interface-shownFiles) | function | ×2 | ×2 | The files the agent showed, each with its newest title. | `src/frontend/lib/domain/threads.ts:457-460` |
| [`splitAnswer`](lib/answerSegments.ts.md#interface-splitAnswer) | function | ×2 | ×2 | The answer's segments, never empty ones; reasoning blocks with nothing between them are one segment. | `src/frontend/lib/answerSegments.ts:28-57` |
| [`startPageRecording`](lib/perf/index.ts.md#interface-startPageRecording) | function | ×2 | ×2 | Turn recording on for this page load, which starts `app_load`; a repeated call and the prerender change nothing. | `src/frontend/lib/perf/index.ts:23-31` |
| [`startsWithConversation`](lib/chatTurn.ts.md#interface-startsWithConversation) | function | ×2 | ×3 | Whether `messages` begins with the turns of `start`, by role and content. | `src/frontend/lib/chatTurn.ts:205-207` |
| [`storeUnsavedEdit`](lib/storage.ts.md#interface-storeUnsavedEdit) | function | ×2 | ×4 | Keep `edit` as the unsaved one of `path`, null forgets it. | `src/frontend/lib/storage.ts:75-77` |
| [`subagentThreadsResource`](lib/client/state/threadWorkspace.ts.md#interface-subagentThreadsResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:33` |
| [`subagentThreadsResource`](lib/client/state/threadWorkspace.ts.md#interface-subagentThreadsResource) | constant | ×2 | ×3 | The ids of the threads whose subagents still work. | `src/frontend/lib/client/state/threadWorkspace.ts:30-33` |
| [`subscribeFactoryReads`](lib/client/state/factoryReads.ts.md#interface-subscribeFactoryReads) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:23` |
| [`subscribeFactoryReads`](lib/client/state/factoryReads.ts.md#interface-subscribeFactoryReads) | function | ×2 | ×3 | Run `listener` when the value or failure of any factory read changed. | `src/frontend/lib/client/state/factoryReads.ts:227-230` |
| [`subscribeToCanvasMutationBatches`](lib/client/streams/canvas.ts.md#interface-subscribeToCanvasMutationBatches) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/canvas.ts | `src/frontend/lib/client/index.ts:13` |
| [`subscribeToCanvasMutationBatches`](lib/client/streams/canvas.ts.md#interface-subscribeToCanvasMutationBatches) | function | ×2 | ×2 | Subscribe to one canvas's gapless batch feed after `sinceRevision` (the snapshot's revision). `onConnectionState`… | `src/frontend/lib/client/streams/canvas.ts:120-149` |
| [`switchColors`](lib/themeTransition.ts.md#interface-switchColors) | function | ×2 | ×2 | Apply a color change through the theme bloom: the new palette reveals from the viewport center. | `src/frontend/lib/themeTransition.ts:29-35` |
| [`takeHostHandoff`](lib/hostHandoff.ts.md#interface-takeHostHandoff) | function | ×2 | ×2 | Read the hand-over and remove it from the address, so a reload does not repeat it. | `src/frontend/lib/hostHandoff.ts:27-31` |
| [`threadAgentName`](lib/domain/threads.ts.md#interface-threadAgentName) | function | ×2 | ×2 | The agent a thread's header names: its agent's stored name, else `Coding`; null where neither is true (a role or an… | `src/frontend/lib/domain/threads.ts:115-118` |
| [`threadWidgetPageUrl`](lib/client/urls.ts.md#interface-threadWidgetPageUrl) | re-export | ×2 | ×2 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:6` |
| [`threadWidgetPageUrl`](lib/client/urls.ts.md#interface-threadWidgetPageUrl) | function | ×2 | ×2 | A widget of a thread as a page of its own, in a sandbox without access to the app. | `src/frontend/lib/client/urls.ts:58-60` |
| [`unmergedThreadsResource`](lib/client/state/threadWorkspace.ts.md#interface-unmergedThreadsResource) | re-export | ×2 | ×4 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:33` |
| [`unmergedThreadsResource`](lib/client/state/threadWorkspace.ts.md#interface-unmergedThreadsResource) | constant | ×2 | ×4 | The ids of the threads whose workspace holds work not merged yet, also once its worktree was released. | `src/frontend/lib/client/state/threadWorkspace.ts:24-27` |
| [`uploadFactoryImage`](lib/client/api/factory.ts.md#interface-uploadFactoryImage) | function | ×2 | ×2 | Store an image for a task's request or message on the host, resolves to its absolute path. | `src/frontend/lib/client/api/factory.ts:58-63` |
| [`uploadFactoryImage`](lib/client/api/factory.ts.md#interface-uploadFactoryImage) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:11` |
| [`useUserSettingsReady`](lib/settings/userSettings.ts.md#interface-useUserSettingsReady) | function | ×2 | ×2 | A value is known, from this browser's cache or the server; false only on a browser's first visit until the load answers. | `src/frontend/lib/settings/userSettings.ts:228-230` |
| [`widgetErrorOf`](lib/domain/threads.ts.md#interface-widgetErrorOf) | function | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:429-433` |
| [`widgetOf`](lib/domain/threads.ts.md#interface-widgetOf) | function | ×2 | ×3 | The widget version a part's content holds, null for any other content. | `src/frontend/lib/domain/threads.ts:443-448` |
| [`withLead`](lib/workbenchLead.ts.md#interface-withLead) | function | ×2 | ×2 | `text` led by `lead` and a blank line, unless there is no lead or `text` calls a command (`/name`) or a skill… | `src/frontend/lib/workbenchLead.ts:67-70` |
| [`writeArchitectureSource`](lib/client/api/architecture.ts.md#interface-writeArchitectureSource) | function | ×2 | ×2 | Replaces `path` with `content`; rejected unless the model then parses without errors. | `src/frontend/lib/client/api/architecture.ts:33-36` |
| [`writeArchitectureSource`](lib/client/api/architecture.ts.md#interface-writeArchitectureSource) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:11` |
| [`zettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenNote) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/zettelkasten.ts:15-17` |
| [`zettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenNote) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:11` |
| [`ACCENTS`](lib/theme/customTheme.ts.md#interface-ACCENTS) | constant | ×1 | ×1 |  | `src/frontend/lib/theme/customTheme.ts:27-31` |
| [`AgentRow`](lib/factory-answers/answers.ts.md#interface-AgentRow) | interface | ×1 | ×5 | One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it. | `src/frontend/lib/factory-answers/answers.ts:1270-1286` |
| [`ArchitectureTreeEntry`](lib/domain/architecture.ts.md#interface-ArchitectureTreeEntry) | interface | ×1 | ×3 | How a source file is listed, from what it declares: a system declares one top-level element (`backend/backend.c4`), a… | `src/frontend/lib/domain/architecture.ts:76-82` |
| [`AttachmentKind`](lib/domain/canvasDocument.ts.md#interface-AttachmentKind) | type | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:62` |
| [`BRAINSTORM_DIFF_TYPE`](lib/domain/brainstorm.ts.md#interface-BRAINSTORM_DIFF_TYPE) | constant | ×1 | ×1 | The Pi custom message type of the diff the supervisor received at a turn. | `src/frontend/lib/domain/brainstorm.ts:99` |
| [`BrainstormPlan`](lib/domain/brainstorm.ts.md#interface-BrainstormPlan) | type | ×1 | ×4 |  | `src/frontend/lib/domain/brainstorm.ts:60` |
| [`BrainstormQuestion`](lib/domain/brainstorm.ts.md#interface-BrainstormQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:58` |
| [`BranchChild`](lib/domain/histories.ts.md#interface-BranchChild) | type | ×1 | ×1 |  | `src/frontend/lib/domain/histories.ts:13` |
| [`BrowserConnection`](lib/client/streams/threadBrowser.ts.md#interface-BrowserConnection) | re-export | ×1 | ×3 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:20` |
| [`BrowserConnection`](lib/client/streams/threadBrowser.ts.md#interface-BrowserConnection) | interface | ×1 | ×3 |  | `src/frontend/lib/client/streams/threadBrowser.ts:68-72` |
| [`BrowserFrame`](lib/client/streams/threadBrowser.ts.md#interface-BrowserFrame) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:20` |
| [`BrowserFrame`](lib/client/streams/threadBrowser.ts.md#interface-BrowserFrame) | interface | ×1 | ×1 | One screencast frame: a base64 JPEG of the page at its device size in CSS pixels. | `src/frontend/lib/client/streams/threadBrowser.ts:34-39` |
| [`BrowserInput`](lib/client/streams/threadBrowser.ts.md#interface-BrowserInput) | re-export | ×1 | ×2 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:20` |
| [`BrowserInput`](lib/client/streams/threadBrowser.ts.md#interface-BrowserInput) | type | ×1 | ×2 | Owner input in page coordinates, the shapes agent-browser's stream takes. | `src/frontend/lib/client/streams/threadBrowser.ts:58-63` |
| [`BrowserPageCopy`](lib/client/streams/threadBrowser.ts.md#interface-BrowserPageCopy) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:20` |
| [`BrowserPageCopy`](lib/client/streams/threadBrowser.ts.md#interface-BrowserPageCopy) | interface | ×1 | ×1 | The shown page's address and `sessionStorage`: what a copy of it in another browser starts from. | `src/frontend/lib/client/streams/threadBrowser.ts:50-53` |
| [`CANVAS_ASPECT`](lib/domain/canvasDocument.ts.md#interface-CANVAS_ASPECT) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:11` |
| [`CODEMODE_TOOL`](lib/domain/threads.ts.md#interface-CODEMODE_TOOL) | constant | ×1 | ×2 | The tool of Pi's codemode: its call runs a JavaScript script (`{ code }`) whose calls are the call's nested calls. | `src/frontend/lib/domain/threads.ts:519` |
| [`COLLECTION_KIND`](lib/domain/canvasDocument.ts.md#interface-COLLECTION_KIND) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:103-108` |
| [`CONTEXT_PART_KINDS`](lib/factory-answers/answers.ts.md#interface-CONTEXT_PART_KINDS) | constant | ×1 | ×1 | Every kind of part in an agent's first context. | `src/frontend/lib/factory-answers/answers.ts:896` |
| [`CORNER_RADIUS`](lib/domain/edgeRouting.ts.md#interface-CORNER_RADIUS) | constant | ×1 | ×1 | Orthogonal connector, like a flowchart: leave each card perpendicular to its side. Facing sides give a Z whose middle… | `src/frontend/lib/domain/edgeRouting.ts:329` |
| [`CanvasAcceptedBatch`](lib/domain/canvasDocument.ts.md#interface-CanvasAcceptedBatch) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:119-123` |
| [`CanvasEmbedRect`](lib/canvasExport.ts.md#interface-CanvasEmbedRect) | interface | ×1 | ×1 | A rendered PDF page already lives in a same-origin canvas. Reuse that decoded bitmap for whiteboard screenshots instead… | `src/frontend/lib/canvasExport.ts:88-94` |
| [`Capability`](lib/domain/threads.ts.md#interface-Capability) | re-export | ×1 | ×3 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`ChatHistoryEntry`](lib/chatTurn.ts.md#interface-ChatHistoryEntry) | type | ×1 | ×1 |  | `src/frontend/lib/chatTurn.ts:22` |
| [`ChatSearchHit`](lib/client/api/chat.ts.md#interface-ChatSearchHit) | type | ×1 | ×1 | A chat holding the query, with its matches (capped per chat by the backend). | `src/frontend/lib/client/api/chat.ts:99` |
| [`ChatSearchHit`](lib/client/api/chat.ts.md#interface-ChatSearchHit) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:11` |
| [`ChatSearchMatch`](lib/client/api/chat.ts.md#interface-ChatSearchMatch) | type | ×1 | ×1 | One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text. | `src/frontend/lib/client/api/chat.ts:96` |
| [`ChatSearchMatch`](lib/client/api/chat.ts.md#interface-ChatSearchMatch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:11` |
| [`ContextBreakdown`](lib/domain/threads.ts.md#interface-ContextBreakdown) | re-export | ×1 | ×5 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`ContextPartKind`](lib/factory-answers/answers.ts.md#interface-ContextPartKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:897` |
| [`ContextUsage`](lib/domain/threads.ts.md#interface-ContextUsage) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`ContextUsage`](lib/domain/threads.ts.md#interface-ContextUsage) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:54` |
| [`CustomTheme`](lib/theme/customTheme.ts.md#interface-CustomTheme) | type | ×1 | ×9 |  | `src/frontend/lib/theme/customTheme.ts:11` |
| [`DEFAULT_THEME`](lib/theme/customTheme.ts.md#interface-DEFAULT_THEME) | constant | ×1 | ×1 | The app's own look, as the values the controls start from. | `src/frontend/lib/theme/customTheme.ts:22` |
| [`DIFF_RECORDS`](lib/domain/brainstorm.ts.md#interface-DIFF_RECORDS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:104` |
| [`DecidedEntry`](lib/domain/decisions.ts.md#interface-DecidedEntry) | type | ×1 | ×6 | A decision taken without the owner; `id` is `recorded:&lt;uuid>` or `factory:&lt;key>`. | `src/frontend/lib/domain/decisions.ts:18` |
| [`Dialog`](lib/client/state/threadTypes.ts.md#interface-Dialog) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadTypes.ts | `src/frontend/lib/client/index.ts:31` |
| [`Dialog`](lib/client/state/threadTypes.ts.md#interface-Dialog) | type | ×1 | ×1 | An open request for the user's answer: an extension dialog (select, confirm, input). | `src/frontend/lib/client/state/threadTypes.ts:15` |
| [`DialogRequest`](lib/domain/threads.ts.md#interface-DialogRequest) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:55` |
| [`Direction`](lib/findInPage.ts.md#interface-Direction) | type | ×1 | ×1 |  | `src/frontend/lib/findInPage.ts:97` |
| [`DirectoryListing`](lib/domain/files.ts.md#interface-DirectoryListing) | type | ×1 | ×1 | Subdirectories of `path` on the backend host; `parent` is null at the filesystem root. | `src/frontend/lib/domain/files.ts:45` |
| [`EDITABLE_FIELDS`](lib/domain/brainstorm.ts.md#interface-EDITABLE_FIELDS) | constant | ×1 | ×3 | The one table of what a card edits: its title field and its text fields. | `src/frontend/lib/domain/brainstorm.ts:113-126` |
| [`ErrorLog`](lib/factory-answers/answers.ts.md#interface-ErrorLog) | type | ×1 | ×3 | Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider`… | `src/frontend/lib/factory-answers/answers.ts:966-971` |
| [`Explanation`](lib/client/api/findings.ts.md#interface-Explanation) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:13` |
| [`Explanation`](lib/client/api/findings.ts.md#interface-Explanation) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:11` |
| [`FACTORY_REPO`](lib/domain/factory.ts.md#interface-FACTORY_REPO) | constant | ×1 | ×2 | The factory's own repository: `release.status` and `release.promote` compare and promote its master. | `src/frontend/lib/domain/factory.ts:30` |
| [`FACTORY_TIERS`](lib/domain/factory.ts.md#interface-FACTORY_TIERS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:55` |
| [`FactoryConfig`](lib/domain/factory.ts.md#interface-FactoryConfig) | interface | ×1 | ×2 | `config.get`: whether the repo has a `factory.yaml`. | `src/frontend/lib/domain/factory.ts:80-82` |
| [`FactoryInsights`](lib/domain/factoryAnswers.ts.md#interface-FactoryInsights) | type | ×1 | ×5 | The `insights` answer; `standstills` is absent in the answer of a release before it, which the published type does not… | `src/frontend/lib/domain/factoryAnswers.ts:27` |
| [`FactoryModelList`](lib/domain/factory.ts.md#interface-FactoryModelList) | interface | ×1 | ×2 | `models.get` and `models.set`: the user's factory models (`provider/model` ids), the only ones a task may use. | `src/frontend/lib/domain/factory.ts:44-46` |
| [`FactoryOrchestrator`](lib/domain/factory.ts.md#interface-FactoryOrchestrator) | type | ×1 | ×1 | A wave's orchestrator; `wave` (its wave's id) is its key. | `src/frontend/lib/domain/factory.ts:197` |
| [`FactoryPlanSpecification`](lib/domain/factory.ts.md#interface-FactoryPlanSpecification) | type | ×1 | ×1 | A specification of a plan with what it cost (dollars) and its waves' tags, oldest first. | `src/frontend/lib/domain/factory.ts:223` |
| [`FactoryPlanWave`](lib/domain/factory.ts.md#interface-FactoryPlanWave) | type | ×1 | ×3 | A declared wave of a plan; `cost` in dollars. | `src/frontend/lib/domain/factory.ts:225` |
| [`FactoryPreview`](lib/domain/factory.ts.md#interface-FactoryPreview) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:147` |
| [`FactoryPromotion`](lib/domain/factory.ts.md#interface-FactoryPromotion) | type | ×1 | ×1 | A promotion of the factory's release to its master's head (`release.promote`, `ReleaseStatus.lastPromotion`). | `src/frontend/lib/domain/factory.ts:33` |
| [`FactoryReadAction`](lib/client/state/factoryReads.ts.md#interface-FactoryReadAction) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:23` |
| [`FactoryReadAction`](lib/client/state/factoryReads.ts.md#interface-FactoryReadAction) | type | ×1 | ×1 |  | `src/frontend/lib/client/state/factoryReads.ts:26` |
| [`FactoryReadAnswers`](lib/client/state/factoryReads.ts.md#interface-FactoryReadAnswers) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:23` |
| [`FactoryReadAnswers`](lib/client/state/factoryReads.ts.md#interface-FactoryReadAnswers) | type | ×1 | ×1 | The factory reads views share, by action, with the answer each gives. | `src/frontend/lib/client/state/factoryReads.ts:24` |
| [`FactoryReleaseStatus`](lib/domain/factory.ts.md#interface-FactoryReleaseStatus) | type | ×1 | ×2 | `release.status`: the release the factory runs against its master, what runs, the last promotion. | `src/frontend/lib/domain/factory.ts:35` |
| [`FactoryRepoAdd`](lib/domain/factory.ts.md#interface-FactoryRepoAdd) | interface | ×1 | ×1 | `repos.add`: the repo it registered (the primary checkout of the path given) and every registered one. | `src/frontend/lib/domain/factory.ts:38-41` |
| [`FactoryRepoSettings`](lib/domain/factory.ts.md#interface-FactoryRepoSettings) | interface | ×1 | ×6 | `settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`. | `src/frontend/lib/domain/factory.ts:69-74` |
| [`FactoryResolvedSettings`](lib/domain/factory.ts.md#interface-FactoryResolvedSettings) | type | ×1 | ×2 | A repo's settings over the defaults, with `preview`, which only gigachad reads. | `src/frontend/lib/domain/factory.ts:64` |
| [`FactoryRoles`](lib/domain/factory.ts.md#interface-FactoryRoles) | type | ×1 | ×2 | The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default. | `src/frontend/lib/domain/factory.ts:61` |
| [`FactoryShownState`](lib/domain/factory.ts.md#interface-FactoryShownState) | type | ×1 | ×6 | A task's state as shown: one of the factory's, or `starting` (none yet), `interrupted` or `unknown`. | `src/frontend/lib/domain/factory.ts:87` |
| [`FactoryTaskAction`](lib/domain/factory.ts.md#interface-FactoryTaskAction) | type | ×1 | ×1 | The task actions the core would accept for a task now, as `FactoryTask.actions` lists them. | `src/frontend/lib/domain/factory.ts:27` |
| [`FactoryTaskCommand`](lib/domain/factory.ts.md#interface-FactoryTaskCommand) | type | ×1 | ×3 | Transitions the core takes with the task id alone (`tasks.&lt;command>`). | `src/frontend/lib/domain/factory.ts:139` |
| [`FactoryTaskOverrides`](lib/domain/factory.ts.md#interface-FactoryTaskOverrides) | type | ×1 | ×2 | Settings over the repo's stored ones for one new task. | `src/frontend/lib/domain/factory.ts:126` |
| [`FactoryTaskRemoval`](lib/domain/factory.ts.md#interface-FactoryTaskRemoval) | interface | ×1 | ×1 | `tasks.remove`: the removed id and, under `force`, what work it dropped. | `src/frontend/lib/domain/factory.ts:142-145` |
| [`FactoryTaskStart`](lib/domain/factory.ts.md#interface-FactoryTaskStart) | interface | ×1 | ×3 | The params of `tasks.start`. | `src/frontend/lib/domain/factory.ts:129-136` |
| [`FactoryTaskState`](lib/domain/factory.ts.md#interface-FactoryTaskState) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:84` |
| [`FactoryTierModels`](lib/domain/factory.ts.md#interface-FactoryTierModels) | type | ×1 | ×2 | The model (`provider/model`) of each tier. | `src/frontend/lib/domain/factory.ts:58` |
| [`FactoryTimeline`](lib/domain/factory.ts.md#interface-FactoryTimeline) | interface | ×1 | ×1 | `tasks.timeline`: the entries after `since`, `next` the cursor for the following read. | `src/frontend/lib/domain/factory.ts:171-174` |
| [`FactoryViewRead`](lib/client/state/factoryViews.ts.md#interface-FactoryViewRead) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryViews.ts | `src/frontend/lib/client/index.ts:24` |
| [`FactoryViewRead`](lib/client/state/factoryViews.ts.md#interface-FactoryViewRead) | interface | ×1 | ×1 | One read a view declares in `FACTORY_VIEWS`. | `src/frontend/lib/client/state/factoryViews.ts:25-32` |
| [`FactoryWaveList`](lib/domain/factory.ts.md#interface-FactoryWaveList) | type | ×1 | ×2 | `waves.list`; `brainstorm` is null outside a factory session. | `src/frontend/lib/domain/factory.ts:201` |
| [`FactoryWaveListParts`](lib/domain/factory.ts.md#interface-FactoryWaveListParts) | type | ×1 | ×4 | `waves.list` read with `parts`: only the parts asked for are there. | `src/frontend/lib/domain/factory.ts:207` |
| [`FactoryWaveMessage`](lib/domain/factory.ts.md#interface-FactoryWaveMessage) | interface | ×1 | ×1 | `waves.message {id: &lt;wave id>, text}`: `question` is the orchestrator's open question it answers, null when none was… | `src/frontend/lib/domain/factory.ts:228-231` |
| [`FactoryWaveReview`](lib/domain/factory.ts.md#interface-FactoryWaveReview) | type | ×1 | ×3 | One review of a wave's whole diff; its model is `agent.model`. | `src/frontend/lib/domain/factory.ts:181` |
| [`FactoryWaveStage`](lib/domain/factory.ts.md#interface-FactoryWaveStage) | type | ×1 | ×1 | Where a wave is: a rejected wave is `blocked` with reason `rejected`. | `src/frontend/lib/domain/factory.ts:177` |
| [`FactoryWaveTask`](lib/domain/factory.ts.md#interface-FactoryWaveTask) | type | ×1 | ×1 | One declared task of a wave and, once started, its task (`taskId`) and state (`pending` before the start). | `src/frontend/lib/domain/factory.ts:179` |
| [`FactoryWork`](lib/client/state/sessionRows.ts.md#interface-FactoryWork) | re-export | ×1 | ×7 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`FactoryWork`](lib/client/state/sessionRows.ts.md#interface-FactoryWork) | interface | ×1 | ×7 | What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one. | `src/frontend/lib/client/state/sessionRows.ts:51-54` |
| [`FileKind`](lib/paths.ts.md#interface-FileKind) | type | ×1 | ×1 |  | `src/frontend/lib/paths.ts:50` |
| [`FileMove`](lib/client/state/fileEvents.ts.md#interface-FileMove) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:25` |
| [`FileMove`](lib/client/state/fileEvents.ts.md#interface-FileMove) | interface | ×1 | ×1 | A file that changed its path: `from` and `to` are absolute paths. | `src/frontend/lib/client/state/fileEvents.ts:6-9` |
| [`FindingDetails`](lib/client/api/findings.ts.md#interface-FindingDetails) | type | ×1 | ×3 |  | `src/frontend/lib/client/api/findings.ts:12` |
| [`FindingDetails`](lib/client/api/findings.ts.md#interface-FindingDetails) | re-export | ×1 | ×3 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:11` |
| [`FiveNumbers`](lib/factory-answers/answers.ts.md#interface-FiveNumbers) | type | ×1 | ×1 | Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default). | `src/frontend/lib/factory-answers/answers.ts:875` |
| [`FoldedHit`](lib/findInPage.ts.md#interface-FoldedHit) | interface | ×1 | ×3 | The `ordinal`-th hit in the text of a folded turn. | `src/frontend/lib/findInPage.ts:49-56` |
| [`FoldingColumn`](lib/findInPage.ts.md#interface-FoldingColumn) | interface | ×1 | ×1 | A column of turns, each in an element with its key as `data-turn-key`. | `src/frontend/lib/findInPage.ts:39-46` |
| [`Frequency`](lib/domain/schedules.ts.md#interface-Frequency) | type | ×1 | ×2 |  | `src/frontend/lib/domain/schedules.ts:12` |
| [`GateKind`](lib/factory-answers/answers.ts.md#interface-GateKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:900` |
| [`GateTime`](lib/factory-answers/answers.ts.md#interface-GateTime) | type | ×1 | ×1 | Summed over gate facts; parallel gates overlap, so not part of the partition. `failed`: runs a check failed, not those… | `src/frontend/lib/factory-answers/answers.ts:923` |
| [`GraphNodeKind`](lib/factory-answers/answers.ts.md#interface-GraphNodeKind) | type | ×1 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:650` |
| [`GraphSpan`](lib/factory-answers/answers.ts.md#interface-GraphSpan) | type | ×1 | ×2 | ISO times; `end` null while it runs or does not rest, never earlier than `start`. | `src/frontend/lib/factory-answers/answers.ts:655` |
| [`Hit`](lib/findInPage.ts.md#interface-Hit) | type | ×1 | ×12 |  | `src/frontend/lib/findInPage.ts:58` |
| [`InsightFinding`](lib/factory-answers/answers.ts.md#interface-InsightFinding) | type | ×1 | ×2 | One notable fact of the recent waves in words, with the comparison behind it. `worse`/`better`: against the baseline;… | `src/frontend/lib/factory-answers/answers.ts:1127` |
| [`InsightLane`](lib/factory-answers/answers.ts.md#interface-InsightLane) | type | ×1 | ×6 | One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown. | `src/frontend/lib/factory-answers/answers.ts:982` |
| [`InsightOutlier`](lib/factory-answers/answers.ts.md#interface-InsightOutlier) | type | ×1 | ×4 | An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `&lt;type>:&lt;id>`… | `src/frontend/lib/factory-answers/answers.ts:879` |
| [`InsightSummary`](lib/factory-answers/answers.ts.md#interface-InsightSummary) | type | ×1 | ×3 | What stands out in the waves begun from `from` to the answer's `at`, against those from `baselineFrom` to `from`. | `src/frontend/lib/factory-answers/answers.ts:1131-1146` |
| [`KEEP_EQUAL`](lib/client/state/resources.ts.md#interface-KEEP_EQUAL) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`KEEP_EQUAL`](lib/client/state/resources.ts.md#interface-KEEP_EQUAL) | constant | ×1 | ×1 | For values read again without a known change: an answer equal as JSON keeps the held value, so nothing renders. | `src/frontend/lib/client/state/resources.ts:28` |
| [`KanbanColumnId`](lib/domain/projects.ts.md#interface-KanbanColumnId) | type | ×1 | ×11 |  | `src/frontend/lib/domain/projects.ts:18` |
| [`LEVEL_RANGE`](lib/theme/customTheme.ts.md#interface-LEVEL_RANGE) | constant | ×1 | ×1 | Range of both surface levels. The middle grays between the modes are left out: no text color reads well on them. | `src/frontend/lib/theme/customTheme.ts:19` |
| [`LOCAL_BACKEND_API_BASE`](lib/clientSetup.ts.md#interface-LOCAL_BACKEND_API_BASE) | constant | ×1 | ×1 | SAFETY: next.config.mjs sets it for every build and dev server, vitest.config.ts for the tests | `src/frontend/lib/clientSetup.ts:21` |
| [`LOOPBACK_HOSTNAMES`](lib/clientSetup.ts.md#interface-LOOPBACK_HOSTNAMES) | constant | ×1 | ×1 | Page hostnames on which the browser talks to the local dev backend directly. | `src/frontend/lib/clientSetup.ts:19` |
| [`LatexBuild`](lib/domain/latex.ts.md#interface-LatexBuild) | type | ×1 | ×1 | `pdf_path`: the newest PDF on disk, from an earlier build when this one failed, null when none exists. | `src/frontend/lib/domain/latex.ts:15` |
| [`LatexPrimitive`](lib/domain/latex.ts.md#interface-LatexPrimitive) | type | ×1 | ×4 | One slide primitive of a template set: `id` is `&lt;group>/&lt;name>`, `group_label` the group's heading, `summary` a… | `src/frontend/lib/domain/latex.ts:42` |
| [`LatexTemplates`](lib/domain/latex.ts.md#interface-LatexTemplates) | type | ×1 | ×2 | The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty. | `src/frontend/lib/domain/latex.ts:45` |
| [`LegacySessionItems`](lib/client/api/threads.ts.md#interface-LegacySessionItems) | interface | ×1 | ×2 |  | `src/frontend/lib/client/api/threads.ts:112-116` |
| [`LegacySessionItems`](lib/client/api/threads.ts.md#interface-LegacySessionItems) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`LiveNotice`](lib/client/state/liveThread.ts.md#interface-LiveNotice) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:26` |
| [`LiveNotice`](lib/client/state/liveThread.ts.md#interface-LiveNotice) | interface | ×1 | ×1 | A notice shown live, as a toast: from the harness or a tool server. | `src/frontend/lib/client/state/liveThread.ts:58-63` |
| [`LiveThread`](lib/client/state/liveThread.ts.md#interface-LiveThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:26` |
| [`LiveThread`](lib/client/state/liveThread.ts.md#interface-LiveThread) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/liveThread.ts:78-88` |
| [`MAX_HITS`](lib/findInPage.ts.md#interface-MAX_HITS) | constant | ×1 | ×2 | More hits than anyone steps through; a one-letter query on a long page stays fast. | `src/frontend/lib/findInPage.ts:10` |
| [`MEMORY_MCP_PREFIX`](lib/domain/memoryTool.ts.md#interface-MEMORY_MCP_PREFIX) | constant | ×1 | ×1 | How Pi names the memory MCP server's tools: `mcp__&lt;server>__&lt;tool>`. | `src/frontend/lib/domain/memoryTool.ts:10` |
| [`MODAL`](lib/findInPage.ts.md#interface-MODAL) | constant | ×1 | ×1 |  | `src/frontend/lib/findInPage.ts:76` |
| [`MONTH_DAYS`](lib/domain/schedules.ts.md#interface-MONTH_DAYS) | constant | ×1 | ×1 | The days every month has: cron skips the months without a 29th, 30th or 31st. | `src/frontend/lib/domain/schedules.ts:39` |
| [`Machine`](lib/client/api/system.ts.md#interface-Machine) | type | ×1 | ×12 |  | `src/frontend/lib/client/api/system.ts:121` |
| [`Machine`](lib/client/api/system.ts.md#interface-Machine) | re-export | ×1 | ×12 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`MaybeKnown`](lib/domain/factory.ts.md#interface-MaybeKnown) | type | ×1 | ×1 | A cost, time or token count as the factory answers it: null or absent while unknown. | `src/frontend/lib/domain/factory.ts:254` |
| [`MemoryOpLine`](lib/domain/memoryTool.ts.md#interface-MemoryOpLine) | interface | ×1 | ×1 | One op of an `apply_memory_ops` call: `marker` (`+`, `~`, `−`, `write_doc`, `describe`), `ref` the id or path it names. | `src/frontend/lib/domain/memoryTool.ts:15-19` |
| [`Model`](lib/domain/threads.ts.md#interface-Model) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:59` |
| [`MouseButton`](lib/client/streams/threadBrowser.ts.md#interface-MouseButton) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:20` |
| [`MouseButton`](lib/client/streams/threadBrowser.ts.md#interface-MouseButton) | type | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:55` |
| [`NestedToolCall`](lib/domain/threads.ts.md#interface-NestedToolCall) | re-export | ×1 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`NoticeAction`](lib/domain/threads.ts.md#interface-NoticeAction) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`NoticeAction`](lib/domain/threads.ts.md#interface-NoticeAction) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:45` |
| [`OWN_WHEEL_ATTRIBUTE`](lib/platform/desktop.ts.md#interface-OWN_WHEEL_ATTRIBUTE) | constant | ×1 | ×2 | Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the app's zoom alone. Set by… | `src/frontend/lib/platform/desktop.ts:54` |
| [`OpenedWorkbenchChat`](lib/client/api/workbench.ts.md#interface-OpenedWorkbenchChat) | interface | ×1 | ×6 | An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute… | `src/frontend/lib/client/api/workbench.ts:65-72` |
| [`OpenedWorkbenchChat`](lib/client/api/workbench.ts.md#interface-OpenedWorkbenchChat) | re-export | ×1 | ×6 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:11` |
| [`OrchestrationOverhead`](lib/factory-answers/answers.ts.md#interface-OrchestrationOverhead) | type | ×1 | ×2 | Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to… | `src/frontend/lib/factory-answers/answers.ts:941-944` |
| [`Overrule`](lib/domain/decisions.ts.md#interface-Overrule) | type | ×1 | ×2 |  | `src/frontend/lib/domain/decisions.ts:15` |
| [`PASTEL_CHROMA`](lib/theme/customTheme.ts.md#interface-PASTEL_CHROMA) | constant | ×1 | ×4 | Accent strength a hue starts with when there was no accent. | `src/frontend/lib/theme/customTheme.ts:25` |
| [`PI_LITELLM_ID`](lib/models.ts.md#interface-PI_LITELLM_ID) | constant | ×1 | ×1 | Stored selector prefix of Pi gateway models, kept from before Pi: `litellm_proxy/&lt;pi-provider>/&lt;id>`. | `src/frontend/lib/models.ts:8` |
| [`PI_MODEL_SOURCE`](lib/models.ts.md#interface-PI_MODEL_SOURCE) | constant | ×1 | ×1 | `source` of the catalog row holding every Pi gateway pick (backend `pi_models.SOURCE`). | `src/frontend/lib/models.ts:10` |
| [`PI_PROVIDER_LABEL`](lib/models.ts.md#interface-PI_PROVIDER_LABEL) | constant | ×1 | ×4 | Label of that row, one selector tab listing `&lt;pi-provider>/&lt;model>` (backend `pi_models.PROVIDER_LABEL`). | `src/frontend/lib/models.ts:12` |
| [`PRESETS`](lib/theme/customTheme.ts.md#interface-PRESETS) | constant | ×1 | ×1 |  | `src/frontend/lib/theme/customTheme.ts:36-45` |
| [`PacedRuns`](lib/client/streams/pacedRuns.ts.md#interface-PacedRuns) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/pacedRuns.ts | `src/frontend/lib/client/index.ts:18` |
| [`PacedRuns`](lib/client/streams/pacedRuns.ts.md#interface-PacedRuns) | interface | ×1 | ×1 | Asks for runs of one function, never two at a time and at least a rest apart. | `src/frontend/lib/client/streams/pacedRuns.ts:8-13` |
| [`PanelSection`](lib/client/api/findings.ts.md#interface-PanelSection) | type | ×1 | ×1 | A collapsed section, filled only when asked for. | `src/frontend/lib/client/api/findings.ts:17` |
| [`PanelSection`](lib/client/api/findings.ts.md#interface-PanelSection) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:11` |
| [`ParallelismInsight`](lib/factory-answers/answers.ts.md#interface-ParallelismInsight) | type | ×1 | ×2 |  | `src/frontend/lib/factory-answers/answers.ts:948` |
| [`PathTreeNode`](lib/pathTree.ts.md#interface-PathTreeNode) | interface | ×1 | ×3 |  | `src/frontend/lib/pathTree.ts:9-16` |
| [`PickerKind`](lib/perf/interactions.ts.md#interface-PickerKind) | re-export | ×1 | ×4 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:18` |
| [`PickerKind`](lib/perf/interactions.ts.md#interface-PickerKind) | type | ×1 | ×4 |  | `src/frontend/lib/perf/interactions.ts:11` |
| [`PluginEntry`](lib/client/api/plugins.ts.md#interface-PluginEntry) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/plugins.ts:6` |
| [`PluginEntry`](lib/client/api/plugins.ts.md#interface-PluginEntry) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/plugins.ts | `src/frontend/lib/client/index.ts:11` |
| [`PreparedWorkbench`](lib/client/api/workbench.ts.md#interface-PreparedWorkbench) | interface | ×1 | ×2 | What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives… | `src/frontend/lib/client/api/workbench.ts:11-13` |
| [`PreparedWorkbench`](lib/client/api/workbench.ts.md#interface-PreparedWorkbench) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:11` |
| [`ProjectData`](lib/domain/projects.ts.md#interface-ProjectData) | type | ×1 | ×7 |  | `src/frontend/lib/domain/projects.ts:22` |
| [`PromptMeta`](lib/domain/types.ts.md#interface-PromptMeta) | type | ×1 | ×4 |  | `src/frontend/lib/domain/types.ts:188` |
| [`ProviderEventKind`](lib/factory-answers/answers.ts.md#interface-ProviderEventKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:902` |
| [`ProviderUsageReport`](lib/domain/types.ts.md#interface-ProviderUsageReport) | type | ×1 | ×4 |  | `src/frontend/lib/domain/types.ts:186` |
| [`RATE_LIMIT_WAIT_REASON`](lib/factory-answers/answers.ts.md#interface-RATE_LIMIT_WAIT_REASON) | constant | ×1 | ×1 | Starts the reason of a `running` task whose coder waits for the provider's rate limit; the time it goes on follows. | `src/frontend/lib/factory-answers/answers.ts:155` |
| [`REVEAL_EVENT`](lib/findInPage.ts.md#interface-REVEAL_EVENT) | constant | ×1 | ×1 | Sent to a scroll container right before `revealHit` moves it for the reader: one that follows its end stops doing so. | `src/frontend/lib/findInPage.ts:13` |
| [`RUNTIME_PARTS`](lib/factory-answers/answers.ts.md#interface-RUNTIME_PARTS) | constant | ×1 | ×1 | A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`. | `src/frontend/lib/factory-answers/answers.ts:920` |
| [`RemoveTurnOptions`](lib/client/api/threads.ts.md#interface-RemoveTurnOptions) | interface | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:220-225` |
| [`RemoveTurnOptions`](lib/client/api/threads.ts.md#interface-RemoveTurnOptions) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`Resource`](lib/client/state/resource.ts.md#interface-Resource) | re-export | ×1 | ×3 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:27` |
| [`Resource`](lib/client/state/resource.ts.md#interface-Resource) | interface | ×1 | ×3 | One backend value shared by every subscriber. | `src/frontend/lib/client/state/resource.ts:7-20` |
| [`ResourceFamily`](lib/client/state/resource.ts.md#interface-ResourceFamily) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:27` |
| [`ResourceFamily`](lib/client/state/resource.ts.md#interface-ResourceFamily) | interface | ×1 | ×2 | One resource per key, created on first use, and the members created so far. | `src/frontend/lib/client/state/resource.ts:186-190` |
| [`RoleContext`](lib/factory-answers/answers.ts.md#interface-RoleContext) | type | ×1 | ×3 | Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no… | `src/frontend/lib/factory-answers/answers.ts:912-917` |
| [`RoleInsight`](lib/factory-answers/answers.ts.md#interface-RoleInsight) | interface | ×1 | ×2 | One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a… | `src/frontend/lib/factory-answers/answers.ts:881-894` |
| [`RoleWaiting`](lib/factory-answers/answers.ts.md#interface-RoleWaiting) | type | ×1 | ×3 | waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first. | `src/frontend/lib/factory-answers/answers.ts:956` |
| [`RouteEnds`](lib/domain/edgeRouting.ts.md#interface-RouteEnds) | interface | ×1 | ×1 | Two cards a route joins. | `src/frontend/lib/domain/edgeRouting.ts:122` |
| [`RouteInput`](lib/domain/edgeRouting.ts.md#interface-RouteInput) | interface | ×1 | ×2 | What to route: every connection around every card, all in one go. | `src/frontend/lib/domain/edgeRouting.ts:50-54` |
| [`RouterName`](lib/domain/edgeRouting.ts.md#interface-RouterName) | type | ×1 | ×2 | "settled" routes whole diagrams, "quick" the few connections a drag moves, which must not wait behind a whole diagram. | `src/frontend/lib/domain/edgeRouting.ts:60` |
| [`RuntimeBreakdown`](lib/factory-answers/answers.ts.md#interface-RuntimeBreakdown) | type | ×1 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:924-930` |
| [`SESSION_WAVE_PARTS`](lib/client/state/factoryViews.ts.md#interface-SESSION_WAVE_PARTS) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryViews.ts | `src/frontend/lib/client/index.ts:24` |
| [`SESSION_WAVE_PARTS`](lib/client/state/factoryViews.ts.md#interface-SESSION_WAVE_PARTS) | constant | ×1 | ×1 | The parts of `waves.list` a session's readers show. | `src/frontend/lib/client/state/factoryViews.ts:20` |
| [`STROKE_OPTIONS`](lib/drawing.ts.md#interface-STROKE_OPTIONS) | constant | ×1 | ×1 |  | `src/frontend/lib/drawing.ts:42-47` |
| [`SandboxOutputRecord`](lib/domain/types.ts.md#interface-SandboxOutputRecord) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:139-144` |
| [`ScheduleDraft`](lib/domain/schedules.ts.md#interface-ScheduleDraft) | interface | ×1 | ×4 | What the form holds; only the fields of its `frequency` count. | `src/frontend/lib/domain/schedules.ts:15-29` |
| [`SearchKind`](lib/perf/interactions.ts.md#interface-SearchKind) | re-export | ×1 | ×1 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:18` |
| [`SearchKind`](lib/perf/interactions.ts.md#interface-SearchKind) | type | ×1 | ×1 |  | `src/frontend/lib/perf/interactions.ts:12` |
| [`SessionFigures`](lib/factory-answers/answers.ts.md#interface-SessionFigures) | interface | ×1 | ×1 | What an agent's session files give, summed over its sessions. | `src/frontend/lib/factory-answers/answers.ts:728-749` |
| [`SessionNode`](lib/client/state/sessionRows.ts.md#interface-SessionNode) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`SessionNode`](lib/client/state/sessionRows.ts.md#interface-SessionNode) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:42-45` |
| [`ShareAccess`](lib/client/api/shareLinks.ts.md#interface-ShareAccess) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:11` |
| [`ShareAccess`](lib/client/api/shareLinks.ts.md#interface-ShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:11` |
| [`ShareTarget`](lib/client/api/shareLinks.ts.md#interface-ShareTarget) | type | ×1 | ×2 | One shareable resource of the owner: a document key or an asset path. | `src/frontend/lib/client/api/shareLinks.ts:14` |
| [`ShareTarget`](lib/client/api/shareLinks.ts.md#interface-ShareTarget) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:11` |
| [`SharedResource`](lib/client/api/shareLinks.ts.md#interface-SharedResource) | type | ×1 | ×1 | What a link opens and how. Only the resource's name is shown, never the owner's key. | `src/frontend/lib/client/api/shareLinks.ts:17` |
| [`SharedResource`](lib/client/api/shareLinks.ts.md#interface-SharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:11` |
| [`ShellRun`](lib/domain/threads.ts.md#interface-ShellRun) | interface | ×1 | ×2 | A `!`/`!!` run as its `shell` UI-only part records it (contract pi-tab-threads, "Shell commands"). | `src/frontend/lib/domain/threads.ts:365-373` |
| [`Side`](lib/domain/edgeRouting.ts.md#interface-Side) | type | ×1 | ×1 |  | `src/frontend/lib/domain/edgeRouting.ts:17` |
| [`SignInQuestion`](lib/client/api/logins.ts.md#interface-SignInQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/logins.ts:10` |
| [`SignInQuestion`](lib/client/api/logins.ts.md#interface-SignInQuestion) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:11` |
| [`SkillSummary`](lib/domain/threads.ts.md#interface-SkillSummary) | type | ×1 | ×1 | A skill of the user's library, called as `$&lt;name>`. | `src/frontend/lib/domain/threads.ts:258` |
| [`SpecificationOutcome`](lib/factory-answers/answers.ts.md#interface-SpecificationOutcome) | type | ×1 | ×7 | A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null… | `src/frontend/lib/factory-answers/answers.ts:974-980` |
| [`StandstillFigure`](lib/factory-answers/answers.ts.md#interface-StandstillFigure) | type | ×1 | ×5 | The standstills of a plan ("" without one) by one cause that began in one week; `ms`: summed. | `src/frontend/lib/factory-answers/answers.ts:1202-1209` |
| [`StandstillInsight`](lib/factory-answers/answers.ts.md#interface-StandstillInsight) | type | ×1 | ×1 | How often and how long waves stood still: stretches of at least 5 minutes in which nothing of a wave ran, nobody was… | `src/frontend/lib/factory-answers/answers.ts:1211-1217` |
| [`StoreItemIdentity`](lib/client/api/library.ts.md#interface-StoreItemIdentity) | type | ×1 | ×2 | What tells an item from every other, installed or not. | `src/frontend/lib/client/api/library.ts:13` |
| [`StoreItemIdentity`](lib/client/api/library.ts.md#interface-StoreItemIdentity) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:11` |
| [`StoreItemKind`](lib/client/api/library.ts.md#interface-StoreItemKind) | type | ×1 | ×2 |  | `src/frontend/lib/client/api/library.ts:11` |
| [`StoreItemKind`](lib/client/api/library.ts.md#interface-StoreItemKind) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:11` |
| [`SummaryWave`](lib/factory-answers/answers.ts.md#interface-SummaryWave) | type | ×1 | ×1 | A wave a finding or the costliest list names; `figure`: its own figure in words. | `src/frontend/lib/factory-answers/answers.ts:1125` |
| [`TEXT_DEFAULT_HEIGHT`](lib/domain/canvasDocument.ts.md#interface-TEXT_DEFAULT_HEIGHT) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:13` |
| [`TEXT_DEFAULT_WIDTH`](lib/domain/canvasDocument.ts.md#interface-TEXT_DEFAULT_WIDTH) | constant | ×1 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:12` |
| [`TaskDefinition`](lib/domain/schedules.ts.md#interface-TaskDefinition) | type | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:8` |
| [`TaskRun`](lib/domain/schedules.ts.md#interface-TaskRun) | type | ×1 | ×2 |  | `src/frontend/lib/domain/schedules.ts:9` |
| [`ThreadBranches`](lib/domain/threads.ts.md#interface-ThreadBranches) | type | ×1 | ×2 | The branches a new thread can start from, `current` preselected. | `src/frontend/lib/domain/threads.ts:97` |
| [`ThreadBrowserSession`](lib/client/streams/threadBrowser.ts.md#interface-ThreadBrowserSession) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:20` |
| [`ThreadBrowserSession`](lib/client/streams/threadBrowser.ts.md#interface-ThreadBrowserSession) | interface | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:84-97` |
| [`ThreadCommand`](lib/domain/threads.ts.md#interface-ThreadCommand) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`ThreadCommand`](lib/domain/threads.ts.md#interface-ThreadCommand) | type | ×1 | ×1 | Narrowed: the schema allows a null `description`, the command menu expects text. | `src/frontend/lib/domain/threads.ts:246` |
| [`ThreadContextFold`](lib/domain/threads.ts.md#interface-ThreadContextFold) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`ThreadContextFold`](lib/domain/threads.ts.md#interface-ThreadContextFold) | type | ×1 | ×1 | A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first. | `src/frontend/lib/domain/threads.ts:185-196` |
| [`ThreadId`](lib/domain/threads.ts.md#interface-ThreadId) | re-export | ×1 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`ThreadListFilter`](lib/client/api/threads.ts.md#interface-ThreadListFilter) | interface | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:18-23` |
| [`ThreadListFilter`](lib/client/api/threads.ts.md#interface-ThreadListFilter) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`ThreadStatus`](lib/domain/threads.ts.md#interface-ThreadStatus) | re-export | ×1 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`ThreadStatus`](lib/domain/threads.ts.md#interface-ThreadStatus) | type | ×1 | ×2 | `waiting`: a dialog or secret request is open. | `src/frontend/lib/domain/threads.ts:126` |
| [`ThreadUsage`](lib/domain/threads.ts.md#interface-ThreadUsage) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`ThreadUsage`](lib/domain/threads.ts.md#interface-ThreadUsage) | type | ×1 | ×1 | The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none. | `src/frontend/lib/domain/threads.ts:86` |
| [`ToolFailures`](lib/factory-answers/answers.ts.md#interface-ToolFailures) | type | ×1 | ×2 | Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures. | `src/frontend/lib/factory-answers/answers.ts:951` |
| [`ToolInputShare`](lib/factory-answers/answers.ts.md#interface-ToolInputShare) | type | ×1 | ×2 | Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first. | `src/frontend/lib/factory-answers/answers.ts:938` |
| [`TurnId`](lib/domain/threads.ts.md#interface-TurnId) | re-export | ×1 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:31` |
| [`TurnId`](lib/domain/threads.ts.md#interface-TurnId) | type | ×1 | ×2 |  | `src/frontend/lib/domain/threads.ts:34` |
| [`UiPart`](lib/domain/threads.ts.md#interface-UiPart) | type | ×1 | ×1 | Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread"). `at` is an… | `src/frontend/lib/domain/threads.ts:228` |
| [`UnsavedEdit`](lib/storage.ts.md#interface-UnsavedEdit) | interface | ×1 | ×1 | An unsaved edit of a file and the stored text it began from. | `src/frontend/lib/storage.ts:64` |
| [`UsageBreakdownView`](lib/domain/usageReport.ts.md#interface-UsageBreakdownView) | type | ×1 | ×1 |  | `src/frontend/lib/domain/usageReport.ts:7` |
| [`UsageGranularity`](lib/domain/usageReport.ts.md#interface-UsageGranularity) | type | ×1 | ×2 |  | `src/frontend/lib/domain/usageReport.ts:5` |
| [`UsageMetricView`](lib/domain/usageReport.ts.md#interface-UsageMetricView) | type | ×1 | ×1 |  | `src/frontend/lib/domain/usageReport.ts:6` |
| [`UsageReport`](lib/domain/usageReport.ts.md#interface-UsageReport) | interface | ×1 | ×5 |  | `src/frontend/lib/domain/usageReport.ts:9-54` |
| [`UsageReset`](lib/client/api/system.ts.md#interface-UsageReset) | type | ×1 | ×3 |  | `src/frontend/lib/client/api/system.ts:20` |
| [`UsageReset`](lib/client/api/system.ts.md#interface-UsageReset) | re-export | ×1 | ×3 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`UsageTimeRange`](lib/domain/usageReport.ts.md#interface-UsageTimeRange) | type | ×1 | ×3 |  | `src/frontend/lib/domain/usageReport.ts:4` |
| [`UserSettings`](lib/settings/userSettings.ts.md#interface-UserSettings) | interface | ×1 | ×1 | Every per-user setting with the value it has for the user. | `src/frontend/lib/settings/userSettings.ts:18-36` |
| [`WaveTable`](lib/factory-answers/answers.ts.md#interface-WaveTable) | interface | ×1 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:836-848` |
| [`WaveTableRow`](lib/factory-answers/answers.ts.md#interface-WaveTableRow) | interface | ×1 | ×5 | One agent of a wave. | `src/frontend/lib/factory-answers/answers.ts:799-819` |
| [`WorkAction`](lib/factory-answers/answers.ts.md#interface-WorkAction) | type | ×1 | ×2 | What the owner may do to the node now through `brainstorm.call`. `edit_links`: only in answers of older releases, no… | `src/frontend/lib/factory-answers/answers.ts:689` |
| [`WorkLink`](lib/factory-answers/answers.ts.md#interface-WorkLink) | type | ×1 | ×1 | `fulfilled`: the dependency no longer holds the node back; for a wave, no longer its next step (its start, then its… | `src/frontend/lib/factory-answers/answers.ts:687` |
| [`WorkState`](lib/factory-answers/answers.ts.md#interface-WorkState) | type | ×1 | ×6 | draft: a plan the owner has not approved. parked: such a plan set aside by the owner. waiting: starts by itself once… | `src/frontend/lib/factory-answers/answers.ts:682` |
| [`WorkspaceJob`](lib/client/state/sessionRows.ts.md#interface-WorkspaceJob) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`WorkspaceJob`](lib/client/state/sessionRows.ts.md#interface-WorkspaceJob) | type | ×1 | ×1 | The review or merge of a session's work that runs, or is due, without its agent. | `src/frontend/lib/client/state/sessionRows.ts:48` |
| [`Worktree`](lib/domain/files.ts.md#interface-Worktree) | type | ×1 | ×4 |  | `src/frontend/lib/domain/files.ts:47` |
| [`WorktreeList`](lib/domain/files.ts.md#interface-WorktreeList) | type | ×1 | ×1 | A mount's worktrees; `is_clone`: the mount holds a `.git` folder, only clones have worktrees. | `src/frontend/lib/domain/files.ts:50` |
| [`ZETTELKASTEN_UI_PART_TOOL`](lib/domain/threads.ts.md#interface-ZETTELKASTEN_UI_PART_TOOL) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:410` |
| [`ZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-ZettelkastenNote) | type | ×1 | ×1 | A note with its Markdown text. | `src/frontend/lib/client/api/zettelkasten.ts:8` |
| [`ZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-ZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:11` |
| [`accentFill`](lib/theme/customTheme.ts.md#interface-accentFill) | constant | ×1 | ×5 | The accent's fill at a strength of 0 to 100 percent. | `src/frontend/lib/theme/customTheme.ts:204` |
| [`addDocument`](lib/client/api/documents.ts.md#interface-addDocument) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/documents.ts:33-35` |
| [`addDocument`](lib/client/api/documents.ts.md#interface-addDocument) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:11` |
| [`addProjectCard`](lib/client/api/projects.ts.md#interface-addProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:42-45` |
| [`addProjectCard`](lib/client/api/projects.ts.md#interface-addProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:11` |
| [`addRootFilesToProject`](lib/client/api/documents.ts.md#interface-addRootFilesToProject) | function | ×1 | ×1 | Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders… | `src/frontend/lib/client/api/documents.ts:17-19` |
| [`addRootFilesToProject`](lib/client/api/documents.ts.md#interface-addRootFilesToProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:11` |
| [`announceFileClosed`](lib/client/state/fileEvents.ts.md#interface-announceFileClosed) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:25` |
| [`announceFileClosed`](lib/client/state/fileEvents.ts.md#interface-announceFileClosed) | function | ×1 | ×1 | Tell every `onFileClosed` listener that no tab shows the file at `path` any more. | `src/frontend/lib/client/state/fileEvents.ts:74-76` |
| [`answerSignIn`](lib/client/api/logins.ts.md#interface-answerSignIn) | function | ×1 | ×1 | Answer an open question; 409 when it is no longer open, e.g. as the browser's callback came first. | `src/frontend/lib/client/api/logins.ts:27-29` |
| [`answerSignIn`](lib/client/api/logins.ts.md#interface-answerSignIn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:11` |
| [`answerThreadDialog`](lib/client/api/threads.ts.md#interface-answerThreadDialog) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:210-213` |
| [`answerThreadDialog`](lib/client/api/threads.ts.md#interface-answerThreadDialog) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`answerThreadSecret`](lib/client/api/threads.ts.md#interface-answerThreadSecret) | function | ×1 | ×1 | Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer… | `src/frontend/lib/client/api/threads.ts:311-316` |
| [`answerThreadSecret`](lib/client/api/threads.ts.md#interface-answerThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`apiWsUrl`](lib/client/urls.ts.md#interface-apiWsUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:6` |
| [`apiWsUrl`](lib/client/urls.ts.md#interface-apiWsUrl) | function | ×1 | ×1 | WebSocket URL of the backend route at `path` (with its leading slash): the backend base URL with its scheme switched to… | `src/frontend/lib/client/urls.ts:82-84` |
| [`applyCustomTheme`](lib/theme/customTheme.ts.md#interface-applyCustomTheme) | function | ×1 | ×4 | Shows `theme` on `&lt;html>`, null the app's own look. The stylesheet follows at once. | `src/frontend/lib/theme/customTheme.ts:280-290` |
| [`areaAt`](lib/findInPage.ts.md#interface-areaAt) | function | ×1 | ×1 | The area of `areas` a press on `target` or a focus there makes the active one. Undefined for what floats over the page,… | `src/frontend/lib/findInPage.ts:87-89` |
| [`areaBox`](lib/findInPage.ts.md#interface-areaBox) | function | ×1 | ×1 | Where an area lies: the main one is the shown tab's. | `src/frontend/lib/findInPage.ts:92-95` |
| [`arrowHeadPath`](lib/domain/edgeRouting.ts.md#interface-arrowHeadPath) | function | ×1 | ×1 | Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side. | `src/frontend/lib/domain/edgeRouting.ts:317-324` |
| [`backendConfigResource`](lib/client/state/resources.ts.md#interface-backendConfigResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`backendConfigResource`](lib/client/state/resources.ts.md#interface-backendConfigResource) | constant | ×1 | ×1 | The backend's config for this login: default models, host access, Neovim, the animated background. | `src/frontend/lib/client/state/resources.ts:31` |
| [`bendThrough`](lib/domain/edgeBend.ts.md#interface-bendThrough) | constant | ×1 | ×3 | The bend that makes a connection pass `point`'s projection onto the normal: the inverse of `bendPoint`. | `src/frontend/lib/domain/edgeBend.ts:30` |
| [`bendThrough`](lib/domain/edgeBend.ts.md#interface-bendThrough) | re-export | ×1 | ×3 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`browseDirectories`](lib/client/api/fileroots.ts.md#interface-browseDirectories) | function | ×1 | ×1 | List a backend directory for picking a workspace; `~` is the backend user's home. | `src/frontend/lib/client/api/fileroots.ts:61-63` |
| [`browseDirectories`](lib/client/api/fileroots.ts.md#interface-browseDirectories) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:11` |
| [`browserTimezone`](lib/domain/schedules.ts.md#interface-browserTimezone) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:43` |
| [`buildLatex`](lib/client/api/latex.ts.md#interface-buildLatex) | function | ×1 | ×1 | Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError… | `src/frontend/lib/client/api/latex.ts:9-11` |
| [`buildLatex`](lib/client/api/latex.ts.md#interface-buildLatex) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:11` |
| [`buildPathTree`](lib/pathTree.ts.md#interface-buildPathTree) | function | ×1 | ×1 | `paths` are file paths split on "/". Each file lands in its parent directory node. Returns the collapsed root. | `src/frontend/lib/pathTree.ts:39-59` |
| [`cacheHitRateOf`](lib/client/state/threadUsage.ts.md#interface-cacheHitRateOf) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadUsage.ts | `src/frontend/lib/client/index.ts:32` |
| [`cacheHitRateOf`](lib/client/state/threadUsage.ts.md#interface-cacheHitRateOf) | function | ×1 | ×1 | Share of the prompt tokens served from cache, null while there are none. | `src/frontend/lib/client/state/threadUsage.ts:57-60` |
| [`callPluginAction`](lib/client/api/plugins.ts.md#interface-callPluginAction) | function | ×1 | ×1 | The JSON result of `action`; starts the plugin's server when it is not running. | `src/frontend/lib/client/api/plugins.ts:19-22` |
| [`callPluginAction`](lib/client/api/plugins.ts.md#interface-callPluginAction) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/plugins.ts | `src/frontend/lib/client/index.ts:11` |
| [`cancelSignIn`](lib/client/api/logins.ts.md#interface-cancelSignIn) | function | ×1 | ×1 | Resolves once the sign-in has ended; one cancelled at the last moment can still be `done`. | `src/frontend/lib/client/api/logins.ts:32-34` |
| [`cancelSignIn`](lib/client/api/logins.ts.md#interface-cancelSignIn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:11` |
| [`canvasLead`](lib/workbenchLead.ts.md#interface-canvasLead) | function | ×1 | ×1 | The line that names canvas `key` to a new session: its file name. The session sees the canvas through screenshots only. | `src/frontend/lib/workbenchLead.ts:34-36` |
| [`catalogOffering`](lib/models.ts.md#interface-catalogOffering) | function | ×1 | ×1 | `models` with only the entries whose gateway id is in `gatewayIds`, for a pick list of what a runtime offers. | `src/frontend/lib/models.ts:37-44` |
| [`chatFileUrl`](lib/client/urls.ts.md#interface-chatFileUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:6` |
| [`chatFileUrl`](lib/client/urls.ts.md#interface-chatFileUrl) | function | ×1 | ×1 |  | `src/frontend/lib/client/urls.ts:47-49` |
| [`chatToolsResource`](lib/client/state/resources.ts.md#interface-chatToolsResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`chatToolsResource`](lib/client/state/resources.ts.md#interface-chatToolsResource) | constant | ×1 | ×1 | The names of the tools a chat may enable. | `src/frontend/lib/client/state/resources.ts:74` |
| [`choiceOnServedHarness`](lib/domain/threads.ts.md#interface-choiceOnServedHarness) | function | ×1 | ×1 | A stored model choice as Pi serves it: a choice on the retired Claude harness becomes Pi's listed `anthropic/&lt;slug>`. | `src/frontend/lib/domain/threads.ts:350-357` |
| [`chooseTexRoot`](lib/client/api/latex.ts.md#interface-chooseTexRoot) | function | ×1 | ×1 | Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project. | `src/frontend/lib/client/api/latex.ts:35-37` |
| [`chooseTexRoot`](lib/client/api/latex.ts.md#interface-chooseTexRoot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:11` |
| [`claudeAccountsResource`](lib/client/state/resources.ts.md#interface-claudeAccountsResource) | re-export | ×1 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`claudeAccountsResource`](lib/client/state/resources.ts.md#interface-claudeAccountsResource) | constant | ×1 | ×3 | The Claude subscriptions Pi can use; a switch on another host shows with the next read. | `src/frontend/lib/client/state/resources.ts:114` |
| [`cloneFileRoot`](lib/client/api/fileroots.ts.md#interface-cloneFileRoot) | function | ×1 | ×1 | Clone an https or ssh git link into `~/git/&lt;repository>` on the backend host and mount it. | `src/frontend/lib/client/api/fileroots.ts:51-53` |
| [`cloneFileRoot`](lib/client/api/fileroots.ts.md#interface-cloneFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:11` |
| [`connectionState`](lib/client/streams/connection.ts.md#interface-connectionState) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/connection.ts | `src/frontend/lib/client/index.ts:15` |
| [`connectionState`](lib/client/streams/connection.ts.md#interface-connectionState) | function | ×1 | ×1 | The worst state among streams with subscribers, `open` when none has any. | `src/frontend/lib/client/streams/connection.ts:74-78` |
| [`createArchitectureSource`](lib/client/api/architecture.ts.md#interface-createArchitectureSource) | function | ×1 | ×1 | Adds a source file exactly as named, empty: for writing `.c4` by hand. | `src/frontend/lib/client/api/architecture.ts:39-42` |
| [`createArchitectureSource`](lib/client/api/architecture.ts.md#interface-createArchitectureSource) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:11` |
| [`createBranch`](lib/client/api/chat.ts.md#interface-createBranch) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:78-80` |
| [`createBranch`](lib/client/api/chat.ts.md#interface-createBranch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:11` |
| [`createOCRStream`](lib/client/api/system.ts.md#interface-createOCRStream) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:99-104` |
| [`createOCRStream`](lib/client/api/system.ts.md#interface-createOCRStream) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`createProject`](lib/client/api/projects.ts.md#interface-createProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:25-27` |
| [`createProject`](lib/client/api/projects.ts.md#interface-createProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:11` |
| [`createPrompt`](lib/client/api/models.ts.md#interface-createPrompt) | function | ×1 | ×1 | Store the new prompt `slug`, rejected with 409 when the slug is taken. | `src/frontend/lib/client/api/models.ts:51-53` |
| [`createPrompt`](lib/client/api/models.ts.md#interface-createPrompt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:11` |
| [`createScheduledTask`](lib/client/api/schedules.ts.md#interface-createScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:11-13` |
| [`createScheduledTask`](lib/client/api/schedules.ts.md#interface-createScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:11` |
| [`createShare`](lib/client/api/shareLinks.ts.md#interface-createShare) | function | ×1 | ×1 | Issue the target's link secret, replacing any previous link. The backend never shows it again. | `src/frontend/lib/client/api/shareLinks.ts:29-31` |
| [`createShare`](lib/client/api/shareLinks.ts.md#interface-createShare) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:11` |
| [`createTexProjectFile`](lib/client/api/latex.ts.md#interface-createTexProjectFile) | function | ×1 | ×1 | Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path. | `src/frontend/lib/client/api/latex.ts:40-43` |
| [`createTexProjectFile`](lib/client/api/latex.ts.md#interface-createTexProjectFile) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:11` |
| [`createWorkbenchDocument`](lib/client/api/workbench.ts.md#interface-createWorkbenchDocument) | function | ×1 | ×1 | Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path. | `src/frontend/lib/client/api/workbench.ts:25-28` |
| [`createWorkbenchDocument`](lib/client/api/workbench.ts.md#interface-createWorkbenchDocument) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:11` |
| [`createWorktree`](lib/client/api/git.ts.md#interface-createWorktree) | function | ×1 | ×1 | Pull `base`, then branch worktree `name` off it, returns the new worktree's path. | `src/frontend/lib/client/api/git.ts:12-14` |
| [`createWorktree`](lib/client/api/git.ts.md#interface-createWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:11` |
| [`createZettelkastenFolder`](lib/client/api/zettelkasten.ts.md#interface-createZettelkastenFolder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:47-49` |
| [`createZettelkastenFolder`](lib/client/api/zettelkasten.ts.md#interface-createZettelkastenFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:11` |
| [`currentConnectionPool`](lib/client/http/request.ts.md#interface-currentConnectionPool) | function | ×1 | ×1 |  | `src/frontend/lib/client/http/request.ts:56-58` |
| [`currentConnectionPool`](lib/client/http/request.ts.md#interface-currentConnectionPool) | re-export | ×1 | ×1 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/index.ts:11` |
| [`dayAndTime`](lib/domain/schedules.ts.md#interface-dayAndTime) | function | ×1 | ×4 | `Today 08:00`, `Tomorrow 08:00`, `Mon 08:00` within six days, else `12 May 08:00`, on this browser's clocks. | `src/frontend/lib/domain/schedules.ts:93-103` |
| [`declineThreadSecret`](lib/client/api/threads.ts.md#interface-declineThreadSecret) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:318-321` |
| [`declineThreadSecret`](lib/client/api/threads.ts.md#interface-declineThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`deleteArchitectureSources`](lib/client/api/architecture.ts.md#interface-deleteArchitectureSources) | function | ×1 | ×1 | Deletes the files together, rejected while the remaining files still use what they declare. | `src/frontend/lib/client/api/architecture.ts:45-49` |
| [`deleteArchitectureSources`](lib/client/api/architecture.ts.md#interface-deleteArchitectureSources) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:11` |
| [`deleteAttachment`](lib/client/api/uploads.ts.md#interface-deleteAttachment) | function | ×1 | ×3 |  | `src/frontend/lib/client/api/uploads.ts:103-107` |
| [`deleteAttachment`](lib/client/api/uploads.ts.md#interface-deleteAttachment) | re-export | ×1 | ×3 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:11` |
| [`deleteProject`](lib/client/api/projects.ts.md#interface-deleteProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:29-32` |
| [`deleteProject`](lib/client/api/projects.ts.md#interface-deleteProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:11` |
| [`deleteProjectCard`](lib/client/api/projects.ts.md#interface-deleteProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:52-55` |
| [`deleteProjectCard`](lib/client/api/projects.ts.md#interface-deleteProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:11` |
| [`deletePrompt`](lib/client/api/models.ts.md#interface-deletePrompt) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:60-63` |
| [`deletePrompt`](lib/client/api/models.ts.md#interface-deletePrompt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:11` |
| [`deleteScheduledTask`](lib/client/api/schedules.ts.md#interface-deleteScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:27-29` |
| [`deleteScheduledTask`](lib/client/api/schedules.ts.md#interface-deleteScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:11` |
| [`deleteWorktreeBranch`](lib/client/api/git.ts.md#interface-deleteWorktreeBranch) | function | ×1 | ×1 | Throws ApiError 409 when the branch is not fully merged and `force` is off. | `src/frontend/lib/client/api/git.ts:29-32` |
| [`deleteWorktreeBranch`](lib/client/api/git.ts.md#interface-deleteWorktreeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:11` |
| [`deleteZettelkastenFolder`](lib/client/api/zettelkasten.ts.md#interface-deleteZettelkastenFolder) | function | ×1 | ×1 | Delete an empty folder; one that holds anything is refused. | `src/frontend/lib/client/api/zettelkasten.ts:56-58` |
| [`deleteZettelkastenFolder`](lib/client/api/zettelkasten.ts.md#interface-deleteZettelkastenFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:11` |
| [`deleteZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-deleteZettelkastenNote) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:23-25` |
| [`deleteZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-deleteZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:11` |
| [`deviceHeaders`](lib/client/http/deviceId.ts.md#interface-deviceHeaders) | function | ×1 | ×1 |  | `src/frontend/lib/client/http/deviceId.ts:15-18` |
| [`deviceHeaders`](lib/client/http/deviceId.ts.md#interface-deviceHeaders) | re-export | ×1 | ×1 | from src/frontend/lib/client/http/deviceId.ts | `src/frontend/lib/client/index.ts:8` |
| [`diffEntities`](lib/domain/canvasDocument.ts.md#interface-diffEntities) | function | ×1 | ×1 | Per-entity delta between two id-keyed lists. Unchanged references and entities `same` calls equal are ignored. Upserts… | `src/frontend/lib/domain/canvasDocument.ts:277-294` |
| [`dismissFindings`](lib/client/api/findings.ts.md#interface-dismissFindings) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:36-38` |
| [`dismissFindings`](lib/client/api/findings.ts.md#interface-dismissFindings) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:11` |
| [`displayName`](lib/domain/projects.ts.md#interface-displayName) | function | ×1 | ×1 | The display name project `slug` gives its file `path`, undefined when it has none. | `src/frontend/lib/domain/projects.ts:34-36` |
| [`draftOf`](lib/domain/schedules.ts.md#interface-draftOf) | function | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:56-74` |
| [`edgeAttachments`](lib/domain/edgeRouting.ts.md#interface-edgeAttachments) | function | ×1 | ×2 | Slot points for every edge, keyed by edge id. An edge with an endpoint missing from `cards` is omitted. | `src/frontend/lib/domain/edgeRouting.ts:248-281` |
| [`editTopics`](lib/client/api/memory.ts.md#interface-editTopics) | function | ×1 | ×1 | Apply `edits` as the user; edits on one topic are all-or-nothing, each reports its result in order. | `src/frontend/lib/client/api/memory.ts:17-20` |
| [`editTopics`](lib/client/api/memory.ts.md#interface-editTopics) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/memory.ts | `src/frontend/lib/client/index.ts:11` |
| [`editZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-editZettelkastenNote) | function | ×1 | ×1 | Replace a note's whole file, header included; refused when it no longer is `replaced`, the `source` it was read with. | `src/frontend/lib/client/api/zettelkasten.ts:28-30` |
| [`editZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-editZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:11` |
| [`enableScheduledTask`](lib/client/api/schedules.ts.md#interface-enableScheduledTask) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/schedules.ts:19-21` |
| [`enableScheduledTask`](lib/client/api/schedules.ts.md#interface-enableScheduledTask) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchChatSkills`](lib/client/api/chat.ts.md#interface-fetchChatSkills) | function | ×1 | ×1 | The skills a plain chat calls by opening a message with `$&lt;name>`. | `src/frontend/lib/client/api/chat.ts:27-29` |
| [`fetchChatSkills`](lib/client/api/chat.ts.md#interface-fetchChatSkills) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchHosts`](lib/client/api/system.ts.md#interface-fetchHosts) | function | ×1 | ×1 | The hosts of the network, each asked now whether its gigachad answers. | `src/frontend/lib/client/api/system.ts:129-131` |
| [`fetchHosts`](lib/client/api/system.ts.md#interface-fetchHosts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchKernelSpecs`](lib/client/api/jupyter.ts.md#interface-fetchKernelSpecs) | function | ×1 | ×1 | The kernel environments for the notebook at absolute `path`, and the one it opens with. | `src/frontend/lib/client/api/jupyter.ts:6-8` |
| [`fetchKernelSpecs`](lib/client/api/jupyter.ts.md#interface-fetchKernelSpecs) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/jupyter.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchLogins`](lib/client/api/logins.ts.md#interface-fetchLogins) | function | ×1 | ×1 | What can be signed in to, of one `kind` such as `provider`. | `src/frontend/lib/client/api/logins.ts:13-15` |
| [`fetchLogins`](lib/client/api/logins.ts.md#interface-fetchLogins) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchMachineStatuses`](lib/client/api/system.ts.md#interface-fetchMachineStatuses) | function | ×1 | ×1 | Asks every machine now; takes seconds when one does not answer. | `src/frontend/lib/client/api/system.ts:144-146` |
| [`fetchMachineStatuses`](lib/client/api/system.ts.md#interface-fetchMachineStatuses) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchMachines`](lib/client/api/system.ts.md#interface-fetchMachines) | function | ×1 | ×1 | The machines whose compute agents may use. | `src/frontend/lib/client/api/system.ts:134-136` |
| [`fetchMachines`](lib/client/api/system.ts.md#interface-fetchMachines) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchModels`](lib/client/api/models.ts.md#interface-fetchModels) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:6-8` |
| [`fetchModels`](lib/client/api/models.ts.md#interface-fetchModels) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchPiCatalog`](lib/client/api/models.ts.md#interface-fetchPiCatalog) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/models.ts:25-27` |
| [`fetchPiCatalog`](lib/client/api/models.ts.md#interface-fetchPiCatalog) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchPiFiles`](lib/client/api/pi.ts.md#interface-fetchPiFiles) | function | ×1 | ×1 | Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion. | `src/frontend/lib/client/api/pi.ts:27-31` |
| [`fetchPiFiles`](lib/client/api/pi.ts.md#interface-fetchPiFiles) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchPiPackages`](lib/client/api/pi.ts.md#interface-fetchPiPackages) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/pi.ts:44-46` |
| [`fetchPiPackages`](lib/client/api/pi.ts.md#interface-fetchPiPackages) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchPlotFigure`](lib/client/api/chat.ts.md#interface-fetchPlotFigure) | function | ×1 | ×1 | The figure of a plot stored as the sandbox file `assetPath`, which never changes. | `src/frontend/lib/client/api/chat.ts:32-34` |
| [`fetchPlotFigure`](lib/client/api/chat.ts.md#interface-fetchPlotFigure) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchPromptBlocks`](lib/client/api/models.ts.md#interface-fetchPromptBlocks) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:42-44` |
| [`fetchPromptBlocks`](lib/client/api/models.ts.md#interface-fetchPromptBlocks) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchPromptList`](lib/client/api/models.ts.md#interface-fetchPromptList) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:38-40` |
| [`fetchPromptList`](lib/client/api/models.ts.md#interface-fetchPromptList) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchPromptRaw`](lib/client/api/models.ts.md#interface-fetchPromptRaw) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:46-48` |
| [`fetchPromptRaw`](lib/client/api/models.ts.md#interface-fetchPromptRaw) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchPrompts`](lib/client/api/models.ts.md#interface-fetchPrompts) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:33-36` |
| [`fetchPrompts`](lib/client/api/models.ts.md#interface-fetchPrompts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchRootDiffContent`](lib/client/api/git.ts.md#interface-fetchRootDiffContent) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/git.ts:46-48` |
| [`fetchRootDiffContent`](lib/client/api/git.ts.md#interface-fetchRootDiffContent) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchRootFileDiff`](lib/client/api/git.ts.md#interface-fetchRootFileDiff) | function | ×1 | ×1 | Unified patch of one changed file, `supported` is false for binary or oversized files. | `src/frontend/lib/client/api/git.ts:42-44` |
| [`fetchRootFileDiff`](lib/client/api/git.ts.md#interface-fetchRootFileDiff) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchScheduledTasks`](lib/client/api/schedules.ts.md#interface-fetchScheduledTasks) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:7-9` |
| [`fetchScheduledTasks`](lib/client/api/schedules.ts.md#interface-fetchScheduledTasks) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchSideQuestions`](lib/client/api/threads.ts.md#interface-fetchSideQuestions) | function | ×1 | ×1 | The thread's side-question forks, oldest first. | `src/frontend/lib/client/api/threads.ts:281-284` |
| [`fetchSideQuestions`](lib/client/api/threads.ts.md#interface-fetchSideQuestions) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchSignIn`](lib/client/api/logins.ts.md#interface-fetchSignIn) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/logins.ts:22-24` |
| [`fetchSignIn`](lib/client/api/logins.ts.md#interface-fetchSignIn) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchSkills`](lib/client/api/threads.ts.md#interface-fetchSkills) | function | ×1 | ×1 | The user's skill library; it belongs to no thread. | `src/frontend/lib/client/api/threads.ts:202-204` |
| [`fetchSkills`](lib/client/api/threads.ts.md#interface-fetchSkills) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchStoreItem`](lib/client/api/library.ts.md#interface-fetchStoreItem) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/library.ts:22-24` |
| [`fetchStoreItem`](lib/client/api/library.ts.md#interface-fetchStoreItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchStoreItems`](lib/client/api/library.ts.md#interface-fetchStoreItems) | function | ×1 | ×1 | `source`: a catalogue's id, `installed` or `own`; absent: everything but the catalogues that only their own search… | `src/frontend/lib/client/api/library.ts:16-20` |
| [`fetchStoreItems`](lib/client/api/library.ts.md#interface-fetchStoreItems) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchTaskRuns`](lib/client/api/schedules.ts.md#interface-fetchTaskRuns) | function | ×1 | ×1 | The task's last runs, newest first. | `src/frontend/lib/client/api/schedules.ts:32-34` |
| [`fetchTaskRuns`](lib/client/api/schedules.ts.md#interface-fetchTaskRuns) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchThread`](lib/client/api/threads.ts.md#interface-fetchThread) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:81-83` |
| [`fetchThread`](lib/client/api/threads.ts.md#interface-fetchThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchThreadConfiguration`](lib/client/api/threads.ts.md#interface-fetchThreadConfiguration) | function | ×1 | ×1 | What the thread runs on now; rejects with 404 or 400 once its agent was deleted or became invalid. | `src/frontend/lib/client/api/threads.ts:58-61` |
| [`fetchThreadConfiguration`](lib/client/api/threads.ts.md#interface-fetchThreadConfiguration) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchThreadContextBreakdown`](lib/client/api/threads.ts.md#interface-fetchThreadContextBreakdown) | function | ×1 | ×1 | Where the thread's context tokens go; 409 when the harness cannot tell. | `src/frontend/lib/client/api/threads.ts:256-258` |
| [`fetchThreadContextBreakdown`](lib/client/api/threads.ts.md#interface-fetchThreadContextBreakdown) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchThreadItems`](lib/client/api/threads.ts.md#interface-fetchThreadItems) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:99-104` |
| [`fetchThreadItems`](lib/client/api/threads.ts.md#interface-fetchThreadItems) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchThreadPlot`](lib/client/api/threads.ts.md#interface-fetchThreadPlot) | function | ×1 | ×1 | The figure of a plot the thread's agent showed, by the id of its part. | `src/frontend/lib/client/api/threads.ts:343-346` |
| [`fetchThreadPlot`](lib/client/api/threads.ts.md#interface-fetchThreadPlot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchThreadSecrets`](lib/client/api/threads.ts.md#interface-fetchThreadSecrets) | function | ×1 | ×1 | The thread's open secret requests, oldest first. | `src/frontend/lib/client/api/threads.ts:302-306` |
| [`fetchThreadSecrets`](lib/client/api/threads.ts.md#interface-fetchThreadSecrets) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchToolOutput`](lib/client/api/threads.ts.md#interface-fetchToolOutput) | function | ×1 | ×1 | The whole text of a tool output that the items carry shortened. | `src/frontend/lib/client/api/threads.ts:107-110` |
| [`fetchToolOutput`](lib/client/api/threads.ts.md#interface-fetchToolOutput) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchUsageReport`](lib/client/api/threads.ts.md#interface-fetchUsageReport) | function | ×1 | ×1 | The usage dashboard's report; `refresh` makes the backend read changed session files first instead of serving its last… | `src/frontend/lib/client/api/threads.ts:287-294` |
| [`fetchUsageReport`](lib/client/api/threads.ts.md#interface-fetchUsageReport) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`fetchWorkbenchChats`](lib/client/api/workbench.ts.md#interface-fetchWorkbenchChats) | function | ×1 | ×1 | The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order. | `src/frontend/lib/client/api/workbench.ts:98-101` |
| [`fetchWorkbenchChats`](lib/client/api/workbench.ts.md#interface-fetchWorkbenchChats) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:11` |
| [`fileRootPaths`](lib/client/api/fileroots.ts.md#interface-fileRootPaths) | function | ×1 | ×1 | The absolute paths of the mounts that exist, without listing their files. | `src/frontend/lib/client/api/fileroots.ts:26-29` |
| [`fileRootPaths`](lib/client/api/fileroots.ts.md#interface-fileRootPaths) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:11` |
| [`findAreas`](lib/findInPage.ts.md#interface-findAreas) | function | ×1 | ×4 | The areas on the page, each searched on its own: the innermost open modal alone, else the main one, which is the body,… | `src/frontend/lib/findInPage.ts:80-84` |
| [`findInPage`](lib/findInPage.ts.md#interface-findInPage) | function | ×1 | ×4 | The shown places of `query` in `area`, without the areas inside it, in document order: the `MAX_HITS` around the text… | `src/frontend/lib/findInPage.ts:154-232` |
| [`findSlideEnd`](lib/client/api/latex.ts.md#interface-findSlideEnd) | function | ×1 | ×1 | The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor… | `src/frontend/lib/client/api/latex.ts:30-32` |
| [`findSlideEnd`](lib/client/api/latex.ts.md#interface-findSlideEnd) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:11` |
| [`findSynctexView`](lib/client/api/latex.ts.md#interface-findSynctexView) | function | ×1 | ×1 | The PDF spot SyncTeX finds for 1-based *line* of the source *file* (absolute) in the PDF the root at absolute *root*… | `src/frontend/lib/client/api/latex.ts:25-27` |
| [`findSynctexView`](lib/client/api/latex.ts.md#interface-findSynctexView) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:11` |
| [`firstHitInView`](lib/findInPage.ts.md#interface-firstHitInView) | function | ×1 | ×3 | Where a new search starts: the first hit in view, else the first in a collapsed card there, else the first. `clearTop`… | `src/frontend/lib/findInPage.ts:284-286` |
| [`forgetProjectDocuments`](lib/client/state/resources.ts.md#interface-forgetProjectDocuments) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`forgetProjectDocuments`](lib/client/state/resources.ts.md#interface-forgetProjectDocuments) | function | ×1 | ×2 | Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away. | `src/frontend/lib/client/state/resources.ts:192-195` |
| [`forkListedThread`](lib/client/state/threadLists.ts.md#interface-forkListedThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadLists.ts | `src/frontend/lib/client/index.ts:30` |
| [`forkListedThread`](lib/client/state/threadLists.ts.md#interface-forkListedThread) | function | ×1 | ×1 | A new thread holding `threadId`'s transcript up to the checkpoint, registered to the current user. | `src/frontend/lib/client/state/threadLists.ts:21-25` |
| [`formatKnown`](lib/domain/factory.ts.md#interface-formatKnown) | function | ×1 | ×1 | `format(value)`, or `UNKNOWN_MARK` for an unknown value. | `src/frontend/lib/domain/factory.ts:257-259` |
| [`getAmbientCanvas`](lib/ambientCanvas.ts.md#interface-getAmbientCanvas) | function | ×1 | ×1 |  | `src/frontend/lib/ambientCanvas.ts:15-17` |
| [`getApiBase`](lib/client/setup.ts.md#interface-getApiBase) | re-export | ×1 | ×1 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:5` |
| [`getApiBase`](lib/client/setup.ts.md#interface-getApiBase) | function | ×1 | ×1 |  | `src/frontend/lib/client/setup.ts:56-58` |
| [`getFactoryPreview`](lib/client/api/factory.ts.md#interface-getFactoryPreview) | function | ×1 | ×1 | The task's preview, null when none was started. | `src/frontend/lib/client/api/factory.ts:45-47` |
| [`getFactoryPreview`](lib/client/api/factory.ts.md#interface-getFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:11` |
| [`getFactoryTaskDiff`](lib/client/api/factory.ts.md#interface-getFactoryTaskDiff) | function | ×1 | ×1 | The backend's diff of the task's code (its branch, or its worktree while that still holds the branch) against its… | `src/frontend/lib/client/api/factory.ts:35-37` |
| [`getFactoryTaskDiff`](lib/client/api/factory.ts.md#interface-getFactoryTaskDiff) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:11` |
| [`hasFileMoved`](lib/workbenchLead.ts.md#interface-hasFileMoved) | function | ×1 | ×1 | Whether the file moved away from the shown thread since it was last told the file's path. | `src/frontend/lib/workbenchLead.ts:52-54` |
| [`heldFactoryAnswers`](lib/client/state/factoryReads.ts.md#interface-heldFactoryAnswers) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:23` |
| [`heldFactoryAnswers`](lib/client/state/factoryReads.ts.md#interface-heldFactoryAnswers) | function | ×1 | ×1 | The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there. | `src/frontend/lib/client/state/factoryReads.ts:221-224` |
| [`historiesResource`](lib/client/state/resources.ts.md#interface-historiesResource) | re-export | ×1 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`historiesResource`](lib/client/state/resources.ts.md#interface-historiesResource) | constant | ×1 | ×3 | Every chat history file and the branch metadata of each, read together. | `src/frontend/lib/client/state/resources.ts:173-176` |
| [`historyChanges`](lib/domain/canvasDocument.ts.md#interface-historyChanges) | function | ×1 | ×2 | Per-entity delta between two docs, matched by id. | `src/frontend/lib/domain/canvasDocument.ts:313-320` |
| [`holdsUnmergedWork`](lib/client/state/threadWorkspace.ts.md#interface-holdsUnmergedWork) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:33` |
| [`holdsUnmergedWork`](lib/client/state/threadWorkspace.ts.md#interface-holdsUnmergedWork) | function | ×1 | ×1 | Whether the thread's workspace holds work not merged yet, read anew; a failed or slow read answers from the last one,… | `src/frontend/lib/client/state/threadWorkspace.ts:39-42` |
| [`holdsUserMessage`](lib/workbenchLead.ts.md#interface-holdsUserMessage) | function | ×1 | ×1 | Whether the transcript `items` hold a user message, so their thread already got the lead naming the file. | `src/frontend/lib/workbenchLead.ts:57-59` |
| [`inGamut`](lib/theme/customTheme.ts.md#interface-inGamut) | function | ×1 | ×1 | The color with the most chroma up to `chroma` that sRGB can show. | `src/frontend/lib/theme/customTheme.ts:126-130` |
| [`installConnectorAt`](lib/client/api/library.ts.md#interface-installConnectorAt) | function | ×1 | ×1 | Install the MCP server that answers at `url`. | `src/frontend/lib/client/api/library.ts:32-34` |
| [`installConnectorAt`](lib/client/api/library.ts.md#interface-installConnectorAt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:11` |
| [`installStoreItem`](lib/client/api/library.ts.md#interface-installStoreItem) | function | ×1 | ×1 | Install the item, or update it to its present version. | `src/frontend/lib/client/api/library.ts:27-29` |
| [`installStoreItem`](lib/client/api/library.ts.md#interface-installStoreItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:11` |
| [`isBackendReachable`](lib/client/api/system.ts.md#interface-isBackendReachable) | function | ×1 | ×1 | Whether the backend answers requests right now; never rejects. | `src/frontend/lib/client/api/system.ts:78-85` |
| [`isBackendReachable`](lib/client/api/system.ts.md#interface-isBackendReachable) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`isBrowserTool`](lib/domain/threads.ts.md#interface-isBrowserTool) | constant | ×1 | ×3 |  | `src/frontend/lib/domain/threads.ts:163` |
| [`isClearOfCards`](lib/domain/edgeRouting.ts.md#interface-isClearOfCards) | function | ×1 | ×1 | Whether no segment of a right-angled route runs through a card. | `src/frontend/lib/domain/edgeRouting.ts:151-160` |
| [`isFolded`](lib/findInPage.ts.md#interface-isFolded) | constant | ×1 | ×12 |  | `src/frontend/lib/findInPage.ts:60` |
| [`isInView`](lib/findInPage.ts.md#interface-isInView) | function | ×1 | ×2 | Whether the reader sees `hit`, by its middle: neither clipped by a box around it nor above `clearTop`, where the find… | `src/frontend/lib/findInPage.ts:275-281` |
| [`isLeadOwed`](lib/workbenchLead.ts.md#interface-isLeadOwed) | function | ×1 | ×1 | Whether the shown thread still has to be told its file: it holds no user message, or the file moved. | `src/frontend/lib/workbenchLead.ts:62-64` |
| [`isSameConversation`](lib/chatTurn.ts.md#interface-isSameConversation) | function | ×1 | ×2 | Whether both hold the same turns, by role and content. | `src/frontend/lib/chatTurn.ts:210-212` |
| [`isShown`](lib/findInPage.ts.md#interface-isShown) | function | ×1 | ×1 |  | `src/frontend/lib/findInPage.ts:117-119` |
| [`isThreadSocketOpen`](lib/client/streams/threadSocket.ts.md#interface-isThreadSocketOpen) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadSocket.ts | `src/frontend/lib/client/index.ts:21` |
| [`isThreadSocketOpen`](lib/client/streams/threadSocket.ts.md#interface-isThreadSocketOpen) | function | ×1 | ×1 | Whether `threads_changed` frames arrive now: a change made while the socket is not open is announced to nobody here. | `src/frontend/lib/client/streams/threadSocket.ts:229-231` |
| [`keepLocalFile`](lib/client/api/uploads.ts.md#interface-keepLocalFile) | function | ×1 | ×1 | Show and read the attachment at `url` from `file` from now on. | `src/frontend/lib/client/api/uploads.ts:43-52` |
| [`keepLocalFile`](lib/client/api/uploads.ts.md#interface-keepLocalFile) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:11` |
| [`keepThreadPreview`](lib/client/api/threadWorkspace.ts.md#interface-keepThreadPreview) | function | ×1 | ×1 | Count the running preview as used, so the backend does not stop it as idle; starts nothing. | `src/frontend/lib/client/api/threadWorkspace.ts:49-51` |
| [`keepThreadPreview`](lib/client/api/threadWorkspace.ts.md#interface-keepThreadPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:11` |
| [`keyPairs`](lib/domain/pairs.ts.md#interface-keyPairs) | function | ×1 | ×2 | A key per pair that survives the delete of an earlier pair and the replacement of one of its messages (a streamed… | `src/frontend/lib/domain/pairs.ts:34-47` |
| [`landThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-landThreadWorkspace) | function | ×1 | ×1 | Land the thread's workspace on its target branch. | `src/frontend/lib/client/api/threadWorkspace.ts:29-31` |
| [`landThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-landThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:11` |
| [`latexPreviewUrl`](lib/client/urls.ts.md#interface-latexPreviewUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:6` |
| [`latexPreviewUrl`](lib/client/urls.ts.md#interface-latexPreviewUrl) | function | ×1 | ×1 | URL of the preview image of slide primitive `id` (`&lt;group>/&lt;name>`) of template set `theme`, `version` changes whenever… | `src/frontend/lib/client/urls.ts:63-65` |
| [`leaveConnectionPool`](lib/client/http/request.ts.md#interface-leaveConnectionPool) | function | ×1 | ×1 | Send later requests over a fresh connection, once per stuck pool however many callers report it. | `src/frontend/lib/client/http/request.ts:61-63` |
| [`leaveConnectionPool`](lib/client/http/request.ts.md#interface-leaveConnectionPool) | re-export | ×1 | ×1 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/index.ts:11` |
| [`listDecided`](lib/client/api/decisions.ts.md#interface-listDecided) | function | ×1 | ×1 | Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first. | `src/frontend/lib/client/api/decisions.ts:21-25` |
| [`listDecided`](lib/client/api/decisions.ts.md#interface-listDecided) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/decisions.ts | `src/frontend/lib/client/index.ts:11` |
| [`listOpenAsks`](lib/client/api/decisions.ts.md#interface-listOpenAsks) | function | ×1 | ×1 | The open asks, oldest first. | `src/frontend/lib/client/api/decisions.ts:9-12` |
| [`listOpenAsks`](lib/client/api/decisions.ts.md#interface-listOpenAsks) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/decisions.ts | `src/frontend/lib/client/index.ts:11` |
| [`loadBackendConfigAtStart`](lib/client/state/resources.ts.md#interface-loadBackendConfigAtStart) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`loadBackendConfigAtStart`](lib/client/state/resources.ts.md#interface-loadBackendConfigAtStart) | function | ×1 | ×1 | Load the config for a page without a `SettingsProvider` (the phone's), again until it is read. Each attempt is bounded:… | `src/frontend/lib/client/state/resources.ts:43-71` |
| [`loadLatexTemplates`](lib/client/api/latex.ts.md#interface-loadLatexTemplates) | function | ×1 | ×1 | The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation. | `src/frontend/lib/client/api/latex.ts:52-54` |
| [`loadLatexTemplates`](lib/client/api/latex.ts.md#interface-loadLatexTemplates) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:11` |
| [`loadPluginPage`](lib/client/api/plugins.ts.md#interface-loadPluginPage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/plugins.ts:14-16` |
| [`loadPluginPage`](lib/client/api/plugins.ts.md#interface-loadPluginPage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/plugins.ts | `src/frontend/lib/client/index.ts:11` |
| [`loadProject`](lib/client/api/projects.ts.md#interface-loadProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:21-23` |
| [`loadProject`](lib/client/api/projects.ts.md#interface-loadProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:11` |
| [`loadRouter`](lib/domain/edgeRouting.ts.md#interface-loadRouter) | function | ×1 | ×1 | Starts the settled router once; resolves false if it cannot route, leaving connections unrouted. | `src/frontend/lib/domain/edgeRouting.ts:76-79` |
| [`loadUserSettings`](lib/settings/userSettings.ts.md#interface-loadUserSettings) | function | ×1 | ×1 | Reads the user's settings from the server, once per call; the first call also uploads settings kept by older versions… | `src/frontend/lib/settings/userSettings.ts:133-155` |
| [`loadUserSettingsAtStart`](lib/settings/userSettings.ts.md#interface-loadUserSettingsAtStart) | function | ×1 | ×1 | Loads the settings on the first call of an app start; a failed load leaves the cached ones. | `src/frontend/lib/settings/userSettings.ts:158-162` |
| [`localFile`](lib/client/api/uploads.ts.md#interface-localFile) | function | ×1 | ×1 | The file this page uploaded as the attachment at `url`, none when it is not kept. | `src/frontend/lib/client/api/uploads.ts:55-57` |
| [`localFile`](lib/client/api/uploads.ts.md#interface-localFile) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:11` |
| [`markWorkbenchChatInformed`](lib/client/api/workbench.ts.md#interface-markWorkbenchChatInformed) | function | ×1 | ×1 | Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link. | `src/frontend/lib/client/api/workbench.ts:104-107` |
| [`markWorkbenchChatInformed`](lib/client/api/workbench.ts.md#interface-markWorkbenchChatInformed) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:11` |
| [`memoryToolView`](lib/domain/memoryTool.ts.md#interface-memoryToolView) | function | ×1 | ×1 | The summary and op lines of a memory tool call; null for another tool or arguments that cannot be read. | `src/frontend/lib/domain/memoryTool.ts:51-70` |
| [`mergeBranch`](lib/client/api/chat.ts.md#interface-mergeBranch) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:82-84` |
| [`mergeBranch`](lib/client/api/chat.ts.md#interface-mergeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:11` |
| [`moveDocument`](lib/client/state/documentChanges.ts.md#interface-moveDocument) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:22` |
| [`moveDocument`](lib/client/state/documentChanges.ts.md#interface-moveDocument) | function | ×1 | ×1 | Move `path` from project `fromScope` into project `toScope`, "" being the loose notes. | `src/frontend/lib/client/state/documentChanges.ts:30-34` |
| [`moveDocumentToFolder`](lib/client/state/documentChanges.ts.md#interface-moveDocumentToFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:22` |
| [`moveDocumentToFolder`](lib/client/state/documentChanges.ts.md#interface-moveDocumentToFolder) | function | ×1 | ×1 | Move the stored project file `path` into the mounted `folder`, where it behaves as a mounted file. | `src/frontend/lib/client/state/documentChanges.ts:37-42` |
| [`moveHistoryItem`](lib/client/api/chat.ts.md#interface-moveHistoryItem) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:74-76` |
| [`moveHistoryItem`](lib/client/api/chat.ts.md#interface-moveHistoryItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:11` |
| [`moveProjectCard`](lib/client/api/projects.ts.md#interface-moveProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:47-50` |
| [`moveProjectCard`](lib/client/api/projects.ts.md#interface-moveProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:11` |
| [`moveZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-moveZettelkastenNote) | function | ×1 | ×1 | Move a note into `folder`, "" for unsorted. | `src/frontend/lib/client/api/zettelkasten.ts:38-40` |
| [`moveZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-moveZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:11` |
| [`neighbourArea`](lib/findInPage.ts.md#interface-neighbourArea) | function | ×1 | ×1 | The area nearest to `from` in a direction. Each other area lies in one: that of the longer way between the middles. | `src/frontend/lib/findInPage.ts:100-110` |
| [`neovimSessionUrl`](lib/client/urls.ts.md#interface-neovimSessionUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:6` |
| [`neovimSessionUrl`](lib/client/urls.ts.md#interface-neovimSessionUrl) | function | ×1 | ×1 | WebSocket for one Neovim terminal session, see `backend/routes/neovim.py`. | `src/frontend/lib/client/urls.ts:92-94` |
| [`newScheduleDraft`](lib/domain/schedules.ts.md#interface-newScheduleDraft) | function | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:50-54` |
| [`objectUrlOf`](lib/client/api/uploads.ts.md#interface-objectUrlOf) | function | ×1 | ×1 | The `blob:` URL of `file`, the same one on every call until `releaseObjectUrl`. | `src/frontend/lib/client/api/uploads.ts:26-32` |
| [`objectUrlOf`](lib/client/api/uploads.ts.md#interface-objectUrlOf) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:11` |
| [`observeSessionThreads`](lib/client/state/sessionRows.ts.md#interface-observeSessionThreads) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`observeSessionThreads`](lib/client/state/sessionRows.ts.md#interface-observeSessionThreads) | function | ×1 | ×1 | Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the… | `src/frontend/lib/client/state/sessionRows.ts:343-356` |
| [`omitKey`](lib/domain/canvasDocument.ts.md#interface-omitKey) | function | ×1 | ×1 | Copy of `value` without `key`; the type stays that of `value` since the key may be a legacy field. | `src/frontend/lib/domain/canvasDocument.ts:182-184` |
| [`onFileChange`](lib/client/state/fileEvents.ts.md#interface-onFileChange) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:25` |
| [`onFileChange`](lib/client/state/fileEvents.ts.md#interface-onFileChange) | function | ×1 | ×1 | Call `listener` with the path of every file the predicate (or the exact path) accepts whose content changed: on another… | `src/frontend/lib/client/state/fileEvents.ts:41-54` |
| [`onFileClosed`](lib/client/state/fileEvents.ts.md#interface-onFileClosed) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:25` |
| [`onFileClosed`](lib/client/state/fileEvents.ts.md#interface-onFileClosed) | function | ×1 | ×1 | Call `listener` with the path of every file the last tab showing it left: that tab closed, was deleted, or opened… | `src/frontend/lib/client/state/fileEvents.ts:79-82` |
| [`onForeground`](lib/client/setup.ts.md#interface-onForeground) | re-export | ×1 | ×1 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:5` |
| [`onForeground`](lib/client/setup.ts.md#interface-onForeground) | function | ×1 | ×1 | `listener` on every return to the foreground; a no-op stop when the platform reports none. | `src/frontend/lib/client/setup.ts:86-88` |
| [`onOnline`](lib/client/setup.ts.md#interface-onOnline) | re-export | ×1 | ×2 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:5` |
| [`onOnline`](lib/client/setup.ts.md#interface-onOnline) | function | ×1 | ×2 | `listener` on every network return; a no-op stop when the platform reports none. | `src/frontend/lib/client/setup.ts:76-78` |
| [`openDefaultWorktree`](lib/client/api/git.ts.md#interface-openDefaultWorktree) | function | ×1 | ×1 | Open the inferred default branch without pulling or switching the main checkout. | `src/frontend/lib/client/api/git.ts:17-19` |
| [`openDefaultWorktree`](lib/client/api/git.ts.md#interface-openDefaultWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:11` |
| [`openPdfAnnotations`](lib/client/api/canvases.ts.md#interface-openPdfAnnotations) | function | ×1 | ×1 | Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use. | `src/frontend/lib/client/api/canvases.ts:10-13` |
| [`openPdfAnnotations`](lib/client/api/canvases.ts.md#interface-openPdfAnnotations) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:11` |
| [`openThreadBrowser`](lib/client/streams/threadBrowser.ts.md#interface-openThreadBrowser) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:20` |
| [`openThreadBrowser`](lib/client/streams/threadBrowser.ts.md#interface-openThreadBrowser) | function | ×1 | ×1 | Open `threadId`'s browser stream and keep it open, reconnecting, until `close()`. | `src/frontend/lib/client/streams/threadBrowser.ts:154-322` |
| [`openWorkbenchChat`](lib/client/api/workbench.ts.md#interface-openWorkbenchChat) | function | ×1 | ×4 | Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the… | `src/frontend/lib/client/api/workbench.ts:86-95` |
| [`openWorkbenchChat`](lib/client/api/workbench.ts.md#interface-openWorkbenchChat) | re-export | ×1 | ×4 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:11` |
| [`orchestratorText`](lib/factory-answers/detail-text.ts.md#interface-orchestratorText) | function | ×1 | ×1 | The contracts an orchestrator wrote, the tasks it wrote and the questions it was asked with its answers. | `src/frontend/lib/factory-answers/detail-text.ts:51-57` |
| [`orthogonalRoute`](lib/domain/edgeRouting.ts.md#interface-orthogonalRoute) | function | ×1 | ×1 | The unrouted elbow between two attach points; `axis` is the way a Z's middle lane slides, null for an L. | `src/frontend/lib/domain/edgeRouting.ts:332-352` |
| [`overruleDecided`](lib/client/api/decisions.ts.md#interface-overruleDecided) | function | ×1 | ×1 | Stores the overrule, then delivers it to the decider. 409 once overruled. | `src/frontend/lib/client/api/decisions.ts:28-30` |
| [`overruleDecided`](lib/client/api/decisions.ts.md#interface-overruleDecided) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/decisions.ts | `src/frontend/lib/client/index.ts:11` |
| [`parsePatchFiles`](lib/diff.ts.md#interface-parsePatchFiles) | function | ×1 | ×1 | The files of a unified patch with numbered display lines, the one parser for every diff view (K5). | `src/frontend/lib/diff.ts:29-67` |
| [`pastePiVideo`](lib/client/api/pi.ts.md#interface-pastePiVideo) | function | ×1 | ×1 | Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`). | `src/frontend/lib/client/api/pi.ts:34-39` |
| [`pastePiVideo`](lib/client/api/pi.ts.md#interface-pastePiVideo) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:11` |
| [`pdfFileNameOf`](lib/domain/latex.ts.md#interface-pdfFileNameOf) | function | ×1 | ×1 | The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`. | `src/frontend/lib/domain/latex.ts:48-50` |
| [`pickPreviewModel`](lib/client/api/system.ts.md#interface-pickPreviewModel) | function | ×1 | ×1 | Let this preview run `model`, a stored selector. Only for a pick in a model menu. | `src/frontend/lib/client/api/system.ts:62-64` |
| [`pickPreviewModel`](lib/client/api/system.ts.md#interface-pickPreviewModel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`pinThread`](lib/client/api/threads.ts.md#interface-pinThread) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:179-181` |
| [`pinThread`](lib/client/api/threads.ts.md#interface-pinThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`pluginsResource`](lib/client/state/resources.ts.md#interface-pluginsResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`pluginsResource`](lib/client/state/resources.ts.md#interface-pluginsResource) | constant | ×1 | ×2 | The plugins of every project that has one, by project slug; their folders change without an event. | `src/frontend/lib/client/state/resources.ts:91` |
| [`postTaskQuestion`](lib/client/api/factory.ts.md#interface-postTaskQuestion) | function | ×1 | ×1 | A hidden thread that reads the task's folder, for a question about its changes; the caller deletes it. | `src/frontend/lib/client/api/factory.ts:40-42` |
| [`postTaskQuestion`](lib/client/api/factory.ts.md#interface-postTaskQuestion) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:11` |
| [`previewModelsResource`](lib/client/state/resources.ts.md#interface-previewModelsResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`previewModelsResource`](lib/client/state/resources.ts.md#interface-previewModelsResource) | constant | ×1 | ×2 | What a preview's model calls run on, null outside a preview. | `src/frontend/lib/client/state/resources.ts:34` |
| [`promoteToTexProject`](lib/client/api/latex.ts.md#interface-promoteToTexProject) | function | ×1 | ×1 | Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder. | `src/frontend/lib/client/api/latex.ts:46-49` |
| [`promoteToTexProject`](lib/client/api/latex.ts.md#interface-promoteToTexProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:11` |
| [`providerUsageResource`](lib/client/state/resources.ts.md#interface-providerUsageResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`providerUsageResource`](lib/client/state/resources.ts.md#interface-providerUsageResource) | constant | ×1 | ×2 |  | `src/frontend/lib/client/state/resources.ts:111` |
| [`putThreadModel`](lib/client/api/threads.ts.md#interface-putThreadModel) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:175-177` |
| [`putThreadModel`](lib/client/api/threads.ts.md#interface-putThreadModel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`readArchitecture`](lib/client/api/architecture.ts.md#interface-readArchitecture) | function | ×1 | ×1 | The whole model: every view, with saved positions applied; empty for a project without an architecture. | `src/frontend/lib/client/api/architecture.ts:19-21` |
| [`readArchitecture`](lib/client/api/architecture.ts.md#interface-readArchitecture) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:11` |
| [`readFileRootRendered`](lib/client/api/fileroots.ts.md#interface-readFileRootRendered) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/fileroots.ts:65-68` |
| [`readFileRootRendered`](lib/client/api/fileroots.ts.md#interface-readFileRootRendered) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:11` |
| [`readFindingDetails`](lib/client/api/findings.ts.md#interface-readFindingDetails) | function | ×1 | ×1 | The details of `findings` in the order asked. | `src/frontend/lib/client/api/findings.ts:30-34` |
| [`readFindingDetails`](lib/client/api/findings.ts.md#interface-readFindingDetails) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:11` |
| [`readFindingsPanel`](lib/client/api/findings.ts.md#interface-readFindingsPanel) | function | ×1 | ×1 | With `sessions` narrowed to the findings these agent sessions saw; `open` names the collapsed sections to fill. | `src/frontend/lib/client/api/findings.ts:20-27` |
| [`readFindingsPanel`](lib/client/api/findings.ts.md#interface-readFindingsPanel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:11` |
| [`readHostHandoff`](lib/hostHandoff.ts.md#interface-readHostHandoff) | function | ×1 | ×1 | The hand-over in this page's address, null without one. | `src/frontend/lib/hostHandoff.ts:20-24` |
| [`readSessionTranscript`](lib/client/state/sessionRows.ts.md#interface-readSessionTranscript) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`readSessionTranscript`](lib/client/state/sessionRows.ts.md#interface-readSessionTranscript) | function | ×1 | ×1 | The newest page of `row`'s thread, an imported one's history before it when the page reaches the thread's start. | `src/frontend/lib/client/state/sessionRows.ts:424-434` |
| [`readShareAccess`](lib/client/api/shareLinks.ts.md#interface-readShareAccess) | function | ×1 | ×1 | What the target's live link allows, null without one. | `src/frontend/lib/client/api/shareLinks.ts:23-26` |
| [`readShareAccess`](lib/client/api/shareLinks.ts.md#interface-readShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:11` |
| [`readSharedResource`](lib/client/api/shareLinks.ts.md#interface-readSharedResource) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:38-40` |
| [`readSharedResource`](lib/client/api/shareLinks.ts.md#interface-readSharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:11` |
| [`readTopic`](lib/client/api/memory.ts.md#interface-readTopic) | function | ×1 | ×1 | A topic with its facts. | `src/frontend/lib/client/api/memory.ts:12-14` |
| [`readTopic`](lib/client/api/memory.ts.md#interface-readTopic) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/memory.ts | `src/frontend/lib/client/index.ts:11` |
| [`reasoningLevelsResource`](lib/client/state/resources.ts.md#interface-reasoningLevelsResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`reasoningLevelsResource`](lib/client/state/resources.ts.md#interface-reasoningLevelsResource) | constant | ×1 | ×1 | Reasoning levels a model accepts, `[]` when it cannot reason. | `src/frontend/lib/client/state/resources.ts:88` |
| [`reframeCamera`](lib/domain/viewport.ts.md#interface-reframeCamera) | function | ×1 | ×1 | Carry a view across a frame resize and an optional host zoom `factor`. The world point at the frame center stays… | `src/frontend/lib/domain/viewport.ts:63-67` |
| [`refreshDocumentLists`](lib/client/state/resources.ts.md#interface-refreshDocumentLists) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`refreshDocumentLists`](lib/client/state/resources.ts.md#interface-refreshDocumentLists) | function | ×1 | ×1 | Read every document list again, after a change that can reach any project's list. | `src/frontend/lib/client/state/resources.ts:187-189` |
| [`refreshProjectDocuments`](lib/client/state/resources.ts.md#interface-refreshProjectDocuments) | re-export | ×1 | ×6 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`refreshProjectDocuments`](lib/client/state/resources.ts.md#interface-refreshProjectDocuments) | function | ×1 | ×6 | Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it. | `src/frontend/lib/client/state/resources.ts:179-181` |
| [`refreshShownFactoryReads`](lib/client/state/factoryReads.ts.md#interface-refreshShownFactoryReads) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:23` |
| [`refreshShownFactoryReads`](lib/client/state/factoryReads.ts.md#interface-refreshShownFactoryReads) | function | ×1 | ×1 | Read `action` again for every view showing it, without the rest after a notice: for a change the user just made. | `src/frontend/lib/client/state/factoryReads.ts:216-218` |
| [`registerFoldingColumn`](lib/findInPage.ts.md#interface-registerFoldingColumn) | function | ×1 | ×1 | Has the folded turns of `element` searched; returns the end of it. | `src/frontend/lib/findInPage.ts:71-74` |
| [`relativeName`](lib/pathTree.ts.md#interface-relativeName) | function | ×1 | ×2 | Display label of *childPath* relative to its parent directory *parentPath*. | `src/frontend/lib/pathTree.ts:62-67` |
| [`relativeTo`](lib/paths.ts.md#interface-relativeTo) | function | ×1 | ×1 | `path` relative to the directory `folder`: `chapters/intro.tex`, or `../main.tex` when it lies above or beside the… | `src/frontend/lib/paths.ts:97-104` |
| [`releaseObjectUrl`](lib/client/api/uploads.ts.md#interface-releaseObjectUrl) | function | ×1 | ×1 | Drop the `blob:` URL of `file`, unless the file is kept for its attachment (`keepLocalFile`). | `src/frontend/lib/client/api/uploads.ts:35-40` |
| [`releaseObjectUrl`](lib/client/api/uploads.ts.md#interface-releaseObjectUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:11` |
| [`relocatedProjectPath`](lib/domain/workbench.ts.md#interface-relocatedProjectPath) | function | ×1 | ×1 | `path`, a file or a workbench folder of project `oldSlug`, as it is named once the project is `newSlug`; any other path… | `src/frontend/lib/domain/workbench.ts:43-48` |
| [`relocatedWorkbenchPath`](lib/domain/workbench.ts.md#interface-relocatedWorkbenchPath) | function | ×1 | ×1 | Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself. | `src/frontend/lib/domain/workbench.ts:29-40` |
| [`remarkInlineCodeFileLinks`](lib/fileLinks.ts.md#interface-remarkInlineCodeFileLinks) | function | ×1 | ×1 | Remark plugin: inline code holding one local path becomes a link to it, code already inside a link stays. | `src/frontend/lib/fileLinks.ts:54-65` |
| [`removeClaudeAccount`](lib/client/api/system.ts.md#interface-removeClaudeAccount) | function | ×1 | ×1 | Forget a subscription Pi does not use now. | `src/frontend/lib/client/api/system.ts:34-36` |
| [`removeClaudeAccount`](lib/client/api/system.ts.md#interface-removeClaudeAccount) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`removeClaudeApiKey`](lib/client/api/system.ts.md#interface-removeClaudeApiKey) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:50-52` |
| [`removeClaudeApiKey`](lib/client/api/system.ts.md#interface-removeClaudeApiKey) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`removeFileRoot`](lib/client/api/fileroots.ts.md#interface-removeFileRoot) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/fileroots.ts:55-58` |
| [`removeFileRoot`](lib/client/api/fileroots.ts.md#interface-removeFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:11` |
| [`removeStorageUnder`](lib/storage.ts.md#interface-removeStorageUnder) | function | ×1 | ×1 | Remove every `localStorage` key starting with `prefix` except `keptKeys`. | `src/frontend/lib/storage.ts:36-43` |
| [`removeStoreItem`](lib/client/api/library.ts.md#interface-removeStoreItem) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/library.ts:36-38` |
| [`removeStoreItem`](lib/client/api/library.ts.md#interface-removeStoreItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:11` |
| [`removeThreadTurn`](lib/client/api/threads.ts.md#interface-removeThreadTurn) | function | ×1 | ×1 | Remove `turn` and every later turn; answers them, oldest first. The engine emits no item removal, so after a non-dry… | `src/frontend/lib/client/api/threads.ts:231-236` |
| [`removeThreadTurn`](lib/client/api/threads.ts.md#interface-removeThreadTurn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`removeWorktree`](lib/client/api/git.ts.md#interface-removeWorktree) | function | ×1 | ×2 | Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off. | `src/frontend/lib/client/api/git.ts:24-26` |
| [`removeWorktree`](lib/client/api/git.ts.md#interface-removeWorktree) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:11` |
| [`renameProject`](lib/client/api/projects.ts.md#interface-renameProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:38-40` |
| [`renameProject`](lib/client/api/projects.ts.md#interface-renameProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:11` |
| [`renameSessionRow`](lib/client/state/sessionRows.ts.md#interface-renameSessionRow) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`renameSessionRow`](lib/client/state/sessionRows.ts.md#interface-renameSessionRow) | function | ×1 | ×1 | Names the session, also in Pi's terminal. | `src/frontend/lib/client/state/sessionRows.ts:392-395` |
| [`renameThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-renameThreadWorkspace) | function | ×1 | ×1 | Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or… | `src/frontend/lib/client/api/threadWorkspace.ts:39-41` |
| [`renameThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-renameThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:11` |
| [`renameZettelkastenFolder`](lib/client/api/zettelkasten.ts.md#interface-renameZettelkastenFolder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:51-53` |
| [`renameZettelkastenFolder`](lib/client/api/zettelkasten.ts.md#interface-renameZettelkastenFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:11` |
| [`renderCanvasTextToJpeg`](lib/canvasRender.ts.md#interface-renderCanvasTextToJpeg) | function | ×1 | ×1 | Rasterize saved canvas text into a JPEG without its windows, or null when it holds no ink, text or images. | `src/frontend/lib/canvasRender.ts:20-27` |
| [`renderStrokesToJpeg`](lib/canvasExport.ts.md#interface-renderStrokesToJpeg) | function | ×1 | ×1 |  | `src/frontend/lib/canvasExport.ts:219-226` |
| [`reopenFindings`](lib/client/api/findings.ts.md#interface-reopenFindings) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:40-42` |
| [`reopenFindings`](lib/client/api/findings.ts.md#interface-reopenFindings) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:11` |
| [`replaceScheduledTask`](lib/client/api/schedules.ts.md#interface-replaceScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:15-17` |
| [`replaceScheduledTask`](lib/client/api/schedules.ts.md#interface-replaceScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:11` |
| [`repoMapExplorerUrl`](lib/client/urls.ts.md#interface-repoMapExplorerUrl) | re-export | ×1 | ×2 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:6` |
| [`repoMapExplorerUrl`](lib/client/urls.ts.md#interface-repoMapExplorerUrl) | function | ×1 | ×2 | The repo-map explorer's page on `repository`, by its name in the repo map. | `src/frontend/lib/client/urls.ts:68-70` |
| [`requestRoutes`](lib/domain/edgeRouting.ts.md#interface-requestRoutes) | function | ×1 | ×1 | Routes in the background, in the order asked; null when routing is unavailable or failed. A router's worker starts with… | `src/frontend/lib/domain/edgeRouting.ts:67-71` |
| [`resetProviderUsage`](lib/client/api/system.ts.md#interface-resetProviderUsage) | function | ×1 | ×1 | Spend a banked rate-limit reset of `account`, which Pi must still use; a repeated `requestId` spends it once. | `src/frontend/lib/client/api/system.ts:23-26` |
| [`resetProviderUsage`](lib/client/api/system.ts.md#interface-resetProviderUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`resetResources`](lib/client/state/resource.ts.md#interface-resetResources) | function | ×1 | ×1 | Forget every resource's value and read in progress without notifying, so one test's values never reach the next. | `src/frontend/lib/client/state/resource.ts:235-238` |
| [`restoreHistory`](lib/domain/canvasDocument.ts.md#interface-restoreHistory) | function | ×1 | ×2 | Replay a recorded delta onto the live doc. A change is skipped when its entity was edited since (no longer equals the… | `src/frontend/lib/domain/canvasDocument.ts:326-360` |
| [`retryWhenStale`](lib/client/state/resource.ts.md#interface-retryWhenStale) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:27` |
| [`retryWhenStale`](lib/client/state/resource.ts.md#interface-retryWhenStale) | function | ×1 | ×1 | Run `read` once at the next `revalidateStale`, unless `signal` aborted by then. | `src/frontend/lib/client/state/resource.ts:222-227` |
| [`revalidateCheckout`](lib/client/state/resources.ts.md#interface-revalidateCheckout) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`revalidateCheckout`](lib/client/state/resources.ts.md#interface-revalidateCheckout) | function | ×1 | ×1 | Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs… | `src/frontend/lib/client/state/resources.ts:218-221` |
| [`revalidateOnActivation`](lib/client/state/resources.ts.md#interface-revalidateOnActivation) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`revalidateOnActivation`](lib/client/state/resources.ts.md#interface-revalidateOnActivation) | function | ×1 | ×1 | Read again what changes without a change event, once a tab comes to the front. Tabs calling it in one task share one… | `src/frontend/lib/client/state/resources.ts:210-215` |
| [`revealHit`](lib/findInPage.ts.md#interface-revealHit) | function | ×1 | ×1 | Center `hit` in every scroll container and camera surface around it that does not show it. What lies above `clearTop`… | `src/frontend/lib/findInPage.ts:334-364` |
| [`reviewThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-reviewThreadWorkspace) | function | ×1 | ×1 | Start the review of the thread's workspace. | `src/frontend/lib/client/api/threadWorkspace.ts:24-26` |
| [`reviewThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-reviewThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:11` |
| [`reviewsText`](lib/factory-answers/detail-text.ts.md#interface-reviewsText) | function | ×1 | ×1 | A wave's task reviews, then its own passes, each in the given order. | `src/frontend/lib/factory-answers/detail-text.ts:43-48` |
| [`revokeShare`](lib/client/api/shareLinks.ts.md#interface-revokeShare) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:33-36` |
| [`revokeShare`](lib/client/api/shareLinks.ts.md#interface-revokeShare) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:11` |
| [`roundedPath`](lib/domain/edgeRouting.ts.md#interface-roundedPath) | function | ×1 | ×2 | A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment. | `src/frontend/lib/domain/edgeRouting.ts:284-299` |
| [`runScheduledTask`](lib/client/api/schedules.ts.md#interface-runScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:23-25` |
| [`runScheduledTask`](lib/client/api/schedules.ts.md#interface-runScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:11` |
| [`runThreadShell`](lib/client/api/threads.ts.md#interface-runThreadShell) | function | ×1 | ×1 | Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next… | `src/frontend/lib/client/api/threads.ts:166-169` |
| [`runThreadShell`](lib/client/api/threads.ts.md#interface-runThreadShell) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`saveClaudeApiKey`](lib/client/api/system.ts.md#interface-saveClaudeApiKey) | function | ×1 | ×1 | Store or replace the API key of `account`; its credit of `monthlyUsd` renews on `renewalDay` of each month. | `src/frontend/lib/client/api/system.ts:46-48` |
| [`saveClaudeApiKey`](lib/client/api/system.ts.md#interface-saveClaudeApiKey) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`saveMachines`](lib/client/api/system.ts.md#interface-saveMachines) | function | ×1 | ×1 | Replace the whole list. | `src/frontend/lib/client/api/system.ts:139-141` |
| [`saveMachines`](lib/client/api/system.ts.md#interface-saveMachines) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`saveModelDefaults`](lib/client/api/models.ts.md#interface-saveModelDefaults) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:29-31` |
| [`saveModelDefaults`](lib/client/api/models.ts.md#interface-saveModelDefaults) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:11` |
| [`saveModelProviders`](lib/client/api/models.ts.md#interface-saveModelProviders) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:14-19` |
| [`saveModelProviders`](lib/client/api/models.ts.md#interface-saveModelProviders) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:11` |
| [`saveModelTabOrder`](lib/client/api/models.ts.md#interface-saveModelTabOrder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:21-23` |
| [`saveModelTabOrder`](lib/client/api/models.ts.md#interface-saveModelTabOrder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:11` |
| [`savePrompt`](lib/client/api/models.ts.md#interface-savePrompt) | function | ×1 | ×1 | Save the prompt `slug`, over the stored one when it exists. | `src/frontend/lib/client/api/models.ts:56-58` |
| [`savePrompt`](lib/client/api/models.ts.md#interface-savePrompt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:11` |
| [`savePromptOrder`](lib/client/api/models.ts.md#interface-savePromptOrder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:65-67` |
| [`savePromptOrder`](lib/client/api/models.ts.md#interface-savePromptOrder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:11` |
| [`scheduleOf`](lib/domain/schedules.ts.md#interface-scheduleOf) | function | ×1 | ×1 | The schedule a draft stands for, null while a field it needs is empty. | `src/frontend/lib/domain/schedules.ts:77-90` |
| [`searchRootFiles`](lib/client/api/fileroots.ts.md#interface-searchRootFiles) | function | ×1 | ×2 | The files that match `query` best, ranked on the host; only those in `folder` when given. A blank query prepares the… | `src/frontend/lib/client/api/fileroots.ts:15-18` |
| [`searchRootFiles`](lib/client/api/fileroots.ts.md#interface-searchRootFiles) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:11` |
| [`section`](lib/factory-answers/detail-text.ts.md#interface-section) | function | ×1 | ×1 |  | `src/frontend/lib/factory-answers/detail-text.ts:20-22` |
| [`segmentsHead`](lib/answerSegments.ts.md#interface-segmentsHead) | function | ×1 | ×1 | The first segments, up to a collapsed card's share of answer text; reasoning does not count. | `src/frontend/lib/answerSegments.ts:60-74` |
| [`selectThreadPreview`](lib/client/api/threadWorkspace.ts.md#interface-selectThreadPreview) | function | ×1 | ×1 | Start the preview of the thread's open workspace: the user opens it. | `src/frontend/lib/client/api/threadWorkspace.ts:44-46` |
| [`selectThreadPreview`](lib/client/api/threadWorkspace.ts.md#interface-selectThreadPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:11` |
| [`sendModeOf`](lib/workbenchLead.ts.md#interface-sendModeOf) | function | ×1 | ×1 | How a send is delivered: a new turn while idle, else steered into the running one or queued after it. | `src/frontend/lib/workbenchLead.ts:73-76` |
| [`serializeCanvasDoc`](lib/domain/canvasDocument.ts.md#interface-serializeCanvasDoc) | function | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:246-248` |
| [`sessionForest`](lib/client/state/sessionRows.ts.md#interface-sessionForest) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`sessionForest`](lib/client/state/sessionRows.ts.md#interface-sessionForest) | function | ×1 | ×1 | Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root. | `src/frontend/lib/client/state/sessionRows.ts:101-112` |
| [`sessionSkillText`](lib/domain/threads.ts.md#interface-sessionSkillText) | function | ×1 | ×1 | `text` with a `$&lt;name>` call of a skill only the session itself offers as `/skill:&lt;name>`, how the harness expands it. | `src/frontend/lib/domain/threads.ts:252-255` |
| [`setAmbientCanvas`](lib/ambientCanvas.ts.md#interface-setAmbientCanvas) | function | ×1 | ×2 |  | `src/frontend/lib/ambientCanvas.ts:10-13` |
| [`setProjectArchived`](lib/client/api/projects.ts.md#interface-setProjectArchived) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:34-36` |
| [`setProjectArchived`](lib/client/api/projects.ts.md#interface-setProjectArchived) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:11` |
| [`shareLinkUrl`](lib/client/api/shareLinks.ts.md#interface-shareLinkUrl) | function | ×1 | ×1 | The page opening a link. The secret rides in the fragment, which browsers never send to the page's host. | `src/frontend/lib/client/api/shareLinks.ts:51-53` |
| [`shareLinkUrl`](lib/client/api/shareLinks.ts.md#interface-shareLinkUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:11` |
| [`sharedCanvasEndpoint`](lib/client/api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:46-48` |
| [`sharedCanvasEndpoint`](lib/client/api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:11` |
| [`sharedContentUrl`](lib/client/api/shareLinks.ts.md#interface-sharedContentUrl) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:42-44` |
| [`sharedContentUrl`](lib/client/api/shareLinks.ts.md#interface-sharedContentUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:11` |
| [`shutdownKernel`](lib/client/api/jupyter.ts.md#interface-shutdownKernel) | function | ×1 | ×1 | Shut the kernel of the notebook at `path` down, whether or not one runs. | `src/frontend/lib/client/api/jupyter.ts:16-18` |
| [`shutdownKernel`](lib/client/api/jupyter.ts.md#interface-shutdownKernel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/jupyter.ts | `src/frontend/lib/client/index.ts:11` |
| [`signOut`](lib/client/api/logins.ts.md#interface-signOut) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/logins.ts:36-38` |
| [`signOut`](lib/client/api/logins.ts.md#interface-signOut) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:11` |
| [`startFactoryPreview`](lib/client/api/factory.ts.md#interface-startFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/factory.ts:49-51` |
| [`startFactoryPreview`](lib/client/api/factory.ts.md#interface-startFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:11` |
| [`startFindingsCleanUp`](lib/client/api/findings.ts.md#interface-startFindingsCleanUp) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:44-46` |
| [`startFindingsCleanUp`](lib/client/api/findings.ts.md#interface-startFindingsCleanUp) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:11` |
| [`startKernel`](lib/client/api/jupyter.ts.md#interface-startKernel) | function | ×1 | ×2 | Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one. | `src/frontend/lib/client/api/jupyter.ts:11-13` |
| [`startKernel`](lib/client/api/jupyter.ts.md#interface-startKernel) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/jupyter.ts | `src/frontend/lib/client/index.ts:11` |
| [`startRedeploy`](lib/client/api/system.ts.md#interface-startRedeploy) | function | ×1 | ×1 | Start the production redeploy, the backend restarts shortly after. Host-access logins only. | `src/frontend/lib/client/api/system.ts:117-119` |
| [`startRedeploy`](lib/client/api/system.ts.md#interface-startRedeploy) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`startSignIn`](lib/client/api/logins.ts.md#interface-startSignIn) | function | ×1 | ×1 | Start a sign-in, which cancels a running one of the same login. It asks nothing yet: read it again for its questions. | `src/frontend/lib/client/api/logins.ts:18-20` |
| [`startSignIn`](lib/client/api/logins.ts.md#interface-startSignIn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:11` |
| [`steerThreadMessage`](lib/client/api/threads.ts.md#interface-steerThreadMessage) | function | ×1 | ×1 | Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`. | `src/frontend/lib/client/api/threads.ts:250-253` |
| [`steerThreadMessage`](lib/client/api/threads.ts.md#interface-steerThreadMessage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`steppedRoute`](lib/domain/edgeRouting.ts.md#interface-steppedRoute) | function | ×1 | ×1 | A right-angled route from the right side of `source` to the left side of `target` that steps past the columns in… | `src/frontend/lib/domain/edgeRouting.ts:194-210` |
| [`stopFactoryPreview`](lib/client/api/factory.ts.md#interface-stopFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/factory.ts:53-55` |
| [`stopFactoryPreview`](lib/client/api/factory.ts.md#interface-stopFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:11` |
| [`stopThreadPreview`](lib/client/api/threadWorkspace.ts.md#interface-stopThreadPreview) | function | ×1 | ×1 | Stop the preview until the user or the agent opens it again. | `src/frontend/lib/client/api/threadWorkspace.ts:54-56` |
| [`stopThreadPreview`](lib/client/api/threadWorkspace.ts.md#interface-stopThreadPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:11` |
| [`storeWorkbenchDiagram`](lib/client/api/workbench.ts.md#interface-storeWorkbenchDiagram) | function | ×1 | ×1 | Store a diagram's drawing (`drawDiagramForPrint`) as PDF next to the LaTeX file at *path*, its file named after *name*. | `src/frontend/lib/client/api/workbench.ts:43-45` |
| [`storeWorkbenchDiagram`](lib/client/api/workbench.ts.md#interface-storeWorkbenchDiagram) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:11` |
| [`storeWorkbenchImage`](lib/client/api/workbench.ts.md#interface-storeWorkbenchImage) | function | ×1 | ×1 | Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder… | `src/frontend/lib/client/api/workbench.ts:31-35` |
| [`storeWorkbenchImage`](lib/client/api/workbench.ts.md#interface-storeWorkbenchImage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:11` |
| [`storeWorkbenchPlot`](lib/client/api/workbench.ts.md#interface-storeWorkbenchPlot) | function | ×1 | ×1 | Store the saved plot *plot* as a still image next to the workbench file at *path*: a PDF for LaTeX, a PNG for Markdown. | `src/frontend/lib/client/api/workbench.ts:38-40` |
| [`storeWorkbenchPlot`](lib/client/api/workbench.ts.md#interface-storeWorkbenchPlot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:11` |
| [`storeZettelkastenPlot`](lib/client/api/zettelkasten.ts.md#interface-storeZettelkastenPlot) | function | ×1 | ×1 | Store the saved plot *plot* as a still image for the notes, resolving to the Markdown that shows it in any of them. | `src/frontend/lib/client/api/zettelkasten.ts:33-35` |
| [`storeZettelkastenPlot`](lib/client/api/zettelkasten.ts.md#interface-storeZettelkastenPlot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:11` |
| [`stretchedRoute`](lib/domain/edgeRouting.ts.md#interface-stretchedRoute) | function | ×1 | ×1 | A right-angled route whose cards moved: its ends stay attached and its segments right-angled, cards in the way are… | `src/frontend/lib/domain/edgeRouting.ts:125-148` |
| [`strokeOutlinePath`](lib/drawing.ts.md#interface-strokeOutlinePath) | function | ×1 | ×2 | SVG path of a freehand stroke's outline. Returns "" when the stroke is too short to outline. | `src/frontend/lib/drawing.ts:75-77` |
| [`submitCanvasMutations`](lib/client/api/canvases.ts.md#interface-submitCanvasMutations) | function | ×1 | ×1 | Resolves with the revision holding these mutations; the stream delivers their content. | `src/frontend/lib/client/api/canvases.ts:51-53` |
| [`submitCanvasMutations`](lib/client/api/canvases.ts.md#interface-submitCanvasMutations) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:11` |
| [`subscribeAmbientCanvas`](lib/ambientCanvas.ts.md#interface-subscribeAmbientCanvas) | function | ×1 | ×1 |  | `src/frontend/lib/ambientCanvas.ts:19-22` |
| [`subscribeConnectionState`](lib/client/streams/connection.ts.md#interface-subscribeConnectionState) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/connection.ts | `src/frontend/lib/client/index.ts:15` |
| [`subscribeConnectionState`](lib/client/streams/connection.ts.md#interface-subscribeConnectionState) | function | ×1 | ×1 | Call `listener` whenever the aggregate `connectionState()` changes. Returns the unsubscribe. | `src/frontend/lib/client/streams/connection.ts:81-86` |
| [`subscribeReadMarks`](lib/client/state/sessionRows.ts.md#interface-subscribeReadMarks) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`subscribeReadMarks`](lib/client/state/sessionRows.ts.md#interface-subscribeReadMarks) | function | ×1 | ×1 | Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe. | `src/frontend/lib/client/state/sessionRows.ts:192-201` |
| [`subscribeToChanges`](lib/client/streams/changes.ts.md#interface-subscribeToChanges) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/changes.ts | `src/frontend/lib/client/index.ts:14` |
| [`subscribeToChanges`](lib/client/streams/changes.ts.md#interface-subscribeToChanges) | function | ×1 | ×1 | Subscribe to this user's change feed, to other devices' changes only unless `ownDevice`. Returns an unsubscribe… | `src/frontend/lib/client/streams/changes.ts:118-128` |
| [`switchClaudeAccount`](lib/client/api/system.ts.md#interface-switchClaudeAccount) | function | ×1 | ×1 | Have Pi use another subscription, on every host and in running threads too. | `src/frontend/lib/client/api/system.ts:29-31` |
| [`switchClaudeAccount`](lib/client/api/system.ts.md#interface-switchClaudeAccount) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`takeBackThreadMessage`](lib/client/api/threads.ts.md#interface-takeBackThreadMessage) | function | ×1 | ×2 | Take a waiting message off the queue and answer its content; 409 once the agent is taking it, 404 once it is gone. | `src/frontend/lib/client/api/threads.ts:244-247` |
| [`takeBackThreadMessage`](lib/client/api/threads.ts.md#interface-takeBackThreadMessage) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:11` |
| [`taskText`](lib/factory-answers/detail-text.ts.md#interface-taskText) | function | ×1 | ×1 | A task's brief, final message and open question, then what was said to and by its agent, oldest first: every message to… | `src/frontend/lib/factory-answers/detail-text.ts:108-122` |
| [`templateSetsResource`](lib/client/state/resources.ts.md#interface-templateSetsResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`templateSetsResource`](lib/client/state/resources.ts.md#interface-templateSetsResource) | constant | ×1 | ×1 | The LaTeX template sets a new file can start from. | `src/frontend/lib/client/state/resources.ts:164` |
| [`terminalSessionUrl`](lib/client/urls.ts.md#interface-terminalSessionUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:6` |
| [`terminalSessionUrl`](lib/client/urls.ts.md#interface-terminalSessionUrl) | function | ×1 | ×1 | WebSocket for one shell terminal session, see `backend/routes/terminal.py`. | `src/frontend/lib/client/urls.ts:97-99` |
| [`themeColors`](lib/theme/customTheme.ts.md#interface-themeColors) | function | ×1 | ×3 | The colors `theme` gives one mode. | `src/frontend/lib/theme/customTheme.ts:218-230` |
| [`threadOfSession`](lib/client/state/sessionRows.ts.md#interface-threadOfSession) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`threadOfSession`](lib/client/state/sessionRows.ts.md#interface-threadOfSession) | function | ×1 | ×2 | The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is… | `src/frontend/lib/client/state/sessionRows.ts:364-368` |
| [`threadUsageResource`](lib/client/state/threadUsage.ts.md#interface-threadUsageResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadUsage.ts | `src/frontend/lib/client/index.ts:32` |
| [`threadUsageResource`](lib/client/state/threadUsage.ts.md#interface-threadUsageResource) | function | ×1 | ×1 |  | `src/frontend/lib/client/state/threadUsage.ts:25-27` |
| [`toCss`](lib/theme/customTheme.ts.md#interface-toCss) | constant | ×1 | ×13 |  | `src/frontend/lib/theme/customTheme.ts:132` |
| [`toSplitRows`](lib/diff.ts.md#interface-toSplitRows) | function | ×1 | ×1 | Pair each run of removed lines with the added run after it, context lines appear on both sides. | `src/frontend/lib/diff.ts:78-94` |
| [`toggled`](lib/utils.ts.md#interface-toggled) | function | ×1 | ×2 | Copy of `set` with `value` removed when present, added otherwise. | `src/frontend/lib/utils.ts:73-77` |
| [`toolPayload`](lib/toolCalls.ts.md#interface-toolPayload) | function | ×1 | ×2 | The only place a tool name is read. Another citing tool joins the `sources` case. | `src/frontend/lib/toolCalls.ts:18-51` |
| [`topicTree`](lib/client/api/memory.ts.md#interface-topicTree) | function | ×1 | ×1 | The topics below `path` with all levels under them, the whole tree without it. | `src/frontend/lib/client/api/memory.ts:7-9` |
| [`topicTree`](lib/client/api/memory.ts.md#interface-topicTree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/memory.ts | `src/frontend/lib/client/index.ts:11` |
| [`transcribeDictation`](lib/client/api/system.ts.md#interface-transcribeDictation) | function | ×1 | ×2 | Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence. | `src/frontend/lib/client/api/system.ts:110-114` |
| [`transcribeDictation`](lib/client/api/system.ts.md#interface-transcribeDictation) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:11` |
| [`turnKeyOf`](lib/findInPage.ts.md#interface-turnKeyOf) | function | ×1 | ×3 | The key of the turn `hit` is in, undefined outside of every column. | `src/frontend/lib/findInPage.ts:63-65` |
| [`watchFiles`](lib/client/streams/fileWatch.ts.md#interface-watchFiles) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/fileWatch.ts | `src/frontend/lib/client/index.ts:17` |
| [`watchFiles`](lib/client/streams/fileWatch.ts.md#interface-watchFiles) | function | ×1 | ×1 | Follow the disk changes of absolute files and folders until the returned function is called. | `src/frontend/lib/client/streams/fileWatch.ts:177-191` |
| [`watchPlugin`](lib/client/streams/pluginLive.ts.md#interface-watchPlugin) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/pluginLive.ts | `src/frontend/lib/client/index.ts:19` |
| [`watchPlugin`](lib/client/streams/pluginLive.ts.md#interface-watchPlugin) | function | ×1 | ×1 | Report the plugin's events to `onEvent` until the returned function is called. | `src/frontend/lib/client/streams/pluginLive.ts:20-39` |
| [`watchSessionRows`](lib/client/state/sessionRows.ts.md#interface-watchSessionRows) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:29` |
| [`watchSessionRows`](lib/client/state/sessionRows.ts.md#interface-watchSessionRows) | function | ×1 | ×1 | Keep every session row list live while anything watches; returns the stop. | `src/frontend/lib/client/state/sessionRows.ts:330-340` |
| [`watchThreadWorkspace`](lib/client/state/threadWorkspace.ts.md#interface-watchThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:33` |
| [`watchThreadWorkspace`](lib/client/state/threadWorkspace.ts.md#interface-watchThreadWorkspace) | function | ×1 | ×1 | Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this… | `src/frontend/lib/client/state/threadWorkspace.ts:97-111` |
| [`withoutFileLead`](lib/workbenchLead.ts.md#interface-withoutFileLead) | function | ×1 | ×1 | `text` without the `File:`, `Project:`, `Canvas:`, `Text:` or `Templates:` lines a lead put in front of a first… | `src/frontend/lib/workbenchLead.ts:39-41` |
| [`withoutToolHeading`](lib/domain/fileContent.ts.md#interface-withoutToolHeading) | function | ×1 | ×1 | A diagram tool's document without its heading, for a view that has no room for it. | `src/frontend/lib/domain/fileContent.ts:45-47` |
| [`workbenchLead`](lib/workbenchLead.ts.md#interface-workbenchLead) | function | ×1 | ×1 | The lead of `chat`: the `named` lines naming the file, then a ready PDF text's `Text:` line, then the LaTeX template… | `src/frontend/lib/workbenchLead.ts:44-49` |
| [`worktreesKey`](lib/client/state/resources.ts.md#interface-worktreesKey) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`worktreesKey`](lib/client/state/resources.ts.md#interface-worktreesKey) | constant | ×1 | ×2 | The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too. | `src/frontend/lib/client/state/resources.ts:155` |
| [`worktreesResource`](lib/client/state/resources.ts.md#interface-worktreesResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:28` |
| [`worktreesResource`](lib/client/state/resources.ts.md#interface-worktreesResource) | constant | ×1 | ×2 | Worktrees of each mount, by `worktreesKey`. | `src/frontend/lib/client/state/resources.ts:158-161` |
| [`writeDeviceSetting`](lib/settings/deviceSettings.ts.md#interface-writeDeviceSetting) | function | ×1 | ×2 | Set one device setting from outside a component. | `src/frontend/lib/settings/deviceSettings.ts:112-114` |
| [`writeDocument`](lib/client/api/documents.ts.md#interface-writeDocument) | function | ×1 | ×1 | Save the document `name`, over the stored one when it exists. | `src/frontend/lib/client/api/documents.ts:72-76` |
| [`writeDocument`](lib/client/api/documents.ts.md#interface-writeDocument) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:11` |
| [`writeReference`](lib/client/api/references.ts.md#interface-writeReference) | function | ×1 | ×1 | Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`) and tell every open view of it. | `src/frontend/lib/client/api/references.ts:44-50` |
| [`writeReference`](lib/client/api/references.ts.md#interface-writeReference) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/references.ts | `src/frontend/lib/client/index.ts:12` |
| [`writtenNoteOf`](lib/domain/threads.ts.md#interface-writtenNoteOf) | function | ×1 | ×1 | The zettelkasten note a part's content says was written, null for any other content. | `src/frontend/lib/domain/threads.ts:413-418` |
| [`zettelkastenFolders`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenFolders) | function | ×1 | ×1 | The names of all folders, the empty ones too. | `src/frontend/lib/client/api/zettelkasten.ts:43-45` |
| [`zettelkastenFolders`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenFolders) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:11` |
| [`zettelkastenNotes`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenNotes) | function | ×1 | ×2 | The notes that hold every word of `query`, the last changed first; all of them for an empty one. | `src/frontend/lib/client/api/zettelkasten.ts:11-13` |
| [`zettelkastenNotes`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenNotes) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:11` |
| [`zoomCamera`](lib/domain/viewport.ts.md#interface-zoomCamera) | function | ×1 | ×2 | Scale the camera by `factor`. A "cursor" anchor keeps the world point under `cursor` fixed on screen. | `src/frontend/lib/domain/viewport.ts:42-58` |

**`cn`** · `src/frontend/lib/utils.ts:8-10` · function · ×153 files · ×439 uses

```ts
export function cn(...inputs: ClassValue[])
```

**`errorMessage`** · `src/frontend/lib/utils.ts:34-36` · function · ×63 files · ×88 uses

```ts
export function errorMessage(cause: unknown, fallback: string): string
```

Message of `cause` when it is an `Error` with a non-empty message, else `fallback`.

**`describeError`** · `src/frontend/lib/utils.ts:29-31` · function · ×53 files · ×69 uses

```ts
export function describeError(error: unknown): string
```

Message of an `Error`, else the string form of `error`.

**`baseName`** · `src/frontend/lib/paths.ts:2-5` · function · ×47 files · ×76 uses

```ts
export function baseName(path: string): string
```

Return the last segment of a slash-separated path.

**`cancelInteraction`** · `src/frontend/lib/perf/index.ts:17` · re-export · ×35 files · ×60 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](lib/perf/interactions.ts.md#interface-cancelInteraction)

**`cancelInteraction`** · `src/frontend/lib/perf/interactions.ts:153-155` · function · ×35 files · ×60 uses

```ts
export function cancelInteraction(name: InteractionName): void
```

Drop a running `name`, e.g. of a picker closed before its preview came.

**`interactionPainted`** · `src/frontend/lib/perf/index.ts:17` · re-export · ×26 files · ×43 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](lib/perf/interactions.ts.md#interface-interactionPainted)

**`interactionPainted`** · `src/frontend/lib/perf/interactions.ts:114-123` · function · ×26 files · ×43 uses

```ts
export function interactionPainted(name: InteractionName, step: Step, { key, count }: { key?: string; count?: number } = {}): void
```

Record `step` of a running `name` after the next paint, once; call it from an effect that committed the step's content.

**`Attachment`** · `src/frontend/lib/domain/types.ts:19-38` · interface · ×23 files · ×102 uses

```ts
export interface Attachment
```

**`Point`** · `src/frontend/lib/domain/edgeBend.ts:5` · interface · ×22 files · ×75 uses

```ts
export interface Point
```

**`Point`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×21 files · ×71 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](lib/domain/edgeBend.ts.md#interface-Point)

**`ApiError`** · `src/frontend/lib/client/http/request.ts:21-26` · class · ×20 files · ×28 uses

```ts
export class ApiError extends Error
```

Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and
`detail` of a `{detail: {code, message, detail?}}` body (the factory core's refusals).

**`ApiError`** · `src/frontend/lib/client/index.ts:11` · re-export · ×20 files · ×28 uses

Defined in [`src/frontend/lib/client/http/request.ts`](lib/client/http/request.ts.md#interface-ApiError)

**`callFactory`** · `src/frontend/lib/client/api/factory.ts:20-30` · function · ×20 files · ×34 uses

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

**`callFactory`** · `src/frontend/lib/client/index.ts:11` · re-export · ×20 files · ×34 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](lib/client/api/factory.ts.md#interface-callFactory)

**`startInteraction`** · `src/frontend/lib/perf/index.ts:17` · re-export · ×20 files · ×29 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](lib/perf/interactions.ts.md#interface-startInteraction)

**`startInteraction`** · `src/frontend/lib/perf/interactions.ts:91-100` · function · ×20 files · ×29 uses

```ts
export function startInteraction(name: InteractionName, { key }: { key?: string } = {}): void
```

Start `name` at the press being handled, else now, in place of a running one; `key` tells two targets apart.

**`LiveThreadState`** · `src/frontend/lib/client/index.ts:26` · re-export · ×19 files · ×63 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](lib/client/state/liveThread.ts.md#interface-LiveThreadState)

**`LiveThreadState`** · `src/frontend/lib/client/state/liveThread.ts:65-76` · interface · ×19 files · ×63 uses

```ts
export interface LiveThreadState
```

**`DEVICE_SETTINGS`** · `src/frontend/lib/settings/deviceSettings.ts:64-99` · constant · ×18 files · ×29 uses

```ts
export const DEVICE_SETTINGS
```

**`isModKey`** · `src/frontend/lib/utils.ts:46-48` · function · ×17 files · ×17 uses

```ts
export function isModKey(event: { ctrlKey: boolean; metaKey: boolean }): boolean
```

True when Ctrl or Cmd is held, the platform-neutral shortcut modifier.

**`formatCost`** · `src/frontend/lib/domain/factory.ts:264-266` · function · ×16 files · ×25 uses

```ts
export function formatCost(dollars: MaybeKnown): string
```

`$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two.

**`liveThread`** · `src/frontend/lib/client/index.ts:26` · re-export · ×16 files · ×20 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](lib/client/state/liveThread.ts.md#interface-liveThread)

**`liveThread`** · `src/frontend/lib/client/state/liveThread.ts:125-132` · function · ×16 files · ×20 uses

```ts
export function liveThread(threadId: string): LiveThread
```

The thread's live state, shared by every view of it.

**`CanvasDocument`** · `src/frontend/lib/domain/canvasDocument.ts:78-85` · interface · ×15 files · ×51 uses

```ts
export interface CanvasDocument
```

**`createStore`** · `src/frontend/lib/store.ts:8-22` · function · ×15 files · ×19 uses

```ts
export function createStore<T>(initial: T): Store<T>
```

**`formatDuration`** · `src/frontend/lib/domain/factory.ts:277-284` · function · ×15 files · ×32 uses

```ts
export function formatDuration(ms: MaybeKnown): string
```

`42s`, `12m 34s`, `1h 5m`.

**`isInside`** · `src/frontend/lib/paths.ts:85-88` · function · ×15 files · ×25 uses

```ts
export function isInside(path: string, root: string): boolean
```

Whether `path` is `root` or below it, `/a/foobar` is not inside `/a/foo`.

**`isRecord`** · `src/frontend/lib/utils.ts:80-82` · function · ×14 files · ×43 uses

```ts
export function isRecord<V = unknown>(value: unknown): value is Record<string, V>
```

True for a plain object (not null, not an array), its values typed `V`: the shape check before reading parsed JSON.

**`dirName`** · `src/frontend/lib/paths.ts:8-11` · function · ×13 files · ×20 uses

```ts
export function dirName(path: string): string
```

Return everything before the last slash, or "" when there is none.

**`FactoryTask`** · `src/frontend/lib/domain/factory.ts:116` · type · ×12 files · ×40 uses

```ts
export type FactoryTask
```

A task as a list shows it: a row of `tasks.list`, all its parser checks. The whole tasks an older factory lists are rows too.
What it lacks (branch, session, last message) is in `FactoryTaskDetail`.

**`ThreadItem`** · `src/frontend/lib/client/index.ts:31` · re-export · ×12 files · ×61 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadItem)

**`ThreadItem`** · `src/frontend/lib/domain/threads.ts:199-222` · type · ×12 files · ×61 uses

```ts
export type ThreadItem
```

The engine-neutral transcript item every agent view renders (contract thread-view).

**`ThreadSummary`** · `src/frontend/lib/domain/threads.ts:236` · type · ×12 files · ×22 uses

```ts
export type ThreadSummary
```

A thread as lists and headers show it; `role` is null or absent for a plain coding thread.
`harnessSessionId` is the harness's own id of the session (Pi's, Claude's), null or absent until the harness started it; the factory files a
thread's work under it. `isSupervisor`: it started a factory wave.
`imported` is set for a thread made from an old Pi or OMP session (contract imported-threads): its old history comes from `/history`.

**`useDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:117-121` · function · ×12 files · ×15 uses

```ts
export function useDeviceSetting<T>(setting: DeviceSetting<T>): [T, (value: T) => void]
```

One device setting's value and its setter, in sync across components and tabs.

**`useUserSetting`** · `src/frontend/lib/settings/userSettings.ts:222-225` · function · ×12 files · ×18 uses

```ts
export function useUserSetting<K extends UserSettingName>(name: K): [UserSettings[K], (value: UserSettings[K]) => void]
```

One setting's value for the user and its setter; re-renders when it changes.

**`StrokeData`** · `src/frontend/lib/drawing.ts:6-16` · interface · ×11 files · ×30 uses

```ts
export interface StrokeData
```

**`fileViewerRawUrl`** · `src/frontend/lib/client/index.ts:6` · re-export · ×11 files · ×14 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-fileViewerRawUrl)

**`fileViewerRawUrl`** · `src/frontend/lib/client/urls.ts:52-55` · function · ×11 files · ×14 uses

```ts
export function fileViewerRawUrl(path: string, version = 0): string
```

Direct URL to a file's raw bytes (images, PDFs), usable as an `<img>`/PDF src; a new `version` makes the browser read a changed file again.

**`kindOf`** · `src/frontend/lib/paths.ts:60-66` · function · ×11 files · ×14 uses

```ts
export function kindOf(path: string): FileKind
```

How a file is shown: image and PDF from the raw URL, markdown rendered, anything else as text.

**`loadFileViewerText`** · `src/frontend/lib/client/api/fileroots.ts:83-86` · function · ×11 files · ×18 uses

```ts
export async function loadFileViewerText(path: string): Promise<string>
```

Read a file's text content (markdown / unknown-treated-as-text).

**`loadFileViewerText`** · `src/frontend/lib/client/index.ts:11` · re-export · ×11 files · ×18 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-loadFileViewerText)

**`platform`** · `src/frontend/lib/platform/index.ts:52` · constant · ×11 files · ×22 uses

```ts
export const platform: Platform
```

**`shortPath`** · `src/frontend/lib/paths.ts:14-16` · function · ×11 files · ×19 uses

```ts
export function shortPath(path: string): string
```

`path` with a home directory shown as `~`.

**`readStorage`** · `src/frontend/lib/storage.ts:9-15` · function · ×10 files · ×11 uses

```ts
export function readStorage(key: string): string | null
```

`localStorage.getItem(key)`, null when storage is unavailable.

**`AgentType`** · `src/frontend/lib/factory-answers/answers.ts:715` · type · ×9 files · ×22 uses

```ts
export type AgentType
```

**`Message`** · `src/frontend/lib/domain/types.ts:153-160` · type · ×9 files · ×65 uses

```ts
export type Message
```

**`SessionRow`** · `src/frontend/lib/client/index.ts:29` · re-export · ×9 files · ×49 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-SessionRow)

**`SessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:32-40` · interface · ×9 files · ×49 uses

```ts
export interface SessionRow
```

One row of a session list: a thread.

**`BrainstormRef`** · `src/frontend/lib/domain/brainstorm.ts:93` · type · ×8 files · ×9 uses

```ts
export type BrainstormRef
```

The repository and store of a session's brainstorm.

**`ModelRef`** · `src/frontend/lib/domain/threads.ts:92` · type · ×8 files · ×19 uses

```ts
export type ModelRef
```

The model a thread runs: harness, model id and thinking level.

**`ProjectDocument`** · `src/frontend/lib/domain/projects.ts:13-16` · type · ×8 files · ×17 uses

```ts
export type ProjectDocument
```

A project file; `name` is its display name, else its file name.
A folder entry (`mime` "inode/directory", a promoted LaTeX project) carries its file tree in `children`, null for a file.
A PDF's extraction, listed in a project, names the PDF's path in `extraction_of`.

**`ProjectListItem`** · `src/frontend/lib/domain/projects.ts:28` · type · ×8 files · ×15 uses

```ts
export type ProjectListItem
```

A listed project; `file_names` holds the display names it gives its files, by path (a file shown under its own name has none).
`folder` is its folder on disk: `linked_root`, what the user linked, else the mount named like its slug.

**`ThreadSummary`** · `src/frontend/lib/client/index.ts:31` · re-export · ×8 files · ×14 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadSummary)

**`ThreadWorkspace`** · `src/frontend/lib/domain/threads.ts:270` · type · ×8 files · ×26 uses

```ts
export type ThreadWorkspace
```

The factory workspace a thread works in: its branch, folder and state, the conflict, landing and review it has, what the backend does next by itself (`follow_up`).

**`WorkGraph`** · `src/frontend/lib/factory-answers/answers.ts:711` · type · ×8 files · ×15 uses

```ts
export type WorkGraph
```

**`isDiskPath`** · `src/frontend/lib/paths.ts:74` · constant · ×8 files · ×12 uses

```ts
export const isDiskPath
```

Disk paths are absolute, a stored key like `project/notes.md` is not and gets its change events from the sync feed.

**`isEditableTarget`** · `src/frontend/lib/utils.ts:39-43` · function · ×8 files · ×8 uses

```ts
export function isEditableTarget(target: EventTarget | null, { includeSelect = false }: { includeSelect?: boolean } = {}): boolean
```

True when `target` takes typed text: an input, a textarea, a contenteditable element, and a select with `includeSelect`.

**`isTerminalKeyEvent`** · `src/frontend/lib/utils.ts:24-26` · function · ×8 files · ×8 uses

```ts
export function isTerminalKeyEvent(event: Event): boolean
```

True for key events typed into a terminal (`data-terminal`: Neovim, the shell), which owns every key while focused.

**`EdgeStyle`** · `src/frontend/lib/domain/edgeRouting.ts:15` · type · ×7 files · ×9 uses

```ts
export type EdgeStyle
```

How connections are drawn: a preference of the window or canvas hosting the graph.

**`FACTORY_VIEWS`** · `src/frontend/lib/client/index.ts:24` · re-export · ×7 files · ×13 uses

Defined in [`src/frontend/lib/client/state/factoryViews.ts`](lib/client/state/factoryViews.ts.md#interface-FACTORY_VIEWS)

**`FACTORY_VIEWS`** · `src/frontend/lib/client/state/factoryViews.ts:43-75` · constant · ×7 files · ×13 uses

```ts
export const FACTORY_VIEWS
```

**`ModelRef`** · `src/frontend/lib/client/index.ts:31` · re-export · ×7 files · ×17 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ModelRef)

**`ModelsResponse`** · `src/frontend/lib/domain/types.ts:173` · type · ×7 files · ×16 uses

```ts
export type ModelsResponse
```

**`TakenBackMessage`** · `src/frontend/lib/client/index.ts:31` · re-export · ×7 files · ×8 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-TakenBackMessage)

**`TakenBackMessage`** · `src/frontend/lib/domain/threads.ts:89` · type · ×7 files · ×8 uses

```ts
export type TakenBackMessage
```

A waiting message taken off the queue, to change and send again.

**`Transcript`** · `src/frontend/lib/client/state/threadTypes.ts:17-24` · interface · ×7 files · ×12 uses

```ts
export interface Transcript
```

**`formatTokens`** · `src/frontend/lib/domain/factory.ts:269-274` · function · ×7 files · ×15 uses

```ts
export function formatTokens(count: MaybeKnown): string
```

`950`, `48.2k`, `3.1M`.

**`projectDocumentsResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×7 files · ×7 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-projectDocumentsResource)

**`projectDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:134-142` · constant · ×7 files · ×7 uses

```ts
export const projectDocumentsResource
```

The files each project lists, by project slug, none for a project that no longer exists.

**`refresh`** · `src/frontend/lib/client/index.ts:27` · re-export · ×7 files · ×7 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-refresh)

**`refresh`** · `src/frontend/lib/client/state/resource.ts:210-214` · function · ×7 files · ×7 uses

```ts
export async function refresh<T>(resource: Resource<T>): Promise<void>
```

`invalidate` `resource`, resolving once a value subscribers see is read again. A failed read keeps that value.

**`relativeIn`** · `src/frontend/lib/paths.ts:91-94` · function · ×7 files · ×8 uses

```ts
export function relativeIn(base: string, path: string): string
```

`path` relative to the directory `base` when below it, else unchanged.

**`sendToThread`** · `src/frontend/lib/client/api/threads.ts:158-160` · function · ×7 files · ×9 uses

```ts
export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode): Promise<void>
```

**`sendToThread`** · `src/frontend/lib/client/index.ts:11` · re-export · ×7 files · ×9 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-sendToThread)

**`workbenchKindOf`** · `src/frontend/lib/domain/workbench.ts:11-16` · function · ×7 files · ×11 uses

```ts
export function workbenchKindOf(path: string): WorkbenchKind | null
```

The workbench kind of the file at `path` by its extension: `.tex .bib .sty .cls` LaTeX, `.md` Markdown, else null.

**`writeRootFile`** · `src/frontend/lib/client/api/fileroots.ts:77-80` · function · ×7 files · ×7 uses

```ts
export async function writeRootFile(path: string, content: string, base: string | undefined): Promise<string | undefined>
```

Write a mounted file.
- With `base`, the text `content` was made from, changes the file got since are merged in and the stored text is answered;
  an `ApiError` of status 409 when they cannot be, nothing is written then: they touch the same lines, or the file is a
  `.canvas` or `.ipynb`, which is never merged
- With `base` undefined, for a caller that does not know that text, the file is overwritten whatever it holds

**`writeRootFile`** · `src/frontend/lib/client/index.ts:11` · re-export · ×7 files · ×7 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-writeRootFile)

**`writeStorage`** · `src/frontend/lib/storage.ts:18-24` · function · ×7 files · ×8 uses

```ts
export function writeStorage(key: string, value: string): void
```

`localStorage.setItem(key, value)`, silently skipped when storage is unavailable or full.

**`FileTreeNode`** · `src/frontend/lib/domain/files.ts:14` · type · ×6 files · ×20 uses

```ts
export type FileTreeNode
```

A file-root node; a root node's `mount` is the registered mount, its `path` differs when one of its worktrees is shown.

**`OutgoingImage`** · `src/frontend/lib/client/index.ts:31` · re-export · ×6 files · ×10 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-OutgoingImage)

**`OutgoingImage`** · `src/frontend/lib/domain/threads.ts:264` · type · ×6 files · ×10 uses

```ts
export type OutgoingImage
```

An image the user attaches to a message, its bytes base64-encoded.

**`PATH_COLLATOR`** · `src/frontend/lib/paths.ts:77` · constant · ×6 files · ×7 uses

```ts
export const PATH_COLLATOR
```

Natural, case-insensitive order for paths and file names ("file2" before "file10").

**`PatchLine`** · `src/frontend/lib/diff.ts:1-6` · interface · ×6 files · ×18 uses

```ts
export interface PatchLine
```

**`PiRepository`** · `src/frontend/lib/client/api/pi.ts:9` · type · ×6 files · ×21 uses

```ts
export type PiRepository
```

**`PiRepository`** · `src/frontend/lib/client/index.ts:11` · re-export · ×6 files · ×21 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](lib/client/api/pi.ts.md#interface-PiRepository)

**`Rect`** · `src/frontend/lib/domain/edgeBend.ts:7-10` · interface · ×6 files · ×15 uses

```ts
export interface Rect extends Point
```

**`Rect`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×6 files · ×15 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](lib/domain/edgeBend.ts.md#interface-Rect)

**`RootDiffFiles`** · `src/frontend/lib/domain/files.ts:60` · type · ×6 files · ×10 uses

```ts
export type RootDiffFiles
```

**`Transcript`** · `src/frontend/lib/client/index.ts:31` · re-export · ×6 files · ×9 uses

Defined in [`src/frontend/lib/client/state/threadTypes.ts`](lib/client/state/threadTypes.ts.md#interface-Transcript)

**`attachmentTraits`** · `src/frontend/lib/domain/canvasAttachments.ts:19-25` · constant · ×6 files · ×6 uses

```ts
export const attachmentTraits: Record<AttachmentKind, AttachmentTraits>
```

Everything that differs between attachment kinds, in one place.

**`capturePointerDrag`** · `src/frontend/lib/pointer.ts:13-43` · function · ×6 files · ×9 uses

```ts
export function capturePointerDrag(
  handle: HTMLElement,
  pointerId: number,
  { onMove, onEnd, pageCursor }: { onMove: (event: PointerEvent) => void; onEnd?: () => void; pageCursor?: string },
): () => void
```

Captures the pointer on `handle` and reports its moves until release, cancel or lost capture, then runs `onEnd` once.

- `pageCursor` shows that cursor on the whole page and locks text selection while dragging; without it the page stays untouched
- The returned function stops the drag early (e.g. on unmount) without calling `onEnd`

**`factoryRead`** · `src/frontend/lib/client/index.ts:23` · re-export · ×6 files · ×6 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](lib/client/state/factoryReads.ts.md#interface-factoryRead)

**`factoryRead`** · `src/frontend/lib/client/state/factoryReads.ts:206-213` · function · ×6 files · ×6 uses

```ts
export function factoryRead<A extends FactoryReadAction>({ action, params, topics }: FactoryViewRead<A>): FactoryRead<FactoryReadAnswers[A]>
```

The shared read of a view's declaration: equal action and params give the same one.

**`fileContentOf`** · `src/frontend/lib/domain/fileContent.ts:54-61` · function · ×6 files · ×6 uses

```ts
export function fileContentOf(path: string, text: string): FileContent
```

**`inkColor`** · `src/frontend/lib/drawing.ts:33-35` · function · ×6 files · ×9 uses

```ts
export function inkColor(color: string): string
```

Display colour of stored ink. The default pen (stored black) follows the theme's text colour (--ink, as the selected sidebar file).

**`isArchitecturePath`** · `src/frontend/lib/domain/architecturePaths.ts:6` · constant · ×6 files · ×8 uses

```ts
export const isArchitecturePath
```

Any `.c4` source in a project's workspace, nested folders included: `graph/<slug>/backend/api.c4`.

**`showSurface`** · `src/frontend/lib/perf/index.ts:19` · re-export · ×6 files · ×6 uses

Defined in [`src/frontend/lib/perf/view.ts`](lib/perf/view.ts.md#interface-showSurface)

**`showSurface`** · `src/frontend/lib/perf/view.ts:21-29` · function · ×6 files · ×6 uses

```ts
export function showSurface(surface: Surface, count?: number): () => void
```

Note `surface` as shown, with the `count` of what it lists; call from an effect of the view, returns the release.

**`BrainstormSpecification`** · `src/frontend/lib/domain/brainstorm.ts:61` · type · ×5 files · ×9 uses

```ts
export type BrainstormSpecification
```

**`CanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:61` · type · ×5 files · ×9 uses

```ts
export type CanvasAttachment
```

**`ChatListing`** · `src/frontend/lib/client/api/chat.ts:93` · type · ×5 files · ×16 uses

```ts
export type ChatListing
```

A chat of the login, project chats included. `historyFile` is what `loadChatHistory` and `TabManager.showChat` take.

**`ChatListing`** · `src/frontend/lib/client/index.ts:11` · re-export · ×5 files · ×16 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-ChatListing)

**`ContextBreakdown`** · `src/frontend/lib/domain/threads.ts:68` · type · ×5 files · ×13 uses

```ts
export type ContextBreakdown
```

Where the thread's context tokens go (`GET /threads/{id}/context-breakdown`); `estimated` parts are not measured.

**`FactoryBoardWave`** · `src/frontend/lib/domain/factory.ts:205` · type · ×5 files · ×16 uses

```ts
export type FactoryBoardWave
```

A row of the board's waves, with the fields the row of an older factory lacks.

**`Harness`** · `src/frontend/lib/domain/threads.ts:62` · type · ×5 files · ×8 uses

```ts
export type Harness
```

An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it cannot start threads now.

**`PlotFigure`** · `src/frontend/lib/domain/types.ts:49-53` · interface · ×5 files · ×7 uses

```ts
export interface PlotFigure
```

Plotly figure JSON exactly as `fig.to_json()` writes it; Plotly validates the interior.

**`SessionStatus`** · `src/frontend/lib/client/index.ts:29` · re-export · ×5 files · ×17 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-SessionStatus)

**`SessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:57-72` · interface · ×5 files · ×17 uses

```ts
export interface SessionStatus
```

What a row's dot shows.

**`WorkNode`** · `src/frontend/lib/factory-answers/answers.ts:690-710` · type · ×5 files · ×47 uses

```ts
export type WorkNode
```

**`ZettelkastenEntry`** · `src/frontend/lib/client/api/zettelkasten.ts:6` · type · ×5 files · ×11 uses

```ts
export type ZettelkastenEntry
```

A note as the list shows it; `name` identifies it and is what `[[name]]` links to.

**`ZettelkastenEntry`** · `src/frontend/lib/client/index.ts:11` · re-export · ×5 files · ×11 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-ZettelkastenEntry)

**`architectureSlug`** · `src/frontend/lib/domain/architecturePaths.ts:8` · constant · ×5 files · ×5 uses

```ts
export const architectureSlug
```

`graph/<slug>/backend/api.c4` -> `<slug>`.

**`architectureSource`** · `src/frontend/lib/domain/architecturePaths.ts:10` · constant · ×5 files · ×5 uses

```ts
export const architectureSource
```

`graph/<slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace.

**`browserClientPlatform`** · `src/frontend/lib/clientSetup.ts:86-98` · constant · ×5 files · ×6 uses

```ts
export const browserClientPlatform: ClientPlatform
```

**`canvasEndpoint`** · `src/frontend/lib/client/api/canvases.ts:18-20` · function · ×5 files · ×5 uses

```ts
export function canvasEndpoint(canvasKey: string): CanvasEndpoint
```

**`canvasEndpoint`** · `src/frontend/lib/client/index.ts:11` · re-export · ×5 files · ×5 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](lib/client/api/canvases.ts.md#interface-canvasEndpoint)

**`compactElapsed`** · `src/frontend/lib/utils.ts:56-62` · function · ×5 files · ×6 uses

```ts
export function compactElapsed(thenMs: number, nowMs: number): string
```

Compact time from `thenMs` to `nowMs`: "now", "5m", "3h", "2d".

**`configureClient`** · `src/frontend/lib/client/setup.ts:45-47` · function · ×5 files · ×6 uses

```ts
export function configureClient(platform: ClientPlatform): void
```

Install the platform every request and stream of the layer uses; call once, before the first request.

**`fetchBytes`** · `src/frontend/lib/client/http/bytes.ts:13-15` · function · ×5 files · ×5 uses

```ts
export async function fetchBytes(url: string, init: ApiInit = {}): Promise<Blob>
```

The bytes behind `url`; rejects with `ApiError` on a non-2xx.

`url` is absolute as given (asset and media URLs, also `blob:` and `data:`), never prefixed with the API base; a
root-relative backend path (`/api/assets/...`) resolves against the backend's root.

**`fetchBytes`** · `src/frontend/lib/client/index.ts:7` · re-export · ×5 files · ×5 uses

Defined in [`src/frontend/lib/client/http/bytes.ts`](lib/client/http/bytes.ts.md#interface-fetchBytes)

**`gatewayModelId`** · `src/frontend/lib/models.ts:17-23` · function · ×5 files · ×5 uses

```ts
export function gatewayModelId(selector: string): string
```

The gateway's `<provider>/<id>` of a stored selector, mirror of backend `pi_models.gateway_model_id`: `litellm_proxy/x` -> `x`, `gemini/m` -> `google/m`.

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

**`onFileMove`** · `src/frontend/lib/client/index.ts:25` · re-export · ×5 files · ×6 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](lib/client/state/fileEvents.ts.md#interface-onFileMove)

**`onFileMove`** · `src/frontend/lib/client/state/fileEvents.ts:24-33` · function · ×5 files · ×6 uses

```ts
export function onFileMove(listener: FileMoveListener): () => void
```

Call `listener` for every file moved by this device (`announceFileMove`) or by another one (a `moved_to` change event). Returns the unsubscribe.

**`parseHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:2-8` · function · ×5 files · ×7 uses

```ts
export function parseHistoryFile(historyFile: string): { slug: string | null; filename: string }
```

Split `slug/filename` (project chat) into parts. A bare filename has no slug.

**`pointsBounds`** · `src/frontend/lib/drawing.ts:118-127` · function · ×5 files · ×5 uses

```ts
export function pointsBounds(points: Iterable<readonly number[]>): Bounds | null
```

Bounding box of `[x, y, ...]` points, or null when there are none.

**`projectsResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×5 files · ×8 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-projectsResource)

**`projectsResource`** · `src/frontend/lib/client/state/resources.ts:128` · constant · ×5 files · ×8 uses

```ts
export const projectsResource
```

The projects, kept current by `watchDocumentLists`.

**`readStorageOrMemory`** · `src/frontend/lib/storage.ts:49-51` · function · ×5 files · ×5 uses

```ts
export function readStorageOrMemory(key: string): string | null
```

The value under `key`: the one this tab could not store, else the stored one.

**`selectableHarnesses`** · `src/frontend/lib/domain/threads.ts:336-338` · function · ×5 files · ×6 uses

```ts
export function selectableHarnesses(harnesses: Harness[]): Harness[]
```

Harnesses a thread may start on or switch to: bare, available, with models.

**`setUserSetting`** · `src/frontend/lib/settings/userSettings.ts:165-178` · function · ×5 files · ×5 uses

```ts
export function setUserSetting<K extends UserSettingName>(name: K, value: UserSettings[K])
```

Changes one setting for the user: shown at once, stored on the server; a failed store reloads the server's value.

**`strokePath`** · `src/frontend/lib/drawing.ts:89-96` · function · ×5 files · ×7 uses

```ts
export function strokePath(stroke: StrokeData): string
```

Outline path of a committed stroke, cached per stroke object.

**`threadWorkspaceResource`** · `src/frontend/lib/client/index.ts:33` · re-export · ×5 files · ×10 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](lib/client/state/threadWorkspace.ts.md#interface-threadWorkspaceResource)

**`threadWorkspaceResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:18-21` · constant · ×5 files · ×10 uses

```ts
export const threadWorkspaceResource
```

The workspace and preview of each thread, by its id.

**`trimSlash`** · `src/frontend/lib/paths.ts:80-82` · function · ×5 files · ×14 uses

```ts
export function trimSlash(path: string): string
```

`path` without trailing slashes, the root `/` stays.

**`writeStorageOrMemory`** · `src/frontend/lib/storage.ts:54-61` · function · ×5 files · ×5 uses

```ts
export function writeStorageOrMemory(key: string, value: string | null): void
```

Store `value` under `key` (null removes it); kept in memory for this tab when `localStorage` refuses it.

**`ArchitectureOperation`** · `src/frontend/lib/domain/architecture.ts:97-118` · type · ×4 files · ×6 uses

```ts
export type ArchitectureOperation
```

**`ArchitectureWorkspace`** · `src/frontend/lib/domain/architecture.ts:92-95` · type · ×4 files · ×6 uses

```ts
export type ArchitectureWorkspace
```

`created`: per operation, the element id or new file path it created; the backend always sends it.

**`Ask`** · `src/frontend/lib/domain/decisions.ts:10` · type · ×4 files · ×10 uses

```ts
export type Ask
```

A structured ask; `answer` and `delivery` are null while it is open.

**`BrainstormItem`** · `src/frontend/lib/domain/brainstorm.ts:53-56` · type · ×4 files · ×7 uses

```ts
export type BrainstormItem<R extends BrainstormRecordName>
```

An item of record `R`: meta always, record fields only when the factory wrote them (an old item lacks newer ones).

**`CanvasFrame`** · `src/frontend/lib/domain/canvasDocument.ts:20-27` · interface · ×4 files · ×4 uses

```ts
export interface CanvasFrame
```

**`ChatRequest`** · `src/frontend/lib/domain/types.ts:169-171` · type · ×4 files · ×10 uses

```ts
export type ChatRequest
```

The chat stream's request (`POST /api/chat`). Narrowed from the schema: fields the backend defaults stay optional, prior
messages are role and content pairs, and the server ignores tools it does not offer; empty or absent `tools` means a tool-free completion.

**`ConnectionState`** · `src/frontend/lib/client/index.ts:15` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/streams/connection.ts`](lib/client/streams/connection.ts.md#interface-ConnectionState)

**`ConnectionState`** · `src/frontend/lib/client/streams/connection.ts:12` · type · ×4 files · ×6 uses

```ts
export type ConnectionState
```

**`DiffStart`** · `src/frontend/lib/domain/files.ts:11` · type · ×4 files · ×5 uses

```ts
export type DiffStart
```

What a branch's diff starts from: its target branch, or the commit its task or workspace started on.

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

**`Json`** · `src/frontend/lib/client/index.ts:31` · re-export · ×4 files · ×7 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-Json)

**`Json`** · `src/frontend/lib/domain/threads.ts:39` · type · ×4 files · ×7 uses

```ts
export type Json
```

**`PI_HARNESS`** · `src/frontend/lib/domain/threads.ts:322` · constant · ×4 files · ×8 uses

```ts
export const PI_HARNESS
```

The engine's id of Pi as gigachad runs it: bare, loading only what the thread's role lists.

**`RouteCard`** · `src/frontend/lib/domain/edgeRouting.ts:19-24` · interface · ×4 files · ×14 uses

```ts
export interface RouteCard extends Rect
```

**`TASK_STATE_LABELS`** · `src/frontend/lib/domain/factory.ts:89-100` · constant · ×4 files · ×5 uses

```ts
export const TASK_STATE_LABELS: Record<FactoryShownState, string>
```

**`TopicNode`** · `src/frontend/lib/domain/memory.ts:11` · type · ×4 files · ×14 uses

```ts
export type TopicNode
```

A topic in the tree: `path` is slash-separated from the top (`coding/python`), `descriptor` its one-line description.

**`Usage`** · `src/frontend/lib/domain/types.ts:13-17` · type · ×4 files · ×13 uses

```ts
export type Usage
```

`Usage` and `Message` are type aliases, not interfaces: only those fit the schema's loose dicts of a saved chat

**`answerText`** · `src/frontend/lib/answerSegments.ts:77-79` · function · ×4 files · ×6 uses

```ts
export function answerText(content: string, isStreaming = false): string
```

The answer without its reasoning. While it streams, the beginning of a tag at its end is left out too.

**`appPath`** · `src/frontend/lib/paths.ts:31-33` · function · ×4 files · ×7 uses

```ts
export function appPath(path: string): string
```

`path` (with its leading slash) of this app under the base path it is served at.

- A factory preview sits under `NEXT_PUBLIC_BASE_PATH` behind the preview gate, next.config.mjs reads the same variable
- Next prefixes its own links and bundles, not `public/` files or URLs opened by hand

**`attachReference`** · `src/frontend/lib/client/api/references.ts:26-32` · function · ×4 files · ×5 uses

```ts
export async function attachReference(path: string): Promise<Attachment>
```

Attach any document as a live reference, re-read on every send.

- Mount files (absolute paths) go through the attach route, which follows moved files
- So do library PDFs (`PDFs/<name>`) and stored project PDFs, whose extracted text it answers
- Other app documents (logical keys) are read by key, text only

**`attachReference`** · `src/frontend/lib/client/index.ts:12` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/api/references.ts`](lib/client/api/references.ts.md#interface-attachReference)

**`canvasEntityId`** · `src/frontend/lib/domain/canvasDocument.ts:154-156` · function · ×4 files · ×6 uses

```ts
export function canvasEntityId(): string
```

**`centre`** · `src/frontend/lib/domain/edgeBend.ts:12` · constant · ×4 files · ×4 uses

```ts
export const centre
```

**`centre`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](lib/domain/edgeBend.ts.md#interface-centre)

**`configureClient`** · `src/frontend/lib/client/index.ts:5` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/client/setup.ts`](lib/client/setup.ts.md#interface-configureClient)

**`copyText`** · `src/frontend/lib/copyText.ts:5-11` · function · ×4 files · ×4 uses

```ts
export function copyText(text: string)
```

Put `text` on the clipboard.

**`extOf`** · `src/frontend/lib/paths.ts:53-57` · function · ×4 files · ×4 uses

```ts
export function extOf(path: string): string
```

Lowercase extension of the file name without the dot, "" for none (dotfiles like ".env" have none).

**`fetchThreadBranches`** · `src/frontend/lib/client/api/threads.ts:64-66` · function · ×4 files · ×5 uses

```ts
export function fetchThreadBranches(cwd: string, signal?: AbortSignal): Promise<ThreadBranches | null>
```

The branches a new thread in `cwd` can start from; null when it gets no workspace of its own.

**`fetchThreadBranches`** · `src/frontend/lib/client/index.ts:11` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThreadBranches)

**`fileLead`** · `src/frontend/lib/workbenchLead.ts:23-25` · function · ×4 files · ×4 uses

```ts
export function fileLead(path: string, cwd: string): string
```

The line that names the file at `path` to a new session in `cwd`: relative to `cwd` when inside it, else absolute.

**`inkPoint`** · `src/frontend/lib/drawing.ts:111-113` · function · ×4 files · ×4 uses

```ts
export function inkPoint(x: number, y: number, pressure: number): number[]
```

Stored stroke point: x/y to 0.01 units, pressure to 0.001.

- Below 0.03 screen px at max zoom, the outline path is drawn at 0.01 anyway
- Full float64 digits made ink about 3× larger to store, send and parse

**`mediaSource`** · `src/frontend/lib/client/api/uploads.ts:60-63` · function · ×4 files · ×7 uses

```ts
export function mediaSource(url: string): string
```

The source to show an attachment from: the uploaded file while this page has it, else `url`.

**`mediaSource`** · `src/frontend/lib/client/index.ts:11` · re-export · ×4 files · ×7 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-mediaSource)

**`modelsResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-modelsResource)

**`modelsResource`** · `src/frontend/lib/client/state/resources.ts:76` · constant · ×4 files · ×5 uses

```ts
export const modelsResource
```

**`notesResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-notesResource)

**`notesResource`** · `src/frontend/lib/client/state/resources.ts:131` · constant · ×4 files · ×5 uses

```ts
export const notesResource
```

Canvases and notes outside any project.

**`opensInWorkbench`** · `src/frontend/lib/domain/workbench.ts:19-21` · function · ×4 files · ×5 uses

```ts
export function opensInWorkbench(path: string): boolean
```

Whether storage key or disk path `path` opens in the workbench: a `.tex .bib .sty .cls` or `.md` file, except notes (`note/<name>`), which stay in the document editor.

**`parseFactoryAnswer`** · `src/frontend/lib/domain/factoryAnswers.ts:921-926` · function · ×4 files · ×4 uses

```ts
export function parseFactoryAnswer<A extends FactoryAnswerAction>(action: A, value: unknown, waveListParts?: readonly WavesListPart[]): ParsedAnswer<FactoryAnswers[A]>
```

Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a `waves.list` call named.

**`rankByScore`** · `src/frontend/lib/fuzzy.ts:44-50` · function · ×4 files · ×4 uses

```ts
export function rankByScore<T>(items: readonly T[], score: (item: T) => number | null): T[]
```

The `items` `score` matches, best first.

**`readDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:107-109` · function · ×4 files · ×5 uses

```ts
export function readDeviceSetting<T>(setting: DeviceSetting<T>): T
```

One device setting's value now, for event handlers that must not act on a rendered value that went stale.

**`rememberLastModel`** · `src/frontend/lib/settings/userSettings.ts:181-183` · function · ×4 files · ×4 uses

```ts
export function rememberLastModel(model: string)
```

Records `model` as the user's most recently used model (`last_model`); a model already recorded stores nothing.

**`rootTreeKey`** · `src/frontend/lib/client/index.ts:28` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-rootTreeKey)

**`rootTreeKey`** · `src/frontend/lib/client/state/resources.ts:148-149` · constant · ×4 files · ×6 uses

```ts
export const rootTreeKey
```

The key of `rootTreeResource`; the same folders in another order are the same key.

**`rootTreeResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-rootTreeResource)

**`rootTreeResource`** · `src/frontend/lib/client/state/resources.ts:152` · constant · ×4 files · ×6 uses

```ts
export const rootTreeResource
```

The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is shown.

**`selectorIdOf`** · `src/frontend/lib/models.ts:31-34` · function · ×4 files · ×4 uses

```ts
export function selectorIdOf(models: ModelsResponse, gatewayId: string): string
```

The catalog's selector id for the gateway's `<provider>/<id>`, that id itself when no catalog entry names it.

**`servedModel`** · `src/frontend/lib/models.ts:101-105` · function · ×4 files · ×5 uses

```ts
export function servedModel(catalog: ModelsResponse | null | undefined, model: string | null): string | null
```

`model` while the catalog loads (undefined or null) or when it serves it, else null: a remembered model may be gone.

**`splitHighlights`** · `src/frontend/lib/drawing.ts:38-40` · function · ×4 files · ×4 uses

```ts
export function splitHighlights<Stroke extends StrokeData>(strokes: readonly Stroke[]): { highlights: Stroke[]; pen: Stroke[] }
```

Strokes split into the translucent highlight layer and the pen ink drawn over it.

**`syncCursorReady`** · `src/frontend/lib/client/index.ts:14` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/client/streams/changes.ts`](lib/client/streams/changes.ts.md#interface-syncCursorReady)

**`syncCursorReady`** · `src/frontend/lib/client/streams/changes.ts:109-115` · function · ×4 files · ×4 uses

```ts
export function syncCursorReady(): Promise<void>
```

Resolve once the change feed knows the head it starts from, opening the feed if needed.

- Await it before reading state that change events refresh: every change after the read then arrives as an event
- Resolves at once without EventSource (tests, server rendering), and after a failed or slow first connection

**`uploadFile`** · `src/frontend/lib/client/api/uploads.ts:81-88` · function · ×4 files · ×5 uses

```ts
export async function uploadFile(chatId: string, file: File, slug: string | null = null, overwrite = false): Promise<Attachment>
```

**`uploadFile`** · `src/frontend/lib/client/index.ts:11` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-uploadFile)

**`waveStageLabel`** · `src/frontend/lib/domain/factory.ts:245-248` · function · ×4 files · ×4 uses

```ts
export function waveStageLabel(wave: Pick<FactoryWave, "stage" | "reason" | "interrupted">): string
```

A wave's stage as the board and a Pi tab show it: interrupted over the stage, a blocked wave's reason after it.

**`A4_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:9` · constant · ×3 files · ×3 uses

```ts
export const A4_ASPECT
```

**`AgentChoice`** · `src/frontend/lib/domain/threads.ts:103` · type · ×3 files · ×8 uses

```ts
export type AgentChoice
```

An agent a new thread can start with (contract thread-agents); `source` may hold values this client does not know.

**`ArchitectureView`** · `src/frontend/lib/domain/architecture.ts:46-59` · interface · ×3 files · ×5 uses

```ts
export interface ArchitectureView
```

**`ArchitectureViewNode`** · `src/frontend/lib/domain/architecture.ts:22-33` · interface · ×3 files · ×3 uses

```ts
export interface ArchitectureViewNode
```

**`Bounds`** · `src/frontend/lib/drawing.ts:115` · interface · ×3 files · ×9 uses

```ts
export interface Bounds
```

**`Brainstorm`** · `src/frontend/lib/domain/brainstorm.ts:76-83` · type · ×3 files · ×10 uses

```ts
export type Brainstorm
```

The factory's `brainstorm.get` answer with each log's items narrowed to their record's fields and its graph's tokens widened.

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

**`BrainstormSettledPlan`** · `src/frontend/lib/factory-answers/answers.ts:1312-1323` · type · ×3 files · ×4 uses

```ts
export type BrainstormSettledPlan
```

An ended plan as its closed row shows it.

**`BranchMeta`** · `src/frontend/lib/domain/histories.ts:11` · type · ×3 files · ×8 uses

```ts
export type BranchMeta
```

`qa_count` is null when the chat's messages are malformed.

**`CheckpointId`** · `src/frontend/lib/client/index.ts:31` · re-export · ×3 files · ×4 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-CheckpointId)

**`CheckpointId`** · `src/frontend/lib/domain/threads.ts:35` · type · ×3 files · ×4 uses

```ts
export type CheckpointId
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

**`FindingRef`** · `src/frontend/lib/client/api/findings.ts:10` · type · ×3 files · ×21 uses

```ts
export type FindingRef
```

**`FindingRef`** · `src/frontend/lib/client/index.ts:11` · re-export · ×3 files · ×21 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-FindingRef)

**`FindingsPanel`** · `src/frontend/lib/client/api/findings.ts:8` · type · ×3 files · ×11 uses

```ts
export type FindingsPanel
```

**`FindingsPanel`** · `src/frontend/lib/client/index.ts:11` · re-export · ×3 files · ×11 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-FindingsPanel)

**`Harness`** · `src/frontend/lib/client/index.ts:31` · re-export · ×3 files · ×5 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-Harness)

**`InteractionName`** · `src/frontend/lib/perf/index.ts:18` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](lib/perf/interactions.ts.md#interface-InteractionName)

**`InteractionName`** · `src/frontend/lib/perf/interactions.ts:13-14` · type · ×3 files · ×3 uses

```ts
export type InteractionName
```

**`Login`** · `src/frontend/lib/client/api/logins.ts:7` · type · ×3 files · ×6 uses

```ts
export type Login
```

**`Login`** · `src/frontend/lib/client/index.ts:11` · re-export · ×3 files · ×6 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-Login)

**`ModelDefaults`** · `src/frontend/lib/domain/types.ts:178` · type · ×3 files · ×10 uses

```ts
export type ModelDefaults
```

**`ModelProvider`** · `src/frontend/lib/domain/types.ts:180` · type · ×3 files · ×14 uses

```ts
export type ModelProvider
```

**`NestedToolCall`** · `src/frontend/lib/domain/threads.ts:166-174` · interface · ×3 files · ×4 uses

```ts
export interface NestedToolCall
```

A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept.

**`OpenSecretRequest`** · `src/frontend/lib/domain/threads.ts:303` · type · ×3 files · ×4 uses

```ts
export type OpenSecretRequest
```

A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the engine's).

**`PLOT_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:391` · constant · ×3 files · ×3 uses

```ts
export const PLOT_UI_PART_TOOL
```

**`PiView`** · `src/frontend/lib/domain/types.ts:195-197` · type · ×3 files · ×4 uses

```ts
export type PiView
```

What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null until its
first message creates one. Legacy: a tab naming a Pi session from before agent threads (`sessionId`), read only until that
session is imported as a thread.

**`RIGHTWARD_ROUTING`** · `src/frontend/lib/domain/edgeRouting.ts:47` · constant · ×3 files · ×3 uses

```ts
export const RIGHTWARD_ROUTING: RoutingStyle
```

Of a left-to-right diagram with narrow gaps between its columns; its layout sizes those gaps by these.

**`ShortenedOutput`** · `src/frontend/lib/domain/threads.ts:140-144` · interface · ×3 files · ×3 uses

```ts
export interface ShortenedOutput
```

Where the whole of a shortened tool output is read (`fetchToolOutput`), and how long it is.

**`Store`** · `src/frontend/lib/store.ts:2-6` · interface · ×3 files · ×3 uses

```ts
export interface Store<T>
```

One value with listeners: `set` replaces it and calls every subscriber before it returns.

**`Surface`** · `src/frontend/lib/perf/index.ts:20` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/perf/view.ts`](lib/perf/view.ts.md#interface-Surface)

**`Surface`** · `src/frontend/lib/perf/view.ts:7-8` · type · ×3 files · ×3 uses

```ts
export type Surface
```

**`TexProject`** · `src/frontend/lib/domain/latex.ts:24` · type · ×3 files · ×4 uses

```ts
export type TexProject
```

The LaTeX project a file belongs to.

- `folder` is the project folder (the root's folder), the chat and the rebuild watch are keyed by it
- `root` is the `.tex` that builds, null when no rule found one
- `candidates` are the root `.tex` files a picker offers when `root` is null (empty for non-`.tex` files)

**`ThreadId`** · `src/frontend/lib/domain/threads.ts:33` · type · ×3 files · ×7 uses

```ts
export type ThreadId
```

**`ThreadImage`** · `src/frontend/lib/client/index.ts:31` · re-export · ×3 files · ×6 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadImage)

**`ThreadImage`** · `src/frontend/lib/domain/threads.ts:132-137` · interface · ×3 files · ×6 uses

```ts
export interface ThreadImage
```

An image a transcript item shows, `url` under `/api/threads`.

**`ThreadWorkspaceState`** · `src/frontend/lib/domain/threads.ts:267` · type · ×3 files · ×4 uses

```ts
export type ThreadWorkspaceState
```

A thread's factory workspace (`workspace` null: it has none) and its live preview (contract thread-workspaces).

**`Tier`** · `src/frontend/lib/factory-answers/answers.ts:196` · type · ×3 files · ×4 uses

```ts
export type Tier
```

**`ToolCallRecord`** · `src/frontend/lib/domain/types.ts:118-130` · interface · ×3 files · ×7 uses

```ts
export interface ToolCallRecord
```

A tool invocation the model made on its own, rendered as its own chat element.
 Unlike a QA pair it has no user turn: it is produced mid-answer and belongs to the
 assistant message it interrupted, so pair indexing and branching stay untouched.

**`ViewportSize`** · `src/frontend/lib/domain/viewport.ts:3-6` · interface · ×3 files · ×6 uses

```ts
export interface ViewportSize
```

**`WorkspacePreview`** · `src/frontend/lib/domain/threads.ts:273` · type · ×3 files · ×6 uses

```ts
export type WorkspacePreview
```

A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the whole window.

**`agentsResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-agentsResource)

**`agentsResource`** · `src/frontend/lib/client/state/resources.ts:82` · constant · ×3 files · ×3 uses

```ts
export const agentsResource
```

The agents a new thread can start with; a picker reads it on every mount, as the owner's files are edited outside the app.

**`archiveSessionRow`** · `src/frontend/lib/client/index.ts:29` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-archiveSessionRow)

**`archiveSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:405-411` · function · ×3 files · ×3 uses

```ts
export async function archiveSessionRow(row: SessionRow, archived: boolean): Promise<ThreadSummary>
```

**`blobToDataUrl`** · `src/frontend/lib/utils.ts:85-92` · function · ×3 files · ×3 uses

```ts
export function blobToDataUrl(blob: Blob): Promise<string>
```

Read `blob` as a `data:` URL.

**`buildHistory`** · `src/frontend/lib/chatTurn.ts:49-61` · function · ×3 files · ×3 uses

```ts
export function buildHistory(messages: Message[]): ChatHistoryEntry[]
```

The prior messages as the model reads them: hidden attachment text before user turns, answers without their reasoning,
the source of the latest mind map, diagram and plot after the turn that drew it. An answer of nothing but reasoning is
left out.

**`claudeApiKeysResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×3 files · ×4 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-claudeApiKeysResource)

**`claudeApiKeysResource`** · `src/frontend/lib/client/state/resources.ts:117` · constant · ×3 files · ×4 uses

```ts
export const claudeApiKeysResource: Resource<ApiCredit[]>
```

The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only.

**`compactStateLabel`** · `src/frontend/lib/domain/factory.ts:105-107` · function · ×3 files · ×4 uses

```ts
export function compactStateLabel(state: string): string
```

A task state's words in lower case for compact views; text that names no task state stays as it is.

**`createDocument`** · `src/frontend/lib/client/api/documents.ts:63-65` · function · ×3 files · ×3 uses

```ts
export async function createDocument(slug: string, name: string, content: string = ""): Promise<ProjectDocument>
```

Store the new document `name`, rejected with 409 when the name is taken.

**`createDocument`** · `src/frontend/lib/client/index.ts:11` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](lib/client/api/documents.ts.md#interface-createDocument)

**`deleteSessionRow`** · `src/frontend/lib/client/index.ts:29` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-deleteSessionRow)

**`deleteSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:413-417` · function · ×3 files · ×3 uses

```ts
export async function deleteSessionRow(row: SessionRow): Promise<ThreadSummary>
```

**`displayName`** · `src/frontend/lib/models.ts:46-52` · function · ×3 files · ×5 uses

```ts
export function displayName(m: string): string
```

**`emptyCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:150-152` · function · ×3 files · ×3 uses

```ts
export function emptyCanvasDoc(): CanvasDocument
```

**`formatCount`** · `src/frontend/lib/utils.ts:65-70` · function · ×3 files · ×13 uses

```ts
export function formatCount(value: number): string
```

`950`, `11.5k`, `388k`, `1.05M`: three significant digits at most.

**`fuzzyPathScore`** · `src/frontend/lib/fuzzy.ts:37-41` · function · ×3 files · ×3 uses

```ts
export function fuzzyPathScore(path: string, query: string, name: string = baseName(path)): number | null
```

Score of `path` for `query`: a match in `name`, its last segment by default, outranks the same match spread over the folders.

**`interruptThread`** · `src/frontend/lib/client/api/threads.ts:171-173` · function · ×3 files · ×3 uses

```ts
export function interruptThread(threadId: ThreadId): Promise<void>
```

**`interruptThread`** · `src/frontend/lib/client/index.ts:11` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-interruptThread)

**`isAltOnly`** · `src/frontend/lib/utils.ts:51-53` · function · ×3 files · ×4 uses

```ts
export function isAltOnly(event: { altKey: boolean; ctrlKey: boolean; metaKey: boolean; shiftKey: boolean }): boolean
```

True when Alt is the only modifier held, the modifier of the shell's shortcuts (Alt+T, Alt+A).

**`listRootFiles`** · `src/frontend/lib/client/api/fileroots.ts:10-12` · function · ×3 files · ×3 uses

```ts
export async function listRootFiles(signal?: AbortSignal): Promise<{ enabled: boolean; files: RootFile[] }>
```

**`listRootFiles`** · `src/frontend/lib/client/index.ts:11` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-listRootFiles)

**`loadChatHistory`** · `src/frontend/lib/client/api/chat.ts:51-55` · function · ×3 files · ×5 uses

```ts
export async function loadChatHistory(filename: string): Promise<ChatHistory>
```

**`loadChatHistory`** · `src/frontend/lib/client/index.ts:11` · re-export · ×3 files · ×5 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-loadChatHistory)

**`markThreadRead`** · `src/frontend/lib/client/index.ts:29` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-markThreadRead)

**`markThreadRead`** · `src/frontend/lib/client/state/sessionRows.ts:177-182` · function · ×3 files · ×3 uses

```ts
export function markThreadRead(threadId: string): void
```

Clear the unread mark of `threadId`, e.g. while it is in view.

**`modelGroups`** · `src/frontend/lib/models.ts:75-84` · function · ×3 files · ×4 uses

```ts
export function modelGroups(catalog: ModelsResponse): ModelGroup[]
```

The served models, one group per provider (Pi's split by Pi provider) in the saved tab order, sorted by display name, without empty groups.

**`mountOf`** · `src/frontend/lib/domain/files.ts:17` · constant · ×3 files · ×8 uses

```ts
export const mountOf
```

Registered path of a file-root node: its mount when set, else its own path.

**`observeThreadSocket`** · `src/frontend/lib/client/index.ts:21` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/streams/threadSocket.ts`](lib/client/streams/threadSocket.ts.md#interface-observeThreadSocket)

**`observeThreadSocket`** · `src/frontend/lib/client/streams/threadSocket.ts:253-263` · function · ×3 files · ×3 uses

```ts
export function observeThreadSocket(observer: SocketObserver, { hold = false }: { hold?: boolean } = {}): () => void
```

Watch the socket's traffic. With `hold` the socket also stays connected while no thread is subscribed. Returns the unobserve.

**`onFileRemoval`** · `src/frontend/lib/client/index.ts:25` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](lib/client/state/fileEvents.ts.md#interface-onFileRemoval)

**`onFileRemoval`** · `src/frontend/lib/client/state/fileEvents.ts:62-71` · function · ×3 files · ×3 uses

```ts
export function onFileRemoval(listener: (path: string) => void): () => void
```

Call `listener` with the path (a file or a folder) of everything deleted by this device (`announceFileRemoval`) or by another one (a `delete` change event). Returns the unsubscribe.

**`onResourcesReset`** · `src/frontend/lib/client/index.ts:27` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-onResourcesReset)

**`onResourcesReset`** · `src/frontend/lib/client/state/resource.ts:230-232` · function · ×3 files · ×3 uses

```ts
export function onResourcesReset(forget: () => void): void
```

Run `forget` with every `resetResources`, for state kept beside a resource.

**`pairMessages`** · `src/frontend/lib/domain/pairs.ts:14-21` · function · ×3 files · ×4 uses

```ts
export function pairMessages(messages: Message[]): Pair[]
```

Pair user/assistant messages, padding a missing assistant reply with an empty one.

**`parseCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:234-244` · function · ×3 files · ×3 uses

```ts
export function parseCanvasDoc(text: string): CanvasDocument
```

Parse and migrate a saved canvas; blank text is a new, empty one.
Throws for anything else that is no version 1 canvas, like `canonical_snapshot` in `src/lib/content/canvas_store.py`: shown as empty, the next save would overwrite it.

**`pinSessionRow`** · `src/frontend/lib/client/index.ts:29` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-pinSessionRow)

**`pinSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:373-389` · function · ×3 files · ×3 uses

```ts
export async function pinSessionRow(row: SessionRow, pinned: boolean): Promise<void>
```

**`prepareWorkbench`** · `src/frontend/lib/client/api/workbench.ts:16-18` · function · ×3 files · ×3 uses

```ts
export function prepareWorkbench(path: string): Promise<PreparedWorkbench>
```

Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back.

**`prepareWorkbench`** · `src/frontend/lib/client/index.ts:11` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-prepareWorkbench)

**`promptsResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-promptsResource)

**`promptsResource`** · `src/frontend/lib/client/state/resources.ts:85` · constant · ×3 files · ×3 uses

```ts
export const promptsResource
```

Resolved system prompt per prompt slug.

**`readToken`** · `src/frontend/lib/palette.ts:28-36` · function · ×3 files · ×6 uses

```ts
export function readToken(name: ColorToken): string
```

The role color as the active stylesheet declares it, else the theme's neutral.

**`renameDocument`** · `src/frontend/lib/client/index.ts:22` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](lib/client/state/documentChanges.ts.md#interface-renameDocument)

**`renameDocument`** · `src/frontend/lib/client/state/documentChanges.ts:18-27` · function · ×3 files · ×3 uses

```ts
export async function renameDocument(scope: string, path: string, name: string): Promise<requests.RenamedDocument>
```

Rename `path` of project `scope` (a note when empty) and resolve with the renamed document.

**`rewriteImages`** · `src/frontend/lib/client/index.ts:6` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-rewriteImages)

**`rewriteImages`** · `src/frontend/lib/client/urls.ts:42-45` · function · ×3 files · ×3 uses

```ts
export function rewriteImages(content: string, pdfName: string): string
```

Point MinerU's relative `images/<name>` markdown refs at the per-user library cache, keyed by the PDF's stem.

**`saveBlob`** · `src/frontend/lib/download.ts:8-15` · function · ×3 files · ×3 uses

```ts
export function saveBlob(blob: Blob, fileName: string)
```

Save `blob` as `fileName` through an object URL: the `download` attribute of a cross-origin link is ignored.

**`setStreaming`** · `src/frontend/lib/perf/index.ts:34-37` · function · ×3 files · ×6 uses

```ts
export function setStreaming(isStreaming: boolean): void
```

Note whether an answer streams in the view in front; its frames are counted meanwhile.

**`streamChatReply`** · `src/frontend/lib/chatTurn.ts:119-188` · function · ×3 files · ×3 uses

```ts
export async function streamChatReply(request: ChatRequest, answer: Message, handlers: ChatReplyHandlers): Promise<boolean>
```

Stream the reply to `request` into `answer`. Resolves to whether the backend completed it (`done`).

- An abort keeps what streamed; without `onFailure`, an error event or a transport failure is appended to the answer as
  its last text, also when the model was still reasoning

**`trackPointer`** · `src/frontend/lib/pointer.ts:46-62` · function · ×3 files · ×3 uses

```ts
export function trackPointer(move: ((event: PointerEvent) => void) | null, end: (cancelled: boolean) => void): () => void
```

Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the tracking early, as a cancel.

**`watchCheckouts`** · `src/frontend/lib/client/index.ts:17` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/streams/fileWatch.ts`](lib/client/streams/fileWatch.ts.md#interface-watchCheckouts)

**`watchCheckouts`** · `src/frontend/lib/client/streams/fileWatch.ts:200-215` · function · ×3 files · ×3 uses

```ts
export function watchCheckouts(checkouts: readonly string[], onChange: (path: string) => void, listeners: CheckoutListeners = {}): () => void
```

Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its changed files, commit or branches.

- Also called once per checkout when its watch runs and after a reconnect, since nobody saw the changes before
- A folder outside a git repository is never reported
- Further saves of changed files and checkouts the server does not watch are told only to `listeners`

**`watchDocumentLists`** · `src/frontend/lib/client/index.ts:28` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-watchDocumentLists)

**`watchDocumentLists`** · `src/frontend/lib/client/state/resources.ts:267-331` · function · ×3 files · ×3 uses

```ts
export function watchDocumentLists(): () => void
```

Keep the document lists and the mount tree current for every tab with one subscription. Returns the unsubscribe.

- A chat created, moved or deleted on any device reads the chat histories again, not the save of a listed one
- A mount added or removed, on any device or by listing Pi sessions (which mounts their repositories), reads the mounts again, and the projects, whose folder can be a mount
- A change to the project catalog, on any device, reads the projects again
- A change to a project's file list, on any device, reads that project's documents and all documents again
- A deleted project lists nothing, all documents read again
- A note created or moved on any device reads the notes again
- An architecture source created or moved on any device reads its project's list again, a deleted one leaves it
- A change to a project's architecture on another device reads its workspace again (this device's writes set their answer), or forgets it while no window shows it
- A file deleted here or elsewhere leaves every list at once, a list reads again when the file lay in one of its folder entries
- A file created inside a folder entry or a mount, or a mounted file renamed, reads the lists that show it again
- New chat histories read the projects again, whose entries show the chats' labels; not the first histories read, which the projects' own startup read already reflects

**`writeBinaryDocument`** · `src/frontend/lib/client/api/documents.ts:78-81` · function · ×3 files · ×3 uses

```ts
export async function writeBinaryDocument(slug: string, filename: string, blob: Blob): Promise<ProjectDocument>
```

**`writeBinaryDocument`** · `src/frontend/lib/client/index.ts:11` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](lib/client/api/documents.ts.md#interface-writeBinaryDocument)

**`A4_WIDTH`** · `src/frontend/lib/domain/canvasDocument.ts:8` · constant · ×2 files · ×2 uses

```ts
export const A4_WIDTH
```

**`AgentIssue`** · `src/frontend/lib/domain/threads.ts:100` · type · ×2 files · ×2 uses

```ts
export type AgentIssue
```

Why an agent does not work as described; `text` is ready to show. It never blocks a start.

**`ApiCredit`** · `src/frontend/lib/client/api/system.ts:38` · type · ×2 files · ×3 uses

```ts
export type ApiCredit
```

**`ApiCredit`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-ApiCredit)

**`ArchitectureElement`** · `src/frontend/lib/domain/architecture.ts:11-20` · interface · ×2 files · ×3 uses

```ts
export interface ArchitectureElement
```

**`AskAnswerChoice`** · `src/frontend/lib/domain/decisions.ts:13` · type · ×2 files · ×3 uses

```ts
export type AskAnswerChoice
```

Exactly one: an option's index, or the owner's own non-empty text (the backend refuses anything else).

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

**`BrainstormRecordName`** · `src/frontend/lib/factory-answers/answers.ts:647` · type · ×2 files · ×8 uses

```ts
export type BrainstormRecordName
```

**`BranchChanges`** · `src/frontend/lib/domain/files.ts:55` · type · ×2 files · ×3 uses

```ts
export type BranchChanges
```

A branch's changes against where it branched off its target (a factory task's, a thread workspace's).

**`BrowserPage`** · `src/frontend/lib/client/index.ts:20` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-BrowserPage)

**`BrowserPage`** · `src/frontend/lib/client/streams/threadBrowser.ts:42-47` · interface · ×2 files · ×3 uses

```ts
export interface BrowserPage
```

A page the agent has open in its browser; the stream shows the active one.

**`BrowserStatus`** · `src/frontend/lib/client/index.ts:20` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-BrowserStatus)

**`BrowserStatus`** · `src/frontend/lib/client/streams/threadBrowser.ts:21-31` · interface · ×2 files · ×4 uses

```ts
export interface BrowserStatus
```

Who controls the browser, as genai-host reports it on open and on every change.

**`CAMERA_REVEAL_EVENT`** · `src/frontend/lib/findInPage.ts:19` · constant · ×2 files · ×2 uses

```ts
export const CAMERA_REVEAL_EVENT
```

Sent by `revealHit` to whatever clips a hit without scrolling, which may be a surface with a camera of its own.
Such a surface calls `preventDefault` and glides by `detail`, in screen px; zero, for a hit in view, ends a glide to a former hit.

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

**`COMMIT_TITLE_RE`** · `src/frontend/lib/factory-answers/answers.ts:190` · constant · ×2 files · ×2 uses

```ts
export const COMMIT_TITLE_RE
```

A conventional commit subject: the form the title of a task or wave must have.

**`CanvasEndpoint`** · `src/frontend/lib/client/api/canvases.ts:16` · type · ×2 files · ×5 uses

```ts
export type CanvasEndpoint
```

API path of one canvas's snapshot and `/mutations` routes: the owner's by key, or a share link's (with `/stream`).

**`CanvasEndpoint`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](lib/client/api/canvases.ts.md#interface-CanvasEndpoint)

**`CanvasMutation`** · `src/frontend/lib/domain/canvasDocument.ts:111-117` · interface · ×2 files · ×7 uses

```ts
export interface CanvasMutation
```

One canvas change: upsert sets `value` on entity `id`, delete omits it.

**`CanvasText`** · `src/frontend/lib/domain/canvasDocument.ts:67-76` · interface · ×2 files · ×3 uses

```ts
export interface CanvasText
```

**`Capability`** · `src/frontend/lib/domain/threads.ts:40` · type · ×2 files · ×4 uses

```ts
export type Capability
```

**`ChatBase`** · `src/frontend/lib/chatTurn.ts:191` · interface · ×2 files · ×6 uses

```ts
export interface ChatBase
```

The chat as this client last read or saved it.

**`ChatContinuedElsewhere`** · `src/frontend/lib/chatTurn.ts:197-202` · class · ×2 files · ×2 uses

```ts
export class ChatContinuedElsewhere extends Error
```

The stored chat was continued elsewhere and `messages` changes what was there: nothing was written.

**`ConfigForm`** · `src/frontend/lib/domain/factory.ts:77` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](lib/factory-answers/answers.ts.md#interface-ConfigForm)

**`ConfigForm`** · `src/frontend/lib/factory-answers/answers.ts:1686-1704` · interface · ×2 files · ×5 uses

```ts
export interface ConfigForm
```

**`DEFAULT_PEN_COLOR`** · `src/frontend/lib/drawing.ts:30` · constant · ×2 files · ×2 uses

```ts
export const DEFAULT_PEN_COLOR
```

Stored colour of the default pen, displayed in the theme's text colour.

**`EdgeAttachment`** · `src/frontend/lib/domain/edgeRouting.ts:221-224` · interface · ×2 files · ×4 uses

```ts
export interface EdgeAttachment
```

**`EditResult`** · `src/frontend/lib/domain/memory.ts:28` · type · ×2 files · ×2 uses

```ts
export type EditResult
```

Outcome of one edit, in batch order; `id` is the new fact's id of an add.

**`EditableRecordKind`** · `src/frontend/lib/domain/brainstorm.ts:23` · type · ×2 files · ×4 uses

```ts
export type EditableRecordKind
```

The records a card edits; plan notes are only shown.

**`FactoryNotice`** · `src/frontend/lib/domain/factoryNotices.ts:15-26` · interface · ×2 files · ×6 uses

```ts
export interface FactoryNotice
```

**`FactoryPlan`** · `src/frontend/lib/domain/factory.ts:221` · type · ×2 files · ×3 uses

```ts
export type FactoryPlan
```

`plans.get {plan: <store>}`.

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

**`FactoryTopic`** · `src/frontend/lib/client/index.ts:16` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/streams/factoryChanges.ts`](lib/client/streams/factoryChanges.ts.md#interface-FactoryTopic)

**`FactoryTopic`** · `src/frontend/lib/client/streams/factoryChanges.ts:25-33` · type · ×2 files · ×3 uses

```ts
export type FactoryTopic
```

What a notice says changed; a wave goes by the first 8 characters of its id, a task and a session by the whole id.

**`FactoryWave`** · `src/frontend/lib/domain/factory.ts:183` · type · ×2 files · ×2 uses

```ts
export type FactoryWave
```

A wave as every client sees it: tasks on one branch, reviewed and merged as a whole.

**`FindingHead`** · `src/frontend/lib/client/api/findings.ts:11` · type · ×2 files · ×17 uses

```ts
export type FindingHead
```

**`FindingHead`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×17 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-FindingHead)

**`FormChange`** · `src/frontend/lib/domain/factory.ts:77` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](lib/factory-answers/answers.ts.md#interface-FormChange)

**`FormChange`** · `src/frontend/lib/factory-answers/answers.ts:1680-1684` · interface · ×2 files · ×2 uses

```ts
export interface FormChange
```

One changed value: `yaml` is a section's text, `value` any other; neither or null takes the key out of the file.

**`GraphCommit`** · `src/frontend/lib/factory-answers/answers.ts:657` · type · ×2 files · ×3 uses

```ts
export type GraphCommit
```

A merged task's commit: git's short hash and its subject line.

**`HostChoice`** · `src/frontend/lib/client/api/system.ts:123` · type · ×2 files · ×3 uses

```ts
export type HostChoice
```

**`HostChoice`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-HostChoice)

**`IDLE_SESSION_STATUS`** · `src/frontend/lib/client/index.ts:29` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-IDLE_SESSION_STATUS)

**`IDLE_SESSION_STATUS`** · `src/frontend/lib/client/state/sessionRows.ts:74` · constant · ×2 files · ×2 uses

```ts
export const IDLE_SESSION_STATUS: SessionStatus
```

**`INHERITED_MODEL`** · `src/frontend/lib/domain/threads.ts:325` · constant · ×2 files · ×2 uses

```ts
export const INHERITED_MODEL
```

The model id a harness lists for "its own pick" (Pi's default): names no model, so it is never offered or chosen by itself.

**`KernelSpecInfo`** · `src/frontend/lib/domain/jupyter.ts:8` · type · ×2 files · ×2 uses

```ts
export type KernelSpecInfo
```

One kernel environment the backend offers for a notebook; `needs_ipykernel`: starting a kernel in it installs ipykernel first.

**`KernelSpecs`** · `src/frontend/lib/domain/jupyter.ts:11` · type · ×2 files · ×5 uses

```ts
export type KernelSpecs
```

`default`: the spec a notebook opens with when it names none.

**`LatexIssue`** · `src/frontend/lib/domain/latex.ts:12` · type · ×2 files · ×2 uses

```ts
export type LatexIssue
```

A TeX error: `file` (absolute) and `line` are null when the log names none.

**`LoginMethod`** · `src/frontend/lib/client/api/logins.ts:8` · type · ×2 files · ×4 uses

```ts
export type LoginMethod
```

**`LoginMethod`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-LoginMethod)

**`MAIN_OPENED_EVENT`** · `src/frontend/lib/findInPage.ts:22` · constant · ×2 files · ×2 uses

```ts
export const MAIN_OPENED_EVENT
```

Sent on the window once the user opened something in a tab: they go on there, wherever they opened it from. Not for a rename or a first save.

**`MEMORY_TOOL_NAMES`** · `src/frontend/lib/domain/memoryTool.ts:7` · constant · ×2 files · ×2 uses

```ts
export const MEMORY_TOOL_NAMES
```

The memory tools' names; the backend expands the chat's `memory` toggle into these.

**`MachineStatus`** · `src/frontend/lib/client/api/system.ts:122` · type · ×2 files · ×4 uses

```ts
export type MachineStatus
```

**`MachineStatus`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-MachineStatus)

**`MapAgentView`** · `src/frontend/lib/factory-answers/answers.ts:1647-1655` · interface · ×2 files · ×3 uses

```ts
export interface MapAgentView
```

`note` only when the map cannot be read: then `parts` is empty.

**`MapViewPart`** · `src/frontend/lib/factory-answers/answers.ts:1645` · type · ×2 files · ×5 uses

```ts
export type MapViewPart
```

One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always part.

**`MapViewRole`** · `src/frontend/lib/factory-answers/answers.ts:1641` · type · ×2 files · ×4 uses

```ts
export type MapViewRole
```

**`NOTICE_REST_MS`** · `src/frontend/lib/client/index.ts:18` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/pacedRuns.ts`](lib/client/streams/pacedRuns.ts.md#interface-NOTICE_REST_MS)

**`NOTICE_REST_MS`** · `src/frontend/lib/client/streams/pacedRuns.ts:5` · constant · ×2 files · ×2 uses

```ts
export const NOTICE_REST_MS
```

The least time between the end of a read and the next one a factory notice causes.

**`NestedCallState`** · `src/frontend/lib/domain/threads.ts:527` · type · ×2 files · ×3 uses

```ts
export type NestedCallState
```

**`NestedCanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:44-48` · type · ×2 files · ×3 uses

```ts
export type NestedCanvasAttachment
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

**`PatchFile`** · `src/frontend/lib/diff.ts:9-13` · interface · ×2 files · ×6 uses

```ts
export interface PatchFile
```

One file of a unified patch: paths from its `---`/`+++` header (absent for a bare hunk list), its numbered lines.

**`PendingMessage`** · `src/frontend/lib/client/index.ts:31` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-PendingMessage)

**`PendingMessage`** · `src/frontend/lib/domain/threads.ts:65` · type · ×2 files · ×4 uses

```ts
export type PendingMessage
```

A message sent as `steer` or `queue` (a follow-up) that the harness has not read yet.

**`PiCatalog`** · `src/frontend/lib/domain/types.ts:182` · type · ×2 files · ×7 uses

```ts
export type PiCatalog
```

**`PiFileScope`** · `src/frontend/lib/client/api/pi.ts:12` · type · ×2 files · ×4 uses

```ts
export type PiFileScope
```

Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd).

**`PiFileScope`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](lib/client/api/pi.ts.md#interface-PiFileScope)

**`RoleSum`** · `src/frontend/lib/factory-answers/answers.ts:821-826` · interface · ×2 files · ×3 uses

```ts
export interface RoleSum
```

Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and `cost` as `sumKnown`.

**`RootFile`** · `src/frontend/lib/domain/files.ts:8` · type · ×2 files · ×4 uses

```ts
export type RootFile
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

**`SKILL_CALL`** · `src/frontend/lib/domain/threads.ts:249` · constant · ×2 files · ×2 uses

```ts
export const SKILL_CALL
```

A text opening with a skill call, `$<name>`; whether a skill has that name is for the library or the session to say.

**`ScheduledTask`** · `src/frontend/lib/domain/schedules.ts:7` · type · ×2 files · ×17 uses

```ts
export type ScheduledTask
```

**`SendMode`** · `src/frontend/lib/client/index.ts:31` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-SendMode)

**`SendMode`** · `src/frontend/lib/domain/threads.ts:261` · type · ×2 files · ×2 uses

```ts
export type SendMode
```

`prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end.

**`ShownField`** · `src/frontend/lib/domain/factory.ts:77` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](lib/factory-answers/answers.ts.md#interface-ShownField)

**`ShownField`** · `src/frontend/lib/factory-answers/answers.ts:1677` · type · ×2 files · ×7 uses

```ts
export type ShownField
```

One field: where it stands in the file, how it is shown and what holds while it is not set (null: nothing).

**`SignInFlow`** · `src/frontend/lib/client/api/logins.ts:9` · type · ×2 files · ×6 uses

```ts
export type SignInFlow
```

**`SignInFlow`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×6 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-SignInFlow)

**`StoreItem`** · `src/frontend/lib/client/api/library.ts:8` · type · ×2 files · ×7 uses

```ts
export type StoreItem
```

**`StoreItem`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-StoreItem)

**`StoreItemDetail`** · `src/frontend/lib/client/api/library.ts:9` · type · ×2 files · ×2 uses

```ts
export type StoreItemDetail
```

**`StoreItemDetail`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-StoreItemDetail)

**`StoredImage`** · `src/frontend/lib/domain/latex.ts:36` · type · ×2 files · ×6 uses

```ts
export type StoredImage
```

A pasted image stored on disk: its absolute `path`, its `placeholder_path` (image folder and file name) relative to the folder it is stored under, the `reference` line to insert into the open file and the `changed` absolute paths of other files the paste rewrote (the root when `graphicx` was added).

**`TIERS`** · `src/frontend/lib/factory-answers/answers.ts:195` · constant · ×2 files · ×2 uses

```ts
export const TIERS
```

The model tiers a project names, the least capable first; `roles` say which role runs on which. `cheap` is no agent's: gigachad runs small one-shot chores on it.

**`ThemeName`** · `src/frontend/lib/palette.ts:13` · type · ×2 files · ×2 uses

```ts
export type ThemeName
```

**`ThreadDefaults`** · `src/frontend/lib/domain/threads.ts:95` · type · ×2 files · ×2 uses

```ts
export type ThreadDefaults
```

What a new thread starts on without a model pick: the place resolver's one default, shaped like a `ModelRef`.

**`Topic`** · `src/frontend/lib/domain/memory.ts:17` · type · ×2 files · ×2 uses

```ts
export type Topic
```

A topic with its facts.

**`TopicEdit`** · `src/frontend/lib/domain/memory.ts:20-25` · type · ×2 files · ×2 uses

```ts
export type TopicEdit
```

One edit of a batch; `expect` on update is the text last seen, a different stored text fails with `conflict`.

**`TopicFact`** · `src/frontend/lib/domain/memory.ts:14` · type · ×2 files · ×4 uses

```ts
export type TopicFact
```

A fact of a topic; `at`, `by` and `why` belong to its last change.

**`WIDGET_ERROR_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:420` · constant · ×2 files · ×2 uses

```ts
export const WIDGET_ERROR_UI_PART_TOOL
```

**`WIDGET_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:389` · constant · ×2 files · ×3 uses

```ts
export const WIDGET_UI_PART_TOOL
```

The tool whose UI-only parts are widgets: HTML pages the agent shows the user.

**`WorkKind`** · `src/frontend/lib/factory-answers/answers.ts:672` · type · ×2 files · ×3 uses

```ts
export type WorkKind
```

**`ZoomAnchor`** · `src/frontend/lib/domain/viewport.ts:14` · type · ×2 files · ×2 uses

```ts
export type ZoomAnchor
```

**`abbreviatePath`** · `src/frontend/lib/paths.ts:19-23` · function · ×2 files · ×4 uses

```ts
export function abbreviatePath(path: string): string
```

`path` cut to `<root><first dir>/.../<last dir>`, e.g. `~/git/.../feat`; paths with fewer than three dirs stay whole.

**`activeThemeName`** · `src/frontend/lib/palette.ts:22-25` · function · ×2 files · ×2 uses

```ts
export function activeThemeName(): ThemeName
```

**`addFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:46-48` · function · ×2 files · ×2 uses

```ts
export async function addFileRoot(path: string): Promise<void>
```

**`addFileRoot`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-addFileRoot)

**`allDocumentsResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-allDocumentsResource)

**`allDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:145` · constant · ×2 files · ×2 uses

```ts
export const allDocumentsResource
```

Every document any project references, the document picker's global list.

**`announceFileChange`** · `src/frontend/lib/client/index.ts:25` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](lib/client/state/fileEvents.ts.md#interface-announceFileChange)

**`announceFileChange`** · `src/frontend/lib/client/state/fileEvents.ts:36-38` · function · ×2 files · ×2 uses

```ts
export function announceFileChange(path: string): void
```

Tell every `onFileChange` listener that the file at `path` changed. The file watcher announces what it sees on disk, and this device announces its own changes through the backend (their change events never come back).

**`answerAsk`** · `src/frontend/lib/client/api/decisions.ts:15-18` · function · ×2 files · ×2 uses

```ts
export async function answerAsk(askId: string, choice: AskAnswerChoice): Promise<Ask>
```

Stores the answer, then delivers it; the returned ask's `delivery` says whether it reached the asker. 409 once answered.

**`answerAsk`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/decisions.ts`](lib/client/api/decisions.ts.md#interface-answerAsk)

**`apiRoot`** · `src/frontend/lib/client/index.ts:6` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-apiRoot)

**`apiRoot`** · `src/frontend/lib/client/urls.ts:27-29` · function · ×2 files · ×2 uses

```ts
export function apiRoot(): string
```

What the backend's root-relative paths (`/api/assets/...`) resolve against: its origin, plus the prefix a proxy serves it under.

**`appendAnswerLine`** · `src/frontend/lib/answerSegments.ts:82-87` · function · ×2 files · ×3 uses

```ts
export function appendAnswerLine(content: string, line: string): string
```

`content` followed by `line` as answer text: reasoning that was cut off ends first, else the line would count as reasoning.

**`applyArchitectureOperations`** · `src/frontend/lib/client/api/architecture.ts:24-26` · function · ×2 files · ×3 uses

```ts
export function applyArchitectureOperations(slug: string, ops: ArchitectureOperation[], file: string | null): Promise<ArchitectureWorkspace>
```

`file` is the editing window's source, where top-level elements drawn there are written; null for ops that name their own file, e.g. creating a system.

**`applyArchitectureOperations`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](lib/client/api/architecture.ts.md#interface-applyArchitectureOperations)

**`applyCanvasMutations`** · `src/frontend/lib/domain/canvasDocument.ts:132-148` · function · ×2 files · ×4 uses

```ts
export function applyCanvasMutations(document: CanvasDocument, mutations: CanvasMutation[]): CanvasDocument
```

Apply upserts and deletes in order to a copy of `document`, touching only affected collections.

**`architectureResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-architectureResource)

**`architectureResource`** · `src/frontend/lib/client/state/resources.ts:167-170` · constant · ×2 files · ×7 uses

```ts
export const architectureResource
```

A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives.

**`archiveThread`** · `src/frontend/lib/client/api/threads.ts:187-189` · function · ×2 files · ×2 uses

```ts
export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void>
```

**`archiveThread`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-archiveThread)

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

Defined in [`src/frontend/lib/domain/edgeBend.ts`](lib/domain/edgeBend.ts.md#interface-bendPoint)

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

**`cascadeDelete`** · `src/frontend/lib/client/api/chat.ts:86-90` · function · ×2 files · ×2 uses

```ts
export async function cascadeDelete(filename: string): Promise<{ status: string; deleted: string[] }>
```

**`cascadeDelete`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-cascadeDelete)

**`codemodeScriptOf`** · `src/frontend/lib/domain/threads.ts:522-525` · function · ×2 files · ×2 uses

```ts
export function codemodeScriptOf(toolName: string, args: unknown): string | null
```

The script of a codemode call; null for any other call or arguments without a script.

**`compactTokens`** · `src/frontend/lib/utils.ts:13-15` · function · ×2 files · ×4 uses

```ts
export function compactTokens(tokens: number): string
```

`950`, `12k`, `48.2k`: the token figure of a context readout.

**`contextTone`** · `src/frontend/lib/utils.ts:18-21` · function · ×2 files · ×2 uses

```ts
export function contextTone(tokens: number | null): string
```

Context readout tone, by tokens not share: long contexts get slow, costly and forgetful whatever the window. Bold past 200k, yellow past 400k.

**`createBuildQueue`** · `src/frontend/lib/latexBuildQueue.ts:9-30` · function · ×2 files · ×2 uses

```ts
export function createBuildQueue(build: () => Promise<void>): () => Promise<void>
```

Run `build` one at a time. The returned trigger resolves once a build that started after the call has finished.

- A trigger during a build asks for exactly one more build after it, however many arrive
- `build` must not throw

**`createFlush`** · `src/frontend/lib/chatTurn.ts:87-103` · function · ×2 files · ×2 uses

```ts
export function createFlush(onFlush: () => void)
```

Throttle `onFlush` to one call per FLUSH_MS. `final` runs a pending call at once, without one it does nothing.

**`createResource`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-createResource)

**`createResource`** · `src/frontend/lib/client/state/resource.ts:55-183` · function · ×2 files · ×2 uses

```ts
export function createResource<T>(
  read: (signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): Resource<T>
```

Share `read`'s result between every caller and subscriber.

**`createThread`** · `src/frontend/lib/client/index.ts:30` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/threadLists.ts`](lib/client/state/threadLists.ts.md#interface-createThread)

**`createThread`** · `src/frontend/lib/client/state/threadLists.ts:14-18` · function · ×2 files · ×2 uses

```ts
export async function createThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

**`currentReadMarks`** · `src/frontend/lib/client/index.ts:29` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-currentReadMarks)

**`currentReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:154-157` · function · ×2 files · ×3 uses

```ts
export function currentReadMarks(): Record<string, string>
```

Per thread id the `updatedAt` the user last read; the same object until the marks change.

**`defaultArchitectureEntry`** · `src/frontend/lib/domain/architecturePaths.ts:12-13` · constant · ×2 files · ×3 uses

```ts
export const defaultArchitectureEntry
```

The entry a window opens without a file: the first system, else the first entry that has a view.

**`deleteDocument`** · `src/frontend/lib/client/index.ts:22` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](lib/client/state/documentChanges.ts.md#interface-deleteDocument)

**`deleteDocument`** · `src/frontend/lib/client/state/documentChanges.ts:12-15` · function · ×2 files · ×2 uses

```ts
export async function deleteDocument(scope: string, path: string): Promise<void>
```

Delete `path` from project `scope` (the loose notes for "").

**`deleteThread`** · `src/frontend/lib/client/api/threads.ts:191-193` · function · ×2 files · ×3 uses

```ts
export function deleteThread(threadId: ThreadId): Promise<void>
```

**`deleteThread`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-deleteThread)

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

**`fetchLegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:141-149` · function · ×2 files · ×3 uses

```ts
export async function fetchLegacySessionItems(sessionId: string, signal?: AbortSignal, held: ThreadItem[] = []): Promise<LegacySessionItems>
```

The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript).

With the items `held` of an earlier read only what follows those that can no longer change is sent: up to the first tool call
without a result, which fills in later. The answer is the whole transcript either way.

**`fetchLegacySessionItems`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchLegacySessionItems)

**`fetchPiRepositories`** · `src/frontend/lib/client/api/pi.ts:17-19` · function · ×2 files · ×2 uses

```ts
export async function fetchPiRepositories(): Promise<PiRepository[]>
```

Git checkouts directly under `~/git` a Pi session may start in.

**`fetchPiRepositories`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](lib/client/api/pi.ts.md#interface-fetchPiRepositories)

**`fetchRootDiffFiles`** · `src/frontend/lib/client/api/git.ts:35-39` · function · ×2 files · ×2 uses

```ts
export async function fetchRootDiffFiles(root: string, counts = true): Promise<RootDiffFiles>
```

Files of the git working tree at a mounted root that differ from HEAD.

**`fetchRootDiffFiles`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/git.ts`](lib/client/api/git.ts.md#interface-fetchRootDiffFiles)

**`fetchThreadCommands`** · `src/frontend/lib/client/api/threads.ts:195-199` · function · ×2 files · ×2 uses

```ts
export async function fetchThreadCommands(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadCommand[]>
```

**`fetchThreadCommands`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThreadCommands)

**`fetchThreadDefaults`** · `src/frontend/lib/client/api/threads.ts:53-55` · function · ×2 files · ×2 uses

```ts
export function fetchThreadDefaults(cwd: string, agent?: string | null, signal?: AbortSignal): Promise<ThreadDefaults>
```

The harness, model and thinking a new coding thread in `cwd`, with `agent` if given, starts on when created without a model.

**`fetchThreadDefaults`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThreadDefaults)

**`filePreviewOf`** · `src/frontend/lib/domain/threads.ts:404-408` · function · ×2 files · ×3 uses

```ts
export function filePreviewOf(content: unknown): ShownFilePreview | null
```

**`fileRootsEnabledResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-fileRootsEnabledResource)

**`fileRootsEnabledResource`** · `src/frontend/lib/client/state/resources.ts:94` · constant · ×2 files · ×3 uses

```ts
export const fileRootsEnabledResource
```

Whether any file root is mounted.

**`findSynctexSource`** · `src/frontend/lib/client/api/latex.ts:19-22` · function · ×2 files · ×2 uses

```ts
export function findSynctexSource(root: string, page: number, x: number, y: number, word = "", offset = 0, occurrence = 0): Promise<SynctexClickedSource>
```

The source line and column SyncTeX finds for the spot `x`, `y` (PDF points from the top-left corner) on 1-based *page* of the PDF the root at absolute *root* built. The double-clicked *word* picks its own line of a beamer frame, whose whole body SyncTeX puts on `\end{frame}`, then the clicked character's 0-based *offset* in it and the word's 0-based *occurrence* among equal words of its rendered line give the column. Rejects with ApiError 404 when there is none, 503 without `synctex`.

**`findSynctexSource`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-findSynctexSource)

**`firstNamedModel`** · `src/frontend/lib/domain/threads.ts:328-330` · function · ×2 files · ×2 uses

```ts
export function firstNamedModel(harness: Harness): Model | undefined
```

A harness's first model that names a model, else its first.

**`fuzzyScore`** · `src/frontend/lib/fuzzy.ts:14-34` · function · ×2 files · ×2 uses

```ts
export function fuzzyScore(text: string, query: string): number | null
```

Subsequence fuzzy scorer shared by the file pickers; `src/lib/host_files/file_search.py` ranks the same way on the host. Returns `null` when the
query is not a subsequence of the text; higher scores rank better. Adjacent
matches and word-boundary hits (after `/`, space, `-`, `_`) are rewarded, and
longer texts are mildly penalised so tighter matches float to the top.

**`handOutTrace`** · `src/frontend/lib/perf/index.ts:17` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](lib/perf/interactions.ts.md#interface-handOutTrace)

**`handOutTrace`** · `src/frontend/lib/perf/interactions.ts:103-111` · function · ×2 files · ×2 uses

```ts
export function handOutTrace(name: InteractionName): void
```

Let the running `name` mark the requests from now on, in place of one started after it.

**`handoffUrl`** · `src/frontend/lib/hostHandoff.ts:15-17` · function · ×2 files · ×2 uses

```ts
export function handoffUrl(origin: string, { repo, text }: HostHandoff, page = "/"): string
```

The address that opens `page` of the gigachad at `origin` with `handoff`.

**`harnessesResource`** · `src/frontend/lib/client/index.ts:30` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/threadLists.ts`](lib/client/state/threadLists.ts.md#interface-harnessesResource)

**`harnessesResource`** · `src/frontend/lib/client/state/threadLists.ts:11` · constant · ×2 files · ×3 uses

```ts
export const harnessesResource
```

Every harness and its models: feeds the model picker, `capabilities` gate optional controls.

**`hasWaveSummary`** · `src/frontend/lib/domain/factoryNotices.ts:132-134` · function · ×2 files · ×3 uses

```ts
export function hasWaveSummary(notice: FactoryNotice): boolean
```

Whether the notice's body is a merged wave's summary, written for the user.

**`hostKey`** · `src/frontend/lib/client/api/system.ts:126` · constant · ×2 files · ×5 uses

```ts
export const hostKey
```

Tells hosts of one name apart.

**`hostKey`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-hostKey)

**`hostsResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-hostsResource)

**`hostsResource`** · `src/frontend/lib/client/state/resources.ts:125` · constant · ×2 files · ×2 uses

```ts
export const hostsResource
```

The hosts of the network; each read asks them again whether they answer.

**`imageFrameEmbeds`** · `src/frontend/lib/canvasRender.ts:8-12` · function · ×2 files · ×2 uses

```ts
export function imageFrameEmbeds(frames: readonly CanvasFrame[]): EmbedRect[]
```

Embed rects of a canvas's image frames.

**`injectedContextLabel`** · `src/frontend/lib/domain/threads.ts:513-516` · function · ×2 files · ×2 uses

```ts
export function injectedContextLabel(item: InjectedContextItem): string
```

The one line an injected context shows: an ended process's name and how it ended, a message's sender, any other injection's summary.

**`inkOutlinePath`** · `src/frontend/lib/drawing.ts:80-82` · function · ×2 files · ×2 uses

```ts
export function inkOutlinePath(points: number[][], size: number, highlight: boolean): string
```

SVG outline of a pen or highlighter stroke.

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

**`isNotebookPath`** · `src/frontend/lib/paths.ts:69-71` · function · ×2 files · ×2 uses

```ts
export function isNotebookPath(path: string): boolean
```

Whether `path` is a notebook the notebook editor opens: an absolute `.ipynb` (kernels and saves need the host path).

**`isUnwatched`** · `src/frontend/lib/perf/requestHeaders.ts:15` · constant · ×2 files · ×2 uses

```ts
export const isUnwatched
```

A preview (the only app served under a base path) or a browser an agent drives.

**`listAllChats`** · `src/frontend/lib/client/api/chat.ts:102-105` · function · ×2 files · ×2 uses

```ts
export async function listAllChats(signal?: AbortSignal): Promise<ChatListing[]>
```

Every chat of the login, newest first.

**`listAllChats`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-listAllChats)

**`loadCanvasSnapshot`** · `src/frontend/lib/client/api/canvases.ts:44-48` · function · ×2 files · ×2 uses

```ts
export async function loadCanvasSnapshot(endpoint: CanvasEndpoint): Promise<CanvasSnapshot>
```

Canvas snapshots carry their durable mutation revision for gapless stream resume.

**`loadCanvasSnapshot`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](lib/client/api/canvases.ts.md#interface-loadCanvasSnapshot)

**`loadTexProject`** · `src/frontend/lib/client/api/latex.ts:14-16` · function · ×2 files · ×2 uses

```ts
export function loadTexProject(path: string): Promise<TexProject>
```

The LaTeX project of the file at absolute *path*: its folder, root `.tex` and, when no root was found, the candidates.

**`loadTexProject`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-loadTexProject)

**`markZettelkastenNoteRead`** · `src/frontend/lib/client/api/zettelkasten.ts:19-21` · function · ×2 files · ×2 uses

```ts
export async function markZettelkastenNoteRead(name: string): Promise<void>
```

**`markZettelkastenNoteRead`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-markZettelkastenNoteRead)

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

**`observeFactoryChanges`** · `src/frontend/lib/client/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/factoryChanges.ts`](lib/client/streams/factoryChanges.ts.md#interface-observeFactoryChanges)

**`observeFactoryChanges`** · `src/frontend/lib/client/streams/factoryChanges.ts:88-101` · function · ×2 files · ×2 uses

```ts
export function observeFactoryChanges(listener: () => unknown, topics?: readonly FactoryTopic[]): () => void
```

Run `listener` after factory change notices and after each reopen following a drop, one run at a time. Returns the unobserve.

With `topics` it runs only after notices that hold one of them or that carry no topics, and after a reopen.

A listener that reads must return its promise: the next run waits for it and the rest after it. One that returns
undefined read nothing, so the next notice runs it at once.

**`offsetToCamera`** · `src/frontend/lib/domain/viewport.ts:25-31` · function · ×2 files · ×3 uses

```ts
export function offsetToCamera(offset: Point, scale: number, viewport: ViewportSize): InfiniteViewportCamera
```

Inverse of `cameraToOffset` at a given scale.

**`owedLeads`** · `src/frontend/lib/workbenchLead.ts:20` · constant · ×2 files · ×5 uses

```ts
export const owedLeads
```

**`pacedRuns`** · `src/frontend/lib/client/index.ts:18` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/pacedRuns.ts`](lib/client/streams/pacedRuns.ts.md#interface-pacedRuns)

**`pacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:16-52` · function · ×2 files · ×2 uses

```ts
export function pacedRuns(run: () => unknown, restMs: () => number): PacedRuns
```

`run` paced by `restMs`, the least time between the end of a run and the next one, asked anew for each wait.

**`parseFiles`** · `src/frontend/lib/client/api/uploads.ts:97-101` · function · ×2 files · ×2 uses

```ts
export async function parseFiles(chatId: string, filenames: string[], slug: string | null = null): Promise<ParsedAttachment[]>
```

**`parseFiles`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-parseFiles)

**`parsePatch`** · `src/frontend/lib/diff.ts:70-72` · function · ×2 files · ×2 uses

```ts
export function parsePatch(patch: string): PatchLine[]
```

Display lines of a unified patch with line numbers, every file's lines in order, file headers dropped.

**`penPressure`** · `src/frontend/lib/drawing.ts:99-101` · function · ×2 files · ×2 uses

```ts
export function penPressure(e: { pressure: number }): number
```

Pen pressure of a pointer event, with a mid value for mice and pens that report none.

**`piCatalogResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-piCatalogResource)

**`piCatalogResource`** · `src/frontend/lib/client/state/resources.ts:79` · constant · ×2 files · ×2 uses

```ts
export const piCatalogResource
```

Models the Pi gateway serves, with each one's context window and thinking ladder.

**`piCustomText`** · `src/frontend/lib/domain/threads.ts:553-557` · function · ×2 files · ×2 uses

```ts
export function piCustomText(content: unknown): string
```

The text of a Pi custom message's `content`: a string, or the text blocks of a block list.

**`plotTitleOf`** · `src/frontend/lib/domain/threads.ts:394-396` · function · ×2 files · ×2 uses

```ts
export function plotTitleOf(content: unknown): string | null
```

The name of the plot a part's content shows, null for any other content; the figure is read apart (`fetchThreadPlot`).

**`pointInPolygon`** · `src/frontend/lib/drawing.ts:19-27` · function · ×2 files · ×3 uses

```ts
export function pointInPolygon(x: number, y: number, poly: [number, number][]): boolean
```

Ray-casting point-in-polygon test, used by the lasso selection tools.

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

**`postSideQuestion`** · `src/frontend/lib/client/api/threads.ts:275-278` · function · ×2 files · ×2 uses

```ts
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary>
```

A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it.

**`postSideQuestion`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-postSideQuestion)

**`projectLead`** · `src/frontend/lib/workbenchLead.ts:28-31` · function · ×2 files · ×2 uses

```ts
export function projectLead(folder: string, root: string | null, cwd: string): string
```

The line that names a LaTeX project to a new session in `cwd`: its folder (relative to `cwd` when inside it, else absolute) and its root file relative to the folder.

**`readThreadWorkspaceDiff`** · `src/frontend/lib/client/api/threadWorkspace.ts:59-61` · function · ×2 files · ×2 uses

```ts
export function readThreadWorkspaceDiff(threadId: ThreadId, since: DiffStart = "target"): Promise<BranchChanges>
```

The workspace's code, uncommitted changes included, against where its branch left the target; shaped like a factory task's diff.

**`readThreadWorkspaceDiff`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-readThreadWorkspaceDiff)

**`readUnsavedEdit`** · `src/frontend/lib/storage.ts:69-72` · function · ×2 files · ×4 uses

```ts
export function readUnsavedEdit(editor: UnsavedEditor, path: string): UnsavedEdit | null
```

**`refreshProviderUsage`** · `src/frontend/lib/client/index.ts:28` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-refreshProviderUsage)

**`refreshProviderUsage`** · `src/frontend/lib/client/state/resources.ts:120-122` · function · ×2 files · ×3 uses

```ts
export async function refreshProviderUsage(): Promise<void>
```

Read usage past the server's cache into `providerUsageResource`.

**`refreshRootTree`** · `src/frontend/lib/client/index.ts:28` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-refreshRootTree)

**`refreshRootTree`** · `src/frontend/lib/client/state/resources.ts:198-200` · function · ×2 files · ×3 uses

```ts
export async function refreshRootTree(): Promise<void>
```

Read the file mount tree again, after this device mounted, unmounted or changed files on disk.

**`removeStorage`** · `src/frontend/lib/storage.ts:27-33` · function · ×2 files · ×2 uses

```ts
export function removeStorage(key: string): void
```

`localStorage.removeItem(key)`, silently skipped when storage is unavailable.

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

**`reportWidgetError`** · `src/frontend/lib/client/api/threads.ts:337-340` · function · ×2 files · ×2 uses

```ts
export async function reportWidgetError(threadId: string, widget: string, message: string): Promise<void>
```

Hand a script error of a shown widget to the thread's agent, with the next message.

**`reportWidgetError`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-reportWidgetError)

**`resolveLocalFileHref`** · `src/frontend/lib/fileLinks.ts:21-36` · function · ×2 files · ×2 uses

```ts
export function resolveLocalFileHref(href: string, base: string): string | null
```

Absolute path a markdown link or inline code names, null for anything else (URLs, anchors, API paths).

- Relative paths resolve against `base`, a trailing `:line[:col]` is dropped, `~/` becomes the home directory `base` lies in, else it stays for the file API to expand

**`resourceFamily`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-resourceFamily)

**`resourceFamily`** · `src/frontend/lib/client/state/resource.ts:193-207` · function · ×2 files · ×2 uses

```ts
export function resourceFamily<T>(
  read: (key: string, signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): ResourceFamily<T>
```

One resource per key, created on first use with `options`, e.g. the reasoning levels of each model.

**`retryImport`** · `src/frontend/lib/retryImport.ts:8-17` · function · ×2 files · ×2 uses

```ts
export async function retryImport<T>(load: () => Promise<T>): Promise<T>
```

`load()`, called again with backoff when it rejects, up to `ATTEMPTS` times. Rejects with the last error.

**`retryThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:34-36` · function · ×2 files · ×2 uses

```ts
export function retryThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Merge the workspace again after a failed merge, checks included.

**`retryThreadWorkspace`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-retryThreadWorkspace)

**`revalidateMounts`** · `src/frontend/lib/client/index.ts:28` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-revalidateMounts)

**`revalidateMounts`** · `src/frontend/lib/client/state/resources.ts:224-226` · function · ×2 files · ×2 uses

```ts
export function revalidateMounts(): void
```

Read every loaded mount tree and every mount's loaded worktrees again, which change without a change event.

**`runThreadCommand`** · `src/frontend/lib/client/api/threads.ts:206-208` · function · ×2 files · ×2 uses

```ts
export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void>
```

**`runThreadCommand`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-runThreadCommand)

**`sandboxAssetUrl`** · `src/frontend/lib/client/index.ts:6` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-sandboxAssetUrl)

**`sandboxAssetUrl`** · `src/frontend/lib/client/urls.ts:72-74` · function · ×2 files · ×3 uses

```ts
export function sandboxAssetUrl(assetPath: string): string
```

**`saveChat`** · `src/frontend/lib/client/api/projects.ts:82-90` · function · ×2 files · ×2 uses

```ts
export async function saveChat(
  historyFile: string, projectSlug: string | null, messages: Message[],
  opts: { chatId: string; title: string; usage?: Usage; expectedRevision?: string },
): Promise<string>
```

Save a chat to `historyFile`: through its project's tab when it belongs to `projectSlug`, as a plain history otherwise.
Resolves to the chat's new revision. With an `expectedRevision` the file no longer has, rejects with an `ApiError` of status 412.

**`saveChat`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-saveChat)

**`saveOverBase`** · `src/frontend/lib/chatTurn.ts:232-249` · function · ×2 files · ×2 uses

```ts
export async function saveOverBase(target: ChatTarget, base: ChatBase, messages: Message[]): Promise<ChatBase>
```

Save `messages`, which this client made from `base`. Resolves to what the file holds now, the next save's base.

- Turns an earlier save of this client stored, its answer lost, are not added again
- Continued elsewhere: added messages go behind the stored ones, any other change rejects with `ChatContinuedElsewhere`
- Rejects with the read's `ApiError` when the file is gone, and with the last 412 when the chat keeps changing

**`searchChats`** · `src/frontend/lib/client/api/chat.ts:108-111` · function · ×2 files · ×2 uses

```ts
export async function searchChats(query: string, limit = 20, signal?: AbortSignal): Promise<ChatSearchHit[]>
```

Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats.

**`searchChats`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-searchChats)

**`searchSessionThreads`** · `src/frontend/lib/client/index.ts:29` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-searchSessionThreads)

**`searchSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:437-440` · function · ×2 files · ×2 uses

```ts
export async function searchSessionThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it.

**`sessionKey`** · `src/frontend/lib/paths.ts:43-46` · function · ×2 files · ×2 uses

```ts
export function sessionKey(name: string): string
```

The `sessionStorage` key of `name` for this app's data.

- All previews share the preview gate's origin and reuse each other's ports, but each has a database of its own: without the
  preview's id in the key one would restore the tabs of another, whose chats it does not have
- The id stays the same when a preview starts again on a fresh database copy: tabs of chats made in the dropped copy are
  still restored then

**`sessionRowList`** · `src/frontend/lib/client/index.ts:29` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-sessionRowList)

**`sessionRowList`** · `src/frontend/lib/client/state/sessionRows.ts:256-270` · function · ×2 files · ×2 uses

```ts
export function sessionRowList(filter: ThreadListFilter = {}): Resource<SessionRow[]>
```

The rows of `filter`, newest first.

**`sessionStatus`** · `src/frontend/lib/client/index.ts:29` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-sessionStatus)

**`sessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:121-132` · function · ×2 files · ×3 uses

```ts
export function sessionStatus(row: SessionRow, readMark: string | undefined): SessionStatus
```

The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change.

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

**`splitAnswer`** · `src/frontend/lib/answerSegments.ts:28-57` · function · ×2 files · ×2 uses

```ts
export function splitAnswer(content: string, isStreaming = false): AnswerSegment[]
```

The answer's segments, never empty ones; reasoning blocks with nothing between them are one segment.

**`startPageRecording`** · `src/frontend/lib/perf/index.ts:23-31` · function · ×2 files · ×2 uses

```ts
export function startPageRecording(): void
```

Turn recording on for this page load, which starts `app_load`; a repeated call and the prerender change nothing.

**`startsWithConversation`** · `src/frontend/lib/chatTurn.ts:205-207` · function · ×2 files · ×3 uses

```ts
export function startsWithConversation(messages: Message[], start: Message[]): boolean
```

Whether `messages` begins with the turns of `start`, by role and content.

**`storeUnsavedEdit`** · `src/frontend/lib/storage.ts:75-77` · function · ×2 files · ×4 uses

```ts
export function storeUnsavedEdit(editor: UnsavedEditor, path: string, edit: UnsavedEdit | null): void
```

Keep `edit` as the unsaved one of `path`, null forgets it.

**`subagentThreadsResource`** · `src/frontend/lib/client/index.ts:33` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](lib/client/state/threadWorkspace.ts.md#interface-subagentThreadsResource)

**`subagentThreadsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:30-33` · constant · ×2 files · ×3 uses

```ts
export const subagentThreadsResource
```

The ids of the threads whose subagents still work.

**`subscribeFactoryReads`** · `src/frontend/lib/client/index.ts:23` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](lib/client/state/factoryReads.ts.md#interface-subscribeFactoryReads)

**`subscribeFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:227-230` · function · ×2 files · ×3 uses

```ts
export function subscribeFactoryReads(listener: () => void): () => void
```

Run `listener` when the value or failure of any factory read changed.

**`subscribeToCanvasMutationBatches`** · `src/frontend/lib/client/index.ts:13` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/canvas.ts`](lib/client/streams/canvas.ts.md#interface-subscribeToCanvasMutationBatches)

**`subscribeToCanvasMutationBatches`** · `src/frontend/lib/client/streams/canvas.ts:120-149` · function · ×2 files · ×2 uses

```ts
export function subscribeToCanvasMutationBatches(
  endpoint: CanvasEndpoint,
  sinceRevision: number,
  onBatch: (batch: CanvasAcceptedBatch) => void,
  onConnectionState: (state: ConnectionState) => void,
  onResync: () => void,
): () => void
```

Subscribe to one canvas's gapless batch feed after `sinceRevision` (the snapshot's revision).
`onConnectionState` receives every change of this stream's connection state. Returns the unsubscribe.
`onResync` is called once, after this subscription ended: load the snapshot again and subscribe from its revision.

**`switchColors`** · `src/frontend/lib/themeTransition.ts:29-35` · function · ×2 files · ×2 uses

```ts
export function switchColors(applyColors: () => void)
```

Apply a color change through the theme bloom: the new palette reveals from the viewport center.

- `applyColors` must update the DOM synchronously (wrap React state in `flushSync`)
- A switch during a running bloom waits for it to finish, instead of skipping it to its end state
- Falls back to an instant change without View Transitions or with reduced motion

**`takeHostHandoff`** · `src/frontend/lib/hostHandoff.ts:27-31` · function · ×2 files · ×2 uses

```ts
export function takeHostHandoff(): HostHandoff | null
```

Read the hand-over and remove it from the address, so a reload does not repeat it.

**`threadAgentName`** · `src/frontend/lib/domain/threads.ts:115-118` · function · ×2 files · ×2 uses

```ts
export function threadAgentName(summary: ThreadSummary): string | null
```

The agent a thread's header names: its agent's stored name, else `Coding`; null where neither is true (a role or an imported thread).

**`threadWidgetPageUrl`** · `src/frontend/lib/client/index.ts:6` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-threadWidgetPageUrl)

**`threadWidgetPageUrl`** · `src/frontend/lib/client/urls.ts:58-60` · function · ×2 files · ×2 uses

```ts
export function threadWidgetPageUrl(threadId: string, widget: string): string
```

A widget of a thread as a page of its own, in a sandbox without access to the app.

**`unmergedThreadsResource`** · `src/frontend/lib/client/index.ts:33` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](lib/client/state/threadWorkspace.ts.md#interface-unmergedThreadsResource)

**`unmergedThreadsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:24-27` · constant · ×2 files · ×4 uses

```ts
export const unmergedThreadsResource
```

The ids of the threads whose workspace holds work not merged yet, also once its worktree was released.

**`uploadFactoryImage`** · `src/frontend/lib/client/api/factory.ts:58-63` · function · ×2 files · ×2 uses

```ts
export async function uploadFactoryImage(image: File): Promise<string>
```

Store an image for a task's request or message on the host, resolves to its absolute path.

**`uploadFactoryImage`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](lib/client/api/factory.ts.md#interface-uploadFactoryImage)

**`useUserSettingsReady`** · `src/frontend/lib/settings/userSettings.ts:228-230` · function · ×2 files · ×2 uses

```ts
export function useUserSettingsReady(): boolean
```

A value is known, from this browser's cache or the server; false only on a browser's first visit until the load answers.

**`widgetErrorOf`** · `src/frontend/lib/domain/threads.ts:429-433` · function · ×2 files · ×2 uses

```ts
export function widgetErrorOf(content: unknown): ThreadWidgetError | null
```

**`widgetOf`** · `src/frontend/lib/domain/threads.ts:443-448` · function · ×2 files · ×3 uses

```ts
export function widgetOf(content: unknown): ThreadWidget | null
```

The widget version a part's content holds, null for any other content.

**`withLead`** · `src/frontend/lib/workbenchLead.ts:67-70` · function · ×2 files · ×2 uses

```ts
export function withLead(text: string, lead: string | undefined): string
```

`text` led by `lead` and a blank line, unless there is no lead or `text` calls a command (`/name`) or a skill (`$name`), which must stay first.

**`writeArchitectureSource`** · `src/frontend/lib/client/api/architecture.ts:33-36` · function · ×2 files · ×2 uses

```ts
export function writeArchitectureSource(slug: string, path: string, content: string, base?: string): Promise<ArchitectureWorkspace>
```

Replaces `path` with `content`; rejected unless the model then parses without errors.
- With `base`, the text `content` was made from, changes the file got since are merged in; an `ApiError` of status 409
  when they touch the same lines, nothing is written then

**`writeArchitectureSource`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](lib/client/api/architecture.ts.md#interface-writeArchitectureSource)

**`zettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:15-17` · function · ×2 files · ×3 uses

```ts
export async function zettelkastenNote(name: string, signal?: AbortSignal): Promise<ZettelkastenNote>
```

**`zettelkastenNote`** · `src/frontend/lib/client/index.ts:11` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenNote)

**`ACCENTS`** · `src/frontend/lib/theme/customTheme.ts:27-31` · constant · ×1 files · ×1 uses

```ts
export const ACCENTS: { name: string; hue: number }[]
```

**`AgentRow`** · `src/frontend/lib/factory-answers/answers.ts:1270-1286` · interface · ×1 files · ×5 uses

```ts
export interface AgentRow extends AgentRun
```

One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it.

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

**`BrainstormPlan`** · `src/frontend/lib/domain/brainstorm.ts:60` · type · ×1 files · ×4 uses

```ts
export type BrainstormPlan
```

**`BrainstormQuestion`** · `src/frontend/lib/domain/brainstorm.ts:58` · type · ×1 files · ×1 uses

```ts
export type BrainstormQuestion
```

**`BranchChild`** · `src/frontend/lib/domain/histories.ts:13` · type · ×1 files · ×1 uses

```ts
export type BranchChild
```

**`BrowserConnection`** · `src/frontend/lib/client/index.ts:20` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-BrowserConnection)

**`BrowserConnection`** · `src/frontend/lib/client/streams/threadBrowser.ts:68-72` · interface · ×1 files · ×3 uses

```ts
export interface BrowserConnection
```

**`BrowserFrame`** · `src/frontend/lib/client/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-BrowserFrame)

**`BrowserFrame`** · `src/frontend/lib/client/streams/threadBrowser.ts:34-39` · interface · ×1 files · ×1 uses

```ts
export interface BrowserFrame
```

One screencast frame: a base64 JPEG of the page at its device size in CSS pixels.

**`BrowserInput`** · `src/frontend/lib/client/index.ts:20` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-BrowserInput)

**`BrowserInput`** · `src/frontend/lib/client/streams/threadBrowser.ts:58-63` · type · ×1 files · ×2 uses

```ts
export type BrowserInput
```

Owner input in page coordinates, the shapes agent-browser's stream takes.

**`BrowserPageCopy`** · `src/frontend/lib/client/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-BrowserPageCopy)

**`BrowserPageCopy`** · `src/frontend/lib/client/streams/threadBrowser.ts:50-53` · interface · ×1 files · ×1 uses

```ts
export interface BrowserPageCopy
```

The shown page's address and `sessionStorage`: what a copy of it in another browser starts from.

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

**`CONTEXT_PART_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:896` · constant · ×1 files · ×1 uses

```ts
export const CONTEXT_PART_KINDS
```

Every kind of part in an agent's first context.

**`CORNER_RADIUS`** · `src/frontend/lib/domain/edgeRouting.ts:329` · constant · ×1 files · ×1 uses

```ts
export const CORNER_RADIUS
```

Orthogonal connector, like a flowchart: leave each card perpendicular to its
side. Facing sides give a Z whose middle lane `bend` shifts along the axis;
perpendicular sides give a single L. Corners are rounded.

**`CanvasAcceptedBatch`** · `src/frontend/lib/domain/canvasDocument.ts:119-123` · interface · ×1 files · ×1 uses

```ts
export interface CanvasAcceptedBatch
```

**`CanvasEmbedRect`** · `src/frontend/lib/canvasExport.ts:88-94` · interface · ×1 files · ×1 uses

```ts
export interface CanvasEmbedRect
```

A rendered PDF page already lives in a same-origin canvas. Reuse that decoded
bitmap for whiteboard screenshots instead of fetching and rendering its source again.

**`Capability`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-Capability)

**`ChatHistoryEntry`** · `src/frontend/lib/chatTurn.ts:22` · type · ×1 files · ×1 uses

```ts
export type ChatHistoryEntry
```

**`ChatSearchHit`** · `src/frontend/lib/client/api/chat.ts:99` · type · ×1 files · ×1 uses

```ts
export type ChatSearchHit
```

A chat holding the query, with its matches (capped per chat by the backend).

**`ChatSearchHit`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-ChatSearchHit)

**`ChatSearchMatch`** · `src/frontend/lib/client/api/chat.ts:96` · type · ×1 files · ×1 uses

```ts
export type ChatSearchMatch
```

One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text.

**`ChatSearchMatch`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-ChatSearchMatch)

**`ContextBreakdown`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×5 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ContextBreakdown)

**`ContextPartKind`** · `src/frontend/lib/factory-answers/answers.ts:897` · type · ×1 files · ×1 uses

```ts
export type ContextPartKind
```

**`ContextUsage`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ContextUsage)

**`ContextUsage`** · `src/frontend/lib/domain/threads.ts:54` · type · ×1 files · ×1 uses

```ts
export type ContextUsage
```

**`CustomTheme`** · `src/frontend/lib/theme/customTheme.ts:11` · type · ×1 files · ×9 uses

```ts
export type CustomTheme
```

**`DEFAULT_THEME`** · `src/frontend/lib/theme/customTheme.ts:22` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_THEME: CustomTheme
```

The app's own look, as the values the controls start from.

**`DIFF_RECORDS`** · `src/frontend/lib/domain/brainstorm.ts:104` · constant · ×1 files · ×1 uses

```ts
export const DIFF_RECORDS
```

**`DecidedEntry`** · `src/frontend/lib/domain/decisions.ts:18` · type · ×1 files · ×6 uses

```ts
export type DecidedEntry
```

A decision taken without the owner; `id` is `recorded:<uuid>` or `factory:<key>`.

**`Dialog`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadTypes.ts`](lib/client/state/threadTypes.ts.md#interface-Dialog)

**`Dialog`** · `src/frontend/lib/client/state/threadTypes.ts:15` · type · ×1 files · ×1 uses

```ts
export type Dialog
```

An open request for the user's answer: an extension dialog (select, confirm, input).

**`DialogRequest`** · `src/frontend/lib/domain/threads.ts:55` · type · ×1 files · ×1 uses

```ts
export type DialogRequest
```

**`Direction`** · `src/frontend/lib/findInPage.ts:97` · type · ×1 files · ×1 uses

```ts
export type Direction
```

**`DirectoryListing`** · `src/frontend/lib/domain/files.ts:45` · type · ×1 files · ×1 uses

```ts
export type DirectoryListing
```

Subdirectories of `path` on the backend host; `parent` is null at the filesystem root.

**`EDITABLE_FIELDS`** · `src/frontend/lib/domain/brainstorm.ts:113-126` · constant · ×1 files · ×3 uses

```ts
export const EDITABLE_FIELDS: EditableFields
```

The one table of what a card edits: its title field and its text fields.

**`ErrorLog`** · `src/frontend/lib/factory-answers/answers.ts:966-971` · type · ×1 files · ×3 uses

```ts
export type ErrorLog
```

Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider` them per provider ("unknown" for null).

**`Explanation`** · `src/frontend/lib/client/api/findings.ts:13` · type · ×1 files · ×1 uses

```ts
export type Explanation
```

**`Explanation`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-Explanation)

**`FACTORY_REPO`** · `src/frontend/lib/domain/factory.ts:30` · constant · ×1 files · ×2 uses

```ts
export const FACTORY_REPO
```

The factory's own repository: `release.status` and `release.promote` compare and promote its master.

**`FACTORY_TIERS`** · `src/frontend/lib/domain/factory.ts:55` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_TIERS
```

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

**`FactoryPreview`** · `src/frontend/lib/domain/factory.ts:147` · type · ×1 files · ×1 uses

```ts
export type FactoryPreview
```

**`FactoryPromotion`** · `src/frontend/lib/domain/factory.ts:33` · type · ×1 files · ×1 uses

```ts
export type FactoryPromotion
```

A promotion of the factory's release to its master's head (`release.promote`, `ReleaseStatus.lastPromotion`).

**`FactoryReadAction`** · `src/frontend/lib/client/index.ts:23` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](lib/client/state/factoryReads.ts.md#interface-FactoryReadAction)

**`FactoryReadAction`** · `src/frontend/lib/client/state/factoryReads.ts:26` · type · ×1 files · ×1 uses

```ts
export type FactoryReadAction
```

**`FactoryReadAnswers`** · `src/frontend/lib/client/index.ts:23` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](lib/client/state/factoryReads.ts.md#interface-FactoryReadAnswers)

**`FactoryReadAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:24` · type · ×1 files · ×1 uses

```ts
export type FactoryReadAnswers
```

The factory reads views share, by action, with the answer each gives.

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

**`FactoryViewRead`** · `src/frontend/lib/client/index.ts:24` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryViews.ts`](lib/client/state/factoryViews.ts.md#interface-FactoryViewRead)

**`FactoryViewRead`** · `src/frontend/lib/client/state/factoryViews.ts:25-32` · interface · ×1 files · ×1 uses

```ts
export interface FactoryViewRead<A extends FactoryReadAction = FactoryReadAction>
```

One read a view declares in `FACTORY_VIEWS`.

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

**`FactoryWork`** · `src/frontend/lib/client/index.ts:29` · re-export · ×1 files · ×7 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-FactoryWork)

**`FactoryWork`** · `src/frontend/lib/client/state/sessionRows.ts:51-54` · interface · ×1 files · ×7 uses

```ts
export interface FactoryWork
```

What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one.

**`FileKind`** · `src/frontend/lib/paths.ts:50` · type · ×1 files · ×1 uses

```ts
export type FileKind
```

**`FileMove`** · `src/frontend/lib/client/index.ts:25` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](lib/client/state/fileEvents.ts.md#interface-FileMove)

**`FileMove`** · `src/frontend/lib/client/state/fileEvents.ts:6-9` · interface · ×1 files · ×1 uses

```ts
export interface FileMove
```

A file that changed its path: `from` and `to` are absolute paths.

**`FindingDetails`** · `src/frontend/lib/client/api/findings.ts:12` · type · ×1 files · ×3 uses

```ts
export type FindingDetails
```

**`FindingDetails`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-FindingDetails)

**`FiveNumbers`** · `src/frontend/lib/factory-answers/answers.ts:875` · type · ×1 files · ×1 uses

```ts
export type FiveNumbers
```

Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default).

**`FoldedHit`** · `src/frontend/lib/findInPage.ts:49-56` · interface · ×1 files · ×3 uses

```ts
export interface FoldedHit
```

The `ordinal`-th hit in the text of a folded turn.

**`FoldingColumn`** · `src/frontend/lib/findInPage.ts:39-46` · interface · ×1 files · ×1 uses

```ts
export interface FoldingColumn
```

A column of turns, each in an element with its key as `data-turn-key`.

**`Frequency`** · `src/frontend/lib/domain/schedules.ts:12` · type · ×1 files · ×2 uses

```ts
export type Frequency
```

**`GateKind`** · `src/frontend/lib/factory-answers/answers.ts:900` · type · ×1 files · ×1 uses

```ts
export type GateKind
```

**`GateTime`** · `src/frontend/lib/factory-answers/answers.ts:923` · type · ×1 files · ×1 uses

```ts
export type GateTime
```

Summed over gate facts; parallel gates overlap, so not part of the partition. `failed`: runs a check failed, not those killed or on a broken environment.

**`GraphNodeKind`** · `src/frontend/lib/factory-answers/answers.ts:650` · type · ×1 files · ×3 uses

```ts
export type GraphNodeKind
```

**`GraphSpan`** · `src/frontend/lib/factory-answers/answers.ts:655` · type · ×1 files · ×2 uses

```ts
export type GraphSpan
```

ISO times; `end` null while it runs or does not rest, never earlier than `start`.

**`Hit`** · `src/frontend/lib/findInPage.ts:58` · type · ×1 files · ×12 uses

```ts
export type Hit
```

**`InsightFinding`** · `src/frontend/lib/factory-answers/answers.ts:1127` · type · ×1 files · ×2 uses

```ts
export type InsightFinding
```

One notable fact of the recent waves in words, with the comparison behind it. `worse`/`better`: against the baseline; `note`: within the recent waves.

**`InsightLane`** · `src/frontend/lib/factory-answers/answers.ts:982` · type · ×1 files · ×6 uses

```ts
export type InsightLane
```

One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown.

**`InsightOutlier`** · `src/frontend/lib/factory-answers/answers.ts:879` · type · ×1 files · ×4 uses

```ts
export type InsightOutlier
```

An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `<type>:<id>` handle. Never on cost.

**`InsightSummary`** · `src/frontend/lib/factory-answers/answers.ts:1131-1146` · type · ×1 files · ×3 uses

```ts
export type InsightSummary
```

What stands out in the waves begun from `from` to the answer's `at`, against those from `baselineFrom` to `from`.

**`KEEP_EQUAL`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-KEEP_EQUAL)

**`KEEP_EQUAL`** · `src/frontend/lib/client/state/resources.ts:28` · constant · ×1 files · ×1 uses

```ts
export const KEEP_EQUAL
```

For values read again without a known change: an answer equal as JSON keeps the held value, so nothing renders.

**`KanbanColumnId`** · `src/frontend/lib/domain/projects.ts:18` · type · ×1 files · ×11 uses

```ts
export type KanbanColumnId
```

**`LEVEL_RANGE`** · `src/frontend/lib/theme/customTheme.ts:19` · constant · ×1 files · ×1 uses

```ts
export const LEVEL_RANGE: Record<ThemeName, { min: number; max: number }>
```

Range of both surface levels. The middle grays between the modes are left out: no text color reads well on them.

**`LOCAL_BACKEND_API_BASE`** · `src/frontend/lib/clientSetup.ts:21` · constant · ×1 files · ×1 uses

```ts
export const LOCAL_BACKEND_API_BASE
```

SAFETY: next.config.mjs sets it for every build and dev server, vitest.config.ts for the tests

**`LOOPBACK_HOSTNAMES`** · `src/frontend/lib/clientSetup.ts:19` · constant · ×1 files · ×1 uses

```ts
export const LOOPBACK_HOSTNAMES
```

Page hostnames on which the browser talks to the local dev backend directly.

**`LatexBuild`** · `src/frontend/lib/domain/latex.ts:15` · type · ×1 files · ×1 uses

```ts
export type LatexBuild
```

`pdf_path`: the newest PDF on disk, from an earlier build when this one failed, null when none exists.

**`LatexPrimitive`** · `src/frontend/lib/domain/latex.ts:42` · type · ×1 files · ×4 uses

```ts
export type LatexPrimitive
```

One slide primitive of a template set: `id` is `<group>/<name>`, `group_label` the group's heading, `summary` a one-line plain-text description, `text` the frame to insert, `preview` the version of its preview image, null without one.

**`LatexTemplates`** · `src/frontend/lib/domain/latex.ts:45` · type · ×1 files · ×2 uses

```ts
export type LatexTemplates
```

The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty.

**`LegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:112-116` · interface · ×1 files · ×2 uses

```ts
export interface LegacySessionItems
```

**`LegacySessionItems`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-LegacySessionItems)

**`LiveNotice`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](lib/client/state/liveThread.ts.md#interface-LiveNotice)

**`LiveNotice`** · `src/frontend/lib/client/state/liveThread.ts:58-63` · interface · ×1 files · ×1 uses

```ts
export interface LiveNotice
```

A notice shown live, as a toast: from the harness or a tool server.

**`LiveThread`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](lib/client/state/liveThread.ts.md#interface-LiveThread)

**`LiveThread`** · `src/frontend/lib/client/state/liveThread.ts:78-88` · interface · ×1 files · ×1 uses

```ts
export interface LiveThread
```

**`MAX_HITS`** · `src/frontend/lib/findInPage.ts:10` · constant · ×1 files · ×2 uses

```ts
export const MAX_HITS
```

More hits than anyone steps through; a one-letter query on a long page stays fast.

**`MEMORY_MCP_PREFIX`** · `src/frontend/lib/domain/memoryTool.ts:10` · constant · ×1 files · ×1 uses

```ts
export const MEMORY_MCP_PREFIX
```

How Pi names the memory MCP server's tools: `mcp__<server>__<tool>`.

**`MODAL`** · `src/frontend/lib/findInPage.ts:76` · constant · ×1 files · ×1 uses

```ts
export const MODAL
```

**`MONTH_DAYS`** · `src/frontend/lib/domain/schedules.ts:39` · constant · ×1 files · ×1 uses

```ts
export const MONTH_DAYS
```

The days every month has: cron skips the months without a 29th, 30th or 31st.

**`Machine`** · `src/frontend/lib/client/api/system.ts:121` · type · ×1 files · ×12 uses

```ts
export type Machine
```

**`Machine`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×12 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-Machine)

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

**`Model`** · `src/frontend/lib/domain/threads.ts:59` · type · ×1 files · ×1 uses

```ts
export type Model
```

**`MouseButton`** · `src/frontend/lib/client/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-MouseButton)

**`MouseButton`** · `src/frontend/lib/client/streams/threadBrowser.ts:55` · type · ×1 files · ×1 uses

```ts
export type MouseButton
```

**`NestedToolCall`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-NestedToolCall)

**`NoticeAction`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-NoticeAction)

**`NoticeAction`** · `src/frontend/lib/domain/threads.ts:45` · type · ×1 files · ×1 uses

```ts
export type NoticeAction
```

**`OWN_WHEEL_ATTRIBUTE`** · `src/frontend/lib/platform/desktop.ts:54` · constant · ×1 files · ×2 uses

```ts
export const OWN_WHEEL_ATTRIBUTE
```

Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the app's zoom alone.
Set by `useWheelGestures`, read by this platform's wheel handler.

**`OpenedWorkbenchChat`** · `src/frontend/lib/client/api/workbench.ts:65-72` · interface · ×1 files · ×6 uses

```ts
export interface OpenedWorkbenchChat
```

An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute folder of the template sets.

**`OpenedWorkbenchChat`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×6 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-OpenedWorkbenchChat)

**`OrchestrationOverhead`** · `src/frontend/lib/factory-answers/answers.ts:941-944` · type · ×1 files · ×2 uses

```ts
export type OrchestrationOverhead
```

Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to its first task's start.

**`Overrule`** · `src/frontend/lib/domain/decisions.ts:15` · type · ×1 files · ×2 uses

```ts
export type Overrule
```

**`PASTEL_CHROMA`** · `src/frontend/lib/theme/customTheme.ts:25` · constant · ×1 files · ×4 uses

```ts
export const PASTEL_CHROMA
```

Accent strength a hue starts with when there was no accent.

**`PI_LITELLM_ID`** · `src/frontend/lib/models.ts:8` · constant · ×1 files · ×1 uses

```ts
export const PI_LITELLM_ID
```

Stored selector prefix of Pi gateway models, kept from before Pi: `litellm_proxy/<pi-provider>/<id>`.

**`PI_MODEL_SOURCE`** · `src/frontend/lib/models.ts:10` · constant · ×1 files · ×1 uses

```ts
export const PI_MODEL_SOURCE
```

`source` of the catalog row holding every Pi gateway pick (backend `pi_models.SOURCE`).

**`PI_PROVIDER_LABEL`** · `src/frontend/lib/models.ts:12` · constant · ×1 files · ×4 uses

```ts
export const PI_PROVIDER_LABEL
```

Label of that row, one selector tab listing `<pi-provider>/<model>` (backend `pi_models.PROVIDER_LABEL`).

**`PRESETS`** · `src/frontend/lib/theme/customTheme.ts:36-45` · constant · ×1 files · ×1 uses

```ts
export const PRESETS: { name: string; theme: CustomTheme }[]
```

**`PacedRuns`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/pacedRuns.ts`](lib/client/streams/pacedRuns.ts.md#interface-PacedRuns)

**`PacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:8-13` · interface · ×1 files · ×1 uses

```ts
export interface PacedRuns
```

Asks for runs of one function, never two at a time and at least a rest apart.

**`PanelSection`** · `src/frontend/lib/client/api/findings.ts:17` · type · ×1 files · ×1 uses

```ts
export type PanelSection
```

A collapsed section, filled only when asked for.

**`PanelSection`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-PanelSection)

**`ParallelismInsight`** · `src/frontend/lib/factory-answers/answers.ts:948` · type · ×1 files · ×2 uses

```ts
export type ParallelismInsight
```

**`PathTreeNode`** · `src/frontend/lib/pathTree.ts:9-16` · interface · ×1 files · ×3 uses

```ts
export interface PathTreeNode
```

**`PickerKind`** · `src/frontend/lib/perf/index.ts:18` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](lib/perf/interactions.ts.md#interface-PickerKind)

**`PickerKind`** · `src/frontend/lib/perf/interactions.ts:11` · type · ×1 files · ×4 uses

```ts
export type PickerKind
```

**`PluginEntry`** · `src/frontend/lib/client/api/plugins.ts:6` · type · ×1 files · ×1 uses

```ts
export type PluginEntry
```

**`PluginEntry`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/plugins.ts`](lib/client/api/plugins.ts.md#interface-PluginEntry)

**`PreparedWorkbench`** · `src/frontend/lib/client/api/workbench.ts:11-13` · interface · ×1 files · ×2 uses

```ts
export interface PreparedWorkbench
```

What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives it from the path.

**`PreparedWorkbench`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-PreparedWorkbench)

**`ProjectData`** · `src/frontend/lib/domain/projects.ts:22` · type · ×1 files · ×7 uses

```ts
export type ProjectData
```

**`PromptMeta`** · `src/frontend/lib/domain/types.ts:188` · type · ×1 files · ×4 uses

```ts
export type PromptMeta
```

**`ProviderEventKind`** · `src/frontend/lib/factory-answers/answers.ts:902` · type · ×1 files · ×1 uses

```ts
export type ProviderEventKind
```

**`ProviderUsageReport`** · `src/frontend/lib/domain/types.ts:186` · type · ×1 files · ×4 uses

```ts
export type ProviderUsageReport
```

**`RATE_LIMIT_WAIT_REASON`** · `src/frontend/lib/factory-answers/answers.ts:155` · constant · ×1 files · ×1 uses

```ts
export const RATE_LIMIT_WAIT_REASON
```

Starts the reason of a `running` task whose coder waits for the provider's rate limit; the time it goes on follows.

**`REVEAL_EVENT`** · `src/frontend/lib/findInPage.ts:13` · constant · ×1 files · ×1 uses

```ts
export const REVEAL_EVENT
```

Sent to a scroll container right before `revealHit` moves it for the reader: one that follows its end stops doing so.

**`RUNTIME_PARTS`** · `src/frontend/lib/factory-answers/answers.ts:920` · constant · ×1 files · ×1 uses

```ts
export const RUNTIME_PARTS
```

A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`.

**`RemoveTurnOptions`** · `src/frontend/lib/client/api/threads.ts:220-225` · interface · ×1 files · ×1 uses

```ts
export interface RemoveTurnOptions
```

**`RemoveTurnOptions`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-RemoveTurnOptions)

**`Resource`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-Resource)

**`Resource`** · `src/frontend/lib/client/state/resource.ts:7-20` · interface · ×1 files · ×3 uses

```ts
export interface Resource<T>
```

One backend value shared by every subscriber.

**`ResourceFamily`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-ResourceFamily)

**`ResourceFamily`** · `src/frontend/lib/client/state/resource.ts:186-190` · interface · ×1 files · ×2 uses

```ts
export interface ResourceFamily<T>
```

One resource per key, created on first use, and the members created so far.

**`RoleContext`** · `src/frontend/lib/factory-answers/answers.ts:912-917` · type · ×1 files · ×3 uses

```ts
export type RoleContext
```

Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no launch recorded in scope.

**`RoleInsight`** · `src/frontend/lib/factory-answers/answers.ts:881-894` · interface · ×1 files · ×2 uses

```ts
export interface RoleInsight
```

One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a separate total.

**`RoleWaiting`** · `src/frontend/lib/factory-answers/answers.ts:956` · type · ×1 files · ×3 uses

```ts
export type RoleWaiting
```

waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first.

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

**`RuntimeBreakdown`** · `src/frontend/lib/factory-answers/answers.ts:924-930` · type · ×1 files · ×3 uses

```ts
export type RuntimeBreakdown
```

**`SESSION_WAVE_PARTS`** · `src/frontend/lib/client/index.ts:24` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryViews.ts`](lib/client/state/factoryViews.ts.md#interface-SESSION_WAVE_PARTS)

**`SESSION_WAVE_PARTS`** · `src/frontend/lib/client/state/factoryViews.ts:20` · constant · ×1 files · ×1 uses

```ts
export const SESSION_WAVE_PARTS
```

The parts of `waves.list` a session's readers show.

**`STROKE_OPTIONS`** · `src/frontend/lib/drawing.ts:42-47` · constant · ×1 files · ×1 uses

```ts
export const STROKE_OPTIONS
```

**`SandboxOutputRecord`** · `src/frontend/lib/domain/types.ts:139-144` · interface · ×1 files · ×1 uses

```ts
export interface SandboxOutputRecord
```

**`ScheduleDraft`** · `src/frontend/lib/domain/schedules.ts:15-29` · interface · ×1 files · ×4 uses

```ts
export interface ScheduleDraft
```

What the form holds; only the fields of its `frequency` count.

**`SearchKind`** · `src/frontend/lib/perf/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](lib/perf/interactions.ts.md#interface-SearchKind)

**`SearchKind`** · `src/frontend/lib/perf/interactions.ts:12` · type · ×1 files · ×1 uses

```ts
export type SearchKind
```

**`SessionFigures`** · `src/frontend/lib/factory-answers/answers.ts:728-749` · interface · ×1 files · ×1 uses

```ts
export interface SessionFigures
```

What an agent's session files give, summed over its sessions.

**`SessionNode`** · `src/frontend/lib/client/index.ts:29` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-SessionNode)

**`SessionNode`** · `src/frontend/lib/client/state/sessionRows.ts:42-45` · interface · ×1 files · ×1 uses

```ts
export interface SessionNode
```

**`ShareAccess`** · `src/frontend/lib/client/api/shareLinks.ts:11` · type · ×1 files · ×1 uses

```ts
export type ShareAccess
```

**`ShareAccess`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-ShareAccess)

**`ShareTarget`** · `src/frontend/lib/client/api/shareLinks.ts:14` · type · ×1 files · ×2 uses

```ts
export type ShareTarget
```

One shareable resource of the owner: a document key or an asset path.

**`ShareTarget`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-ShareTarget)

**`SharedResource`** · `src/frontend/lib/client/api/shareLinks.ts:17` · type · ×1 files · ×1 uses

```ts
export type SharedResource
```

What a link opens and how. Only the resource's name is shown, never the owner's key.

**`SharedResource`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-SharedResource)

**`ShellRun`** · `src/frontend/lib/domain/threads.ts:365-373` · interface · ×1 files · ×2 uses

```ts
export interface ShellRun
```

A `!`/`!!` run as its `shell` UI-only part records it (contract pi-tab-threads, "Shell commands").

**`Side`** · `src/frontend/lib/domain/edgeRouting.ts:17` · type · ×1 files · ×1 uses

```ts
export type Side
```

**`SignInQuestion`** · `src/frontend/lib/client/api/logins.ts:10` · type · ×1 files · ×1 uses

```ts
export type SignInQuestion
```

**`SignInQuestion`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-SignInQuestion)

**`SkillSummary`** · `src/frontend/lib/domain/threads.ts:258` · type · ×1 files · ×1 uses

```ts
export type SkillSummary
```

A skill of the user's library, called as `$<name>`.

**`SpecificationOutcome`** · `src/frontend/lib/factory-answers/answers.ts:974-980` · type · ×1 files · ×7 uses

```ts
export type SpecificationOutcome
```

A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null while a wave runs.

**`StandstillFigure`** · `src/frontend/lib/factory-answers/answers.ts:1202-1209` · type · ×1 files · ×5 uses

```ts
export type StandstillFigure
```

The standstills of a plan ("" without one) by one cause that began in one week; `ms`: summed.

**`StandstillInsight`** · `src/frontend/lib/factory-answers/answers.ts:1211-1217` · type · ×1 files · ×1 uses

```ts
export type StandstillInsight
```

How often and how long waves stood still: stretches of at least 5 minutes in which nothing of a wave ran, nobody was asked and it waited for no other wave.

**`StoreItemIdentity`** · `src/frontend/lib/client/api/library.ts:13` · type · ×1 files · ×2 uses

```ts
export type StoreItemIdentity
```

What tells an item from every other, installed or not.

**`StoreItemIdentity`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-StoreItemIdentity)

**`StoreItemKind`** · `src/frontend/lib/client/api/library.ts:11` · type · ×1 files · ×2 uses

```ts
export type StoreItemKind
```

**`StoreItemKind`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-StoreItemKind)

**`SummaryWave`** · `src/frontend/lib/factory-answers/answers.ts:1125` · type · ×1 files · ×1 uses

```ts
export type SummaryWave
```

A wave a finding or the costliest list names; `figure`: its own figure in words.

**`TEXT_DEFAULT_HEIGHT`** · `src/frontend/lib/domain/canvasDocument.ts:13` · constant · ×1 files · ×2 uses

```ts
export const TEXT_DEFAULT_HEIGHT
```

**`TEXT_DEFAULT_WIDTH`** · `src/frontend/lib/domain/canvasDocument.ts:12` · constant · ×1 files · ×3 uses

```ts
export const TEXT_DEFAULT_WIDTH
```

**`TaskDefinition`** · `src/frontend/lib/domain/schedules.ts:8` · type · ×1 files · ×1 uses

```ts
export type TaskDefinition
```

**`TaskRun`** · `src/frontend/lib/domain/schedules.ts:9` · type · ×1 files · ×2 uses

```ts
export type TaskRun
```

**`ThreadBranches`** · `src/frontend/lib/domain/threads.ts:97` · type · ×1 files · ×2 uses

```ts
export type ThreadBranches
```

The branches a new thread can start from, `current` preselected.

**`ThreadBrowserSession`** · `src/frontend/lib/client/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-ThreadBrowserSession)

**`ThreadBrowserSession`** · `src/frontend/lib/client/streams/threadBrowser.ts:84-97` · interface · ×1 files · ×1 uses

```ts
export interface ThreadBrowserSession
```

**`ThreadCommand`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadCommand)

**`ThreadCommand`** · `src/frontend/lib/domain/threads.ts:246` · type · ×1 files · ×1 uses

```ts
export type ThreadCommand
```

Narrowed: the schema allows a null `description`, the command menu expects text.

**`ThreadContextFold`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadContextFold)

**`ThreadContextFold`** · `src/frontend/lib/domain/threads.ts:185-196` · type · ×1 files · ×1 uses

```ts
export type ThreadContextFold
```

A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first.

**`ThreadId`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadId)

**`ThreadListFilter`** · `src/frontend/lib/client/api/threads.ts:18-23` · interface · ×1 files · ×1 uses

```ts
export interface ThreadListFilter
```

**`ThreadListFilter`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-ThreadListFilter)

**`ThreadStatus`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadStatus)

**`ThreadStatus`** · `src/frontend/lib/domain/threads.ts:126` · type · ×1 files · ×2 uses

```ts
export type ThreadStatus
```

`waiting`: a dialog or secret request is open.

**`ThreadUsage`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadUsage)

**`ThreadUsage`** · `src/frontend/lib/domain/threads.ts:86` · type · ×1 files · ×1 uses

```ts
export type ThreadUsage
```

The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none.

**`ToolFailures`** · `src/frontend/lib/factory-answers/answers.ts:951` · type · ×1 files · ×2 uses

```ts
export type ToolFailures
```

Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures.

**`ToolInputShare`** · `src/frontend/lib/factory-answers/answers.ts:938` · type · ×1 files · ×2 uses

```ts
export type ToolInputShare
```

Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first.

**`TurnId`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-TurnId)

**`TurnId`** · `src/frontend/lib/domain/threads.ts:34` · type · ×1 files · ×2 uses

```ts
export type TurnId
```

**`UiPart`** · `src/frontend/lib/domain/threads.ts:228` · type · ×1 files · ×1 uses

```ts
export type UiPart
```

Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread").
`at` is an ISO time.

**`UnsavedEdit`** · `src/frontend/lib/storage.ts:64` · interface · ×1 files · ×1 uses

```ts
export interface UnsavedEdit
```

An unsaved edit of a file and the stored text it began from.

**`UsageBreakdownView`** · `src/frontend/lib/domain/usageReport.ts:7` · type · ×1 files · ×1 uses

```ts
export type UsageBreakdownView
```

**`UsageGranularity`** · `src/frontend/lib/domain/usageReport.ts:5` · type · ×1 files · ×2 uses

```ts
export type UsageGranularity
```

**`UsageMetricView`** · `src/frontend/lib/domain/usageReport.ts:6` · type · ×1 files · ×1 uses

```ts
export type UsageMetricView
```

**`UsageReport`** · `src/frontend/lib/domain/usageReport.ts:9-54` · interface · ×1 files · ×5 uses

```ts
export interface UsageReport
```

**`UsageReset`** · `src/frontend/lib/client/api/system.ts:20` · type · ×1 files · ×3 uses

```ts
export type UsageReset
```

**`UsageReset`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-UsageReset)

**`UsageTimeRange`** · `src/frontend/lib/domain/usageReport.ts:4` · type · ×1 files · ×3 uses

```ts
export type UsageTimeRange
```

**`UserSettings`** · `src/frontend/lib/settings/userSettings.ts:18-36` · interface · ×1 files · ×1 uses

```ts
export interface UserSettings
```

Every per-user setting with the value it has for the user.

**`WaveTable`** · `src/frontend/lib/factory-answers/answers.ts:836-848` · interface · ×1 files · ×3 uses

```ts
export interface WaveTable
```

**`WaveTableRow`** · `src/frontend/lib/factory-answers/answers.ts:799-819` · interface · ×1 files · ×5 uses

```ts
export interface WaveTableRow
```

One agent of a wave.

**`WorkAction`** · `src/frontend/lib/factory-answers/answers.ts:689` · type · ×1 files · ×2 uses

```ts
export type WorkAction
```

What the owner may do to the node now through `brainstorm.call`. `edit_links`: only in answers of older releases, no node offers it.

**`WorkLink`** · `src/frontend/lib/factory-answers/answers.ts:687` · type · ×1 files · ×1 uses

```ts
export type WorkLink
```

`fulfilled`: the dependency no longer holds the node back; for a wave, no longer its next step (its start, then its merge).
`reason`: the text stored with the link between the goals; null without one and for tasks.

**`WorkState`** · `src/frontend/lib/factory-answers/answers.ts:682` · type · ×1 files · ×6 uses

```ts
export type WorkState
```

draft: a plan the owner has not approved. parked: such a plan set aside by the owner.
waiting: starts by itself once every `after` link is fulfilled, or once what `waitingFor` names is there. Also a started
wave whose tasks are done and which only its links keep from its review and merge.
ready: nothing left to wait for, not started yet (short-lived). running: started, not final.
done: a landed plan, a merged wave, a merged task. cancelled: final without result.
stuck: does not go on by itself (a failed landing, a refused start, a blocked wave, a blocked task, or waiting
behind a dependency that is cancelled, deleted or stuck).

**`WorkspaceJob`** · `src/frontend/lib/client/index.ts:29` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-WorkspaceJob)

**`WorkspaceJob`** · `src/frontend/lib/client/state/sessionRows.ts:48` · type · ×1 files · ×1 uses

```ts
export type WorkspaceJob
```

The review or merge of a session's work that runs, or is due, without its agent.

**`Worktree`** · `src/frontend/lib/domain/files.ts:47` · type · ×1 files · ×4 uses

```ts
export type Worktree
```

**`WorktreeList`** · `src/frontend/lib/domain/files.ts:50` · type · ×1 files · ×1 uses

```ts
export type WorktreeList
```

A mount's worktrees; `is_clone`: the mount holds a `.git` folder, only clones have worktrees.

**`ZETTELKASTEN_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:410` · constant · ×1 files · ×1 uses

```ts
export const ZETTELKASTEN_UI_PART_TOOL
```

**`ZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:8` · type · ×1 files · ×1 uses

```ts
export type ZettelkastenNote
```

A note with its Markdown text.

**`ZettelkastenNote`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-ZettelkastenNote)

**`accentFill`** · `src/frontend/lib/theme/customTheme.ts:204` · constant · ×1 files · ×5 uses

```ts
export const accentFill
```

The accent's fill at a strength of 0 to 100 percent.

**`addDocument`** · `src/frontend/lib/client/api/documents.ts:33-35` · function · ×1 files · ×1 uses

```ts
export async function addDocument(slug: string, path: string): Promise<ProjectDocument>
```

**`addDocument`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](lib/client/api/documents.ts.md#interface-addDocument)

**`addProjectCard`** · `src/frontend/lib/client/api/projects.ts:42-45` · function · ×1 files · ×1 uses

```ts
export async function addProjectCard(name: string, title: string, description: string = "", state: string = "backlog"): Promise<KanbanCard>
```

**`addProjectCard`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-addProjectCard)

**`addRootFilesToProject`** · `src/frontend/lib/client/api/documents.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function addRootFilesToProject(slug: string, paths: string[]): Promise<ProjectDocument[]>
```

Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders expand to their valid files.

**`addRootFilesToProject`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](lib/client/api/documents.ts.md#interface-addRootFilesToProject)

**`announceFileClosed`** · `src/frontend/lib/client/index.ts:25` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](lib/client/state/fileEvents.ts.md#interface-announceFileClosed)

**`announceFileClosed`** · `src/frontend/lib/client/state/fileEvents.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function announceFileClosed(path: string): void
```

Tell every `onFileClosed` listener that no tab shows the file at `path` any more.

**`answerSignIn`** · `src/frontend/lib/client/api/logins.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function answerSignIn(flow: string, question: string, value: string): Promise<void>
```

Answer an open question; 409 when it is no longer open, e.g. as the browser's callback came first.

**`answerSignIn`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-answerSignIn)

**`answerThreadDialog`** · `src/frontend/lib/client/api/threads.ts:210-213` · function · ×1 files · ×1 uses

```ts
export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void>
```

**`answerThreadDialog`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-answerThreadDialog)

**`answerThreadSecret`** · `src/frontend/lib/client/api/threads.ts:311-316` · function · ×1 files · ×1 uses

```ts
export function answerThreadSecret(threadId: ThreadId, requestId: string, answer: string): Promise<void>
```

Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer throws its 422 message.

**`answerThreadSecret`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-answerThreadSecret)

**`apiWsUrl`** · `src/frontend/lib/client/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-apiWsUrl)

**`apiWsUrl`** · `src/frontend/lib/client/urls.ts:82-84` · function · ×1 files · ×1 uses

```ts
export function apiWsUrl(path: string): string
```

WebSocket URL of the backend route at `path` (with its leading slash): the backend base URL with its scheme switched to ws(s).

**`applyCustomTheme`** · `src/frontend/lib/theme/customTheme.ts:280-290` · function · ×1 files · ×4 uses

```ts
export function applyCustomTheme(theme: CustomTheme | null)
```

Shows `theme` on `<html>`, null the app's own look. The stylesheet follows at once.

`data-palette` changes only once the colors rest: diagrams, plots and terminals redraw on it (`hooks/usePaletteKey.ts`).

**`areaAt`** · `src/frontend/lib/findInPage.ts:87-89` · function · ×1 files · ×1 uses

```ts
export function areaAt(target: Element, areas: readonly Element[]): Element | undefined
```

The area of `areas` a press on `target` or a focus there makes the active one. Undefined for what floats over the page, e.g. a menu.

**`areaBox`** · `src/frontend/lib/findInPage.ts:92-95` · function · ×1 files · ×1 uses

```ts
export function areaBox(area: Element): DOMRect
```

Where an area lies: the main one is the shown tab's.

**`arrowHeadPath`** · `src/frontend/lib/domain/edgeRouting.ts:317-324` · function · ×1 files · ×1 uses

```ts
export function arrowHeadPath(tip: Point, from: Point): string
```

Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side.

**`backendConfigResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-backendConfigResource)

**`backendConfigResource`** · `src/frontend/lib/client/state/resources.ts:31` · constant · ×1 files · ×1 uses

```ts
export const backendConfigResource
```

The backend's config for this login: default models, host access, Neovim, the animated background.

**`bendThrough`** · `src/frontend/lib/domain/edgeBend.ts:30` · constant · ×1 files · ×3 uses

```ts
export const bendThrough
```

The bend that makes a connection pass `point`'s projection onto the normal: the inverse of `bendPoint`.

**`bendThrough`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](lib/domain/edgeBend.ts.md#interface-bendThrough)

**`browseDirectories`** · `src/frontend/lib/client/api/fileroots.ts:61-63` · function · ×1 files · ×1 uses

```ts
export async function browseDirectories(path: string): Promise<DirectoryListing>
```

List a backend directory for picking a workspace; `~` is the backend user's home.

**`browseDirectories`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-browseDirectories)

**`browserTimezone`** · `src/frontend/lib/domain/schedules.ts:43` · constant · ×1 files · ×1 uses

```ts
export const browserTimezone
```

**`buildLatex`** · `src/frontend/lib/client/api/latex.ts:9-11` · function · ×1 files · ×1 uses

```ts
export function buildLatex(path: string): Promise<LatexBuild>
```

Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError 503.

**`buildLatex`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-buildLatex)

**`buildPathTree`** · `src/frontend/lib/pathTree.ts:39-59` · function · ×1 files · ×1 uses

```ts
export function buildPathTree(paths: string[]): PathTreeNode
```

`paths` are file paths split on "/". Each file lands in its parent directory node. Returns the collapsed root.

**`cacheHitRateOf`** · `src/frontend/lib/client/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadUsage.ts`](lib/client/state/threadUsage.ts.md#interface-cacheHitRateOf)

**`cacheHitRateOf`** · `src/frontend/lib/client/state/threadUsage.ts:57-60` · function · ×1 files · ×1 uses

```ts
export function cacheHitRateOf(usage: ThreadUsage): number | null
```

Share of the prompt tokens served from cache, null while there are none.

**`callPluginAction`** · `src/frontend/lib/client/api/plugins.ts:19-22` · function · ×1 files · ×1 uses

```ts
export async function callPluginAction(slug: string, name: string, action: string, input: Record<string, unknown> = {}): Promise<unknown>
```

The JSON result of `action`; starts the plugin's server when it is not running.

**`callPluginAction`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/plugins.ts`](lib/client/api/plugins.ts.md#interface-callPluginAction)

**`cancelSignIn`** · `src/frontend/lib/client/api/logins.ts:32-34` · function · ×1 files · ×1 uses

```ts
export async function cancelSignIn(flow: string): Promise<void>
```

Resolves once the sign-in has ended; one cancelled at the last moment can still be `done`.

**`cancelSignIn`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-cancelSignIn)

**`canvasLead`** · `src/frontend/lib/workbenchLead.ts:34-36` · function · ×1 files · ×1 uses

```ts
export function canvasLead(key: string): string
```

The line that names canvas `key` to a new session: its file name. The session sees the canvas through screenshots only.

**`catalogOffering`** · `src/frontend/lib/models.ts:37-44` · function · ×1 files · ×1 uses

```ts
export function catalogOffering(models: ModelsResponse, gatewayIds: ReadonlySet<string>): ModelsResponse
```

`models` with only the entries whose gateway id is in `gatewayIds`, for a pick list of what a runtime offers.

**`chatFileUrl`** · `src/frontend/lib/client/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-chatFileUrl)

**`chatFileUrl`** · `src/frontend/lib/client/urls.ts:47-49` · function · ×1 files · ×1 uses

```ts
export function chatFileUrl(chatId: string, filename: string, slug: string | null = null): string
```

**`chatToolsResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-chatToolsResource)

**`chatToolsResource`** · `src/frontend/lib/client/state/resources.ts:74` · constant · ×1 files · ×1 uses

```ts
export const chatToolsResource
```

The names of the tools a chat may enable.

**`choiceOnServedHarness`** · `src/frontend/lib/domain/threads.ts:350-357` · function · ×1 files · ×1 uses

```ts
export function choiceOnServedHarness(choice: ModelRef, harnesses: Harness[]): ModelRef | null
```

A stored model choice as Pi serves it: a choice on the retired Claude harness becomes Pi's listed `anthropic/<slug>`.

- Its thinking is kept when the Pi model offers it, else dropped
- Null when Pi lists no such model; any other choice is returned unchanged

**`chooseTexRoot`** · `src/frontend/lib/client/api/latex.ts:35-37` · function · ×1 files · ×1 uses

```ts
export function chooseTexRoot(path: string, root: string): Promise<TexProject>
```

Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project.

**`chooseTexRoot`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-chooseTexRoot)

**`claudeAccountsResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-claudeAccountsResource)

**`claudeAccountsResource`** · `src/frontend/lib/client/state/resources.ts:114` · constant · ×1 files · ×3 uses

```ts
export const claudeAccountsResource: Resource<ClaudeAccounts>
```

The Claude subscriptions Pi can use; a switch on another host shows with the next read.

**`cloneFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function cloneFileRoot(url: string): Promise<void>
```

Clone an https or ssh git link into `~/git/<repository>` on the backend host and mount it.

**`cloneFileRoot`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-cloneFileRoot)

**`connectionState`** · `src/frontend/lib/client/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/connection.ts`](lib/client/streams/connection.ts.md#interface-connectionState)

**`connectionState`** · `src/frontend/lib/client/streams/connection.ts:74-78` · function · ×1 files · ×1 uses

```ts
export function connectionState(): ConnectionState
```

The worst state among streams with subscribers, `open` when none has any.

**`createArchitectureSource`** · `src/frontend/lib/client/api/architecture.ts:39-42` · function · ×1 files · ×1 uses

```ts
export function createArchitectureSource(slug: string, path: string): Promise<ArchitectureWorkspace>
```

Adds a source file exactly as named, empty: for writing `.c4` by hand.

**`createArchitectureSource`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](lib/client/api/architecture.ts.md#interface-createArchitectureSource)

**`createBranch`** · `src/frontend/lib/client/api/chat.ts:78-80` · function · ×1 files · ×1 uses

```ts
export async function createBranch(parentFile: string, branchMessageIdx: number): Promise<{ status: string; child_file: string; chat_id: string }>
```

**`createBranch`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-createBranch)

**`createOCRStream`** · `src/frontend/lib/client/api/system.ts:99-104` · function · ×1 files · ×1 uses

```ts
export function createOCRStream(
  imgBase64: string,
  model?: string
): SSEStreamResult
```

**`createOCRStream`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-createOCRStream)

**`createProject`** · `src/frontend/lib/client/api/projects.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function createProject(name: string): Promise<ProjectData>
```

**`createProject`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-createProject)

**`createPrompt`** · `src/frontend/lib/client/api/models.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function createPrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

Store the new prompt `slug`, rejected with 409 when the slug is taken.

**`createPrompt`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-createPrompt)

**`createScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function createScheduledTask(task: TaskDefinition): Promise<ScheduledTask>
```

**`createScheduledTask`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](lib/client/api/schedules.ts.md#interface-createScheduledTask)

**`createShare`** · `src/frontend/lib/client/api/shareLinks.ts:29-31` · function · ×1 files · ×1 uses

```ts
export async function createShare(target: ShareTarget): Promise<{ secret: string; access: ShareAccess }>
```

Issue the target's link secret, replacing any previous link. The backend never shows it again.

**`createShare`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-createShare)

**`createTexProjectFile`** · `src/frontend/lib/client/api/latex.ts:40-43` · function · ×1 files · ×1 uses

```ts
export async function createTexProjectFile(folder: string, name: string): Promise<string>
```

Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path.

**`createTexProjectFile`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-createTexProjectFile)

**`createWorkbenchDocument`** · `src/frontend/lib/client/api/workbench.ts:25-28` · function · ×1 files · ×1 uses

```ts
export async function createWorkbenchDocument(slug: string, name: string, template?: string): Promise<string>
```

Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path.

- *template* names a LaTeX template set: the document becomes a presentation folder `<stem>/main.tex` with the theme beside it

**`createWorkbenchDocument`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-createWorkbenchDocument)

**`createWorktree`** · `src/frontend/lib/client/api/git.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function createWorktree(root: string, name: string, base: string): Promise<RootFile>
```

Pull `base`, then branch worktree `name` off it, returns the new worktree's path.

**`createWorktree`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](lib/client/api/git.ts.md#interface-createWorktree)

**`createZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:47-49` · function · ×1 files · ×1 uses

```ts
export async function createZettelkastenFolder(folder: string): Promise<void>
```

**`createZettelkastenFolder`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-createZettelkastenFolder)

**`currentConnectionPool`** · `src/frontend/lib/client/http/request.ts:56-58` · function · ×1 files · ×1 uses

```ts
export function currentConnectionPool(): number
```

**`currentConnectionPool`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/http/request.ts`](lib/client/http/request.ts.md#interface-currentConnectionPool)

**`dayAndTime`** · `src/frontend/lib/domain/schedules.ts:93-103` · function · ×1 files · ×4 uses

```ts
export function dayAndTime(iso: string, now: number): string
```

`Today 08:00`, `Tomorrow 08:00`, `Mon 08:00` within six days, else `12 May 08:00`, on this browser's clocks.

**`declineThreadSecret`** · `src/frontend/lib/client/api/threads.ts:318-321` · function · ×1 files · ×1 uses

```ts
export function declineThreadSecret(threadId: ThreadId, requestId: string): Promise<void>
```

**`declineThreadSecret`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-declineThreadSecret)

**`deleteArchitectureSources`** · `src/frontend/lib/client/api/architecture.ts:45-49` · function · ×1 files · ×1 uses

```ts
export function deleteArchitectureSources(slug: string, paths: string[]): Promise<ArchitectureWorkspace>
```

Deletes the files together, rejected while the remaining files still use what they declare.

**`deleteArchitectureSources`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](lib/client/api/architecture.ts.md#interface-deleteArchitectureSources)

**`deleteAttachment`** · `src/frontend/lib/client/api/uploads.ts:103-107` · function · ×1 files · ×3 uses

```ts
export async function deleteAttachment(chatId: string, filename: string, slug: string | null = null): Promise<void>
```

**`deleteAttachment`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-deleteAttachment)

**`deleteProject`** · `src/frontend/lib/client/api/projects.ts:29-32` · function · ×1 files · ×1 uses

```ts
export async function deleteProject(name: string): Promise<void>
```

**`deleteProject`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-deleteProject)

**`deleteProjectCard`** · `src/frontend/lib/client/api/projects.ts:52-55` · function · ×1 files · ×1 uses

```ts
export async function deleteProjectCard(name: string, cardId: string): Promise<void>
```

**`deleteProjectCard`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-deleteProjectCard)

**`deletePrompt`** · `src/frontend/lib/client/api/models.ts:60-63` · function · ×1 files · ×1 uses

```ts
export async function deletePrompt(slug: string): Promise<void>
```

**`deletePrompt`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-deletePrompt)

**`deleteScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function deleteScheduledTask(taskId: string): Promise<void>
```

**`deleteScheduledTask`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](lib/client/api/schedules.ts.md#interface-deleteScheduledTask)

**`deleteWorktreeBranch`** · `src/frontend/lib/client/api/git.ts:29-32` · function · ×1 files · ×1 uses

```ts
export async function deleteWorktreeBranch(root: string, branch: string, force = false): Promise<void>
```

Throws ApiError 409 when the branch is not fully merged and `force` is off.

**`deleteWorktreeBranch`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](lib/client/api/git.ts.md#interface-deleteWorktreeBranch)

**`deleteZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:56-58` · function · ×1 files · ×1 uses

```ts
export async function deleteZettelkastenFolder(folder: string): Promise<void>
```

Delete an empty folder; one that holds anything is refused.

**`deleteZettelkastenFolder`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-deleteZettelkastenFolder)

**`deleteZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function deleteZettelkastenNote(name: string): Promise<void>
```

**`deleteZettelkastenNote`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-deleteZettelkastenNote)

**`deviceHeaders`** · `src/frontend/lib/client/http/deviceId.ts:15-18` · function · ×1 files · ×1 uses

```ts
export function deviceHeaders(): Record<string, string>
```

**`deviceHeaders`** · `src/frontend/lib/client/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/http/deviceId.ts`](lib/client/http/deviceId.ts.md#interface-deviceHeaders)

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

**`dismissFindings`** · `src/frontend/lib/client/api/findings.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function dismissFindings(repo: string, findings: readonly FindingRef[], reason: string): Promise<void>
```

**`dismissFindings`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-dismissFindings)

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

**`editTopics`** · `src/frontend/lib/client/api/memory.ts:17-20` · function · ×1 files · ×1 uses

```ts
export async function editTopics(edits: TopicEdit[]): Promise<EditResult[]>
```

Apply `edits` as the user; edits on one topic are all-or-nothing, each reports its result in order.

**`editTopics`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/memory.ts`](lib/client/api/memory.ts.md#interface-editTopics)

**`editZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function editZettelkastenNote(name: string, source: string, replaced: string): Promise<void>
```

Replace a note's whole file, header included; refused when it no longer is `replaced`, the `source` it was read with.

**`editZettelkastenNote`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-editZettelkastenNote)

**`enableScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:19-21` · function · ×1 files · ×2 uses

```ts
export function enableScheduledTask(taskId: string, enabled: boolean): Promise<ScheduledTask>
```

**`enableScheduledTask`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](lib/client/api/schedules.ts.md#interface-enableScheduledTask)

**`fetchChatSkills`** · `src/frontend/lib/client/api/chat.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function fetchChatSkills(): Promise<Schemas["ChatSkillEntry"][]>
```

The skills a plain chat calls by opening a message with `$<name>`.

**`fetchChatSkills`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-fetchChatSkills)

**`fetchHosts`** · `src/frontend/lib/client/api/system.ts:129-131` · function · ×1 files · ×1 uses

```ts
export async function fetchHosts(signal?: AbortSignal): Promise<HostChoice[]>
```

The hosts of the network, each asked now whether its gigachad answers.

**`fetchHosts`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-fetchHosts)

**`fetchKernelSpecs`** · `src/frontend/lib/client/api/jupyter.ts:6-8` · function · ×1 files · ×1 uses

```ts
export function fetchKernelSpecs(path: string, signal?: AbortSignal): Promise<KernelSpecs>
```

The kernel environments for the notebook at absolute `path`, and the one it opens with.

**`fetchKernelSpecs`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/jupyter.ts`](lib/client/api/jupyter.ts.md#interface-fetchKernelSpecs)

**`fetchLogins`** · `src/frontend/lib/client/api/logins.ts:13-15` · function · ×1 files · ×1 uses

```ts
export async function fetchLogins(kind: string, signal?: AbortSignal): Promise<Login[]>
```

What can be signed in to, of one `kind` such as `provider`.

**`fetchLogins`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-fetchLogins)

**`fetchMachineStatuses`** · `src/frontend/lib/client/api/system.ts:144-146` · function · ×1 files · ×1 uses

```ts
export async function fetchMachineStatuses(signal?: AbortSignal): Promise<MachineStatus[]>
```

Asks every machine now; takes seconds when one does not answer.

**`fetchMachineStatuses`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-fetchMachineStatuses)

**`fetchMachines`** · `src/frontend/lib/client/api/system.ts:134-136` · function · ×1 files · ×1 uses

```ts
export async function fetchMachines(signal?: AbortSignal): Promise<Machine[]>
```

The machines whose compute agents may use.

**`fetchMachines`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-fetchMachines)

**`fetchModels`** · `src/frontend/lib/client/api/models.ts:6-8` · function · ×1 files · ×1 uses

```ts
export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse>
```

**`fetchModels`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-fetchModels)

**`fetchPiCatalog`** · `src/frontend/lib/client/api/models.ts:25-27` · function · ×1 files · ×2 uses

```ts
export async function fetchPiCatalog(refresh = false): Promise<PiCatalog>
```

**`fetchPiCatalog`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-fetchPiCatalog)

**`fetchPiFiles`** · `src/frontend/lib/client/api/pi.ts:27-31` · function · ×1 files · ×1 uses

```ts
export async function fetchPiFiles(scope: PiFileScope): Promise<string[]>
```

Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion.

**`fetchPiFiles`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](lib/client/api/pi.ts.md#interface-fetchPiFiles)

**`fetchPiPackages`** · `src/frontend/lib/client/api/pi.ts:44-46` · function · ×1 files · ×1 uses

```ts
export async function fetchPiPackages(signal?: AbortSignal): Promise<PiInstalledPackage[]>
```

**`fetchPiPackages`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](lib/client/api/pi.ts.md#interface-fetchPiPackages)

**`fetchPlotFigure`** · `src/frontend/lib/client/api/chat.ts:32-34` · function · ×1 files · ×1 uses

```ts
export async function fetchPlotFigure(assetPath: string): Promise<PlotFigure>
```

The figure of a plot stored as the sandbox file `assetPath`, which never changes.

**`fetchPlotFigure`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-fetchPlotFigure)

**`fetchPromptBlocks`** · `src/frontend/lib/client/api/models.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptBlocks(): Promise<Record<string, string>>
```

**`fetchPromptBlocks`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-fetchPromptBlocks)

**`fetchPromptList`** · `src/frontend/lib/client/api/models.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptList(): Promise<PromptMeta[]>
```

**`fetchPromptList`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-fetchPromptList)

**`fetchPromptRaw`** · `src/frontend/lib/client/api/models.ts:46-48` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptRaw(slug: string): Promise<{ slug: string; content: string }>
```

**`fetchPromptRaw`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-fetchPromptRaw)

**`fetchPrompts`** · `src/frontend/lib/client/api/models.ts:33-36` · function · ×1 files · ×1 uses

```ts
export async function fetchPrompts(signal?: AbortSignal): Promise<Record<string, string>>
```

**`fetchPrompts`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-fetchPrompts)

**`fetchRootDiffContent`** · `src/frontend/lib/client/api/git.ts:46-48` · function · ×1 files · ×1 uses

```ts
export async function fetchRootDiffContent(root: string, path: string): Promise<{ base_content: string; content: string }>
```

**`fetchRootDiffContent`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](lib/client/api/git.ts.md#interface-fetchRootDiffContent)

**`fetchRootFileDiff`** · `src/frontend/lib/client/api/git.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function fetchRootFileDiff(root: string, path: string): Promise<components["schemas"]["FileDiffResponse"]>
```

Unified patch of one changed file, `supported` is false for binary or oversized files.

**`fetchRootFileDiff`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](lib/client/api/git.ts.md#interface-fetchRootFileDiff)

**`fetchScheduledTasks`** · `src/frontend/lib/client/api/schedules.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function fetchScheduledTasks(signal?: AbortSignal): Promise<ScheduledTask[]>
```

**`fetchScheduledTasks`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](lib/client/api/schedules.ts.md#interface-fetchScheduledTasks)

**`fetchSideQuestions`** · `src/frontend/lib/client/api/threads.ts:281-284` · function · ×1 files · ×1 uses

```ts
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]>
```

The thread's side-question forks, oldest first.

**`fetchSideQuestions`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchSideQuestions)

**`fetchSignIn`** · `src/frontend/lib/client/api/logins.ts:22-24` · function · ×1 files · ×2 uses

```ts
export async function fetchSignIn(flow: string, signal?: AbortSignal): Promise<SignInFlow>
```

**`fetchSignIn`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-fetchSignIn)

**`fetchSkills`** · `src/frontend/lib/client/api/threads.ts:202-204` · function · ×1 files · ×1 uses

```ts
export function fetchSkills(): Promise<SkillSummary[]>
```

The user's skill library; it belongs to no thread.

**`fetchSkills`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchSkills)

**`fetchStoreItem`** · `src/frontend/lib/client/api/library.ts:22-24` · function · ×1 files · ×1 uses

```ts
export async function fetchStoreItem({ kind, catalogue, entry }: StoreItemIdentity, signal?: AbortSignal): Promise<StoreItemDetail>
```

**`fetchStoreItem`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-fetchStoreItem)

**`fetchStoreItems`** · `src/frontend/lib/client/api/library.ts:16-20` · function · ×1 files · ×1 uses

```ts
export async function fetchStoreItems(
  request: { kind: StoreItemKind; source?: string; query?: string; cursor?: string }, signal?: AbortSignal,
): Promise<StoreItemPage>
```

`source`: a catalogue's id, `installed` or `own`; absent: everything but the catalogues that only their own search reaches.

**`fetchStoreItems`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-fetchStoreItems)

**`fetchTaskRuns`** · `src/frontend/lib/client/api/schedules.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function fetchTaskRuns(taskId: string, signal?: AbortSignal): Promise<TaskRun[]>
```

The task's last runs, newest first.

**`fetchTaskRuns`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](lib/client/api/schedules.ts.md#interface-fetchTaskRuns)

**`fetchThread`** · `src/frontend/lib/client/api/threads.ts:81-83` · function · ×1 files · ×1 uses

```ts
export function fetchThread(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary>
```

**`fetchThread`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThread)

**`fetchThreadConfiguration`** · `src/frontend/lib/client/api/threads.ts:58-61` · function · ×1 files · ×1 uses

```ts
export function fetchThreadConfiguration(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadConfiguration>
```

What the thread runs on now; rejects with 404 or 400 once its agent was deleted or became invalid.

**`fetchThreadConfiguration`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThreadConfiguration)

**`fetchThreadContextBreakdown`** · `src/frontend/lib/client/api/threads.ts:256-258` · function · ×1 files · ×1 uses

```ts
export function fetchThreadContextBreakdown(threadId: ThreadId, signal?: AbortSignal): Promise<ContextBreakdown>
```

Where the thread's context tokens go; 409 when the harness cannot tell.

**`fetchThreadContextBreakdown`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThreadContextBreakdown)

**`fetchThreadItems`** · `src/frontend/lib/client/api/threads.ts:99-104` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadItems(threadId: ThreadId, { signal, ...range }: ThreadItemsRange & { signal?: AbortSignal } = {}): Promise<ThreadItemsPage>
```

**`fetchThreadItems`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThreadItems)

**`fetchThreadPlot`** · `src/frontend/lib/client/api/threads.ts:343-346` · function · ×1 files · ×1 uses

```ts
export function fetchThreadPlot(threadId: ThreadId, callId: string): Promise<PlotFigure>
```

The figure of a plot the thread's agent showed, by the id of its part.

**`fetchThreadPlot`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThreadPlot)

**`fetchThreadSecrets`** · `src/frontend/lib/client/api/threads.ts:302-306` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadSecrets(threadId: ThreadId, signal?: AbortSignal): Promise<OpenSecretRequest[]>
```

The thread's open secret requests, oldest first.

**`fetchThreadSecrets`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThreadSecrets)

**`fetchToolOutput`** · `src/frontend/lib/client/api/threads.ts:107-110` · function · ×1 files · ×1 uses

```ts
export async function fetchToolOutput(threadId: ThreadId, callId: string): Promise<string>
```

The whole text of a tool output that the items carry shortened.

**`fetchToolOutput`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchToolOutput)

**`fetchUsageReport`** · `src/frontend/lib/client/api/threads.ts:287-294` · function · ×1 files · ×1 uses

```ts
export async function fetchUsageReport(
  range: UsageTimeRange,
  granularity: UsageGranularity,
  { refresh = false, signal }: { refresh?: boolean, signal?: AbortSignal } = {},
): Promise<UsageReport>
```

The usage dashboard's report; `refresh` makes the backend read changed session files first instead of serving its last refresh.

**`fetchUsageReport`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchUsageReport)

**`fetchWorkbenchChats`** · `src/frontend/lib/client/api/workbench.ts:98-101` · function · ×1 files · ×1 uses

```ts
export async function fetchWorkbenchChats(path: string): Promise<{ link: WorkbenchChatLink; threads: ThreadSummary[] }>
```

The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order.

**`fetchWorkbenchChats`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-fetchWorkbenchChats)

**`fileRootPaths`** · `src/frontend/lib/client/api/fileroots.ts:26-29` · function · ×1 files · ×1 uses

```ts
export async function fileRootPaths(): Promise<string[]>
```

The absolute paths of the mounts that exist, without listing their files.

**`fileRootPaths`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-fileRootPaths)

**`findAreas`** · `src/frontend/lib/findInPage.ts:80-84` · function · ×1 files · ×4 uses

```ts
export function findAreas(): Element[]
```

The areas on the page, each searched on its own: the innermost open modal alone, else the main one, which is the body, and the marked ones.

**`findInPage`** · `src/frontend/lib/findInPage.ts:154-232` · function · ×1 files · ×4 uses

```ts
export function findInPage(query: string, area: Element = findAreas()[0]): Hit[]
```

The shown places of `query` in `area`, without the areas inside it, in document order: the `MAX_HITS` around the text on screen when there are more.

**`findSlideEnd`** · `src/frontend/lib/client/api/latex.ts:30-32` · function · ×1 files · ×1 uses

```ts
export function findSlideEnd(root: string, page: number): Promise<SynctexSource>
```

The source line after the slide on 1-based *page* of the PDF the root at absolute *root* built, where Neovim's cursor makes "Add slide" put the next frame: the slide's `\end{frame}`, or the heading of a theme's chapter slide. Rejects with ApiError 404 when there is none, 403 for a file outside the roots.

**`findSlideEnd`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-findSlideEnd)

**`findSynctexView`** · `src/frontend/lib/client/api/latex.ts:25-27` · function · ×1 files · ×1 uses

```ts
export function findSynctexView(root: string, file: string, line: number): Promise<SynctexView>
```

The PDF spot SyncTeX finds for 1-based *line* of the source *file* (absolute) in the PDF the root at absolute *root* built. Rejects with ApiError 404 when there is none, 403 for a file outside the roots, 503 without `synctex`.

**`findSynctexView`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-findSynctexView)

**`firstHitInView`** · `src/frontend/lib/findInPage.ts:284-286` · function · ×1 files · ×3 uses

```ts
export function firstHitInView(hits: readonly Hit[], clearTop = 0): number
```

Where a new search starts: the first hit in view, else the first in a collapsed card there, else the first. `clearTop` as in `isInView`.

**`forgetProjectDocuments`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-forgetProjectDocuments)

**`forgetProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:192-195` · function · ×1 files · ×2 uses

```ts
export function forgetProjectDocuments(slug: string): void
```

Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away.

**`forkListedThread`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadLists.ts`](lib/client/state/threadLists.ts.md#interface-forkListedThread)

**`forkListedThread`** · `src/frontend/lib/client/state/threadLists.ts:21-25` · function · ×1 files · ×1 uses

```ts
export async function forkListedThread(threadId: string, checkpointId: CheckpointId): Promise<ThreadSummary>
```

A new thread holding `threadId`'s transcript up to the checkpoint, registered to the current user.

**`formatKnown`** · `src/frontend/lib/domain/factory.ts:257-259` · function · ×1 files · ×1 uses

```ts
export function formatKnown(value: MaybeKnown, format: (known: number) => string): string
```

`format(value)`, or `UNKNOWN_MARK` for an unknown value.

**`getAmbientCanvas`** · `src/frontend/lib/ambientCanvas.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function getAmbientCanvas(): HTMLCanvasElement | null
```

**`getApiBase`** · `src/frontend/lib/client/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/setup.ts`](lib/client/setup.ts.md#interface-getApiBase)

**`getApiBase`** · `src/frontend/lib/client/setup.ts:56-58` · function · ×1 files · ×1 uses

```ts
export function getApiBase(): string
```

**`getFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function getFactoryPreview(id: string): Promise<FactoryPreview | null>
```

The task's preview, null when none was started.

**`getFactoryPreview`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](lib/client/api/factory.ts.md#interface-getFactoryPreview)

**`getFactoryTaskDiff`** · `src/frontend/lib/client/api/factory.ts:35-37` · function · ×1 files · ×1 uses

```ts
export function getFactoryTaskDiff(id: string, since: DiffStart): Promise<BranchChanges>
```

The backend's diff of the task's code (its branch, or its worktree while that still holds the branch) against its target branch or the commit it started on.

**`getFactoryTaskDiff`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](lib/client/api/factory.ts.md#interface-getFactoryTaskDiff)

**`hasFileMoved`** · `src/frontend/lib/workbenchLead.ts:52-54` · function · ×1 files · ×1 uses

```ts
export function hasFileMoved(chat: OpenedWorkbenchChat): boolean
```

Whether the file moved away from the shown thread since it was last told the file's path.

**`heldFactoryAnswers`** · `src/frontend/lib/client/index.ts:23` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](lib/client/state/factoryReads.ts.md#interface-heldFactoryAnswers)

**`heldFactoryAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:221-224` · function · ×1 files · ×1 uses

```ts
export function heldFactoryAnswers<A extends FactoryReadAction>(action: A): FactoryReadAnswers[A][]
```

The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there.

**`historiesResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-historiesResource)

**`historiesResource`** · `src/frontend/lib/client/state/resources.ts:173-176` · constant · ×1 files · ×3 uses

```ts
export const historiesResource
```

Every chat history file and the branch metadata of each, read together.

**`historyChanges`** · `src/frontend/lib/domain/canvasDocument.ts:313-320` · function · ×1 files · ×2 uses

```ts
export function historyChanges(before: CanvasDocument, after: CanvasDocument): CanvasHistoryChange[]
```

Per-entity delta between two docs, matched by id.

**`holdsUnmergedWork`** · `src/frontend/lib/client/index.ts:33` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](lib/client/state/threadWorkspace.ts.md#interface-holdsUnmergedWork)

**`holdsUnmergedWork`** · `src/frontend/lib/client/state/threadWorkspace.ts:39-42` · function · ×1 files · ×1 uses

```ts
export async function holdsUnmergedWork(threadId: string): Promise<boolean>
```

Whether the thread's workspace holds work not merged yet, read anew; a failed or slow read answers from the last one, false without one.

**`holdsUserMessage`** · `src/frontend/lib/workbenchLead.ts:57-59` · function · ×1 files · ×1 uses

```ts
export function holdsUserMessage(items: ThreadItem[]): boolean
```

Whether the transcript `items` hold a user message, so their thread already got the lead naming the file.

**`inGamut`** · `src/frontend/lib/theme/customTheme.ts:126-130` · function · ×1 files · ×1 uses

```ts
export function inGamut(lightness: number, chroma: number, hue: number): Oklch
```

The color with the most chroma up to `chroma` that sRGB can show.

**`installConnectorAt`** · `src/frontend/lib/client/api/library.ts:32-34` · function · ×1 files · ×1 uses

```ts
export async function installConnectorAt(url: string, name?: string): Promise<StoreItemDetail>
```

Install the MCP server that answers at `url`.

**`installConnectorAt`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-installConnectorAt)

**`installStoreItem`** · `src/frontend/lib/client/api/library.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function installStoreItem({ kind, catalogue, entry }: StoreItemIdentity): Promise<StoreItemDetail>
```

Install the item, or update it to its present version.

**`installStoreItem`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-installStoreItem)

**`isBackendReachable`** · `src/frontend/lib/client/api/system.ts:78-85` · function · ×1 files · ×1 uses

```ts
export async function isBackendReachable(): Promise<boolean>
```

Whether the backend answers requests right now; never rejects.

Asks an `/api` route, not `/healthz`: the dev stack over the tailnet routes only `/api` to the backend. A 4xx is still
an answer, a 5xx is a proxy without a backend or a backend without its database.

**`isBackendReachable`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-isBackendReachable)

**`isBrowserTool`** · `src/frontend/lib/domain/threads.ts:163` · constant · ×1 files · ×3 uses

```ts
export const isBrowserTool
```

**`isClearOfCards`** · `src/frontend/lib/domain/edgeRouting.ts:151-160` · function · ×1 files · ×1 uses

```ts
export function isClearOfCards(route: readonly Point[], cards: readonly Rect[]): boolean
```

Whether no segment of a right-angled route runs through a card.

**`isFolded`** · `src/frontend/lib/findInPage.ts:60` · constant · ×1 files · ×12 uses

```ts
export const isFolded
```

**`isInView`** · `src/frontend/lib/findInPage.ts:275-281` · function · ×1 files · ×2 uses

```ts
export function isInView(hit: Hit, clearTop = 0): boolean
```

Whether the reader sees `hit`, by its middle: neither clipped by a box around it nor above `clearTop`, where the find bar covers it.

**`isLeadOwed`** · `src/frontend/lib/workbenchLead.ts:62-64` · function · ×1 files · ×1 uses

```ts
export function isLeadOwed(chat: OpenedWorkbenchChat, hasUserMessage: boolean): boolean
```

Whether the shown thread still has to be told its file: it holds no user message, or the file moved.

**`isSameConversation`** · `src/frontend/lib/chatTurn.ts:210-212` · function · ×1 files · ×2 uses

```ts
export function isSameConversation(left: Message[], right: Message[]): boolean
```

Whether both hold the same turns, by role and content.

**`isShown`** · `src/frontend/lib/findInPage.ts:117-119` · function · ×1 files · ×1 uses

```ts
export function isShown(element: Element): boolean
```

**`isThreadSocketOpen`** · `src/frontend/lib/client/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadSocket.ts`](lib/client/streams/threadSocket.ts.md#interface-isThreadSocketOpen)

**`isThreadSocketOpen`** · `src/frontend/lib/client/streams/threadSocket.ts:229-231` · function · ×1 files · ×1 uses

```ts
export function isThreadSocketOpen(): boolean
```

Whether `threads_changed` frames arrive now: a change made while the socket is not open is announced to nobody here.

**`keepLocalFile`** · `src/frontend/lib/client/api/uploads.ts:43-52` · function · ×1 files · ×1 uses

```ts
export function keepLocalFile(url: string, file: File): void
```

Show and read the attachment at `url` from `file` from now on.

**`keepLocalFile`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-keepLocalFile)

**`keepThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function keepThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Count the running preview as used, so the backend does not stop it as idle; starts nothing.

**`keepThreadPreview`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-keepThreadPreview)

**`keyPairs`** · `src/frontend/lib/domain/pairs.ts:34-47` · function · ×1 files · ×2 uses

```ts
export function keyPairs(pairs: readonly Pair[], previous?: PairKeys): PairKeys
```

A key per pair that survives the delete of an earlier pair and the replacement of one of its messages (a streamed answer,
a toggled attachment): a pair keeps the key of the earlier pair that shares a message with it, else it takes a new one.

**`landThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:29-31` · function · ×1 files · ×1 uses

```ts
export function landThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Land the thread's workspace on its target branch.

**`landThreadWorkspace`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-landThreadWorkspace)

**`latexPreviewUrl`** · `src/frontend/lib/client/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-latexPreviewUrl)

**`latexPreviewUrl`** · `src/frontend/lib/client/urls.ts:63-65` · function · ×1 files · ×1 uses

```ts
export function latexPreviewUrl(theme: string, id: string, version: number): string
```

URL of the preview image of slide primitive `id` (`<group>/<name>`) of template set `theme`, `version` changes whenever it is re-rendered.

**`leaveConnectionPool`** · `src/frontend/lib/client/http/request.ts:61-63` · function · ×1 files · ×1 uses

```ts
export function leaveConnectionPool(pool: number): void
```

Send later requests over a fresh connection, once per stuck pool however many callers report it.

**`leaveConnectionPool`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/http/request.ts`](lib/client/http/request.ts.md#interface-leaveConnectionPool)

**`listDecided`** · `src/frontend/lib/client/api/decisions.ts:21-25` · function · ×1 files · ×1 uses

```ts
export async function listDecided(origin: string | null = null): Promise<DecidedEntry[]>
```

Recorded entries, plus the factory's decisions of the Pi session `origin` when given; newest first.

**`listDecided`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/decisions.ts`](lib/client/api/decisions.ts.md#interface-listDecided)

**`listOpenAsks`** · `src/frontend/lib/client/api/decisions.ts:9-12` · function · ×1 files · ×1 uses

```ts
export async function listOpenAsks(): Promise<Ask[]>
```

The open asks, oldest first.

**`listOpenAsks`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/decisions.ts`](lib/client/api/decisions.ts.md#interface-listOpenAsks)

**`loadBackendConfigAtStart`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-loadBackendConfigAtStart)

**`loadBackendConfigAtStart`** · `src/frontend/lib/client/state/resources.ts:43-71` · function · ×1 files · ×1 uses

```ts
export function loadBackendConfigAtStart(): () => void
```

Load the config for a page without a `SettingsProvider` (the phone's), again until it is read. Each attempt is bounded:
one that hangs on a dead connection is aborted and the next takes a fresh one. A refused login
(401, 403) is not repeated. Returns the stop.

**`loadLatexTemplates`** · `src/frontend/lib/client/api/latex.ts:52-54` · function · ×1 files · ×1 uses

```ts
export function loadLatexTemplates(root: string): Promise<LatexTemplates>
```

The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation.

**`loadLatexTemplates`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-loadLatexTemplates)

**`loadPluginPage`** · `src/frontend/lib/client/api/plugins.ts:14-16` · function · ×1 files · ×1 uses

```ts
export function loadPluginPage(slug: string, name: string, signal?: AbortSignal): Promise<PluginPage>
```

**`loadPluginPage`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/plugins.ts`](lib/client/api/plugins.ts.md#interface-loadPluginPage)

**`loadProject`** · `src/frontend/lib/client/api/projects.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function loadProject(name: string): Promise<ProjectData>
```

**`loadProject`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-loadProject)

**`loadRouter`** · `src/frontend/lib/domain/edgeRouting.ts:76-79` · function · ×1 files · ×1 uses

```ts
export function loadRouter(): Promise<boolean>
```

Starts the settled router once; resolves false if it cannot route, leaving connections unrouted.

**`loadUserSettings`** · `src/frontend/lib/settings/userSettings.ts:133-155` · function · ×1 files · ×1 uses

```ts
export function loadUserSettings(): Promise<void>
```

Reads the user's settings from the server, once per call; the first call also uploads settings kept by older versions in this browser.

**`loadUserSettingsAtStart`** · `src/frontend/lib/settings/userSettings.ts:158-162` · function · ×1 files · ×1 uses

```ts
export function loadUserSettingsAtStart()
```

Loads the settings on the first call of an app start; a failed load leaves the cached ones.

**`localFile`** · `src/frontend/lib/client/api/uploads.ts:55-57` · function · ×1 files · ×1 uses

```ts
export function localFile(url: string): File | undefined
```

The file this page uploaded as the attachment at `url`, none when it is not kept.

**`localFile`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-localFile)

**`markWorkbenchChatInformed`** · `src/frontend/lib/client/api/workbench.ts:104-107` · function · ×1 files · ×1 uses

```ts
export async function markWorkbenchChatInformed(path: string, threadId: string): Promise<WorkbenchChatLink>
```

Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link.

**`markWorkbenchChatInformed`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-markWorkbenchChatInformed)

**`memoryToolView`** · `src/frontend/lib/domain/memoryTool.ts:51-70` · function · ×1 files · ×1 uses

```ts
export function memoryToolView(name: string, args: unknown): MemoryToolView | null
```

The summary and op lines of a memory tool call; null for another tool or arguments that cannot be read.

**`mergeBranch`** · `src/frontend/lib/client/api/chat.ts:82-84` · function · ×1 files · ×1 uses

```ts
export async function mergeBranch(childFile: string): Promise<{ status: string }>
```

**`mergeBranch`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-mergeBranch)

**`moveDocument`** · `src/frontend/lib/client/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](lib/client/state/documentChanges.ts.md#interface-moveDocument)

**`moveDocument`** · `src/frontend/lib/client/state/documentChanges.ts:30-34` · function · ×1 files · ×1 uses

```ts
export async function moveDocument(path: string, fromScope: string, toScope: string): Promise<void>
```

Move `path` from project `fromScope` into project `toScope`, "" being the loose notes.

**`moveDocumentToFolder`** · `src/frontend/lib/client/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](lib/client/state/documentChanges.ts.md#interface-moveDocumentToFolder)

**`moveDocumentToFolder`** · `src/frontend/lib/client/state/documentChanges.ts:37-42` · function · ×1 files · ×1 uses

```ts
export async function moveDocumentToFolder(path: string, folder: string): Promise<void>
```

Move the stored project file `path` into the mounted `folder`, where it behaves as a mounted file.

**`moveHistoryItem`** · `src/frontend/lib/client/api/chat.ts:74-76` · function · ×1 files · ×1 uses

```ts
export async function moveHistoryItem(filename: string, targetDir: string): Promise<{ status: string; new_path: string }>
```

**`moveHistoryItem`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-moveHistoryItem)

**`moveProjectCard`** · `src/frontend/lib/client/api/projects.ts:47-50` · function · ×1 files · ×1 uses

```ts
export async function moveProjectCard(name: string, cardId: string, state: string): Promise<KanbanCard>
```

**`moveProjectCard`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-moveProjectCard)

**`moveZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function moveZettelkastenNote(name: string, folder: string): Promise<void>
```

Move a note into `folder`, "" for unsorted.

**`moveZettelkastenNote`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-moveZettelkastenNote)

**`neighbourArea`** · `src/frontend/lib/findInPage.ts:100-110` · function · ×1 files · ×1 uses

```ts
export function neighbourArea(from: Element, direction: Direction, areas: readonly Element[]): Element | undefined
```

The area nearest to `from` in a direction. Each other area lies in one: that of the longer way between the middles.

**`neovimSessionUrl`** · `src/frontend/lib/client/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-neovimSessionUrl)

**`neovimSessionUrl`** · `src/frontend/lib/client/urls.ts:92-94` · function · ×1 files · ×1 uses

```ts
export function neovimSessionUrl(): string
```

WebSocket for one Neovim terminal session, see `backend/routes/neovim.py`.

**`newScheduleDraft`** · `src/frontend/lib/domain/schedules.ts:50-54` · function · ×1 files · ×1 uses

```ts
export function newScheduleDraft(now: number): ScheduleDraft
```

**`objectUrlOf`** · `src/frontend/lib/client/api/uploads.ts:26-32` · function · ×1 files · ×1 uses

```ts
export function objectUrlOf(file: File): string
```

The `blob:` URL of `file`, the same one on every call until `releaseObjectUrl`.

**`objectUrlOf`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-objectUrlOf)

**`observeSessionThreads`** · `src/frontend/lib/client/index.ts:29` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-observeSessionThreads)

**`observeSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:343-356` · function · ×1 files · ×1 uses

```ts
export function observeSessionThreads(listener: (threads: ThreadSummary[]) => void): () => void
```

Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the stop.

**`omitKey`** · `src/frontend/lib/domain/canvasDocument.ts:182-184` · function · ×1 files · ×1 uses

```ts
export function omitKey<T extends object>(value: T, key: string): T
```

Copy of `value` without `key`; the type stays that of `value` since the key may be a legacy field.

**`onFileChange`** · `src/frontend/lib/client/index.ts:25` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](lib/client/state/fileEvents.ts.md#interface-onFileChange)

**`onFileChange`** · `src/frontend/lib/client/state/fileEvents.ts:41-54` · function · ×1 files · ×1 uses

```ts
export function onFileChange(match: string | ((path: string) => boolean), listener: (path: string) => void): () => void
```

Call `listener` with the path of every file the predicate (or the exact path) accepts whose content changed: on another device, through the backend, on disk (file watcher), or announced by this device. Returns the unsubscribe.

**`onFileClosed`** · `src/frontend/lib/client/index.ts:25` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](lib/client/state/fileEvents.ts.md#interface-onFileClosed)

**`onFileClosed`** · `src/frontend/lib/client/state/fileEvents.ts:79-82` · function · ×1 files · ×1 uses

```ts
export function onFileClosed(listener: (path: string) => void): () => void
```

Call `listener` with the path of every file the last tab showing it left: that tab closed, was deleted, or opened another file. A file only hidden (its editor closed in a tab that still holds it) is not closed. Returns the unsubscribe.

**`onForeground`** · `src/frontend/lib/client/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/setup.ts`](lib/client/setup.ts.md#interface-onForeground)

**`onForeground`** · `src/frontend/lib/client/setup.ts:86-88` · function · ×1 files · ×1 uses

```ts
export function onForeground(listener: () => void): () => void
```

`listener` on every return to the foreground; a no-op stop when the platform reports none.

**`onOnline`** · `src/frontend/lib/client/index.ts:5` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/setup.ts`](lib/client/setup.ts.md#interface-onOnline)

**`onOnline`** · `src/frontend/lib/client/setup.ts:76-78` · function · ×1 files · ×2 uses

```ts
export function onOnline(listener: () => void): () => void
```

`listener` on every network return; a no-op stop when the platform reports none.

**`openDefaultWorktree`** · `src/frontend/lib/client/api/git.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function openDefaultWorktree(root: string): Promise<RootFile>
```

Open the inferred default branch without pulling or switching the main checkout.

**`openDefaultWorktree`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](lib/client/api/git.ts.md#interface-openDefaultWorktree)

**`openPdfAnnotations`** · `src/frontend/lib/client/api/canvases.ts:10-13` · function · ×1 files · ×1 uses

```ts
export async function openPdfAnnotations(path: string): Promise<string>
```

Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use.

**`openPdfAnnotations`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](lib/client/api/canvases.ts.md#interface-openPdfAnnotations)

**`openThreadBrowser`** · `src/frontend/lib/client/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-openThreadBrowser)

**`openThreadBrowser`** · `src/frontend/lib/client/streams/threadBrowser.ts:154-322` · function · ×1 files · ×1 uses

```ts
export function openThreadBrowser(threadId: string, listener: ThreadBrowserListener): ThreadBrowserSession
```

Open `threadId`'s browser stream and keep it open, reconnecting, until `close()`.

**`openWorkbenchChat`** · `src/frontend/lib/client/api/workbench.ts:86-95` · function · ×1 files · ×4 uses

```ts
export async function openWorkbenchChat({ path, threadId, new: fresh = false, model }: { path: string; threadId?: string; new?: boolean; model?: ModelRef | null }): Promise<OpenedWorkbenchChat>
```

Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the file's active one.

- *threadId* resumes that thread, *new* starts one, otherwise the active thread resumes (a new one without)
- *model* applies to a new thread only (none: the role's defaults), a resumed one keeps its own

**`openWorkbenchChat`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-openWorkbenchChat)

**`orchestratorText`** · `src/frontend/lib/factory-answers/detail-text.ts:51-57` · function · ×1 files · ×1 uses

```ts
export function orchestratorText({ contracts, tasks, questions }: Pick<OrchestratorView, "contracts" | "tasks" | "questions">): string
```

The contracts an orchestrator wrote, the tasks it wrote and the questions it was asked with its answers.

**`orthogonalRoute`** · `src/frontend/lib/domain/edgeRouting.ts:332-352` · function · ×1 files · ×1 uses

```ts
export function orthogonalRoute(from: AttachPoint, to: AttachPoint, bend: number)
```

The unrouted elbow between two attach points; `axis` is the way a Z's middle lane slides, null for an L.

**`overruleDecided`** · `src/frontend/lib/client/api/decisions.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function overruleDecided(overrule: OverruleRequest): Promise<DecidedEntry>
```

Stores the overrule, then delivers it to the decider. 409 once overruled.

**`overruleDecided`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/decisions.ts`](lib/client/api/decisions.ts.md#interface-overruleDecided)

**`parsePatchFiles`** · `src/frontend/lib/diff.ts:29-67` · function · ×1 files · ×1 uses

```ts
export function parsePatchFiles(patch: string): PatchFile[]
```

The files of a unified patch with numbered display lines, the one parser for every diff view (K5).

- A `--- ` line followed by `+++ ` starts a file, a hunk header before any starts a pathless one
- Lines before a file's first hunk (`diff --git`, `index`) and lines no hunk prefix matches are dropped
- `\ No newline at end of file` becomes a `note`

**`pastePiVideo`** · `src/frontend/lib/client/api/pi.ts:34-39` · function · ×1 files · ×1 uses

```ts
export async function pastePiVideo(video: File, scope: PiFileScope): Promise<string>
```

Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`).

**`pastePiVideo`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](lib/client/api/pi.ts.md#interface-pastePiVideo)

**`pdfFileNameOf`** · `src/frontend/lib/domain/latex.ts:48-50` · function · ×1 files · ×1 uses

```ts
export function pdfFileNameOf(root: string): string
```

The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`.

**`pickPreviewModel`** · `src/frontend/lib/client/api/system.ts:62-64` · function · ×1 files · ×1 uses

```ts
export async function pickPreviewModel(model: string): Promise<PreviewModels>
```

Let this preview run `model`, a stored selector. Only for a pick in a model menu.

**`pickPreviewModel`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-pickPreviewModel)

**`pinThread`** · `src/frontend/lib/client/api/threads.ts:179-181` · function · ×1 files · ×1 uses

```ts
export function pinThread(threadId: ThreadId, pinned: boolean): Promise<void>
```

**`pinThread`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-pinThread)

**`pluginsResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-pluginsResource)

**`pluginsResource`** · `src/frontend/lib/client/state/resources.ts:91` · constant · ×1 files · ×2 uses

```ts
export const pluginsResource
```

The plugins of every project that has one, by project slug; their folders change without an event.

**`postTaskQuestion`** · `src/frontend/lib/client/api/factory.ts:40-42` · function · ×1 files · ×1 uses

```ts
export function postTaskQuestion(id: string): Promise<ThreadSummary>
```

A hidden thread that reads the task's folder, for a question about its changes; the caller deletes it.

**`postTaskQuestion`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](lib/client/api/factory.ts.md#interface-postTaskQuestion)

**`previewModelsResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-previewModelsResource)

**`previewModelsResource`** · `src/frontend/lib/client/state/resources.ts:34` · constant · ×1 files · ×2 uses

```ts
export const previewModelsResource
```

What a preview's model calls run on, null outside a preview.

**`promoteToTexProject`** · `src/frontend/lib/client/api/latex.ts:46-49` · function · ×1 files · ×1 uses

```ts
export async function promoteToTexProject(slug: string, path: string): Promise<string>
```

Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder.

**`promoteToTexProject`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-promoteToTexProject)

**`providerUsageResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-providerUsageResource)

**`providerUsageResource`** · `src/frontend/lib/client/state/resources.ts:111` · constant · ×1 files · ×2 uses

```ts
export const providerUsageResource: Resource<ProviderUsageState>
```

**`putThreadModel`** · `src/frontend/lib/client/api/threads.ts:175-177` · function · ×1 files · ×1 uses

```ts
export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void>
```

**`putThreadModel`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-putThreadModel)

**`readArchitecture`** · `src/frontend/lib/client/api/architecture.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function readArchitecture(slug: string): Promise<ArchitectureWorkspace>
```

The whole model: every view, with saved positions applied; empty for a project without an architecture.

**`readArchitecture`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](lib/client/api/architecture.ts.md#interface-readArchitecture)

**`readFileRootRendered`** · `src/frontend/lib/client/api/fileroots.ts:65-68` · function · ×1 files · ×1 uses

```ts
export async function readFileRootRendered(path: string): Promise<string>
```

**`readFileRootRendered`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-readFileRootRendered)

**`readFindingDetails`** · `src/frontend/lib/client/api/findings.ts:30-34` · function · ×1 files · ×1 uses

```ts
export async function readFindingDetails(repo: string, findings: readonly FindingRef[]): Promise<FindingDetails[]>
```

The details of `findings` in the order asked.

**`readFindingDetails`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-readFindingDetails)

**`readFindingsPanel`** · `src/frontend/lib/client/api/findings.ts:20-27` · function · ×1 files · ×1 uses

```ts
export async function readFindingsPanel(
  repo: string,
  request: { sessions?: readonly string[]; exploration?: string; open?: readonly PanelSection[] },
): Promise<FindingsPanel>
```

With `sessions` narrowed to the findings these agent sessions saw; `open` names the collapsed sections to fill.

**`readFindingsPanel`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-readFindingsPanel)

**`readHostHandoff`** · `src/frontend/lib/hostHandoff.ts:20-24` · function · ×1 files · ×1 uses

```ts
export function readHostHandoff(): HostHandoff | null
```

The hand-over in this page's address, null without one.

**`readSessionTranscript`** · `src/frontend/lib/client/index.ts:29` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-readSessionTranscript)

**`readSessionTranscript`** · `src/frontend/lib/client/state/sessionRows.ts:424-434` · function · ×1 files · ×1 uses

```ts
export async function readSessionTranscript(row: SessionRow, signal?: AbortSignal): Promise<Transcript>
```

The newest page of `row`'s thread, an imported one's history before it when the page reaches the thread's start.

A thread held live and loaded (open in a tab) answers from its live state, without a request.

**`readShareAccess`** · `src/frontend/lib/client/api/shareLinks.ts:23-26` · function · ×1 files · ×1 uses

```ts
export async function readShareAccess(target: ShareTarget): Promise<ShareAccess | null>
```

What the target's live link allows, null without one.

**`readShareAccess`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-readShareAccess)

**`readSharedResource`** · `src/frontend/lib/client/api/shareLinks.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function readSharedResource(secret: string): Promise<SharedResource>
```

**`readSharedResource`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-readSharedResource)

**`readTopic`** · `src/frontend/lib/client/api/memory.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function readTopic(path: string): Promise<Topic>
```

A topic with its facts.

**`readTopic`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/memory.ts`](lib/client/api/memory.ts.md#interface-readTopic)

**`reasoningLevelsResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-reasoningLevelsResource)

**`reasoningLevelsResource`** · `src/frontend/lib/client/state/resources.ts:88` · constant · ×1 files · ×1 uses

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

**`refreshDocumentLists`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-refreshDocumentLists)

**`refreshDocumentLists`** · `src/frontend/lib/client/state/resources.ts:187-189` · function · ×1 files · ×1 uses

```ts
export async function refreshDocumentLists(): Promise<void>
```

Read every document list again, after a change that can reach any project's list.

**`refreshProjectDocuments`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×6 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-refreshProjectDocuments)

**`refreshProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:179-181` · function · ×1 files · ×6 uses

```ts
export async function refreshProjectDocuments(scope: string): Promise<void>
```

Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it.

**`refreshShownFactoryReads`** · `src/frontend/lib/client/index.ts:23` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](lib/client/state/factoryReads.ts.md#interface-refreshShownFactoryReads)

**`refreshShownFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:216-218` · function · ×1 files · ×1 uses

```ts
export function refreshShownFactoryReads(action: FactoryReadAction): void
```

Read `action` again for every view showing it, without the rest after a notice: for a change the user just made.

**`registerFoldingColumn`** · `src/frontend/lib/findInPage.ts:71-74` · function · ×1 files · ×1 uses

```ts
export function registerFoldingColumn(element: Element, column: FoldingColumn): () => void
```

Has the folded turns of `element` searched; returns the end of it.

**`relativeName`** · `src/frontend/lib/pathTree.ts:62-67` · function · ×1 files · ×2 uses

```ts
export function relativeName(parentPath: string, childPath: string): string
```

Display label of *childPath* relative to its parent directory *parentPath*.

**`relativeTo`** · `src/frontend/lib/paths.ts:97-104` · function · ×1 files · ×1 uses

```ts
export function relativeTo(folder: string, path: string): string
```

`path` relative to the directory `folder`: `chapters/intro.tex`, or `../main.tex` when it lies above or beside the folder.

**`releaseObjectUrl`** · `src/frontend/lib/client/api/uploads.ts:35-40` · function · ×1 files · ×1 uses

```ts
export function releaseObjectUrl(file: File): void
```

Drop the `blob:` URL of `file`, unless the file is kept for its attachment (`keepLocalFile`).

**`releaseObjectUrl`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-releaseObjectUrl)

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

**`remarkInlineCodeFileLinks`** · `src/frontend/lib/fileLinks.ts:54-65` · function · ×1 files · ×1 uses

```ts
export function remarkInlineCodeFileLinks()
```

Remark plugin: inline code holding one local path becomes a link to it, code already inside a link stays.

**`removeClaudeAccount`** · `src/frontend/lib/client/api/system.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function removeClaudeAccount(account: string): Promise<void>
```

Forget a subscription Pi does not use now.

**`removeClaudeAccount`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-removeClaudeAccount)

**`removeClaudeApiKey`** · `src/frontend/lib/client/api/system.ts:50-52` · function · ×1 files · ×1 uses

```ts
export async function removeClaudeApiKey(account: string): Promise<void>
```

**`removeClaudeApiKey`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-removeClaudeApiKey)

**`removeFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:55-58` · function · ×1 files · ×1 uses

```ts
export async function removeFileRoot(path: string): Promise<void>
```

**`removeFileRoot`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-removeFileRoot)

**`removeStorageUnder`** · `src/frontend/lib/storage.ts:36-43` · function · ×1 files · ×1 uses

```ts
export function removeStorageUnder(prefix: string, keptKeys: ReadonlySet<string>): void
```

Remove every `localStorage` key starting with `prefix` except `keptKeys`.

**`removeStoreItem`** · `src/frontend/lib/client/api/library.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function removeStoreItem(installedId: string): Promise<void>
```

**`removeStoreItem`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-removeStoreItem)

**`removeThreadTurn`** · `src/frontend/lib/client/api/threads.ts:231-236` · function · ×1 files · ×1 uses

```ts
export async function removeThreadTurn(threadId: ThreadId, turn: TurnId, { dryRun = false, restoreFiles = true }: RemoveTurnOptions = {}): Promise<TurnId[]>
```

Remove `turn` and every later turn; answers them, oldest first. The engine emits no item removal, so after a
non-dry run the caller re-reads the items. 409 while a turn runs.

**`removeThreadTurn`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-removeThreadTurn)

**`removeWorktree`** · `src/frontend/lib/client/api/git.ts:24-26` · function · ×1 files · ×2 uses

```ts
export async function removeWorktree(root: string, path: string, force = false): Promise<void>
```

Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off.

**`removeWorktree`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/git.ts`](lib/client/api/git.ts.md#interface-removeWorktree)

**`renameProject`** · `src/frontend/lib/client/api/projects.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function renameProject(slug: string, name: string): Promise<{ name: string; slug: string; archived: boolean }>
```

**`renameProject`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-renameProject)

**`renameSessionRow`** · `src/frontend/lib/client/index.ts:29` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-renameSessionRow)

**`renameSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:392-395` · function · ×1 files · ×1 uses

```ts
export async function renameSessionRow(row: SessionRow, title: string): Promise<void>
```

Names the session, also in Pi's terminal.

**`renameThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:39-41` · function · ×1 files · ×1 uses

```ts
export function renameThreadWorkspace(threadId: ThreadId, branch: string): Promise<ThreadWorkspaceState>
```

Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or is reviewed.

**`renameThreadWorkspace`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-renameThreadWorkspace)

**`renameZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function renameZettelkastenFolder(folder: string, to: string): Promise<void>
```

**`renameZettelkastenFolder`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-renameZettelkastenFolder)

**`renderCanvasTextToJpeg`** · `src/frontend/lib/canvasRender.ts:20-27` · function · ×1 files · ×1 uses

```ts
export async function renderCanvasTextToJpeg(text: string): Promise<CanvasPicture | null>
```

Rasterize saved canvas text into a JPEG without its windows, or null when it holds no ink, text or images.

**`renderStrokesToJpeg`** · `src/frontend/lib/canvasExport.ts:219-226` · function · ×1 files · ×1 uses

```ts
export async function renderStrokesToJpeg(
  strokes: StrokeData[],
  width: number,
  height: number,
  bgColor: string,
): Promise<Blob>
```

**`reopenFindings`** · `src/frontend/lib/client/api/findings.ts:40-42` · function · ×1 files · ×1 uses

```ts
export async function reopenFindings(repo: string, findings: readonly FindingRef[]): Promise<void>
```

**`reopenFindings`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-reopenFindings)

**`replaceScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function replaceScheduledTask(taskId: string, task: TaskDefinition): Promise<ScheduledTask>
```

**`replaceScheduledTask`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](lib/client/api/schedules.ts.md#interface-replaceScheduledTask)

**`repoMapExplorerUrl`** · `src/frontend/lib/client/index.ts:6` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-repoMapExplorerUrl)

**`repoMapExplorerUrl`** · `src/frontend/lib/client/urls.ts:68-70` · function · ×1 files · ×2 uses

```ts
export function repoMapExplorerUrl(repository: string): string
```

The repo-map explorer's page on `repository`, by its name in the repo map.

**`requestRoutes`** · `src/frontend/lib/domain/edgeRouting.ts:67-71` · function · ×1 files · ×1 uses

```ts
export function requestRoutes(name: RouterName, input: RouteInput): Promise<Routes | null>
```

Routes in the background, in the order asked; null when routing is unavailable or failed. A router's worker starts with its first request.

**`resetProviderUsage`** · `src/frontend/lib/client/api/system.ts:23-26` · function · ×1 files · ×1 uses

```ts
export async function resetProviderUsage(account: string, grantId: string, requestId: string): Promise<string>
```

Spend a banked rate-limit reset of `account`, which Pi must still use; a repeated `requestId` spends it once.

**`resetProviderUsage`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-resetProviderUsage)

**`resetResources`** · `src/frontend/lib/client/state/resource.ts:235-238` · function · ×1 files · ×1 uses

```ts
export function resetResources(): void
```

Forget every resource's value and read in progress without notifying, so one test's values never reach the next.

**`restoreHistory`** · `src/frontend/lib/domain/canvasDocument.ts:326-360` · function · ×1 files · ×2 uses

```ts
export function restoreHistory(doc: CanvasDocument, changes: CanvasHistoryChange[], direction: "undo" | "redo"): CanvasDocument
```

Replay a recorded delta onto the live doc. A change is skipped when its entity was edited since
(no longer equals the expected state), and removed entities return at their recorded index.

**`retryWhenStale`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-retryWhenStale)

**`retryWhenStale`** · `src/frontend/lib/client/state/resource.ts:222-227` · function · ×1 files · ×1 uses

```ts
export function retryWhenStale(read: () => void, signal: AbortSignal): void
```

Run `read` once at the next `revalidateStale`, unless `signal` aborted by then.

**`revalidateCheckout`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-revalidateCheckout)

**`revalidateCheckout`** · `src/frontend/lib/client/state/resources.ts:218-221` · function · ×1 files · ×1 uses

```ts
export function revalidateCheckout(mount: string, checkout: string): void
```

Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs a git status.

**`revalidateOnActivation`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-revalidateOnActivation)

**`revalidateOnActivation`** · `src/frontend/lib/client/state/resources.ts:210-215` · function · ×1 files · ×1 uses

```ts
export function revalidateOnActivation(): void
```

Read again what changes without a change event, once a tab comes to the front. Tabs calling it in one task share one request per value.

- Every project list holding a folder entry, whose disk tree it embeds, or architecture sources, which a file mount keeps on disk
- Every project's architecture, whose `.c4` files an agent or a git checkout can change on disk; one no longer shown is forgotten
- The plugins of every project
- Every value whose latest re-read failed

**`revealHit`** · `src/frontend/lib/findInPage.ts:334-364` · function · ×1 files · ×1 uses

```ts
export function revealHit(hit: Range, clearTop = 0): void
```

Center `hit` in every scroll container and camera surface around it that does not show it.
What lies above `clearTop` in the window is covered, by the find bar, and counts as not shown.
Scrolling is instant, so quick steps never race; a camera glides, and a next reveal takes over from where it is.

**`reviewThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:24-26` · function · ×1 files · ×1 uses

```ts
export function reviewThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Start the review of the thread's workspace.

**`reviewThreadWorkspace`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-reviewThreadWorkspace)

**`reviewsText`** · `src/frontend/lib/factory-answers/detail-text.ts:43-48` · function · ×1 files · ×1 uses

```ts
export function reviewsText(taskReviews: readonly (WaveReview & { key: string })[], waveReviews: readonly WaveReview[]): string
```

A wave's task reviews, then its own passes, each in the given order.

**`revokeShare`** · `src/frontend/lib/client/api/shareLinks.ts:33-36` · function · ×1 files · ×1 uses

```ts
export async function revokeShare(target: ShareTarget): Promise<void>
```

**`revokeShare`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-revokeShare)

**`roundedPath`** · `src/frontend/lib/domain/edgeRouting.ts:284-299` · function · ×1 files · ×2 uses

```ts
export function roundedPath(points: readonly Point[], radius: number): string
```

A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment.

**`runScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:23-25` · function · ×1 files · ×1 uses

```ts
export function runScheduledTask(taskId: string): Promise<ScheduledTask>
```

**`runScheduledTask`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](lib/client/api/schedules.ts.md#interface-runScheduledTask)

**`runThreadShell`** · `src/frontend/lib/client/api/threads.ts:166-169` · function · ×1 files · ×1 uses

```ts
export function runThreadShell(threadId: ThreadId, command: string, context: boolean): Promise<ThreadShellRun>
```

Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next send.

**`runThreadShell`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-runThreadShell)

**`saveClaudeApiKey`** · `src/frontend/lib/client/api/system.ts:46-48` · function · ×1 files · ×1 uses

```ts
export async function saveClaudeApiKey(account: string, key: string, monthlyUsd: number, renewalDay: number): Promise<void>
```

Store or replace the API key of `account`; its credit of `monthlyUsd` renews on `renewalDay` of each month.

**`saveClaudeApiKey`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-saveClaudeApiKey)

**`saveMachines`** · `src/frontend/lib/client/api/system.ts:139-141` · function · ×1 files · ×1 uses

```ts
export async function saveMachines(machines: Machine[]): Promise<Machine[]>
```

Replace the whole list.

**`saveMachines`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-saveMachines)

**`saveModelDefaults`** · `src/frontend/lib/client/api/models.ts:29-31` · function · ×1 files · ×1 uses

```ts
export async function saveModelDefaults(defaults: ModelDefaults): Promise<ModelsResponse>
```

**`saveModelDefaults`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-saveModelDefaults)

**`saveModelProviders`** · `src/frontend/lib/client/api/models.ts:14-19` · function · ×1 files · ×1 uses

```ts
export async function saveModelProviders(providers: ModelProvider[]): Promise<ModelsResponse>
```

**`saveModelProviders`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-saveModelProviders)

**`saveModelTabOrder`** · `src/frontend/lib/client/api/models.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function saveModelTabOrder(order: string[]): Promise<ModelsResponse>
```

**`saveModelTabOrder`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-saveModelTabOrder)

**`savePrompt`** · `src/frontend/lib/client/api/models.ts:56-58` · function · ×1 files · ×1 uses

```ts
export async function savePrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

Save the prompt `slug`, over the stored one when it exists.

**`savePrompt`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-savePrompt)

**`savePromptOrder`** · `src/frontend/lib/client/api/models.ts:65-67` · function · ×1 files · ×1 uses

```ts
export async function savePromptOrder(order: string[]): Promise<void>
```

**`savePromptOrder`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-savePromptOrder)

**`scheduleOf`** · `src/frontend/lib/domain/schedules.ts:77-90` · function · ×1 files · ×1 uses

```ts
export function scheduleOf(draft: ScheduleDraft): Schedule | null
```

The schedule a draft stands for, null while a field it needs is empty.

**`searchRootFiles`** · `src/frontend/lib/client/api/fileroots.ts:15-18` · function · ×1 files · ×2 uses

```ts
export async function searchRootFiles(query: string, folder: string | null, signal?: AbortSignal): Promise<RootFile[]>
```

The files that match `query` best, ranked on the host; only those in `folder` when given. A blank query prepares the next search.

**`searchRootFiles`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-searchRootFiles)

**`section`** · `src/frontend/lib/factory-answers/detail-text.ts:20-22` · function · ×1 files · ×1 uses

```ts
export function section(title: string, items: readonly string[], separator = "\n\n"): string
```

**`segmentsHead`** · `src/frontend/lib/answerSegments.ts:60-74` · function · ×1 files · ×1 uses

```ts
export function segmentsHead(segments: readonly AnswerSegment[]): AnswerSegment[]
```

The first segments, up to a collapsed card's share of answer text; reasoning does not count.

**`selectThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:44-46` · function · ×1 files · ×1 uses

```ts
export function selectThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Start the preview of the thread's open workspace: the user opens it.

**`selectThreadPreview`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-selectThreadPreview)

**`sendModeOf`** · `src/frontend/lib/workbenchLead.ts:73-76` · function · ×1 files · ×1 uses

```ts
export function sendModeOf(queueMode: "steer" | "followUp", isRunning: boolean): SendMode
```

How a send is delivered: a new turn while idle, else steered into the running one or queued after it.

**`serializeCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:246-248` · function · ×1 files · ×1 uses

```ts
export function serializeCanvasDoc(doc: CanvasDocument): string
```

**`sessionForest`** · `src/frontend/lib/client/index.ts:29` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-sessionForest)

**`sessionForest`** · `src/frontend/lib/client/state/sessionRows.ts:101-112` · function · ×1 files · ×1 uses

```ts
export function sessionForest(rows: readonly SessionRow[]): SessionNode[]
```

Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root.

**`sessionSkillText`** · `src/frontend/lib/domain/threads.ts:252-255` · function · ×1 files · ×1 uses

```ts
export function sessionSkillText(text: string, commands: readonly Pick<ThreadCommand, "name">[]): string
```

`text` with a `$<name>` call of a skill only the session itself offers as `/skill:<name>`, how the harness expands it.

**`setAmbientCanvas`** · `src/frontend/lib/ambientCanvas.ts:10-13` · function · ×1 files · ×2 uses

```ts
export function setAmbientCanvas(next: HTMLCanvasElement | null): void
```

**`setProjectArchived`** · `src/frontend/lib/client/api/projects.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function setProjectArchived(slug: string, archived: boolean): Promise<void>
```

**`setProjectArchived`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-setProjectArchived)

**`shareLinkUrl`** · `src/frontend/lib/client/api/shareLinks.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function shareLinkUrl(secret: string): string
```

The page opening a link. The secret rides in the fragment, which browsers never send to the page's host.

**`shareLinkUrl`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-shareLinkUrl)

**`sharedCanvasEndpoint`** · `src/frontend/lib/client/api/shareLinks.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function sharedCanvasEndpoint(secret: string): CanvasEndpoint
```

**`sharedCanvasEndpoint`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-sharedCanvasEndpoint)

**`sharedContentUrl`** · `src/frontend/lib/client/api/shareLinks.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function sharedContentUrl(secret: string): string
```

**`sharedContentUrl`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-sharedContentUrl)

**`shutdownKernel`** · `src/frontend/lib/client/api/jupyter.ts:16-18` · function · ×1 files · ×1 uses

```ts
export function shutdownKernel(path: string): Promise<void>
```

Shut the kernel of the notebook at `path` down, whether or not one runs.

**`shutdownKernel`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/jupyter.ts`](lib/client/api/jupyter.ts.md#interface-shutdownKernel)

**`signOut`** · `src/frontend/lib/client/api/logins.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function signOut(login: string): Promise<void>
```

**`signOut`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-signOut)

**`startFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function startFactoryPreview(id: string): Promise<FactoryPreview>
```

**`startFactoryPreview`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](lib/client/api/factory.ts.md#interface-startFactoryPreview)

**`startFindingsCleanUp`** · `src/frontend/lib/client/api/findings.ts:44-46` · function · ×1 files · ×1 uses

```ts
export async function startFindingsCleanUp(repo: string): Promise<void>
```

**`startFindingsCleanUp`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-startFindingsCleanUp)

**`startKernel`** · `src/frontend/lib/client/api/jupyter.ts:11-13` · function · ×1 files · ×2 uses

```ts
export function startKernel(path: string, name: string): Promise<RunningKernel>
```

Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one.

**`startKernel`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/jupyter.ts`](lib/client/api/jupyter.ts.md#interface-startKernel)

**`startRedeploy`** · `src/frontend/lib/client/api/system.ts:117-119` · function · ×1 files · ×1 uses

```ts
export async function startRedeploy(): Promise<void>
```

Start the production redeploy, the backend restarts shortly after. Host-access logins only.

**`startRedeploy`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-startRedeploy)

**`startSignIn`** · `src/frontend/lib/client/api/logins.ts:18-20` · function · ×1 files · ×1 uses

```ts
export async function startSignIn(login: string, method: LoginMethod): Promise<SignInFlow>
```

Start a sign-in, which cancels a running one of the same login. It asks nothing yet: read it again for its questions.

**`startSignIn`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-startSignIn)

**`steerThreadMessage`** · `src/frontend/lib/client/api/threads.ts:250-253` · function · ×1 files · ×1 uses

```ts
export function steerThreadMessage(threadId: ThreadId, messageId: string): Promise<void>
```

Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`.

**`steerThreadMessage`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-steerThreadMessage)

**`steppedRoute`** · `src/frontend/lib/domain/edgeRouting.ts:194-210` · function · ×1 files · ×1 uses

```ts
export function steppedRoute(source: Rect, target: Rect, cards: readonly Rect[]): Point[]
```

A right-angled route from the right side of `source` to the left side of `target` that steps past the columns in between.

Routes to one target share their last turn and stretch. `cards` are all of the diagram's, `source` and `target` among them.

**`stopFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:53-55` · function · ×1 files · ×1 uses

```ts
export function stopFactoryPreview(id: string): Promise<FactoryPreview>
```

**`stopFactoryPreview`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](lib/client/api/factory.ts.md#interface-stopFactoryPreview)

**`stopThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:54-56` · function · ×1 files · ×1 uses

```ts
export function stopThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Stop the preview until the user or the agent opens it again.

**`stopThreadPreview`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-stopThreadPreview)

**`storeWorkbenchDiagram`** · `src/frontend/lib/client/api/workbench.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchDiagram(path: string, name: string, drawing: { svg: string; width: number; height: number }): Promise<StoredImage>
```

Store a diagram's drawing (`drawDiagramForPrint`) as PDF next to the LaTeX file at *path*, its file named after *name*.

**`storeWorkbenchDiagram`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-storeWorkbenchDiagram)

**`storeWorkbenchImage`** · `src/frontend/lib/client/api/workbench.ts:31-35` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchImage(path: string, image: Blob): Promise<StoredImage>
```

Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder path and the line to insert.

**`storeWorkbenchImage`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-storeWorkbenchImage)

**`storeWorkbenchPlot`** · `src/frontend/lib/client/api/workbench.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchPlot(path: string, plot: string): Promise<StoredImage>
```

Store the saved plot *plot* as a still image next to the workbench file at *path*: a PDF for LaTeX, a PNG for Markdown.

**`storeWorkbenchPlot`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-storeWorkbenchPlot)

**`storeZettelkastenPlot`** · `src/frontend/lib/client/api/zettelkasten.ts:33-35` · function · ×1 files · ×1 uses

```ts
export async function storeZettelkastenPlot(plot: string): Promise<string>
```

Store the saved plot *plot* as a still image for the notes, resolving to the Markdown that shows it in any of them.

**`storeZettelkastenPlot`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-storeZettelkastenPlot)

**`stretchedRoute`** · `src/frontend/lib/domain/edgeRouting.ts:125-148` · function · ×1 files · ×1 uses

```ts
export function stretchedRoute(route: Point[], before: RouteEnds, after: RouteEnds): Point[]
```

A right-angled route whose cards moved: its ends stay attached and its segments right-angled, cards in the way are ignored.

**`strokeOutlinePath`** · `src/frontend/lib/drawing.ts:75-77` · function · ×1 files · ×2 uses

```ts
export function strokeOutlinePath(points: number[][], size: number, options: Parameters<typeof getStroke>[1] = STROKE_OPTIONS): string
```

SVG path of a freehand stroke's outline. Returns "" when the stroke is too short to outline.

**`submitCanvasMutations`** · `src/frontend/lib/client/api/canvases.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function submitCanvasMutations(endpoint: CanvasEndpoint, mutations: CanvasMutation[]): Promise<{ revision: number }>
```

Resolves with the revision holding these mutations; the stream delivers their content.

**`submitCanvasMutations`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](lib/client/api/canvases.ts.md#interface-submitCanvasMutations)

**`subscribeAmbientCanvas`** · `src/frontend/lib/ambientCanvas.ts:19-22` · function · ×1 files · ×1 uses

```ts
export function subscribeAmbientCanvas(listener: () => void): () => void
```

**`subscribeConnectionState`** · `src/frontend/lib/client/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/connection.ts`](lib/client/streams/connection.ts.md#interface-subscribeConnectionState)

**`subscribeConnectionState`** · `src/frontend/lib/client/streams/connection.ts:81-86` · function · ×1 files · ×1 uses

```ts
export function subscribeConnectionState(listener: (state: ConnectionState) => void): () => void
```

Call `listener` whenever the aggregate `connectionState()` changes. Returns the unsubscribe.

**`subscribeReadMarks`** · `src/frontend/lib/client/index.ts:29` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-subscribeReadMarks)

**`subscribeReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:192-201` · function · ×1 files · ×1 uses

```ts
export function subscribeReadMarks(listener: () => void): () => void
```

Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe.

**`subscribeToChanges`** · `src/frontend/lib/client/index.ts:14` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/changes.ts`](lib/client/streams/changes.ts.md#interface-subscribeToChanges)

**`subscribeToChanges`** · `src/frontend/lib/client/streams/changes.ts:118-128` · function · ×1 files · ×1 uses

```ts
export function subscribeToChanges(listener: Listener, { ownDevice = false }: { ownDevice?: boolean } = {}): () => void
```

Subscribe to this user's change feed, to other devices' changes only unless `ownDevice`. Returns an unsubscribe function.

**`switchClaudeAccount`** · `src/frontend/lib/client/api/system.ts:29-31` · function · ×1 files · ×1 uses

```ts
export async function switchClaudeAccount(account: string): Promise<void>
```

Have Pi use another subscription, on every host and in running threads too.

**`switchClaudeAccount`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-switchClaudeAccount)

**`takeBackThreadMessage`** · `src/frontend/lib/client/api/threads.ts:244-247` · function · ×1 files · ×2 uses

```ts
export function takeBackThreadMessage(threadId: ThreadId, messageId: string): Promise<TakenBackMessage>
```

Take a waiting message off the queue and answer its content; 409 once the agent is taking it, 404 once it is gone.

**`takeBackThreadMessage`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-takeBackThreadMessage)

**`taskText`** · `src/frontend/lib/factory-answers/detail-text.ts:108-122` · function · ×1 files · ×1 uses

```ts
export function taskText(task: {
  entries: readonly ShownEntry[];
  role: TaskRole;
  /** Null while the task is unfinished. */
  finalMessage: string | null;
  openQuestion: string | null;
}): string
```

A task's brief, final message and open question, then what was said to and by its agent, oldest first: every message
to it but the request (`→`), its questions and the message that ended each of its turns (`←`), each failed gate and
each rejecting review (`→`).

**`templateSetsResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-templateSetsResource)

**`templateSetsResource`** · `src/frontend/lib/client/state/resources.ts:164` · constant · ×1 files · ×1 uses

```ts
export const templateSetsResource
```

The LaTeX template sets a new file can start from.

**`terminalSessionUrl`** · `src/frontend/lib/client/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-terminalSessionUrl)

**`terminalSessionUrl`** · `src/frontend/lib/client/urls.ts:97-99` · function · ×1 files · ×1 uses

```ts
export function terminalSessionUrl(): string
```

WebSocket for one shell terminal session, see `backend/routes/terminal.py`.

**`themeColors`** · `src/frontend/lib/theme/customTheme.ts:218-230` · function · ×1 files · ×3 uses

```ts
export function themeColors(theme: CustomTheme, mode: ThemeName): ThemeColors
```

The colors `theme` gives one mode.

**`threadOfSession`** · `src/frontend/lib/client/index.ts:29` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-threadOfSession)

**`threadOfSession`** · `src/frontend/lib/client/state/sessionRows.ts:364-368` · function · ×1 files · ×2 uses

```ts
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null>
```

The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is listed
(a factory agent's session, contract legacy-session-transcript).

**`threadUsageResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadUsage.ts`](lib/client/state/threadUsage.ts.md#interface-threadUsageResource)

**`threadUsageResource`** · `src/frontend/lib/client/state/threadUsage.ts:25-27` · function · ×1 files · ×1 uses

```ts
export function threadUsageResource(threadId: string): Resource<ThreadUsage>
```

**`toCss`** · `src/frontend/lib/theme/customTheme.ts:132` · constant · ×1 files · ×13 uses

```ts
export const toCss
```

**`toSplitRows`** · `src/frontend/lib/diff.ts:78-94` · function · ×1 files · ×1 uses

```ts
export function toSplitRows(lines: PatchLine[]): SplitRow[]
```

Pair each run of removed lines with the added run after it, context lines appear on both sides.

**`toggled`** · `src/frontend/lib/utils.ts:73-77` · function · ×1 files · ×2 uses

```ts
export function toggled<T>(set: ReadonlySet<T>, value: T): Set<T>
```

Copy of `set` with `value` removed when present, added otherwise.

**`toolPayload`** · `src/frontend/lib/toolCalls.ts:18-51` · function · ×1 files · ×2 uses

```ts
export function toolPayload(call: ToolCallRecord): ToolPayload
```

The only place a tool name is read. Another citing tool joins the `sources` case.

**`topicTree`** · `src/frontend/lib/client/api/memory.ts:7-9` · function · ×1 files · ×1 uses

```ts
export async function topicTree(path?: string): Promise<TopicNode[]>
```

The topics below `path` with all levels under them, the whole tree without it.

**`topicTree`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/memory.ts`](lib/client/api/memory.ts.md#interface-topicTree)

**`transcribeDictation`** · `src/frontend/lib/client/api/system.ts:110-114` · function · ×1 files · ×2 uses

```ts
export async function transcribeDictation(wav: Blob): Promise<string>
```

Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence.

**`transcribeDictation`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-transcribeDictation)

**`turnKeyOf`** · `src/frontend/lib/findInPage.ts:63-65` · function · ×1 files · ×3 uses

```ts
export function turnKeyOf(hit: Hit): string | undefined
```

The key of the turn `hit` is in, undefined outside of every column.

**`watchFiles`** · `src/frontend/lib/client/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/fileWatch.ts`](lib/client/streams/fileWatch.ts.md#interface-watchFiles)

**`watchFiles`** · `src/frontend/lib/client/streams/fileWatch.ts:177-191` · function · ×1 files · ×1 uses

```ts
export function watchFiles({ files, folders }: WatchTargets): () => void
```

Follow the disk changes of absolute files and folders until the returned function is called.

- One lazy WebSocket per browser tab serves every registration. It opens on the first and closes after the last leaves
- A path held by several registrations is sent once and unwatched only when the last one leaves
- Each change goes to the `onFileChange` listeners, a folder watch reports the changed file inside it
- After a reconnect every watched path is reported once more, since writes during the outage were missed; not on the first open

**`watchPlugin`** · `src/frontend/lib/client/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/pluginLive.ts`](lib/client/streams/pluginLive.ts.md#interface-watchPlugin)

**`watchPlugin`** · `src/frontend/lib/client/streams/pluginLive.ts:20-39` · function · ×1 files · ×1 uses

```ts
export function watchPlugin(slug: string, name: string, onEvent: (event: PluginEvent) => void): () => void
```

Report the plugin's events to `onEvent` until the returned function is called.

**`watchSessionRows`** · `src/frontend/lib/client/index.ts:29` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-watchSessionRows)

**`watchSessionRows`** · `src/frontend/lib/client/state/sessionRows.ts:330-340` · function · ×1 files · ×1 uses

```ts
export function watchSessionRows(): () => void
```

Keep every session row list live while anything watches; returns the stop.

**`watchThreadWorkspace`** · `src/frontend/lib/client/index.ts:33` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](lib/client/state/threadWorkspace.ts.md#interface-watchThreadWorkspace)

**`watchThreadWorkspace`** · `src/frontend/lib/client/state/threadWorkspace.ts:97-111` · function · ×1 files · ×1 uses

```ts
export function watchThreadWorkspace(threadId: string): () => void
```

Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this caller's watch.

**`withoutFileLead`** · `src/frontend/lib/workbenchLead.ts:39-41` · function · ×1 files · ×1 uses

```ts
export function withoutFileLead(text: string): string
```

`text` without the `File:`, `Project:`, `Canvas:`, `Text:` or `Templates:` lines a lead put in front of a first message, so chat titles show the request.

**`withoutToolHeading`** · `src/frontend/lib/domain/fileContent.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function withoutToolHeading(text: string): string
```

A diagram tool's document without its heading, for a view that has no room for it.

**`workbenchLead`** · `src/frontend/lib/workbenchLead.ts:44-49` · function · ×1 files · ×1 uses

```ts
export function workbenchLead(named: string, chat: OpenedWorkbenchChat): string
```

The lead of `chat`: the `named` lines naming the file, then a ready PDF text's `Text:` line, then the LaTeX template sets' `Templates:` line.

**`worktreesKey`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-worktreesKey)

**`worktreesKey`** · `src/frontend/lib/client/state/resources.ts:155` · constant · ×1 files · ×2 uses

```ts
export const worktreesKey
```

The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too.

**`worktreesResource`** · `src/frontend/lib/client/index.ts:28` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-worktreesResource)

**`worktreesResource`** · `src/frontend/lib/client/state/resources.ts:158-161` · constant · ×1 files · ×2 uses

```ts
export const worktreesResource
```

Worktrees of each mount, by `worktreesKey`.

**`writeDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:112-114` · function · ×1 files · ×2 uses

```ts
export function writeDeviceSetting<T>(setting: DeviceSetting<T>, value: T)
```

Set one device setting from outside a component.

**`writeDocument`** · `src/frontend/lib/client/api/documents.ts:72-76` · function · ×1 files · ×1 uses

```ts
export async function writeDocument(slug: string, name: string, content: string, base: string | undefined): Promise<ProjectDocument & { content?: string }>
```

Save the document `name`, over the stored one when it exists.
- With `base`, the text `content` was made from, changes the document got since are merged in and the stored text is
  answered; an `ApiError` of status 409 when they cannot be, nothing is written then

**`writeDocument`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](lib/client/api/documents.ts.md#interface-writeDocument)

**`writeReference`** · `src/frontend/lib/client/api/references.ts:44-50` · function · ×1 files · ×1 uses

```ts
export async function writeReference(path: string, content: string, base: string | undefined): Promise<string>
```

Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`) and tell every open view of it.

- Mount files in place, project documents (`project/<slug>/document/<name>`) and loose notes (`note/<name>`) by name, architecture sources in their workspace, whose shared value is updated
- `base` is the text `content` was made from: changes the source got since are merged in, an `ApiError` of status 409 when
  they cannot be, nothing is written then
- Answers the text the source holds afterwards
- Stored documents are announced (`announceFileChange`), the file watch reports mount files
- Throws for sources that are not text documents (PDFs, images), so a text edit never overwrites them

**`writeReference`** · `src/frontend/lib/client/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/references.ts`](lib/client/api/references.ts.md#interface-writeReference)

**`writtenNoteOf`** · `src/frontend/lib/domain/threads.ts:413-418` · function · ×1 files · ×1 uses

```ts
export function writtenNoteOf(content: unknown): { name: string; title: string; summary: string } | null
```

The zettelkasten note a part's content says was written, null for any other content.

**`zettelkastenFolders`** · `src/frontend/lib/client/api/zettelkasten.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function zettelkastenFolders(signal?: AbortSignal): Promise<string[]>
```

The names of all folders, the empty ones too.

**`zettelkastenFolders`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenFolders)

**`zettelkastenNotes`** · `src/frontend/lib/client/api/zettelkasten.ts:11-13` · function · ×1 files · ×2 uses

```ts
export async function zettelkastenNotes(query: string, signal?: AbortSignal): Promise<ZettelkastenEntry[]>
```

The notes that hold every word of `query`, the last changed first; all of them for an empty one.

**`zettelkastenNotes`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenNotes)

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
