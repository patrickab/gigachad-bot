# `src/frontend/lib`

The web frontend's shared code below its screens: backend access, data types, settings, file and drawing helpers.

Desktop, phone and share pages all build on this code, so that a file path, a pen stroke, a saved setting or a backend error does not need its own handling in each feature. The data layer in `client` is the way to the backend, except that the notebook editor, Neovim and the terminal open their own connections at addresses it gives them; `domain` names most of what it returns and the rules views agree on, and `platform` hides whether the app runs in a browser or in the native app. The files directly in this directory are helpers that several screens need, such as running a chat turn, exporting a canvas as an image or parsing a diff.

What the user typed but did not send is kept by the draft stores of `draftStore.ts`, and `storage.ts` decides where the state of the open window, such as its tabs, is kept: per browser tab in a browser, and across restarts in the native app.

Every page that uses the data layer installs the adapter from `clientSetup.ts` before its first request through it; the root layout's inline scripts (`app/layout.tsx`) show the stored theme and ask the backend for the theme stylesheet before that, finding the backend by the same rules as the adapter, and open the phone UI on a phone that chose it (`settings/phoneStart.ts`). The adapter gives the data layer the backend address and page signals, takes the address chosen in the native app from `platform`, and hands requests and stream messages to `perf` for the performance records. Screens then call, subscribe or follow a live connection through `client`, which types most of its answers with `domain`. It keeps one shared copy of values that several views show, such as the project and document lists, and, while a view subscribes to one, keeps its old value when reading it again fails; other calls, such as loading a saved chat, ask the backend each time. Two flows shared by several screens sit on top: `chatTurn.ts` streams a model's reply into a message, writing a streaming failure into that message instead of throwing unless the caller takes the failure over, and saves a chat behind turns another device stored meanwhile, or refuses when that would change them; `workbenchLead.ts` writes the lines that tell a document chat's agent which file it is about.

## Boundaries

- Pages, features, components, contexts and hooks of the frontend may all import from here, but `client` only through its entry `@/lib/client` (`eslint.config.mjs`)
- Of the app, the data layer in `client` may import only `lib/domain`, `lib/store` and `lib/paths`; lint checks imports written with `@/`, not relative ones (`eslint.config.mjs`)
- `client` must not use React, DOM-only globals or Tauri: platform features reach it through the adapter from `clientSetup.ts` (`eslint.config.mjs`, `client/setup.ts`)
- `repo-map`, `wheelGestures.ts` and `twoFingerGesture.ts` are also loaded by the repo map's own explorer in `packages/memory-store`, so they stay free of React and of path aliases, and nothing the agent factory loads may import them (`wheelGestures.ts`, `twoFingerGesture.ts`, `AGENTS.md`)
- `factory-answers` is written by `scripts/sync-factory-answers.sh` from the same checkout: a copy of what the agent factory package publishes, so that the frontend does not depend on the package, and the tables that check its answers

## Where to change

- Call a new backend route or keep its answer current in every view: `src/frontend/lib/client`, `src/frontend/lib/domain`
- Read a new or changed answer of the agent factory: `src/frontend/lib/client/state/factoryReads.ts`, `src/frontend/lib/domain/factoryAnswers.ts`, `src/frontend/lib/factory-answers`
- Change how the app finds its backend address: `src/frontend/lib/clientSetup.ts`, `src/frontend/lib/platform`
- Change how handwriting looks on screen and in exported images: `src/frontend/lib/canvasExport.ts`, `src/frontend/lib/drawing.ts`
- Open a new file type or change how a file is shown by its kind: `src/frontend/lib/domain/workbench.ts`, `src/frontend/lib/paths.ts`
- Keep what a form or message box holds unsent, or what the window brings back after a reload: `src/frontend/lib/draftStore.ts`, `src/frontend/lib/storage.ts`

## Parent

- [`src/frontend/`](../frontend.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`client/`](lib/client.md)                          | The web frontend's data layer: the shared code through which screens read, change and follow backend data. |
| [`domain/`](lib/domain.md)                          | The web frontend's shared vocabulary: types of what the backend answers, and the display-free rules all views agree on. |
| [`factory-answers/`](lib/factory-answers.md)        | Generated files on the agent factory for the frontend: its actions, answer types, samples, texts and answer checks. |
| [`perf/`](lib/perf.md)                              | Measures what the user waits for in the web app and sends the timings to the backend as performance records. |
| [`platform/`](lib/platform.md)                      | Hides the differences between web browser and the native app (Linux, Windows, Android) from the rest of the frontend. |
| [`repo-map/`](lib/repo-map.md)                      | ? |
| [`settings/`](lib/settings.md)                      | Defines the app's settings and stores them: per user on the server, or per browser on the device. |
| [`theme/`](lib/theme.md)                            | Turns the user's own theme into the app's colors and shows the stored theme before the page is first painted. |
| [`ambientCanvas.ts`](lib/ambientCanvas.ts.md)       | Shares the canvas of the app's animated background with windows that show the same picture |
| [`answerSegments.ts`](lib/answerSegments.ts.md)     | Splits a stored chat answer into the model's reasoning and its answer text, in the order they were written. |
| [`canvasExport.ts`](lib/canvasExport.ts.md)         | Draws a canvas's ink, text and images into a PNG or JPEG image for export and screenshots |
| [`canvasRender.ts`](lib/canvasRender.ts.md)         | Turns a saved canvas document into a JPEG to attach to a chat, and places its images for PDF export and screenshots |
| [`chatTurn.ts`](lib/chatTurn.ts.md)                 | Runs one turn of the plain chat: builds the model's history, streams the reply, and saves without losing others' turns. |
| [`clientSetup.ts`](lib/clientSetup.ts.md)           | Tells the data layer where the backend is and how to get the page's frames and signals in browser or desktop app. |
| [`copyText.ts`](lib/copyText.ts.md)                 | Gives the app's screens the shared way to copy text to the clipboard, which also works over plain http. |
| [`diagramDrawing.ts`](lib/diagramDrawing.ts.md)     | Draws the shapes and connections of a canvas diagram as plain paths and text lines, for the screen and for exports… |
| [`diff.ts`](lib/diff.ts.md)                         | Parses unified patches into numbered lines for every diff view, inline or side by side |
| [`download.ts`](lib/download.ts.md)                 | Saves a generated file such as a PDF or Markdown to the user's device, in browser and desktop app |
| [`draftStore.ts`](lib/draftStore.ts.md)             | Stores for what the user typed or attached but did not send yet, one value per draft key, kept in `localStorage` and… |
| [`drawing.ts`](lib/drawing.ts.md)                   | Freehand ink shared by every canvas: stroke data, outlines, bounds, colours and stored precision |
| [`fileLinks.ts`](lib/fileLinks.ts.md)               | Recognises local file paths in agent answers and turns them into links that open the file |
| [`findInPage.ts`](lib/findInPage.ts.md)             | The search engine of find-in-page: finds text in what the page shows and scrolls or pans to a hit. |
| [`fuzzy.ts`](lib/fuzzy.ts.md)                       | Fuzzy matching and ranking for the file pickers: scores how well a name or path fits typed letters |
| [`hostHandoff.ts`](lib/hostHandoff.ts.md)           | Carries a composer's typed text to another host's app when the user switches hosts. |
| [`models.ts`](lib/models.ts.md)                     | Helpers for model selectors: translate model ids, name models and group the catalog for every model picker. |
| [`palette.ts`](lib/palette.ts.md)                   | Gives code that cannot use CSS, such as canvas drawing and exports, the active theme's colours |
| [`pathTree.ts`](lib/pathTree.ts.md)                 | Turns a flat list of file paths into a folder tree that opens where the paths first branch |
| [`paths.ts`](lib/paths.ts.md)                       | Path helpers for the whole frontend: split, shorten, compare and classify file paths. |
| [`pointer.ts`](lib/pointer.ts.md)                   | Helpers that follow a pointer drag until release, on a drag handle or on the whole window |
| [`readerScroll.ts`](lib/readerScroll.ts.md)         | Lets a view tell scrolling done on the user's behalf from the browser's own layout scrolling. |
| [`retryImport.ts`](lib/retryImport.ts.md)           | Retries loading a lazy code chunk, so a rebuild or deploy does not break a page that is open. |
| [`storage.ts`](lib/storage.ts.md)                   | Safe access to browser storage, and the choice of where a window's state such as its open tabs is kept. |
| [`store.ts`](lib/store.ts.md)                       | Minimal shared store: one value outside React that tells its subscribers when it is replaced |
| [`themeTransition.ts`](lib/themeTransition.ts.md)   | Plays the animated colour change when the theme switches, one switch at a time for the whole page |
| [`toolCalls.ts`](lib/toolCalls.ts.md)               | Reads a chat's tool calls into the data each renderer shows: sources, plots, diagrams, mind maps |
| [`twoFingerGesture.ts`](lib/twoFingerGesture.ts.md) | Two-finger pinch and pan on a surface that pans and zooms. One-finger input underneath is left untouched. Free of React… |
| [`utils.ts`](lib/utils.ts.md)                       | Small helpers used across the interface: class names, keys and focus, error texts, short readouts and base64 data. |
| [`wheelGestures.ts`](lib/wheelGestures.ts.md)       | The wheel of every surface that pans and zooms: a mouse wheel zooms, a trackpad pans. Free of React and of path… |
| [`workbenchLead.ts`](lib/workbenchLead.ts.md)       | Writes the opening lines that tell a document chat's agent which file it is about, and when to add them |

## Imports from

- [`packages/harness-bridge/src/`](../../packages/harness-bridge/src.md)
- [`packages/memory-store/ts/repo_map/notes/`](../../packages/memory-store/ts/repo_map/notes.md)
- [`packages/memory-store/ts/repo_map/visualize/`](../../packages/memory-store/ts/repo_map/visualize.md)
- [`src/c4/`](../c4.md)
- [`src/frontend/hooks/`](hooks.md)
- [`src/frontend/packages/chat-ui/src/`](packages/chat-ui/src.md)

## Imported by

- [`packages/memory-store/apps/repo-map-explorer/page/`](../../packages/memory-store/apps/repo-map-explorer/page.md)
- [`packages/memory-store/ts/repo_map/visualize/`](../../packages/memory-store/ts/repo_map/visualize.md)
- [`packages/memory-store/ts/repo_map/visualize/client/`](../../packages/memory-store/ts/repo_map/visualize/client.md)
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
- [`src/frontend/features/editor/canvas/diagram/`](features/editor/canvas/diagram.md)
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
- [`src/frontend/features/pi/repo-map/`](features/pi/repo-map.md)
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
| [`cn`](lib/utils.ts.md#interface-cn) | function | ×175 | ×453 |  | `src/frontend/lib/utils.ts:7-9` |
| [`errorMessage`](lib/utils.ts.md#interface-errorMessage) | function | ×76 | ×100 | `fallback` unless `cause` is an `Error` with a non-empty message. | `src/frontend/lib/utils.ts:36-38` |
| [`baseName`](lib/paths.ts.md#interface-baseName) | function | ×53 | ×89 |  | `src/frontend/lib/paths.ts:4-7` |
| [`describeError`](lib/utils.ts.md#interface-describeError) | function | ×50 | ×70 |  | `src/frontend/lib/utils.ts:31-33` |
| [`cancelInteraction`](lib/perf/interactions.ts.md#interface-cancelInteraction) | re-export | ×33 | ×58 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:12` |
| [`cancelInteraction`](lib/perf/interactions.ts.md#interface-cancelInteraction) | function | ×33 | ×58 | Drop a running `name` with the steps marked but not painted yet, e.g. of a view closed before its content came. | `src/frontend/lib/perf/interactions.ts:168-170` |
| [`createStore`](lib/store.ts.md#interface-createStore) | function | ×25 | ×35 |  | `src/frontend/lib/store.ts:10-24` |
| [`Point`](lib/domain/edgeBend.ts.md#interface-Point) | interface | ×24 | ×80 |  | `src/frontend/lib/domain/edgeBend.ts:4` |
| [`Point`](lib/domain/edgeBend.ts.md#interface-Point) | re-export | ×23 | ×79 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`interactionPainted`](lib/perf/interactions.ts.md#interface-interactionPainted) | re-export | ×23 | ×40 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:12` |
| [`interactionPainted`](lib/perf/interactions.ts.md#interface-interactionPainted) | function | ×23 | ×40 | Record `step` of a running `name` after the next paint, once; call it from an effect that committed the step's content. | `src/frontend/lib/perf/interactions.ts:118-128` |
| [`Attachment`](lib/domain/types.ts.md#interface-Attachment) | interface | ×22 | ×113 |  | `src/frontend/lib/domain/types.ts:14-33` |
| [`LiveThreadState`](lib/client/state/liveThread.ts.md#interface-LiveThreadState) | re-export | ×21 | ×65 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:24` |
| [`LiveThreadState`](lib/client/state/liveThread.ts.md#interface-LiveThreadState) | interface | ×21 | ×65 |  | `src/frontend/lib/client/state/liveThread.ts:27-42` |
| [`ApiError`](lib/client/http/request.ts.md#interface-ApiError) | class | ×20 | ×32 | A non-2xx answer: its status, and the `code` and `detail` where the backend's refusal names them. | `src/frontend/lib/client/http/request.ts:14-19` |
| [`ApiError`](lib/client/http/request.ts.md#interface-ApiError) | re-export | ×20 | ×32 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/index.ts:9` |
| [`DEVICE_SETTINGS`](lib/settings/deviceSettings.ts.md#interface-DEVICE_SETTINGS) | constant | ×20 | ×32 |  | `src/frontend/lib/settings/deviceSettings.ts:62-102` |
| [`startInteraction`](lib/perf/interactions.ts.md#interface-startInteraction) | re-export | ×20 | ×28 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:12` |
| [`startInteraction`](lib/perf/interactions.ts.md#interface-startInteraction) | function | ×20 | ×28 | Start `name` at the press being handled, else now, in place of a running one; `key` tells two targets apart. | `src/frontend/lib/perf/interactions.ts:95-104` |
| [`callFactory`](lib/client/api/factory.ts.md#interface-callFactory) | function | ×19 | ×26 | Run a factory action and answer its result unchecked as `T`. | `src/frontend/lib/client/api/factory.ts:16-26` |
| [`callFactory`](lib/client/api/factory.ts.md#interface-callFactory) | re-export | ×19 | ×26 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`isModKey`](lib/utils.ts.md#interface-isModKey) | function | ×18 | ×18 | Whether Ctrl or Cmd is held. | `src/frontend/lib/utils.ts:52-54` |
| [`liveThread`](lib/client/state/liveThread.ts.md#interface-liveThread) | re-export | ×17 | ×22 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:24` |
| [`liveThread`](lib/client/state/liveThread.ts.md#interface-liveThread) | function | ×17 | ×22 |  | `src/frontend/lib/client/state/liveThread.ts:89-96` |
| [`CanvasDocument`](lib/domain/canvasDocument.ts.md#interface-CanvasDocument) | interface | ×16 | ×58 |  | `src/frontend/lib/domain/canvasDocument.ts:107-116` |
| [`isInside`](lib/paths.ts.md#interface-isInside) | function | ×16 | ×25 | Whether `path` is `root` or below it. | `src/frontend/lib/paths.ts:79-82` |
| [`dirName`](lib/paths.ts.md#interface-dirName) | function | ×15 | ×22 | Everything before the last slash, "" when there is none. | `src/frontend/lib/paths.ts:10-13` |
| [`SessionRow`](lib/client/state/sessionRows.ts.md#interface-SessionRow) | re-export | ×14 | ×61 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`SessionRow`](lib/client/state/sessionRows.ts.md#interface-SessionRow) | interface | ×14 | ×61 | One row of a session list: a thread. | `src/frontend/lib/client/state/sessionRows.ts:25-33` |
| [`ThreadItem`](lib/domain/threads.ts.md#interface-ThreadItem) | type | ×14 | ×61 | One item of a transcript as every agent view shows it, whatever harness ran the thread. | `src/frontend/lib/domain/threads.ts:185-207` |
| [`ThreadSummary`](lib/domain/threads.ts.md#interface-ThreadSummary) | type | ×14 | ×26 | A thread as lists and headers show it. | `src/frontend/lib/domain/threads.ts:227` |
| [`formatDuration`](lib/domain/factory.ts.md#interface-formatDuration) | function | ×14 | ×29 | `42s`, `12m 34s`, `1h 5m`. | `src/frontend/lib/domain/factory.ts:237-244` |
| [`kindOf`](lib/paths.ts.md#interface-kindOf) | function | ×14 | ×22 | The one rule for what kind of file `path` is, by which every view that opens files chooses. What a text holds:… | `src/frontend/lib/paths.ts:55-65` |
| [`ThreadItem`](lib/domain/threads.ts.md#interface-ThreadItem) | re-export | ×13 | ×59 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`formatCost`](lib/domain/factory.ts.md#interface-formatCost) | function | ×13 | ×21 | `$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two. | `src/frontend/lib/domain/factory.ts:214-216` |
| [`isRecord`](lib/utils.ts.md#interface-isRecord) | function | ×13 | ×37 | Whether `value` is an object, not null or an array; the value type `V` is not checked. | `src/frontend/lib/utils.ts:85-87` |
| [`useUserSetting`](lib/settings/userSettings.ts.md#interface-useUserSetting) | function | ×13 | ×25 |  | `src/frontend/lib/settings/userSettings.ts:227-230` |
| [`FactoryTask`](lib/domain/factory.ts.md#interface-FactoryTask) | type | ×12 | ×36 | A row of `tasks.list`. | `src/frontend/lib/domain/factory.ts:98` |
| [`isEditableTarget`](lib/utils.ts.md#interface-isEditableTarget) | function | ×12 | ×12 |  | `src/frontend/lib/utils.ts:40-44` |
| [`fileViewerRawUrl`](lib/client/urls.ts.md#interface-fileViewerRawUrl) | re-export | ×11 | ×14 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`fileViewerRawUrl`](lib/client/urls.ts.md#interface-fileViewerRawUrl) | function | ×11 | ×14 | Direct URL to a file's raw bytes (images, PDFs), usable as an `&lt;img>`/PDF src; a new `version` makes the browser read a… | `src/frontend/lib/client/urls.ts:48-51` |
| [`shortPath`](lib/paths.ts.md#interface-shortPath) | function | ×11 | ×19 |  | `src/frontend/lib/paths.ts:15-17` |
| [`useDeviceSetting`](lib/settings/deviceSettings.ts.md#interface-useDeviceSetting) | function | ×11 | ×16 | The value and its setter, in sync across components and tabs. | `src/frontend/lib/settings/deviceSettings.ts:119-123` |
| [`FactoryWaveRow`](lib/domain/factory.ts.md#interface-FactoryWaveRow) | type | ×10 | ×24 | A row of part `waveRows` of `waves.list`; the factory always sends the fields its published type leaves optional. | `src/frontend/lib/domain/factory.ts:157` |
| [`ProjectListItem`](lib/domain/projects.ts.md#interface-ProjectListItem) | type | ×10 | ×18 | `file_names` holds the display names the project gives its files, by path. `folder` is its folder on disk:… | `src/frontend/lib/domain/projects.ts:27` |
| [`ThreadWorkspace`](lib/domain/threads.ts.md#interface-ThreadWorkspace) | type | ×10 | ×31 | The factory workspace a thread works in; `follow_up` is what the backend does next by itself. | `src/frontend/lib/domain/threads.ts:264` |
| [`WorkGraph`](lib/factory-answers/generated-answers.ts.md#interface-WorkGraph) | re-export | ×10 | ×16 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkGraph`](lib/factory-answers/generated-answers.ts.md#interface-WorkGraph) | type | ×10 | ×16 |  | `src/frontend/lib/factory-answers/generated-answers.ts:248-250` |
| [`WorkNode`](lib/factory-answers/generated-answers.ts.md#interface-WorkNode) | re-export | ×10 | ×56 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkNode`](lib/factory-answers/generated-answers.ts.md#interface-WorkNode) | type | ×10 | ×56 |  | `src/frontend/lib/factory-answers/generated-answers.ts:222-246` |
| [`isKeyOwnedByTarget`](lib/utils.ts.md#interface-isKeyOwnedByTarget) | function | ×10 | ×11 | True for key events typed into an element that takes every key while focused (`data-owns-keys`): Neovim, a shell, the… | `src/frontend/lib/utils.ts:18-20` |
| [`readStorage`](lib/storage.ts.md#interface-readStorage) | function | ×10 | ×11 |  | `src/frontend/lib/storage.ts:6-12` |
| [`AgentType`](lib/factory-answers/answers.ts.md#interface-AgentType) | type | ×9 | ×21 |  | `src/frontend/lib/factory-answers/answers.ts:786` |
| [`Message`](lib/domain/types.ts.md#interface-Message) | type | ×9 | ×75 |  | `src/frontend/lib/domain/types.ts:120-129` |
| [`ModelRef`](lib/domain/threads.ts.md#interface-ModelRef) | type | ×9 | ×25 | The model a thread runs; `thinking` is null for the harness's own level. | `src/frontend/lib/domain/threads.ts:81` |
| [`StrokeData`](lib/drawing.ts.md#interface-StrokeData) | interface | ×9 | ×25 |  | `src/frontend/lib/drawing.ts:4-14` |
| [`ThreadSummary`](lib/domain/threads.ts.md#interface-ThreadSummary) | re-export | ×9 | ×17 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`copyText`](packages/chat-ui/src/copyText.ts.md#interface-copyText) | re-export | ×9 | ×10 | from src/frontend/packages/chat-ui/src/copyText.ts | `src/frontend/lib/copyText.ts:2` |
| [`isDiskPath`](lib/paths.ts.md#interface-isDiskPath) | constant | ×9 | ×12 | A relative path like `project/notes.md` is a stored key, not a file on disk. | `src/frontend/lib/paths.ts:68` |
| [`loadFileViewerText`](lib/client/api/fileroots.ts.md#interface-loadFileViewerText) | function | ×9 | ×17 |  | `src/frontend/lib/client/api/fileroots.ts:81-84` |
| [`loadFileViewerText`](lib/client/api/fileroots.ts.md#interface-loadFileViewerText) | re-export | ×9 | ×17 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`prefersReducedMotion`](lib/utils.ts.md#interface-prefersReducedMotion) | function | ×9 | ×11 | Whether the system asks for reduced motion, read anew on each call. | `src/frontend/lib/utils.ts:47-49` |
| [`CanvasShape`](lib/domain/canvasDocument.ts.md#interface-CanvasShape) | interface | ×8 | ×33 | A labelled shape of a diagram, part of the export. | `src/frontend/lib/domain/canvasDocument.ts:85-95` |
| [`FACTORY_VIEWS`](lib/client/state/factoryViews.ts.md#interface-FACTORY_VIEWS) | re-export | ×8 | ×14 | from src/frontend/lib/client/state/factoryViews.ts | `src/frontend/lib/client/index.ts:22` |
| [`FACTORY_VIEWS`](lib/client/state/factoryViews.ts.md#interface-FACTORY_VIEWS) | constant | ×8 | ×14 |  | `src/frontend/lib/client/state/factoryViews.ts:40-72` |
| [`ModelRef`](lib/domain/threads.ts.md#interface-ModelRef) | re-export | ×8 | ×23 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ProjectDocument`](lib/domain/projects.ts.md#interface-ProjectDocument) | type | ×8 | ×17 | A project file; `name` is its display name, else its file name. A folder entry (`mime` "inode/directory", a promoted… | `src/frontend/lib/domain/projects.ts:12-15` |
| [`RootDiffFiles`](lib/domain/files.ts.md#interface-RootDiffFiles) | type | ×8 | ×12 | The changed files of a working tree; a file's line counts are null without a text diff. | `src/frontend/lib/domain/files.ts:55` |
| [`TakenBackMessage`](lib/domain/threads.ts.md#interface-TakenBackMessage) | re-export | ×8 | ×11 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`TakenBackMessage`](lib/domain/threads.ts.md#interface-TakenBackMessage) | type | ×8 | ×11 | A waiting message taken off the queue, to change and send again. | `src/frontend/lib/domain/threads.ts:75` |
| [`formatCount`](lib/utils.ts.md#interface-formatCount) | function | ×8 | ×29 | `950`, `11.5k`, `388k`, `1.05M`, `1.23B`: three significant digits at most. | `src/frontend/lib/utils.ts:70-76` |
| [`platform`](lib/platform/index.ts.md#interface-platform) | constant | ×8 | ×19 |  | `src/frontend/lib/platform/index.ts:46` |
| [`relativeIn`](lib/paths.ts.md#interface-relativeIn) | function | ×8 | ×9 | Unchanged when `path` is not below `base`. | `src/frontend/lib/paths.ts:85-88` |
| [`BrainstormRef`](lib/domain/brainstorm.ts.md#interface-BrainstormRef) | type | ×7 | ×7 | The repository and store of a session's brainstorm. | `src/frontend/lib/domain/brainstorm.ts:68` |
| [`EdgeStyle`](lib/domain/edgeRouting.ts.md#interface-EdgeStyle) | type | ×7 | ×9 | How connections are drawn: a preference of the window or canvas hosting the graph. | `src/frontend/lib/domain/edgeRouting.ts:10` |
| [`FileTreeNode`](lib/domain/files.ts.md#interface-FileTreeNode) | type | ×7 | ×20 | A file-root node; a root node's `mount` is the registered mount, its `path` differs when one of its worktrees is shown. | `src/frontend/lib/domain/files.ts:13` |
| [`ModelsResponse`](lib/domain/types.ts.md#interface-ModelsResponse) | type | ×7 | ×16 |  | `src/frontend/lib/domain/types.ts:139` |
| [`Rect`](lib/domain/edgeBend.ts.md#interface-Rect) | interface | ×7 | ×16 |  | `src/frontend/lib/domain/edgeBend.ts:6-9` |
| [`Rect`](lib/domain/edgeBend.ts.md#interface-Rect) | re-export | ×7 | ×16 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`SessionStatus`](lib/client/state/sessionRows.ts.md#interface-SessionStatus) | re-export | ×7 | ×18 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`SessionStatus`](lib/client/state/sessionRows.ts.md#interface-SessionStatus) | interface | ×7 | ×18 | What a row's dot shows. | `src/frontend/lib/client/state/sessionRows.ts:50-67` |
| [`Transcript`](lib/client/state/threadTypes.ts.md#interface-Transcript) | re-export | ×7 | ×10 | from src/frontend/lib/client/state/threadTypes.ts | `src/frontend/lib/client/index.ts:30` |
| [`Transcript`](lib/client/state/threadTypes.ts.md#interface-Transcript) | interface | ×7 | ×10 |  | `src/frontend/lib/client/state/threadTypes.ts:16-23` |
| [`capturePointerDrag`](lib/pointer.ts.md#interface-capturePointerDrag) | function | ×7 | ×10 | Captures the pointer on `handle`, also over embedded pages, and reports its moves until release, cancel or lost… | `src/frontend/lib/pointer.ts:11-41` |
| [`onFileMove`](lib/client/state/fileEvents.ts.md#interface-onFileMove) | re-export | ×7 | ×8 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`onFileMove`](lib/client/state/fileEvents.ts.md#interface-onFileMove) | function | ×7 | ×8 | Call `listener` for every file moved on any device. Returns the unsubscribe. | `src/frontend/lib/client/state/fileEvents.ts:24-33` |
| [`projectDocumentsResource`](lib/client/state/resources.ts.md#interface-projectDocumentsResource) | re-export | ×7 | ×7 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`projectDocumentsResource`](lib/client/state/resources.ts.md#interface-projectDocumentsResource) | constant | ×7 | ×7 | The files each project lists, by project slug, none for a project that no longer exists. | `src/frontend/lib/client/state/resources.ts:105-113` |
| [`refresh`](lib/client/state/resource.ts.md#interface-refresh) | re-export | ×7 | ×7 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`refresh`](lib/client/state/resource.ts.md#interface-refresh) | function | ×7 | ×7 | Invalidate `resource` and wait for the re-read of a held, subscribed value. A failed read keeps the value and rejects… | `src/frontend/lib/client/state/resource.ts:227-231` |
| [`syncCursorReady`](lib/client/streams/changes.ts.md#interface-syncCursorReady) | re-export | ×7 | ×7 | from src/frontend/lib/client/streams/changes.ts | `src/frontend/lib/client/index.ts:12` |
| [`syncCursorReady`](lib/client/streams/changes.ts.md#interface-syncCursorReady) | function | ×7 | ×7 | Resolves once the change feed delivers every later change. Await it before reading state that change events refresh, or… | `src/frontend/lib/client/streams/changes.ts:97-103` |
| [`trimSlash`](lib/paths.ts.md#interface-trimSlash) | function | ×7 | ×14 | Drops trailing slashes, the root `/` stays. | `src/frontend/lib/paths.ts:74-76` |
| [`writeStorage`](lib/storage.ts.md#interface-writeStorage) | function | ×7 | ×8 | Store `value`; false when storage is unavailable or full. | `src/frontend/lib/storage.ts:15-22` |
| [`PATH_COLLATOR`](lib/paths.ts.md#interface-PATH_COLLATOR) | constant | ×6 | ×7 | Natural, case-insensitive order: "file2" before "file10". | `src/frontend/lib/paths.ts:71` |
| [`PatchLine`](lib/diff.ts.md#interface-PatchLine) | interface | ×6 | ×18 |  | `src/frontend/lib/diff.ts:3-8` |
| [`PiRepository`](lib/client/api/pi.ts.md#interface-PiRepository) | type | ×6 | ×22 |  | `src/frontend/lib/client/api/pi.ts:8` |
| [`PiRepository`](lib/client/api/pi.ts.md#interface-PiRepository) | re-export | ×6 | ×22 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`ThreadCommand`](lib/domain/threads.ts.md#interface-ThreadCommand) | type | ×6 | ×17 | A command of the harness or its extensions, such as Pi's `/compact`; `description` is empty when it has none. | `src/frontend/lib/domain/threads.ts:236` |
| [`appPath`](lib/paths.ts.md#interface-appPath) | function | ×6 | ×10 | `path` under the base path the app is served at, for `public/` files and hand-opened URLs, which Next does not prefix. | `src/frontend/lib/paths.ts:30-32` |
| [`factoryRead`](lib/client/state/factoryReads.ts.md#interface-factoryRead) | re-export | ×6 | ×7 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`factoryRead`](lib/client/state/factoryReads.ts.md#interface-factoryRead) | function | ×6 | ×7 | The shared read of a view's declaration: equal action and params give the same one. | `src/frontend/lib/client/state/factoryReads.ts:164-171` |
| [`formatTokens`](lib/domain/factory.ts.md#interface-formatTokens) | function | ×6 | ×14 | `950`, `48.2k`, `3.14M`. | `src/frontend/lib/domain/factory.ts:219-221` |
| [`inkColor`](lib/drawing.ts.md#interface-inkColor) | function | ×6 | ×8 | Display colour of stored ink: the pen's presets follow the theme, so that they stay readable on a dark canvas. | `src/frontend/lib/drawing.ts:37-39` |
| [`isAltOnly`](lib/utils.ts.md#interface-isAltOnly) | function | ×6 | ×7 |  | `src/frontend/lib/utils.ts:56-58` |
| [`isTurnInProgress`](lib/domain/threads.ts.md#interface-isTurnInProgress) | constant | ×6 | ×9 | A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up. | `src/frontend/lib/domain/threads.ts:119` |
| [`parseHistoryFile`](lib/domain/historyFile.ts.md#interface-parseHistoryFile) | function | ×6 | ×10 | A bare filename has no slug. | `src/frontend/lib/domain/historyFile.ts:4-10` |
| [`projectsResource`](lib/client/state/resources.ts.md#interface-projectsResource) | re-export | ×6 | ×9 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`projectsResource`](lib/client/state/resources.ts.md#interface-projectsResource) | constant | ×6 | ×9 |  | `src/frontend/lib/client/state/resources.ts:99` |
| [`showSurface`](lib/perf/view.ts.md#interface-showSurface) | re-export | ×6 | ×6 | from src/frontend/lib/perf/view.ts | `src/frontend/lib/perf/index.ts:14` |
| [`showSurface`](lib/perf/view.ts.md#interface-showSurface) | function | ×6 | ×6 | Note `surface` as shown, with the `count` of what it lists. Returns the release. | `src/frontend/lib/perf/view.ts:20-28` |
| [`threadWorkspaceResource`](lib/client/state/threadWorkspace.ts.md#interface-threadWorkspaceResource) | re-export | ×6 | ×14 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`threadWorkspaceResource`](lib/client/state/threadWorkspace.ts.md#interface-threadWorkspaceResource) | constant | ×6 | ×14 | The workspace and preview of each thread, by its id. A thread without a value is read by itself, held ones share a… | `src/frontend/lib/client/state/threadWorkspace.ts:9-14` |
| [`useDraftValue`](lib/draftStore.ts.md#interface-useDraftValue) | function | ×6 | ×7 | The value of `draftKey` in `store` and the key to write it under; null keeps it in memory until the component unmounts. | `src/frontend/lib/draftStore.ts:120-131` |
| [`workbenchKindOf`](lib/domain/workbench.ts.md#interface-workbenchKindOf) | function | ×6 | ×10 |  | `src/frontend/lib/domain/workbench.ts:10-15` |
| [`writeRootFile`](lib/client/api/fileroots.ts.md#interface-writeRootFile) | function | ×6 | ×6 | Write a mounted file. | `src/frontend/lib/client/api/fileroots.ts:76-79` |
| [`writeRootFile`](lib/client/api/fileroots.ts.md#interface-writeRootFile) | re-export | ×6 | ×6 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`CanvasConnection`](lib/domain/canvasDocument.ts.md#interface-CanvasConnection) | interface | ×5 | ×8 | An arrow that stays attached to the shapes `from` and `to`. | `src/frontend/lib/domain/canvasDocument.ts:98-105` |
| [`ChatListing`](lib/client/api/chat.ts.md#interface-ChatListing) | type | ×5 | ×16 | A chat of the user, project chats included. | `src/frontend/lib/client/api/chat.ts:93` |
| [`ChatListing`](lib/client/api/chat.ts.md#interface-ChatListing) | re-export | ×5 | ×16 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`ChatRequest`](lib/domain/types.ts.md#interface-ChatRequest) | type | ×5 | ×11 | The request of `POST /api/chat`. The server ignores tools it does not offer; no `tools` means a tool-free completion. | `src/frontend/lib/domain/types.ts:135-137` |
| [`ConnectionLine`](lib/domain/diagramGeometry.ts.md#interface-ConnectionLine) | interface | ×5 | ×6 | A drawn connection: its SVG path, where its label sits and where its arrow head points. | `src/frontend/lib/domain/diagramGeometry.ts:16-24` |
| [`ContextBreakdown`](lib/domain/threads.ts.md#interface-ContextBreakdown) | type | ×5 | ×13 | Where the thread's context tokens go; `estimated` parts are not measured. | `src/frontend/lib/domain/threads.ts:57` |
| [`Harness`](lib/domain/threads.ts.md#interface-Harness) | type | ×5 | ×9 | An agent program such as Pi and what it can do; `available` false: it cannot start threads now. | `src/frontend/lib/domain/threads.ts:51` |
| [`OffsetCamera`](lib/domain/viewport.ts.md#interface-OffsetCamera) | interface | ×5 | ×8 | Shows world point `p` at screen point `p * scale + (x, y)`. | `src/frontend/lib/domain/viewport.ts:61` |
| [`OutgoingImage`](lib/domain/threads.ts.md#interface-OutgoingImage) | re-export | ×5 | ×8 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`OutgoingImage`](lib/domain/threads.ts.md#interface-OutgoingImage) | type | ×5 | ×8 | An image the user attaches to a message, its bytes base64-encoded. | `src/frontend/lib/domain/threads.ts:254` |
| [`STATE_LABELS`](lib/repo-map/nodes.ts.md#interface-STATE_LABELS) | constant | ×5 | ×8 |  | `src/frontend/lib/repo-map/nodes.ts:37-42` |
| [`TASK_STATE_LABELS`](lib/domain/factory.ts.md#interface-TASK_STATE_LABELS) | constant | ×5 | ×5 |  | `src/frontend/lib/domain/factory.ts:74-85` |
| [`ZettelkastenEntry`](lib/client/api/zettelkasten.ts.md#interface-ZettelkastenEntry) | type | ×5 | ×11 | A note as the list shows it; `name` identifies it and is what `[[name]]` links to. | `src/frontend/lib/client/api/zettelkasten.ts:6` |
| [`ZettelkastenEntry`](lib/client/api/zettelkasten.ts.md#interface-ZettelkastenEntry) | re-export | ×5 | ×11 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`architectureSlug`](lib/domain/architecturePaths.ts.md#interface-architectureSlug) | constant | ×5 | ×5 |  | `src/frontend/lib/domain/architecturePaths.ts:5` |
| [`architectureSource`](lib/domain/architecturePaths.ts.md#interface-architectureSource) | constant | ×5 | ×5 | `graph/&lt;slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace. | `src/frontend/lib/domain/architecturePaths.ts:7` |
| [`attachReference`](lib/client/api/references.ts.md#interface-attachReference) | function | ×5 | ×5 | Attach any document as a live reference, which is read again on every send. `path` is an absolute path or a stored… | `src/frontend/lib/client/api/references.ts:20-26` |
| [`attachReference`](lib/client/api/references.ts.md#interface-attachReference) | re-export | ×5 | ×5 | from src/frontend/lib/client/api/references.ts | `src/frontend/lib/client/index.ts:10` |
| [`attachmentTraits`](lib/domain/canvasAttachments.ts.md#interface-attachmentTraits) | constant | ×5 | ×5 |  | `src/frontend/lib/domain/canvasAttachments.ts:18-24` |
| [`blobToDataUrl`](lib/utils.ts.md#interface-blobToDataUrl) | function | ×5 | ×5 |  | `src/frontend/lib/utils.ts:98-105` |
| [`browserClientPlatform`](lib/clientSetup.ts.md#interface-browserClientPlatform) | constant | ×5 | ×5 |  | `src/frontend/lib/clientSetup.ts:92-102` |
| [`canvasEndpoint`](lib/client/api/canvases.ts.md#interface-canvasEndpoint) | function | ×5 | ×5 |  | `src/frontend/lib/client/api/canvases.ts:15-17` |
| [`canvasEndpoint`](lib/client/api/canvases.ts.md#interface-canvasEndpoint) | re-export | ×5 | ×5 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:9` |
| [`canvasEntityId`](lib/domain/canvasDocument.ts.md#interface-canvasEntityId) | function | ×5 | ×10 |  | `src/frontend/lib/domain/canvasDocument.ts:188-190` |
| [`compactElapsed`](lib/utils.ts.md#interface-compactElapsed) | function | ×5 | ×6 | `now`, `5m`, `3h`, `2d`. | `src/frontend/lib/utils.ts:61-67` |
| [`configureClient`](lib/client/setup.ts.md#interface-configureClient) | function | ×5 | ×5 |  | `src/frontend/lib/client/setup.ts:31-33` |
| [`fetchBytes`](lib/client/http/bytes.ts.md#interface-fetchBytes) | function | ×5 | ×5 | The bytes behind `url`, absolute (also `blob:` and `data:`) or a backend path from `/api` on. Rejects with `ApiError`… | `src/frontend/lib/client/http/bytes.ts:6-8` |
| [`fetchBytes`](lib/client/http/bytes.ts.md#interface-fetchBytes) | re-export | ×5 | ×5 | from src/frontend/lib/client/http/bytes.ts | `src/frontend/lib/client/index.ts:5` |
| [`fileContentOf`](lib/domain/fileContent.ts.md#interface-fileContentOf) | function | ×5 | ×5 |  | `src/frontend/lib/domain/fileContent.ts:127-136` |
| [`fileLead`](lib/workbenchLead.ts.md#interface-fileLead) | function | ×5 | ×5 |  | `src/frontend/lib/workbenchLead.ts:16-18` |
| [`gatewayModelId`](lib/models.ts.md#interface-gatewayModelId) | function | ×5 | ×5 | The gateway's `&lt;provider>/&lt;id>` of a stored selector: `litellm_proxy/x` -> `x`, `gemini/m` -> `google/m`. | `src/frontend/lib/models.ts:12-18` |
| [`modelRefFor`](lib/domain/threads.ts.md#interface-modelRefFor) | function | ×5 | ×6 | `model` of `harness` at the level nearest to `thinking` (medium when null) it offers, null for a model without… | `src/frontend/lib/domain/threads.ts:307-310` |
| [`selectableHarnesses`](lib/domain/threads.ts.md#interface-selectableHarnesses) | function | ×5 | ×6 | The harnesses a thread may start on or switch to: available, with models, and without a system prompt or tools of their… | `src/frontend/lib/domain/threads.ts:326-328` |
| [`setUserSetting`](lib/settings/userSettings.ts.md#interface-setUserSetting) | function | ×5 | ×5 | Changes one setting: shown at once and stored on the server, back to the server's value when storing fails. | `src/frontend/lib/settings/userSettings.ts:171-184` |
| [`strokePath`](lib/drawing.ts.md#interface-strokePath) | function | ×5 | ×7 |  | `src/frontend/lib/drawing.ts:90-97` |
| [`$`](lib/repo-map/dom.ts.md#interface-$) | function | ×4 | ×37 | Only for elements that are sure to exist: a missing one is not reported. | `src/frontend/lib/repo-map/dom.ts:4-6` |
| [`ArchitectureOperation`](lib/domain/architecture.ts.md#interface-ArchitectureOperation) | type | ×4 | ×6 |  | `src/frontend/lib/domain/architecture.ts:21` |
| [`ArchitectureWorkspace`](lib/domain/architecture.ts.md#interface-ArchitectureWorkspace) | type | ×4 | ×6 | `created`: per operation, the element id or new file path it created. | `src/frontend/lib/domain/architecture.ts:16-19` |
| [`Bounds`](lib/drawing.ts.md#interface-Bounds) | interface | ×4 | ×8 |  | `src/frontend/lib/drawing.ts:111` |
| [`BrainstormGraphNode`](lib/domain/brainstorm.ts.md#interface-BrainstormGraphNode) | type | ×4 | ×23 |  | `src/frontend/lib/domain/brainstorm.ts:52` |
| [`BrainstormItem`](lib/domain/brainstorm.ts.md#interface-BrainstormItem) | type | ×4 | ×7 | An item of record `R`. Record fields are optional: an item written before a field existed lacks it. | `src/frontend/lib/domain/brainstorm.ts:40-43` |
| [`CANVAS_LOOK`](lib/domain/diagramGeometry.ts.md#interface-CANVAS_LOOK) | constant | ×4 | ×8 | Canvases are always hand-drawn, graphs let the user choose. | `src/frontend/lib/domain/diagramGeometry.ts:10` |
| [`CanvasAttachment`](lib/domain/canvasDocument.ts.md#interface-CanvasAttachment) | type | ×4 | ×8 | A live window on a file or nested canvas, not part of the export. | `src/frontend/lib/domain/canvasDocument.ts:58` |
| [`ConnectionState`](lib/client/streams/connection.ts.md#interface-ConnectionState) | re-export | ×4 | ×6 | from src/frontend/lib/client/streams/connection.ts | `src/frontend/lib/client/index.ts:13` |
| [`ConnectionState`](lib/client/streams/connection.ts.md#interface-ConnectionState) | type | ×4 | ×6 |  | `src/frontend/lib/client/streams/connection.ts:6` |
| [`DiffStart`](lib/domain/files.ts.md#interface-DiffStart) | type | ×4 | ×5 | What a branch's diff starts from: its target branch, or the commit its task or workspace started on. | `src/frontend/lib/domain/files.ts:10` |
| [`DiffStatus`](lib/domain/files.ts.md#interface-DiffStatus) | type | ×4 | ×8 |  | `src/frontend/lib/domain/files.ts:49` |
| [`FactoryTimelineEntry`](lib/domain/factory.ts.md#interface-FactoryTimelineEntry) | type | ×4 | ×8 |  | `src/frontend/lib/domain/factory.ts:132` |
| [`FactoryUsage`](lib/domain/factory.ts.md#interface-FactoryUsage) | type | ×4 | ×8 | `input` is uncached input tokens; `cost` is dollars rounded to cents. | `src/frontend/lib/domain/factory.ts:95` |
| [`InteractionName`](lib/perf/interactions.ts.md#interface-InteractionName) | re-export | ×4 | ×4 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:13` |
| [`InteractionName`](lib/perf/interactions.ts.md#interface-InteractionName) | type | ×4 | ×4 |  | `src/frontend/lib/perf/interactions.ts:10-11` |
| [`Json`](lib/domain/threads.ts.md#interface-Json) | re-export | ×4 | ×7 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`Json`](lib/domain/threads.ts.md#interface-Json) | type | ×4 | ×7 |  | `src/frontend/lib/domain/threads.ts:28` |
| [`OpenSecretRequest`](lib/domain/threads.ts.md#interface-OpenSecretRequest) | type | ×4 | ×7 | A secret or passkey an agent asked for, open until the user answers or declines it. For a passkey `name` is the host of… | `src/frontend/lib/domain/threads.ts:295` |
| [`PI_HARNESS`](lib/domain/threads.ts.md#interface-PI_HARNESS) | constant | ×4 | ×7 | The id of Pi as gigachad runs it, loading only what the thread's role lists. | `src/frontend/lib/domain/threads.ts:313` |
| [`PasskeyApprovalAnswer`](lib/domain/threads.ts.md#interface-PasskeyApprovalAnswer) | type | ×4 | ×6 |  | `src/frontend/lib/domain/threads.ts:296` |
| [`ROOT_ID`](lib/repo-map/nodes.ts.md#interface-ROOT_ID) | constant | ×4 | ×6 |  | `src/frontend/lib/repo-map/nodes.ts:6` |
| [`RouteCard`](lib/domain/edgeRouting.ts.md#interface-RouteCard) | interface | ×4 | ×14 |  | `src/frontend/lib/domain/edgeRouting.ts:14-19` |
| [`Store`](lib/store.ts.md#interface-Store) | interface | ×4 | ×4 | `set` replaces the value and calls every subscriber before it returns. | `src/frontend/lib/store.ts:4-8` |
| [`ThreadId`](lib/domain/threads.ts.md#interface-ThreadId) | type | ×4 | ×7 |  | `src/frontend/lib/domain/threads.ts:19` |
| [`ThreadImage`](lib/domain/threads.ts.md#interface-ThreadImage) | re-export | ×4 | ×10 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadImage`](lib/domain/threads.ts.md#interface-ThreadImage) | interface | ×4 | ×10 | An image a transcript item shows, `url` under `/api/threads`. | `src/frontend/lib/domain/threads.ts:122-127` |
| [`Usage`](lib/domain/types.ts.md#interface-Usage) | type | ×4 | ×13 | `Usage` and `Message` are type aliases, not interfaces: only those fit the schema's loose dicts of a saved chat | `src/frontend/lib/domain/types.ts:8-12` |
| [`answerText`](lib/answerSegments.ts.md#interface-answerText) | function | ×4 | ×6 | The answer without its reasoning. While it streams, the beginning of a tag at its end is left out too. | `src/frontend/lib/answerSegments.ts:80-82` |
| [`centre`](lib/domain/edgeBend.ts.md#interface-centre) | constant | ×4 | ×4 |  | `src/frontend/lib/domain/edgeBend.ts:11` |
| [`centre`](lib/domain/edgeBend.ts.md#interface-centre) | re-export | ×4 | ×4 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`configureClient`](lib/client/setup.ts.md#interface-configureClient) | re-export | ×4 | ×4 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:3` |
| [`directoryId`](lib/repo-map/nodes.ts.md#interface-directoryId) | function | ×4 | ×14 |  | `src/frontend/lib/repo-map/nodes.ts:8-10` |
| [`escapeHtml`](lib/repo-map/nodes.ts.md#interface-escapeHtml) | function | ×4 | ×31 | Safe as HTML text and as a quoted attribute value. | `src/frontend/lib/repo-map/nodes.ts:53-55` |
| [`extOf`](lib/paths.ts.md#interface-extOf) | function | ×4 | ×4 | Lowercase extension without the dot, "" for none, also for dotfiles like `.env`. | `src/frontend/lib/paths.ts:42-46` |
| [`fetchThreadBranches`](lib/client/api/threads.ts.md#interface-fetchThreadBranches) | function | ×4 | ×5 | The branches a new thread in `cwd` can start from; null when it gets no workspace of its own. | `src/frontend/lib/client/api/threads.ts:51-53` |
| [`fetchThreadBranches`](lib/client/api/threads.ts.md#interface-fetchThreadBranches) | re-export | ×4 | ×5 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`formatAge`](lib/domain/factory.ts.md#interface-formatAge) | function | ×4 | ×5 | How long ago `at` was, in the largest unit that fits: `5min`, `3h`, `2d` or `4w`; "" for an unreadable time. | `src/frontend/lib/domain/factory.ts:226-234` |
| [`inkPoint`](lib/drawing.ts.md#interface-inkPoint) | function | ×4 | ×4 | A stroke point as stored: x/y rounded to 0.01 units, pressure to 0.001. | `src/frontend/lib/drawing.ts:107-109` |
| [`insertHtml`](lib/repo-map/dom.ts.md#interface-insertHtml) | function | ×4 | ×19 | The one place HTML reaches the DOM: every string in `html` must be escaped, and markdown sanitised, before. | `src/frontend/lib/repo-map/dom.ts:9-12` |
| [`loadChatHistory`](lib/client/api/chat.ts.md#interface-loadChatHistory) | function | ×4 | ×6 |  | `src/frontend/lib/client/api/chat.ts:47-51` |
| [`loadChatHistory`](lib/client/api/chat.ts.md#interface-loadChatHistory) | re-export | ×4 | ×6 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`mediaSource`](lib/client/api/uploads.ts.md#interface-mediaSource) | function | ×4 | ×7 | The source to show an attachment from: the uploaded file while this page has it, else `url`. | `src/frontend/lib/client/api/uploads.ts:56-59` |
| [`mediaSource`](lib/client/api/uploads.ts.md#interface-mediaSource) | re-export | ×4 | ×7 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`modelsResource`](lib/client/state/resources.ts.md#interface-modelsResource) | re-export | ×4 | ×5 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`modelsResource`](lib/client/state/resources.ts.md#interface-modelsResource) | constant | ×4 | ×5 |  | `src/frontend/lib/client/state/resources.ts:48` |
| [`notesResource`](lib/client/state/resources.ts.md#interface-notesResource) | re-export | ×4 | ×5 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`notesResource`](lib/client/state/resources.ts.md#interface-notesResource) | constant | ×4 | ×5 | Canvases and notes outside any project. | `src/frontend/lib/client/state/resources.ts:102` |
| [`onFileRemoval`](lib/client/state/fileEvents.ts.md#interface-onFileRemoval) | re-export | ×4 | ×4 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`onFileRemoval`](lib/client/state/fileEvents.ts.md#interface-onFileRemoval) | function | ×4 | ×4 | Call `listener` with every path (a file or a folder) deleted on any device. Returns the unsubscribe. | `src/frontend/lib/client/state/fileEvents.ts:62-71` |
| [`opensInWorkbench`](lib/domain/workbench.ts.md#interface-opensInWorkbench) | function | ×4 | ×7 | Takes a storage key or disk path and the kinds that can open. Notes (`note/&lt;name>`) stay in the document editor. | `src/frontend/lib/domain/workbench.ts:18-21` |
| [`pointsBounds`](lib/drawing.ts.md#interface-pointsBounds) | function | ×4 | ×6 |  | `src/frontend/lib/drawing.ts:113-122` |
| [`rankByScore`](lib/fuzzy.ts.md#interface-rankByScore) | function | ×4 | ×4 | The `items` `score` matches, best first. | `src/frontend/lib/fuzzy.ts:39-45` |
| [`readFactoryAnswer`](lib/client/state/factoryReads.ts.md#interface-readFactoryAnswer) | re-export | ×4 | ×9 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`readFactoryAnswer`](lib/client/state/factoryReads.ts.md#interface-readFactoryAnswer) | function | ×4 | ×9 | The core's answer; one the parser rejects throws its problem line. | `src/frontend/lib/client/state/factoryReads.ts:51-58` |
| [`rememberLastModel`](lib/settings/userSettings.ts.md#interface-rememberLastModel) | function | ×4 | ×4 |  | `src/frontend/lib/settings/userSettings.ts:186-188` |
| [`rootTreeKey`](lib/client/state/resources.ts.md#interface-rootTreeKey) | re-export | ×4 | ×6 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`rootTreeKey`](lib/client/state/resources.ts.md#interface-rootTreeKey) | constant | ×4 | ×6 | The key of `rootTreeResource`; the same folders in another order are the same key. | `src/frontend/lib/client/state/resources.ts:119-120` |
| [`rootTreeResource`](lib/client/state/resources.ts.md#interface-rootTreeResource) | re-export | ×4 | ×6 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`rootTreeResource`](lib/client/state/resources.ts.md#interface-rootTreeResource) | constant | ×4 | ×6 | The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is… | `src/frontend/lib/client/state/resources.ts:123` |
| [`selectorIdOf`](lib/models.ts.md#interface-selectorIdOf) | function | ×4 | ×4 | The catalog's selector id for the gateway's `&lt;provider>/&lt;id>`, that id itself when no catalog entry names it. | `src/frontend/lib/models.ts:26-29` |
| [`sendToThread`](lib/client/api/threads.ts.md#interface-sendToThread) | function | ×4 | ×6 | Send a message; one with a `messageKey` can be sent again with it, in mode `prompt` only, without arriving twice. | `src/frontend/lib/client/api/threads.ts:150-153` |
| [`sendToThread`](lib/client/api/threads.ts.md#interface-sendToThread) | re-export | ×4 | ×6 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`servedModel`](lib/models.ts.md#interface-servedModel) | function | ×4 | ×5 | `model` if the catalog serves it, else null; unchanged while the catalog is still loading. | `src/frontend/lib/models.ts:93-97` |
| [`splitHighlights`](lib/drawing.ts.md#interface-splitHighlights) | function | ×4 | ×4 |  | `src/frontend/lib/drawing.ts:43-45` |
| [`toggled`](lib/utils.ts.md#interface-toggled) | function | ×4 | ×5 |  | `src/frontend/lib/utils.ts:78-82` |
| [`uploadFile`](lib/client/api/uploads.ts.md#interface-uploadFile) | function | ×4 | ×5 |  | `src/frontend/lib/client/api/uploads.ts:72-78` |
| [`uploadFile`](lib/client/api/uploads.ts.md#interface-uploadFile) | re-export | ×4 | ×5 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`watchCheckouts`](lib/client/streams/fileWatch.ts.md#interface-watchCheckouts) | re-export | ×4 | ×4 | from src/frontend/lib/client/streams/fileWatch.ts | `src/frontend/lib/client/index.ts:15` |
| [`watchCheckouts`](lib/client/streams/fileWatch.ts.md#interface-watchCheckouts) | function | ×4 | ×4 | Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its… | `src/frontend/lib/client/streams/fileWatch.ts:160-175` |
| [`AgentChoice`](lib/domain/threads.ts.md#interface-AgentChoice) | type | ×3 | ×8 | An agent a new thread can start with; `source` may hold values this client does not know. | `src/frontend/lib/domain/threads.ts:93` |
| [`ArchitectureView`](../c4/wire.ts.md#interface-ViewPayload) | re-export | ×3 | ×5 | from src/c4/wire.ts | `src/frontend/lib/domain/architecture.ts:9` |
| [`ArchitectureViewNode`](../c4/wire.ts.md#interface-NodePayload) | re-export | ×3 | ×3 | from src/c4/wire.ts | `src/frontend/lib/domain/architecture.ts:7` |
| [`BrainstormDecision`](lib/domain/brainstorm.ts.md#interface-BrainstormDecision) | type | ×3 | ×12 |  | `src/frontend/lib/domain/brainstorm.ts:46` |
| [`BranchMeta`](lib/domain/histories.ts.md#interface-BranchMeta) | type | ×3 | ×8 | Empty for a chat that cannot be read; `qa_count` is null when its messages are malformed. | `src/frontend/lib/domain/histories.ts:10` |
| [`CanvasDrawing`](lib/domain/canvasDocument.ts.md#interface-CanvasDrawing) | type | ×3 | ×7 | What is drawn on a canvas and gets selected, erased and handed to another canvas together. | `src/frontend/lib/domain/canvasDocument.ts:193` |
| [`CanvasFrame`](lib/domain/canvasDocument.ts.md#interface-CanvasFrame) | interface | ×3 | ×3 | A page or image that is part of the artwork and so of the export. | `src/frontend/lib/domain/canvasDocument.ts:16-23` |
| [`DEFAULT_PEN_COLOR`](lib/drawing.ts.md#interface-DEFAULT_PEN_COLOR) | constant | ×3 | ×3 |  | `src/frontend/lib/drawing.ts:26` |
| [`DiagramColor`](lib/domain/canvasDocument.ts.md#interface-DiagramColor) | type | ×3 | ×9 |  | `src/frontend/lib/domain/canvasDocument.ts:78` |
| [`DiagramLook`](lib/domain/diagramGeometry.ts.md#interface-DiagramLook) | type | ×3 | ×7 | How diagrams are drawn: with hand-traced outlines and handwriting, or exact. | `src/frontend/lib/domain/diagramGeometry.ts:7` |
| [`FALLBACK_ASPECT`](lib/domain/canvasDocument.ts.md#interface-FALLBACK_ASPECT) | constant | ×3 | ×4 | Height / width of an image or PDF until its real aspect is measured. | `src/frontend/lib/domain/canvasDocument.ts:9` |
| [`FactoryAgentRow`](lib/domain/factory.ts.md#interface-FactoryAgentRow) | type | ×3 | ×10 | A row of the agents table; `agent` is null before a launch is recorded. | `src/frontend/lib/domain/factory.ts:150` |
| [`FactoryWaveDetail`](lib/domain/factory.ts.md#interface-FactoryWaveDetail) | interface | ×3 | ×4 | `waves.get` answers `{ wave: FactoryWaveDetail }`. | `src/frontend/lib/domain/factory.ts:166-171` |
| [`FindingRef`](lib/client/api/findings.ts.md#interface-FindingRef) | type | ×3 | ×21 |  | `src/frontend/lib/client/api/findings.ts:8` |
| [`FindingRef`](lib/client/api/findings.ts.md#interface-FindingRef) | re-export | ×3 | ×21 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`FindingsPanel`](lib/client/api/findings.ts.md#interface-FindingsPanel) | type | ×3 | ×11 |  | `src/frontend/lib/client/api/findings.ts:6` |
| [`FindingsPanel`](lib/client/api/findings.ts.md#interface-FindingsPanel) | re-export | ×3 | ×11 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`Login`](lib/client/api/logins.ts.md#interface-Login) | type | ×3 | ×7 |  | `src/frontend/lib/client/api/logins.ts:6` |
| [`Login`](lib/client/api/logins.ts.md#interface-Login) | re-export | ×3 | ×7 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`MapViewRole`](lib/factory-answers/answers.ts.md#interface-MapViewRole) | type | ×3 | ×8 |  | `src/frontend/lib/factory-answers/answers.ts:1671` |
| [`ModelDefaults`](lib/domain/types.ts.md#interface-ModelDefaults) | type | ×3 | ×10 |  | `src/frontend/lib/domain/types.ts:144` |
| [`ModelProvider`](lib/domain/types.ts.md#interface-ModelProvider) | type | ×3 | ×14 |  | `src/frontend/lib/domain/types.ts:146` |
| [`NestedToolCall`](lib/domain/threads.ts.md#interface-NestedToolCall) | interface | ×3 | ×4 | A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept. | `src/frontend/lib/domain/threads.ts:156-164` |
| [`PLOT_UI_PART_TOOL`](lib/domain/threads.ts.md#interface-PLOT_UI_PART_TOOL) | constant | ×3 | ×3 |  | `src/frontend/lib/domain/threads.ts:377` |
| [`PiView`](lib/domain/types.ts.md#interface-PiView) | type | ×3 | ×4 | What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null… | `src/frontend/lib/domain/types.ts:160-163` |
| [`PlotFigure`](lib/domain/types.ts.md#interface-PlotFigure) | interface | ×3 | ×4 | Plotly figure JSON as `fig.to_json()` writes it. | `src/frontend/lib/domain/types.ts:43-47` |
| [`RIGHTWARD_ROUTING`](lib/domain/edgeRouting.ts.md#interface-RIGHTWARD_ROUTING) | constant | ×3 | ×3 | For a left-to-right diagram with narrow gaps between its columns. | `src/frontend/lib/domain/edgeRouting.ts:42` |
| [`Resource`](lib/client/state/resource.ts.md#interface-Resource) | re-export | ×3 | ×11 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`Resource`](lib/client/state/resource.ts.md#interface-Resource) | interface | ×3 | ×11 | One backend value shared by every subscriber. | `src/frontend/lib/client/state/resource.ts:6-22` |
| [`SEVERITIES`](lib/domain/severities.ts.md#interface-SEVERITIES) | constant | ×3 | ×4 | Most severe first. | `src/frontend/lib/domain/severities.ts:4` |
| [`STATE_COLORS`](lib/repo-map/nodes.ts.md#interface-STATE_COLORS) | constant | ×3 | ×3 |  | `src/frontend/lib/repo-map/nodes.ts:30-35` |
| [`STATE_ORDER`](lib/repo-map/nodes.ts.md#interface-STATE_ORDER) | constant | ×3 | ×5 | What needs attention first. | `src/frontend/lib/repo-map/nodes.ts:28` |
| [`Severity`](lib/domain/severities.ts.md#interface-Severity) | type | ×3 | ×3 |  | `src/frontend/lib/domain/severities.ts:6` |
| [`ShortenedOutput`](lib/domain/threads.ts.md#interface-ShortenedOutput) | interface | ×3 | ×3 | Where the whole of a shortened tool output is read (`fetchToolOutput`), and how long it is. | `src/frontend/lib/domain/threads.ts:130-134` |
| [`Subagent`](lib/domain/threads.ts.md#interface-Subagent) | type | ×3 | ×7 | A subagent a thread started; a completed one has a report. | `src/frontend/lib/domain/threads.ts:257` |
| [`Surface`](lib/perf/view.ts.md#interface-Surface) | re-export | ×3 | ×3 | from src/frontend/lib/perf/view.ts | `src/frontend/lib/perf/index.ts:15` |
| [`Surface`](lib/perf/view.ts.md#interface-Surface) | type | ×3 | ×3 |  | `src/frontend/lib/perf/view.ts:6-7` |
| [`TexProject`](lib/domain/latex.ts.md#interface-TexProject) | type | ×3 | ×4 | The LaTeX project a file belongs to. | `src/frontend/lib/domain/latex.ts:19` |
| [`ThreadBranches`](lib/domain/threads.ts.md#interface-ThreadBranches) | type | ×3 | ×4 | The branches a new thread can start from, `current` preselected. | `src/frontend/lib/domain/threads.ts:87` |
| [`ThreadDefaults`](lib/domain/threads.ts.md#interface-ThreadDefaults) | type | ×3 | ×4 | What a new thread starts on without a model pick; `modelPlace` is the place whose settings chose the model. | `src/frontend/lib/domain/threads.ts:84` |
| [`ThreadWorkspaceState`](lib/domain/threads.ts.md#interface-ThreadWorkspaceState) | type | ×3 | ×4 | A thread's factory workspace, null when it has none, and its preview. | `src/frontend/lib/domain/threads.ts:261` |
| [`ToolCallRecord`](lib/domain/types.ts.md#interface-ToolCallRecord) | interface | ×3 | ×7 | A tool call the model made mid-answer. It belongs to that assistant message and is no pair of its own. | `src/frontend/lib/domain/types.ts:108-118` |
| [`TopicNode`](lib/domain/memory.ts.md#interface-TopicNode) | type | ×3 | ×13 | A topic in the tree: `path` is slash-separated from the top (`coding/python`), `descriptor` its one-line description. | `src/frontend/lib/domain/memory.ts:7` |
| [`UserSettings`](lib/settings/userSettings.ts.md#interface-UserSettings) | interface | ×3 | ×4 |  | `src/frontend/lib/settings/userSettings.ts:13-35` |
| [`ViewportSize`](lib/domain/viewport.ts.md#interface-ViewportSize) | interface | ×3 | ×6 |  | `src/frontend/lib/domain/viewport.ts:4-7` |
| [`WorkbenchKind`](lib/domain/workbench.ts.md#interface-WorkbenchKind) | type | ×3 | ×3 |  | `src/frontend/lib/domain/workbench.ts:4` |
| [`WorkspacePreview`](lib/domain/threads.ts.md#interface-WorkspacePreview) | type | ×3 | ×7 | A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the… | `src/frontend/lib/domain/threads.ts:267` |
| [`agentsResource`](lib/client/state/resources.ts.md#interface-agentsResource) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`agentsResource`](lib/client/state/resources.ts.md#interface-agentsResource) | constant | ×3 | ×3 | The agents a new thread can start with, whose files the owner edits outside the app. | `src/frontend/lib/client/state/resources.ts:54` |
| [`buildHistory`](lib/chatTurn.ts.md#interface-buildHistory) | function | ×3 | ×3 | The prior messages as the model reads them: questions as they were sent, answers without their reasoning and failure… | `src/frontend/lib/chatTurn.ts:50-61` |
| [`claudeApiKeysResource`](lib/client/state/resources.ts.md#interface-claudeApiKeysResource) | re-export | ×3 | ×5 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`claudeApiKeysResource`](lib/client/state/resources.ts.md#interface-claudeApiKeysResource) | constant | ×3 | ×5 | The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only. | `src/frontend/lib/client/state/resources.ts:89` |
| [`codemodeScriptOf`](lib/domain/threads.ts.md#interface-codemodeScriptOf) | function | ×3 | ×3 | The script of a codemode call; null for any other call or arguments without a script. | `src/frontend/lib/domain/threads.ts:506-509` |
| [`compactStateLabel`](lib/domain/factory.ts.md#interface-compactStateLabel) | function | ×3 | ×4 | A task state's words in lower case for compact views; text that names no task state stays as it is. | `src/frontend/lib/domain/factory.ts:90-92` |
| [`contentBounds`](lib/domain/canvasBounds.ts.md#interface-contentBounds) | function | ×3 | ×3 | Null for an empty canvas. `ink` takes bounds of its strokes that are already known. | `src/frontend/lib/domain/canvasBounds.ts:40-50` |
| [`createDocument`](lib/client/api/documents.ts.md#interface-createDocument) | function | ×3 | ×3 | Store the new document `name`, rejected with 409 when the name is taken. | `src/frontend/lib/client/api/documents.ts:59-61` |
| [`createDocument`](lib/client/api/documents.ts.md#interface-createDocument) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:9` |
| [`createDraftStore`](lib/draftStore.ts.md#interface-createDraftStore) | function | ×3 | ×3 | A store under `format.storagePrefix`; a value `localStorage` refuses stays in this tab's memory. | `src/frontend/lib/draftStore.ts:32-96` |
| [`displayName`](lib/models.ts.md#interface-displayName) | function | ×3 | ×5 | A selector without its provider prefix; a Pi model keeps its Pi provider (`anthropic/claude-opus-5`). | `src/frontend/lib/models.ts:42-46` |
| [`dropSentDraft`](lib/draftStore.ts.md#interface-dropSentDraft) | function | ×3 | ×4 | Empty the draft of `key` once `sent` went out, unless it was changed meanwhile. | `src/frontend/lib/draftStore.ts:115-117` |
| [`emptyCanvasDoc`](lib/domain/canvasDocument.ts.md#interface-emptyCanvasDoc) | function | ×3 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:184-186` |
| [`fuzzyPathScore`](lib/fuzzy.ts.md#interface-fuzzyPathScore) | function | ×3 | ×3 | Score of `path` for `query`: a match in `name`, its last segment by default, outranks the same match spread over the… | `src/frontend/lib/fuzzy.ts:32-36` |
| [`interruptThread`](lib/client/api/threads.ts.md#interface-interruptThread) | function | ×3 | ×3 | Stop the running turn; the answer alone still holds the messages that waited. A host with an older backend answers… | `src/frontend/lib/client/api/threads.ts:164-166` |
| [`interruptThread`](lib/client/api/threads.ts.md#interface-interruptThread) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`isArchitecturePath`](lib/domain/architecturePaths.ts.md#interface-isArchitecturePath) | constant | ×3 | ×4 |  | `src/frontend/lib/domain/architecturePaths.ts:4` |
| [`isFolderNode`](lib/domain/files.ts.md#interface-isFolderNode) | constant | ×3 | ×8 | Whether a tree node can hold others; a folder that was not listed yet has no `children`. | `src/frontend/lib/domain/files.ts:23` |
| [`markThreadRead`](lib/client/state/sessionRows.ts.md#interface-markThreadRead) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`markThreadRead`](lib/client/state/sessionRows.ts.md#interface-markThreadRead) | function | ×3 | ×3 | Record that the user reads `threadId` now, e.g. while it is in view; shown at once and on all their devices. | `src/frontend/lib/client/state/sessionRows.ts:246-258` |
| [`modelGroups`](lib/models.ts.md#interface-modelGroups) | function | ×3 | ×4 | The served models, one group per provider (Pi's split by Pi provider) in the saved tab order, sorted by display name,… | `src/frontend/lib/models.ts:69-78` |
| [`mountOf`](lib/domain/files.ts.md#interface-mountOf) | constant | ×3 | ×7 |  | `src/frontend/lib/domain/files.ts:15` |
| [`pairMessages`](lib/domain/pairs.ts.md#interface-pairMessages) | function | ×3 | ×4 | A missing assistant reply is padded with an empty one. | `src/frontend/lib/domain/pairs.ts:15-22` |
| [`parseCanvasDoc`](lib/domain/canvasDocument.ts.md#interface-parseCanvasDoc) | function | ×3 | ×3 | Reads a saved canvas, adding missing stroke ids and note sizes; blank text is a new, empty one. Throws for anything… | `src/frontend/lib/domain/canvasDocument.ts:291-301` |
| [`pinSessionRow`](lib/client/state/sessionRows.ts.md#interface-pinSessionRow) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`pinSessionRow`](lib/client/state/sessionRows.ts.md#interface-pinSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:263-278` |
| [`promptsResource`](lib/client/state/resources.ts.md#interface-promptsResource) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`promptsResource`](lib/client/state/resources.ts.md#interface-promptsResource) | constant | ×3 | ×3 | Resolved system prompt per prompt slug. | `src/frontend/lib/client/state/resources.ts:57` |
| [`readDeviceSetting`](lib/settings/deviceSettings.ts.md#interface-readDeviceSetting) | function | ×3 | ×5 | The value now, for event handlers whose rendered value may be stale. | `src/frontend/lib/settings/deviceSettings.ts:110-112` |
| [`readOneAtATime`](lib/domain/readOneAtATime.ts.md#interface-readOneAtATime) | function | ×3 | ×3 | `read` one at a time: a call's answer is from a read begun after it, so what changed meanwhile is in it. | `src/frontend/lib/domain/readOneAtATime.ts:4-19` |
| [`readSessionState`](lib/storage.ts.md#interface-readSessionState) | function | ×3 | ×3 | What this window last stored under `name` with `writeSessionState`, also after a reload and, in the desktop app, a… | `src/frontend/lib/storage.ts:51-57` |
| [`readToken`](lib/palette.ts.md#interface-readToken) | function | ×3 | ×6 | The role's color in the active theme; a neutral one where no stylesheet applies. | `src/frontend/lib/palette.ts:26-34` |
| [`resourceFamily`](lib/client/state/resource.ts.md#interface-resourceFamily) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`resourceFamily`](lib/client/state/resource.ts.md#interface-resourceFamily) | function | ×3 | ×3 | Share `read`'s result per key, e.g. the reasoning levels of each model. | `src/frontend/lib/client/state/resource.ts:210-224` |
| [`rewriteImages`](lib/client/urls.ts.md#interface-rewriteImages) | re-export | ×3 | ×3 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`rewriteImages`](lib/client/urls.ts.md#interface-rewriteImages) | function | ×3 | ×3 | Point MinerU's relative `images/&lt;name>` markdown refs at the per-user library cache, keyed by the PDF's stem. | `src/frontend/lib/client/urls.ts:38-41` |
| [`runThreadCommand`](lib/client/api/threads.ts.md#interface-runThreadCommand) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/threads.ts:202-204` |
| [`runThreadCommand`](lib/client/api/threads.ts.md#interface-runThreadCommand) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveBlob`](lib/download.ts.md#interface-saveBlob) | function | ×3 | ×3 |  | `src/frontend/lib/download.ts:5-14` |
| [`setStreaming`](lib/perf/index.ts.md#interface-setStreaming) | function | ×3 | ×6 | Note whether an answer streams in the view in front. | `src/frontend/lib/perf/index.ts:29-32` |
| [`shapeAt`](lib/domain/diagramGeometry.ts.md#interface-shapeAt) | function | ×3 | ×4 | The topmost shape under a point, `margin` around it included; a see-through one yields to a smaller shape it surrounds. | `src/frontend/lib/domain/diagramGeometry.ts:122-131` |
| [`shapeOutline`](lib/diagramDrawing.ts.md#interface-shapeOutline) | function | ×3 | ×3 |  | `src/frontend/lib/diagramDrawing.ts:111-113` |
| [`streamChatReply`](lib/chatTurn.ts.md#interface-streamChatReply) | function | ×3 | ×3 | Stream the reply to `request` into `answer`. Resolves to whether the backend completed it. A reply that failed or was… | `src/frontend/lib/chatTurn.ts:113-173` |
| [`subagentThreadsResource`](lib/client/state/threadWorkspace.ts.md#interface-subagentThreadsResource) | re-export | ×3 | ×4 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`subagentThreadsResource`](lib/client/state/threadWorkspace.ts.md#interface-subagentThreadsResource) | constant | ×3 | ×4 | The ids of the threads whose subagents still work. | `src/frontend/lib/client/state/threadWorkspace.ts:79-82` |
| [`subscribeFactoryReads`](lib/client/state/factoryReads.ts.md#interface-subscribeFactoryReads) | re-export | ×3 | ×4 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`subscribeFactoryReads`](lib/client/state/factoryReads.ts.md#interface-subscribeFactoryReads) | function | ×3 | ×4 | Run `listener` when the value or failure of any factory read changed. | `src/frontend/lib/client/state/factoryReads.ts:185-188` |
| [`textDrafts`](lib/draftStore.ts.md#interface-textDrafts) | constant | ×3 | ×25 | The unsent texts of the desktop, by draft key. | `src/frontend/lib/draftStore.ts:109` |
| [`trackPointer`](lib/pointer.ts.md#interface-trackPointer) | function | ×3 | ×3 | Follows the pointer until it lifts or is cancelled, then runs `end`. The returned function ends it early, as a cancel. | `src/frontend/lib/pointer.ts:44-60` |
| [`useUserSettingsReady`](lib/settings/userSettings.ts.md#interface-useUserSettingsReady) | function | ×3 | ×3 | False only on a browser's first visit, until the server answers. | `src/frontend/lib/settings/userSettings.ts:233-235` |
| [`watchDocumentLists`](lib/client/state/resources.ts.md#interface-watchDocumentLists) | re-export | ×3 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`watchDocumentLists`](lib/client/state/resources.ts.md#interface-watchDocumentLists) | function | ×3 | ×3 | Keep the projects, the document lists, the file mounts, the chat histories, the models and the prompts current with… | `src/frontend/lib/client/state/resources.ts:229-301` |
| [`waveStageLabel`](lib/domain/factory.ts.md#interface-waveStageLabel) | function | ×3 | ×3 | A wave's stage in words: "interrupted" replaces it, a blocked wave's reason follows it. | `src/frontend/lib/domain/factory.ts:197-200` |
| [`withoutDrawn`](lib/domain/canvasDocument.ts.md#interface-withoutDrawn) | function | ×3 | ×4 | Removes the drawn entities in `ids`; a shape takes its connections with it. | `src/frontend/lib/domain/canvasDocument.ts:214-221` |
| [`writeBinaryDocument`](lib/client/api/documents.ts.md#interface-writeBinaryDocument) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/documents.ts:74-77` |
| [`writeBinaryDocument`](lib/client/api/documents.ts.md#interface-writeBinaryDocument) | re-export | ×3 | ×3 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:9` |
| [`writeSessionState`](lib/storage.ts.md#interface-writeSessionState) | function | ×3 | ×3 | Keep `value` for `readSessionState`; with storage unavailable or full it is not kept. | `src/frontend/lib/storage.ts:60-66` |
| [`zoomOffsetCamera`](lib/domain/viewport.ts.md#interface-zoomOffsetCamera) | function | ×3 | ×3 | Zooms to `scale`, bringing the world point shown at `from` to `to`. | `src/frontend/lib/domain/viewport.ts:64-67` |
| [`A4_ASPECT`](lib/domain/canvasDocument.ts.md#interface-A4_ASPECT) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:7` |
| [`A4_WIDTH`](lib/domain/canvasDocument.ts.md#interface-A4_WIDTH) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:6` |
| [`AgentIssue`](lib/domain/threads.ts.md#interface-AgentIssue) | type | ×2 | ×2 | Why an agent does not work as described; `text` is ready to show. It never blocks a start. | `src/frontend/lib/domain/threads.ts:90` |
| [`ApiCredit`](lib/client/api/system.ts.md#interface-ApiCredit) | type | ×2 | ×5 |  | `src/frontend/lib/client/api/system.ts:37` |
| [`ApiCredit`](lib/client/api/system.ts.md#interface-ApiCredit) | re-export | ×2 | ×5 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`ArchitectureElement`](../c4/wire.ts.md#interface-ElementPayload) | re-export | ×2 | ×3 | from src/c4/wire.ts | `src/frontend/lib/domain/architecture.ts:6` |
| [`AttachmentPatch`](lib/domain/canvasDocument.ts.md#interface-AttachmentPatch) | type | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:61` |
| [`Brainstorm`](lib/domain/brainstorm.ts.md#interface-Brainstorm) | type | ×2 | ×9 | The `brainstorm.get` answer, also part of `waves.list`. | `src/frontend/lib/domain/brainstorm.ts:55-59` |
| [`BrainstormFields`](lib/domain/brainstorm.ts.md#interface-BrainstormFields) | interface | ×2 | ×3 | The fields per record the frontend reads. `from` holds the ids of parent items; only links between specifications order… | `src/frontend/lib/domain/brainstorm.ts:21-38` |
| [`BrainstormPoint`](lib/domain/brainstorm.ts.md#interface-BrainstormPoint) | type | ×2 | ×11 |  | `src/frontend/lib/domain/brainstorm.ts:49` |
| [`BrainstormRecordName`](lib/factory-answers/answers.ts.md#interface-BrainstormRecordName) | type | ×2 | ×7 |  | `src/frontend/lib/factory-answers/answers.ts:713` |
| [`BrainstormSettledPlan`](lib/factory-answers/answers.ts.md#interface-BrainstormSettledPlan) | type | ×2 | ×3 | An ended plan as its closed row shows it. | `src/frontend/lib/factory-answers/answers.ts:1399-1410` |
| [`BrainstormSpecification`](lib/domain/brainstorm.ts.md#interface-BrainstormSpecification) | type | ×2 | ×3 |  | `src/frontend/lib/domain/brainstorm.ts:48` |
| [`BranchChanges`](lib/domain/files.ts.md#interface-BranchChanges) | type | ×2 | ×4 | A branch's changes against its `DiffStart`. | `src/frontend/lib/domain/files.ts:52` |
| [`BrowserPage`](lib/client/streams/threadBrowser.ts.md#interface-BrowserPage) | re-export | ×2 | ×3 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserPage`](lib/client/streams/threadBrowser.ts.md#interface-BrowserPage) | interface | ×2 | ×3 | A page the agent has open in its browser; the stream shows the active one. | `src/frontend/lib/client/streams/threadBrowser.ts:32-37` |
| [`BrowserStatus`](lib/client/streams/threadBrowser.ts.md#interface-BrowserStatus) | re-export | ×2 | ×4 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserStatus`](lib/client/streams/threadBrowser.ts.md#interface-BrowserStatus) | interface | ×2 | ×4 | Whether a browser runs and who controls it. | `src/frontend/lib/client/streams/threadBrowser.ts:11-21` |
| [`CANVAS_COLLECTIONS`](lib/domain/canvasDocument.ts.md#interface-CANVAS_COLLECTIONS) | constant | ×2 | ×2 | The document's entity arrays, in the order mutations are derived in. | `src/frontend/lib/domain/canvasDocument.ts:121` |
| [`CODING_AGENT_NAME`](lib/domain/threads.ts.md#interface-CODING_AGENT_NAME) | constant | ×2 | ×4 | The name clients show where no agent was chosen. | `src/frontend/lib/domain/threads.ts:102` |
| [`COMMIT_TITLE_RE`](lib/factory-answers/answers.ts.md#interface-COMMIT_TITLE_RE) | constant | ×2 | ×2 | A conventional commit subject: the form the title of a task or wave must have. | `src/frontend/lib/factory-answers/answers.ts:718` |
| [`CanvasEndpoint`](lib/client/api/canvases.ts.md#interface-CanvasEndpoint) | type | ×2 | ×5 | The encoded API path of one canvas, as its owner or a share link reaches it. | `src/frontend/lib/client/api/canvases.ts:13` |
| [`CanvasEndpoint`](lib/client/api/canvases.ts.md#interface-CanvasEndpoint) | re-export | ×2 | ×5 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:9` |
| [`CanvasText`](lib/domain/canvasDocument.ts.md#interface-CanvasText) | interface | ×2 | ×3 | A note in a resizable box, part of the export. | `src/frontend/lib/domain/canvasDocument.ts:64-73` |
| [`Capability`](lib/domain/threads.ts.md#interface-Capability) | type | ×2 | ×4 |  | `src/frontend/lib/domain/threads.ts:29` |
| [`ChatBase`](lib/chatTurn.ts.md#interface-ChatBase) | interface | ×2 | ×6 | The chat as this client last read or saved it. | `src/frontend/lib/chatTurn.ts:176` |
| [`ChatContinuedElsewhere`](lib/chatTurn.ts.md#interface-ChatContinuedElsewhere) | class | ×2 | ×2 | The stored chat was continued elsewhere and `messages` changes what was there: nothing was written. | `src/frontend/lib/chatTurn.ts:181-186` |
| [`ConfigForm`](lib/factory-answers/answers.ts.md#interface-ConfigForm) | re-export | ×2 | ×5 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:62` |
| [`ConfigForm`](lib/factory-answers/answers.ts.md#interface-ConfigForm) | interface | ×2 | ×5 |  | `src/frontend/lib/factory-answers/answers.ts:1716-1734` |
| [`DIAGRAM_COLORS`](lib/domain/canvasDocument.ts.md#interface-DIAGRAM_COLORS) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:77` |
| [`DialogRequest`](lib/domain/threads.ts.md#interface-DialogRequest) | type | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:44` |
| [`EdgeAttachment`](lib/domain/edgeRouting.ts.md#interface-EdgeAttachment) | interface | ×2 | ×4 |  | `src/frontend/lib/domain/edgeRouting.ts:213-216` |
| [`EditableRecordKind`](lib/domain/brainstorm.ts.md#interface-EditableRecordKind) | type | ×2 | ×4 | The records a card edits; plan notes are only shown. | `src/frontend/lib/domain/brainstorm.ts:12` |
| [`FactoryInsights`](lib/domain/factoryAnswers.ts.md#interface-FactoryInsights) | type | ×2 | ×6 |  | `src/frontend/lib/domain/factoryAnswers.ts:10` |
| [`FactoryNotice`](lib/domain/factoryNotices.ts.md#interface-FactoryNotice) | interface | ×2 | ×6 |  | `src/frontend/lib/domain/factoryNotices.ts:12-23` |
| [`FactoryRoundTrigger`](lib/domain/factory.ts.md#interface-FactoryRoundTrigger) | type | ×2 | ×2 | What opened a round. | `src/frontend/lib/domain/factory.ts:129` |
| [`FactoryScout`](lib/domain/factory.ts.md#interface-FactoryScout) | type | ×2 | ×2 |  | `src/frontend/lib/domain/factory.ts:151` |
| [`FactoryShownState`](lib/domain/factory.ts.md#interface-FactoryShownState) | type | ×2 | ×8 | A task's state as shown: `starting` while the factory has none yet. | `src/frontend/lib/domain/factory.ts:72` |
| [`FactoryTaskDetail`](lib/domain/factory.ts.md#interface-FactoryTaskDetail) | type | ×2 | ×3 |  | `src/frontend/lib/domain/factory.ts:99` |
| [`FactoryTimelineData`](lib/domain/factory.ts.md#interface-FactoryTimelineData) | type | ×2 | ×5 |  | `src/frontend/lib/domain/factory.ts:130` |
| [`FactoryTopic`](lib/client/streams/factoryChanges.ts.md#interface-FactoryTopic) | re-export | ×2 | ×3 | from src/frontend/lib/client/streams/factoryChanges.ts | `src/frontend/lib/client/index.ts:14` |
| [`FactoryTopic`](lib/client/streams/factoryChanges.ts.md#interface-FactoryTopic) | type | ×2 | ×3 | What a notice says changed; a wave goes by the first 8 characters of its id, a task and a session by the whole id. | `src/frontend/lib/client/streams/factoryChanges.ts:12-20` |
| [`FactoryWave`](lib/domain/factory.ts.md#interface-FactoryWave) | type | ×2 | ×2 | Tasks on one branch, reviewed and merged as a whole. | `src/frontend/lib/domain/factory.ts:147` |
| [`FactoryWaveListParts`](lib/domain/factory.ts.md#interface-FactoryWaveListParts) | type | ×2 | ×5 | `waves.list` read with `parts`: only the parts asked for are there. | `src/frontend/lib/domain/factory.ts:159-161` |
| [`FileState`](../../packages/memory-store/ts/repo_map/notes/types.ts.md#interface-FileState) | re-export | ×2 | ×3 | from packages/memory-store/ts/repo_map/notes/types.ts | `src/frontend/lib/domain/repoMap.ts:2` |
| [`FindingHead`](lib/client/api/findings.ts.md#interface-FindingHead) | type | ×2 | ×16 |  | `src/frontend/lib/client/api/findings.ts:9` |
| [`FindingHead`](lib/client/api/findings.ts.md#interface-FindingHead) | re-export | ×2 | ×16 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`FormChange`](lib/factory-answers/answers.ts.md#interface-FormChange) | re-export | ×2 | ×2 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:62` |
| [`FormChange`](lib/factory-answers/answers.ts.md#interface-FormChange) | interface | ×2 | ×2 | One changed value: `yaml` is a section's text, `value` any other; neither or null takes the key out of the file. | `src/frontend/lib/factory-answers/answers.ts:1710-1714` |
| [`GraphCommit`](lib/factory-answers/answers.ts.md#interface-GraphCommit) | type | ×2 | ×3 | A merged task's commit: git's short hash and its subject line. | `src/frontend/lib/factory-answers/answers.ts:768` |
| [`HIGHLIGHT_OPACITY`](lib/drawing.ts.md#interface-HIGHLIGHT_OPACITY) | constant | ×2 | ×2 |  | `src/frontend/lib/drawing.ts:41` |
| [`Harness`](lib/domain/threads.ts.md#interface-Harness) | re-export | ×2 | ×4 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`HostChoice`](lib/client/api/system.ts.md#interface-HostChoice) | type | ×2 | ×3 |  | `src/frontend/lib/client/api/system.ts:115` |
| [`HostChoice`](lib/client/api/system.ts.md#interface-HostChoice) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`INHERITED_MODEL`](lib/domain/threads.ts.md#interface-INHERITED_MODEL) | constant | ×2 | ×2 | The model id a harness lists for its own pick, which names no model. | `src/frontend/lib/domain/threads.ts:316` |
| [`KernelSpecInfo`](lib/domain/jupyter.ts.md#interface-KernelSpecInfo) | type | ×2 | ×2 | A kernel environment offered for a notebook; `needs_ipykernel`: starting a kernel in it installs ipykernel first. | `src/frontend/lib/domain/jupyter.ts:7` |
| [`KernelSpecs`](lib/domain/jupyter.ts.md#interface-KernelSpecs) | type | ×2 | ×5 | `default`: the spec a notebook opens with when it names none. | `src/frontend/lib/domain/jupyter.ts:10` |
| [`LatexIssue`](lib/domain/latex.ts.md#interface-LatexIssue) | type | ×2 | ×2 | A TeX error: `file` (absolute) and `line` are null when the log names none. | `src/frontend/lib/domain/latex.ts:8` |
| [`LoginMethod`](lib/client/api/logins.ts.md#interface-LoginMethod) | type | ×2 | ×4 |  | `src/frontend/lib/client/api/logins.ts:7` |
| [`LoginMethod`](lib/client/api/logins.ts.md#interface-LoginMethod) | re-export | ×2 | ×4 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`MAIN_OPENED_EVENT`](lib/findInPage.ts.md#interface-MAIN_OPENED_EVENT) | constant | ×2 | ×2 | Sent on the window once the user opened something in a tab. | `src/frontend/lib/findInPage.ts:16` |
| [`MIN_SHAPE_HEIGHT`](lib/domain/canvasDocument.ts.md#interface-MIN_SHAPE_HEIGHT) | constant | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:82` |
| [`MIN_SHAPE_WIDTH`](lib/domain/canvasDocument.ts.md#interface-MIN_SHAPE_WIDTH) | constant | ×2 | ×3 | Resizing makes a shape no smaller. | `src/frontend/lib/domain/canvasDocument.ts:81` |
| [`MachineStatus`](lib/client/api/system.ts.md#interface-MachineStatus) | type | ×2 | ×4 |  | `src/frontend/lib/client/api/system.ts:114` |
| [`MachineStatus`](lib/client/api/system.ts.md#interface-MachineStatus) | re-export | ×2 | ×4 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`MapAgentView`](lib/factory-answers/answers.ts.md#interface-MapAgentView) | interface | ×2 | ×3 | `note` only when the map cannot be read: then `parts` is empty. | `src/frontend/lib/factory-answers/answers.ts:1677-1685` |
| [`MapGraph`](../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-MapGraph) | re-export | ×2 | ×4 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/domain/repoMap.ts:2` |
| [`MapViewPart`](lib/factory-answers/answers.ts.md#interface-MapViewPart) | type | ×2 | ×5 | One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always… | `src/frontend/lib/factory-answers/answers.ts:1675` |
| [`NOTICE_REST_MS`](lib/client/streams/pacedRuns.ts.md#interface-NOTICE_REST_MS) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/pacedRuns.ts | `src/frontend/lib/client/index.ts:16` |
| [`NOTICE_REST_MS`](lib/client/streams/pacedRuns.ts.md#interface-NOTICE_REST_MS) | constant | ×2 | ×2 | The rest between two reads of factory state: each takes seconds and starts a process on the host. | `src/frontend/lib/client/streams/pacedRuns.ts:4` |
| [`NestedCallState`](lib/domain/threads.ts.md#interface-NestedCallState) | type | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:511` |
| [`NestedCanvasAttachment`](lib/domain/canvasDocument.ts.md#interface-NestedCanvasAttachment) | type | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:40-44` |
| [`NodePage`](../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-NodePage) | re-export | ×2 | ×5 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/domain/repoMap.ts:2` |
| [`OWN_WHEEL_ATTRIBUTE`](lib/wheelGestures.ts.md#interface-OWN_WHEEL_ATTRIBUTE) | constant | ×2 | ×2 | Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the zoom of a desktop app alone. | `src/frontend/lib/wheelGestures.ts:5` |
| [`PDF_WORKER_URL`](lib/paths.ts.md#interface-PDF_WORKER_URL) | constant | ×2 | ×2 | pdf.js's worker, which next.config.mjs copies into public/. | `src/frontend/lib/paths.ts:35` |
| [`PHONE_DRAFT_PREFIX`](lib/draftStore.ts.md#interface-PHONE_DRAFT_PREFIX) | constant | ×2 | ×3 | The phone's composers keep their unsent texts under this prefix. | `src/frontend/lib/draftStore.ts:112` |
| [`PREVIEW_UI_PART_TOOL`](lib/domain/threads.ts.md#interface-PREVIEW_UI_PART_TOOL) | constant | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:376` |
| [`Pair`](lib/domain/pairs.ts.md#interface-Pair) | interface | ×2 | ×5 | One question and its answer. Messages alternate user, assistant, so a pair starts at an even message index. | `src/frontend/lib/domain/pairs.ts:5-12` |
| [`PatchFile`](lib/diff.ts.md#interface-PatchFile) | interface | ×2 | ×6 | One file of a unified patch; its paths are absent for a bare hunk list. | `src/frontend/lib/diff.ts:11-15` |
| [`PendingMessage`](lib/domain/threads.ts.md#interface-PendingMessage) | re-export | ×2 | ×6 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`PendingMessage`](lib/domain/threads.ts.md#interface-PendingMessage) | type | ×2 | ×6 | A message to a running thread that the agent has not read yet. | `src/frontend/lib/domain/threads.ts:54` |
| [`PiCatalog`](lib/domain/types.ts.md#interface-PiCatalog) | type | ×2 | ×7 |  | `src/frontend/lib/domain/types.ts:148` |
| [`PiFileScope`](lib/client/api/pi.ts.md#interface-PiFileScope) | type | ×2 | ×4 | Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder. | `src/frontend/lib/client/api/pi.ts:11` |
| [`PiFileScope`](lib/client/api/pi.ts.md#interface-PiFileScope) | re-export | ×2 | ×4 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`PreparedEntry`](lib/repo-map/palette-lib.ts.md#interface-PreparedEntry) | interface | ×2 | ×4 | An entry with what every query compares, so that it is computed once. | `src/frontend/lib/repo-map/palette-lib.ts:31-41` |
| [`REVEAL_EVENT`](lib/findInPage.ts.md#interface-REVEAL_EVENT) | constant | ×2 | ×3 | Sent to a scroll container right before `revealHit` moves it: one that follows its end or holds a place has to let go. | `src/frontend/lib/findInPage.ts:7` |
| [`RoleSum`](lib/factory-answers/answers.ts.md#interface-RoleSum) | interface | ×2 | ×3 | Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and… | `src/frontend/lib/factory-answers/answers.ts:892-897` |
| [`RootFile`](lib/domain/files.ts.md#interface-RootFile) | type | ×2 | ×4 |  | `src/frontend/lib/domain/files.ts:7` |
| [`Routes`](lib/domain/edgeRouting.ts.md#interface-Routes) | type | ×2 | ×6 | Routes by connection id; a connection that cannot be routed is missing. | `src/frontend/lib/domain/edgeRouting.ts:51` |
| [`SHELL_UI_PART_TOOL`](lib/domain/threads.ts.md#interface-SHELL_UI_PART_TOOL) | constant | ×2 | ×2 | The tool name of the part a `!` or `!!` run of a thread records. | `src/frontend/lib/domain/threads.ts:348` |
| [`SKILL_CALL`](lib/domain/threads.ts.md#interface-SKILL_CALL) | constant | ×2 | ×2 | Matches a text that opens with `$&lt;name>`, whether or not a skill has that name. | `src/frontend/lib/domain/threads.ts:239` |
| [`ScheduledTask`](lib/domain/schedules.ts.md#interface-ScheduledTask) | type | ×2 | ×16 |  | `src/frontend/lib/domain/schedules.ts:6` |
| [`ShapeKind`](lib/domain/canvasDocument.ts.md#interface-ShapeKind) | type | ×2 | ×5 |  | `src/frontend/lib/domain/canvasDocument.ts:75` |
| [`ShownField`](lib/factory-answers/answers.ts.md#interface-ShownField) | re-export | ×2 | ×7 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:62` |
| [`ShownField`](lib/factory-answers/answers.ts.md#interface-ShownField) | type | ×2 | ×7 | One field: where it stands in the file, how it is shown and what holds while it is not set (null: nothing). | `src/frontend/lib/factory-answers/answers.ts:1707` |
| [`Side`](lib/domain/edgeRouting.ts.md#interface-Side) | type | ×2 | ×2 |  | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`SignInFlow`](lib/client/api/logins.ts.md#interface-SignInFlow) | type | ×2 | ×6 |  | `src/frontend/lib/client/api/logins.ts:8` |
| [`SignInFlow`](lib/client/api/logins.ts.md#interface-SignInFlow) | re-export | ×2 | ×6 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`StoreItem`](lib/client/api/library.ts.md#interface-StoreItem) | type | ×2 | ×7 |  | `src/frontend/lib/client/api/library.ts:6` |
| [`StoreItem`](lib/client/api/library.ts.md#interface-StoreItem) | re-export | ×2 | ×7 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`StoreItemDetail`](lib/client/api/library.ts.md#interface-StoreItemDetail) | type | ×2 | ×2 |  | `src/frontend/lib/client/api/library.ts:7` |
| [`StoreItemDetail`](lib/client/api/library.ts.md#interface-StoreItemDetail) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`StoredImage`](lib/domain/latex.ts.md#interface-StoredImage) | type | ×2 | ×7 | A picture stored next to a document. | `src/frontend/lib/domain/latex.ts:36` |
| [`TIERS`](lib/factory-answers/answers.ts.md#interface-TIERS) | constant | ×2 | ×2 | The model tiers a project names, the least capable first; `roles` say which role runs on which. `cheap` is no agent's:… | `src/frontend/lib/factory-answers/answers.ts:205` |
| [`ThemeName`](lib/palette.ts.md#interface-ThemeName) | type | ×2 | ×2 |  | `src/frontend/lib/palette.ts:11` |
| [`ThreadStatus`](lib/domain/threads.ts.md#interface-ThreadStatus) | type | ×2 | ×4 | `waiting`: a dialog or secret request is open. | `src/frontend/lib/domain/threads.ts:116` |
| [`Tier`](lib/factory-answers/answers.ts.md#interface-Tier) | type | ×2 | ×2 |  | `src/frontend/lib/factory-answers/answers.ts:206` |
| [`TopicFact`](lib/domain/memory.ts.md#interface-TopicFact) | type | ×2 | ×2 | A fact of a topic; `at`, `by` and `why` belong to its last change. | `src/frontend/lib/domain/memory.ts:10` |
| [`TreeEntry`](lib/repo-map/sidebar-lib.ts.md#interface-TreeEntry) | interface | ×2 | ×2 |  | `src/frontend/lib/repo-map/sidebar-lib.ts:5-11` |
| [`WIDGET_ERROR_UI_PART_TOOL`](lib/domain/threads.ts.md#interface-WIDGET_ERROR_UI_PART_TOOL) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:406` |
| [`WIDGET_UI_PART_TOOL`](lib/domain/threads.ts.md#interface-WIDGET_UI_PART_TOOL) | constant | ×2 | ×3 | The tool whose parts are widgets: HTML pages the agent shows the user. | `src/frontend/lib/domain/threads.ts:375` |
| [`WORKBENCH_KINDS`](lib/domain/workbench.ts.md#interface-WORKBENCH_KINDS) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/workbench.ts:6` |
| [`ZETTELKASTEN_UI_PART_TOOL`](lib/domain/threads.ts.md#interface-ZETTELKASTEN_UI_PART_TOOL) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:396` |
| [`ZoomAnchor`](lib/domain/viewport.ts.md#interface-ZoomAnchor) | type | ×2 | ×2 |  | `src/frontend/lib/domain/viewport.ts:15` |
| [`abbreviatePath`](lib/paths.ts.md#interface-abbreviatePath) | function | ×2 | ×4 | E.g. `~/git/.../feat`; paths with fewer than three directories stay whole. | `src/frontend/lib/paths.ts:20-24` |
| [`activeThemeName`](lib/palette.ts.md#interface-activeThemeName) | function | ×2 | ×2 |  | `src/frontend/lib/palette.ts:20-23` |
| [`addFileRoot`](lib/client/api/fileroots.ts.md#interface-addFileRoot) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/fileroots.ts:46-48` |
| [`addFileRoot`](lib/client/api/fileroots.ts.md#interface-addFileRoot) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`allDocumentsResource`](lib/client/state/resources.ts.md#interface-allDocumentsResource) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`allDocumentsResource`](lib/client/state/resources.ts.md#interface-allDocumentsResource) | constant | ×2 | ×2 | Every document any project references, the document picker's global list. | `src/frontend/lib/client/state/resources.ts:116` |
| [`ambientCanvas`](lib/ambientCanvas.ts.md#interface-ambientCanvas) | constant | ×2 | ×3 |  | `src/frontend/lib/ambientCanvas.ts:4` |
| [`ancestorIds`](lib/repo-map/nodes.ts.md#interface-ancestorIds) | function | ×2 | ×3 | The directories above `id`, outermost first; [] for the root. | `src/frontend/lib/repo-map/nodes.ts:21-25` |
| [`announceFileChange`](lib/client/state/fileEvents.ts.md#interface-announceFileChange) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`announceFileChange`](lib/client/state/fileEvents.ts.md#interface-announceFileChange) | function | ×2 | ×2 | Tell every `onFileChange` listener that the file at `path` changed on disk or by this device, whose own change events… | `src/frontend/lib/client/state/fileEvents.ts:36-38` |
| [`apiRoot`](lib/client/urls.ts.md#interface-apiRoot) | re-export | ×2 | ×2 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`apiRoot`](lib/client/urls.ts.md#interface-apiRoot) | function | ×2 | ×2 | What the backend's root-relative paths (`/api/assets/...`) resolve against: its origin, plus the prefix a proxy serves… | `src/frontend/lib/client/urls.ts:25-27` |
| [`applyArchitectureOperations`](lib/client/api/architecture.ts.md#interface-applyArchitectureOperations) | function | ×2 | ×3 | Apply `ops` to the current model; rejects with ApiError 400 and a reason when one no longer fits it. `file` is where… | `src/frontend/lib/client/api/architecture.ts:22-24` |
| [`applyArchitectureOperations`](lib/client/api/architecture.ts.md#interface-applyArchitectureOperations) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:9` |
| [`architectureResource`](lib/client/state/resources.ts.md#interface-architectureResource) | re-export | ×2 | ×7 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`architectureResource`](lib/client/state/resources.ts.md#interface-architectureResource) | constant | ×2 | ×7 | A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives. | `src/frontend/lib/client/state/resources.ts:138-141` |
| [`archiveSessionRow`](lib/client/state/sessionRows.ts.md#interface-archiveSessionRow) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`archiveSessionRow`](lib/client/state/sessionRows.ts.md#interface-archiveSessionRow) | function | ×2 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:293-299` |
| [`attachmentHeight`](lib/domain/canvasBounds.ts.md#interface-attachmentHeight) | function | ×2 | ×2 |  | `src/frontend/lib/domain/canvasBounds.ts:11-15` |
| [`attachmentName`](lib/domain/canvasAttachments.ts.md#interface-attachmentName) | function | ×2 | ×2 | Title shown on an attachment window; `shownName` is the display name its project gives the file, if any. | `src/frontend/lib/domain/canvasAttachments.ts:27-30` |
| [`backendConfigResource`](lib/client/state/resources.ts.md#interface-backendConfigResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`backendConfigResource`](lib/client/state/resources.ts.md#interface-backendConfigResource) | constant | ×2 | ×3 | The backend's config for this login: default models, host access, Neovim, the animated background. | `src/frontend/lib/client/state/resources.ts:26` |
| [`bendPoint`](lib/domain/edgeBend.ts.md#interface-bendPoint) | constant | ×2 | ×2 | Where a connection with this bend passes. | `src/frontend/lib/domain/edgeBend.ts:26` |
| [`bendPoint`](lib/domain/edgeBend.ts.md#interface-bendPoint) | re-export | ×2 | ×2 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`buildHistoryFile`](lib/domain/historyFile.ts.md#interface-buildHistoryFile) | function | ×2 | ×2 |  | `src/frontend/lib/domain/historyFile.ts:12-14` |
| [`buildTree`](lib/repo-map/sidebar-lib.ts.md#interface-buildTree) | function | ×2 | ×2 | Answers the root; throws for a graph without one or with a node whose directory is missing. | `src/frontend/lib/repo-map/sidebar-lib.ts:20-33` |
| [`cameraToOffset`](lib/domain/viewport.ts.md#interface-cameraToOffset) | function | ×2 | ×3 | Screen offset of the world origin for a camera centered on `centerX/centerY`. | `src/frontend/lib/domain/viewport.ts:18-23` |
| [`cascadeDelete`](lib/client/api/chat.ts.md#interface-cascadeDelete) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/chat.ts:87-90` |
| [`cascadeDelete`](lib/client/api/chat.ts.md#interface-cascadeDelete) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`chatToolsResource`](lib/client/state/resources.ts.md#interface-chatToolsResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`chatToolsResource`](lib/client/state/resources.ts.md#interface-chatToolsResource) | constant | ×2 | ×3 | The names of the tools a chat may enable. | `src/frontend/lib/client/state/resources.ts:46` |
| [`claudeAccountsResource`](lib/client/state/resources.ts.md#interface-claudeAccountsResource) | re-export | ×2 | ×4 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`claudeAccountsResource`](lib/client/state/resources.ts.md#interface-claudeAccountsResource) | constant | ×2 | ×4 | The Claude subscriptions Pi can use; a switch on another host shows with the next read. | `src/frontend/lib/client/state/resources.ts:86` |
| [`commitTitleFaults`](lib/factory-answers/answers.ts.md#interface-commitTitleFaults) | function | ×2 | ×2 | Every fault of a commit title, [] for none. | `src/frontend/lib/factory-answers/answers.ts:754-758` |
| [`comparePropsBy`](lib/utils.ts.md#interface-comparePropsBy) | function | ×2 | ×2 | A `memo` comparison whose type demands one for every prop, so a new prop cannot be left out. | `src/frontend/lib/utils.ts:92-96` |
| [`connectionEnds`](lib/domain/diagramGeometry.ts.md#interface-connectionEnds) | function | ×2 | ×2 | Where every connection meets its shapes. Several on one side share it evenly, in the order of the shapes they lead to. | `src/frontend/lib/domain/diagramGeometry.ts:66-96` |
| [`connectionLine`](lib/domain/diagramGeometry.ts.md#interface-connectionLine) | function | ×2 | ×2 | A line in right angles, straight between ends that lie on one axis. | `src/frontend/lib/domain/diagramGeometry.ts:99-116` |
| [`contextTone`](lib/utils.ts.md#interface-contextTone) | function | ×2 | ×2 | Classes of a context readout, by tokens whatever the window: bold past 200k, yellow past 400k. | `src/frontend/lib/utils.ts:12-15` |
| [`createFlush`](lib/chatTurn.ts.md#interface-createFlush) | function | ×2 | ×2 | Paces `onFlush`: `schedule` asks for a call soon, `final` runs a pending one at once. | `src/frontend/lib/chatTurn.ts:83-99` |
| [`createThread`](lib/client/state/threadLists.ts.md#interface-createThread) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/threadLists.ts | `src/frontend/lib/client/index.ts:29` |
| [`createThread`](lib/client/state/threadLists.ts.md#interface-createThread) | function | ×2 | ×2 | Start a thread, registered to the current user. | `src/frontend/lib/client/state/threadLists.ts:20-24` |
| [`defaultArchitectureEntry`](lib/domain/architecturePaths.ts.md#interface-defaultArchitectureEntry) | constant | ×2 | ×3 | The entry a window opens without a file: the first system, else the first entry that has a view. | `src/frontend/lib/domain/architecturePaths.ts:9-10` |
| [`deleteAttachment`](lib/client/api/uploads.ts.md#interface-deleteAttachment) | function | ×2 | ×4 |  | `src/frontend/lib/client/api/uploads.ts:93-96` |
| [`deleteAttachment`](lib/client/api/uploads.ts.md#interface-deleteAttachment) | re-export | ×2 | ×4 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteDocument`](lib/client/state/documentChanges.ts.md#interface-deleteDocument) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:20` |
| [`deleteDocument`](lib/client/state/documentChanges.ts.md#interface-deleteDocument) | function | ×2 | ×2 | Delete `path` from project `scope` (the loose notes for ""). | `src/frontend/lib/client/state/documentChanges.ts:9-12` |
| [`deleteSessionRow`](lib/client/state/sessionRows.ts.md#interface-deleteSessionRow) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`deleteSessionRow`](lib/client/state/sessionRows.ts.md#interface-deleteSessionRow) | function | ×2 | ×2 |  | `src/frontend/lib/client/state/sessionRows.ts:301-305` |
| [`deleteThread`](lib/client/api/threads.ts.md#interface-deleteThread) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/threads.ts:188-190` |
| [`deleteThread`](lib/client/api/threads.ts.md#interface-deleteThread) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`diagramFontFamily`](lib/diagramDrawing.ts.md#interface-diagramFontFamily) | function | ×2 | ×3 | As a CSS value. | `src/frontend/lib/diagramDrawing.ts:214-216` |
| [`diagramFontSize`](lib/diagramDrawing.ts.md#interface-diagramFontSize) | function | ×2 | ×3 |  | `src/frontend/lib/diagramDrawing.ts:209-211` |
| [`drawnConnection`](lib/diagramDrawing.ts.md#interface-drawnConnection) | function | ×2 | ×2 |  | `src/frontend/lib/diagramDrawing.ts:177-180` |
| [`factoryNoticesLabel`](lib/domain/factoryNotices.ts.md#interface-factoryNoticesLabel) | function | ×2 | ×2 | The one line of `notices` closed: a single one's title, else their number and the newest that needs attention, or the… | `src/frontend/lib/domain/factoryNotices.ts:133-136` |
| [`factoryNoticesOf`](lib/domain/factoryNotices.ts.md#interface-factoryNoticesOf) | function | ×2 | ×3 | The notices of an injection by the factory's tool server; null for any other injection. | `src/frontend/lib/domain/factoryNotices.ts:122-125` |
| [`fetchLegacySessionItems`](lib/client/api/threads.ts.md#interface-fetchLegacySessionItems) | function | ×2 | ×3 | The whole transcript of a Pi or OMP session file that is not a thread. `held`, the items of an earlier read, saves… | `src/frontend/lib/client/api/threads.ts:131-140` |
| [`fetchLegacySessionItems`](lib/client/api/threads.ts.md#interface-fetchLegacySessionItems) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPiRepositories`](lib/client/api/pi.ts.md#interface-fetchPiRepositories) | function | ×2 | ×2 | Git checkouts directly under `~/git` a Pi session may start in. | `src/frontend/lib/client/api/pi.ts:14-16` |
| [`fetchPiRepositories`](lib/client/api/pi.ts.md#interface-fetchPiRepositories) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchRootDiffFiles`](lib/client/api/git.ts.md#interface-fetchRootDiffFiles) | function | ×2 | ×2 | Files of the git working tree at a mounted root that differ from HEAD. | `src/frontend/lib/client/api/git.ts:33-35` |
| [`fetchRootDiffFiles`](lib/client/api/git.ts.md#interface-fetchRootDiffFiles) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadCommands`](lib/client/api/threads.ts.md#interface-fetchThreadCommands) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:192-195` |
| [`fetchThreadCommands`](lib/client/api/threads.ts.md#interface-fetchThreadCommands) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadDefaults`](lib/client/api/threads.ts.md#interface-fetchThreadDefaults) | function | ×2 | ×2 | The harness, model and thinking a new coding thread in `cwd`, with `agent` if given, starts on when created without a… | `src/frontend/lib/client/api/threads.ts:41-43` |
| [`fetchThreadDefaults`](lib/client/api/threads.ts.md#interface-fetchThreadDefaults) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`filePreviewOf`](lib/domain/threads.ts.md#interface-filePreviewOf) | function | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:390-394` |
| [`fileRootsEnabledResource`](lib/client/state/resources.ts.md#interface-fileRootsEnabledResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`fileRootsEnabledResource`](lib/client/state/resources.ts.md#interface-fileRootsEnabledResource) | constant | ×2 | ×3 | Whether any file root is mounted. | `src/frontend/lib/client/state/resources.ts:66` |
| [`filesOfBase64Images`](lib/utils.ts.md#interface-filesOfBase64Images) | function | ×2 | ×2 | Files of base64 images that carry no name, named `image-&lt;position>.&lt;subtype>`. | `src/frontend/lib/utils.ts:108-113` |
| [`findSynctexSource`](lib/client/api/latex.ts.md#interface-findSynctexSource) | function | ×2 | ×2 | The source spot of a double-click in the PDF built from *root*. Rejects with ApiError 404 when there is none, 503… | `src/frontend/lib/client/api/latex.ts:20-23` |
| [`findSynctexSource`](lib/client/api/latex.ts.md#interface-findSynctexSource) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`firstNamedModel`](lib/domain/threads.ts.md#interface-firstNamedModel) | function | ×2 | ×2 | A harness's first model that names a model, else its first. | `src/frontend/lib/domain/threads.ts:319-321` |
| [`fuzzyScore`](lib/fuzzy.ts.md#interface-fuzzyScore) | function | ×2 | ×2 | Scores `query` as a case-insensitive subsequence of `text`: higher ranks better, `null` is no match (0 is a score).… | `src/frontend/lib/fuzzy.ts:9-29` |
| [`handOutTrace`](lib/perf/interactions.ts.md#interface-handOutTrace) | re-export | ×2 | ×2 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:12` |
| [`handOutTrace`](lib/perf/interactions.ts.md#interface-handOutTrace) | function | ×2 | ×2 | Let the running `name` mark the requests from now on, in place of one started after it. | `src/frontend/lib/perf/interactions.ts:107-115` |
| [`handoffUrl`](lib/hostHandoff.ts.md#interface-handoffUrl) | function | ×2 | ×2 |  | `src/frontend/lib/hostHandoff.ts:12-14` |
| [`harnessesResource`](lib/client/state/threadLists.ts.md#interface-harnessesResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/threadLists.ts | `src/frontend/lib/client/index.ts:29` |
| [`harnessesResource`](lib/client/state/threadLists.ts.md#interface-harnessesResource) | constant | ×2 | ×3 | Every harness and its models: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/lib/client/state/threadLists.ts:11` |
| [`hasWaveSummary`](lib/domain/factoryNotices.ts.md#interface-hasWaveSummary) | function | ×2 | ×3 | Whether the notice's body is a merged wave's summary, written for the user. | `src/frontend/lib/domain/factoryNotices.ts:128-130` |
| [`hostKey`](lib/client/api/system.ts.md#interface-hostKey) | constant | ×2 | ×5 | Tells hosts of one name apart. | `src/frontend/lib/client/api/system.ts:118` |
| [`hostKey`](lib/client/api/system.ts.md#interface-hostKey) | re-export | ×2 | ×5 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`hostsResource`](lib/client/state/resources.ts.md#interface-hostsResource) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`hostsResource`](lib/client/state/resources.ts.md#interface-hostsResource) | constant | ×2 | ×2 | The hosts of the network; each read asks them again whether they answer. | `src/frontend/lib/client/state/resources.ts:97` |
| [`imageFrameEmbeds`](lib/canvasRender.ts.md#interface-imageFrameEmbeds) | function | ×2 | ×2 |  | `src/frontend/lib/canvasRender.ts:7-11` |
| [`injectedContextLabel`](lib/domain/threads.ts.md#interface-injectedContextLabel) | function | ×2 | ×2 | The one line an injected context shows. | `src/frontend/lib/domain/threads.ts:497-500` |
| [`inkBounds`](lib/domain/canvasBounds.ts.md#interface-inkBounds) | function | ×2 | ×2 |  | `src/frontend/lib/domain/canvasBounds.ts:17-23` |
| [`inkOutlinePath`](lib/drawing.ts.md#interface-inkOutlinePath) | function | ×2 | ×2 |  | `src/frontend/lib/drawing.ts:83-85` |
| [`isRejecting`](lib/domain/severities.ts.md#interface-isRejecting) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/severities.ts:10` |
| [`isUnwatched`](lib/perf/requestHeaders.ts.md#interface-isUnwatched) | constant | ×2 | ×2 | A preview or a browser an agent drives. | `src/frontend/lib/perf/requestHeaders.ts:15` |
| [`layoutShapeText`](lib/diagramDrawing.ts.md#interface-layoutShapeText) | function | ×2 | ×2 | `measure` gives a text's width at `diagramFontSize`. | `src/frontend/lib/diagramDrawing.ts:246-250` |
| [`listAllChats`](lib/client/api/chat.ts.md#interface-listAllChats) | function | ×2 | ×2 | Every chat of the user, newest first. | `src/frontend/lib/client/api/chat.ts:102-105` |
| [`listAllChats`](lib/client/api/chat.ts.md#interface-listAllChats) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`listRootFiles`](lib/client/api/fileroots.ts.md#interface-listRootFiles) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/fileroots.ts:10-12` |
| [`listRootFiles`](lib/client/api/fileroots.ts.md#interface-listRootFiles) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadTexProject`](lib/client/api/latex.ts.md#interface-loadTexProject) | function | ×2 | ×2 | The LaTeX project the file at absolute *path* belongs to. | `src/frontend/lib/client/api/latex.ts:11-13` |
| [`loadTexProject`](lib/client/api/latex.ts.md#interface-loadTexProject) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`markWorkbenchChatInformed`](lib/client/api/workbench.ts.md#interface-markWorkbenchChatInformed) | function | ×2 | ×2 | Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link. | `src/frontend/lib/client/api/workbench.ts:96-99` |
| [`markWorkbenchChatInformed`](lib/client/api/workbench.ts.md#interface-markWorkbenchChatInformed) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`markZettelkastenNoteRead`](lib/client/api/zettelkasten.ts.md#interface-markZettelkastenNoteRead) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/zettelkasten.ts:19-21` |
| [`markZettelkastenNoteRead`](lib/client/api/zettelkasten.ts.md#interface-markZettelkastenNoteRead) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`mountCanvas`](lib/repo-map/canvas.ts.md#interface-mountCanvas) | function | ×2 | ×2 | Draws the map into `region`, which needs a position. Returns what removes it again. | `src/frontend/lib/repo-map/canvas.ts:170-1093` |
| [`moveFocus`](lib/utils.ts.md#interface-moveFocus) | function | ×2 | ×2 | Moves the focus `step` places on among the `selector` elements of the handling element, round the ends. | `src/frontend/lib/utils.ts:23-29` |
| [`nestedCallDepths`](lib/domain/threads.ts.md#interface-nestedCallDepths) | function | ×2 | ×2 | Each nested call's depth below the row's own call: 0 for a call the row's tool made itself. | `src/frontend/lib/domain/threads.ts:519-523` |
| [`nestedCallState`](lib/domain/threads.ts.md#interface-nestedCallState) | function | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:513-516` |
| [`newestWidgets`](lib/domain/threads.ts.md#interface-newestWidgets) | function | ×2 | ×2 | The newest version of every widget, by id. | `src/frontend/lib/domain/threads.ts:437-440` |
| [`observeFactoryChanges`](lib/client/streams/factoryChanges.ts.md#interface-observeFactoryChanges) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/factoryChanges.ts | `src/frontend/lib/client/index.ts:14` |
| [`observeFactoryChanges`](lib/client/streams/factoryChanges.ts.md#interface-observeFactoryChanges) | function | ×2 | ×2 | Run `listener` after each change notice, with `topics` only after those that may concern one of them, and after a… | `src/frontend/lib/client/streams/factoryChanges.ts:49-62` |
| [`observeThreadSocket`](lib/client/streams/threadSocket.ts.md#interface-observeThreadSocket) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/threadSocket.ts | `src/frontend/lib/client/index.ts:19` |
| [`observeThreadSocket`](lib/client/streams/threadSocket.ts.md#interface-observeThreadSocket) | function | ×2 | ×2 | Hear of changes in any thread while a thread is watched, with `hold` also otherwise. Returns the unobserve. | `src/frontend/lib/client/streams/threadSocket.ts:214-224` |
| [`offsetToCamera`](lib/domain/viewport.ts.md#interface-offsetToCamera) | function | ×2 | ×3 |  | `src/frontend/lib/domain/viewport.ts:25-31` |
| [`onChatChange`](lib/client/state/resources.ts.md#interface-onChatChange) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`onChatChange`](lib/client/state/resources.ts.md#interface-onChatChange) | function | ×2 | ×2 | Call `listener` with the history file of every chat another device wrote, moved away or deleted. Returns the… | `src/frontend/lib/client/state/resources.ts:209-214` |
| [`onResourcesReset`](lib/client/state/resource.ts.md#interface-onResourcesReset) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`onResourcesReset`](lib/client/state/resource.ts.md#interface-onResourcesReset) | function | ×2 | ×2 | Run `forget` with every `resetResources`, for state kept beside a resource. | `src/frontend/lib/client/state/resource.ts:286-288` |
| [`outlinePoints`](lib/diagramDrawing.ts.md#interface-outlinePoints) | function | ×2 | ×2 | The closed outline of `shape` as [x, y] points, joined by straight segments. | `src/frontend/lib/diagramDrawing.ts:118-128` |
| [`owedLeads`](lib/workbenchLead.ts.md#interface-owedLeads) | constant | ×2 | ×5 |  | `src/frontend/lib/workbenchLead.ts:14` |
| [`pacedRuns`](lib/client/streams/pacedRuns.ts.md#interface-pacedRuns) | re-export | ×2 | ×2 | from src/frontend/lib/client/streams/pacedRuns.ts | `src/frontend/lib/client/index.ts:16` |
| [`pacedRuns`](lib/client/streams/pacedRuns.ts.md#interface-pacedRuns) | function | ×2 | ×2 | `run` with at least `restMs` between the end of a run and the next one. A run that answers undefined did nothing and… | `src/frontend/lib/client/streams/pacedRuns.ts:14-50` |
| [`parseFiles`](lib/client/api/uploads.ts.md#interface-parseFiles) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/uploads.ts:87-91` |
| [`parseFiles`](lib/client/api/uploads.ts.md#interface-parseFiles) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`parsePatch`](lib/diff.ts.md#interface-parsePatch) | function | ×2 | ×2 | The lines of all files of a unified patch in order, without file headers. | `src/frontend/lib/diff.ts:65-67` |
| [`penPressure`](lib/drawing.ts.md#interface-penPressure) | function | ×2 | ×2 | Pen pressure of a pointer event, with a mid value for mice and pens that report none. | `src/frontend/lib/drawing.ts:100-102` |
| [`piCatalogResource`](lib/client/state/resources.ts.md#interface-piCatalogResource) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`piCatalogResource`](lib/client/state/resources.ts.md#interface-piCatalogResource) | constant | ×2 | ×2 | Models the Pi gateway serves, with each one's context window and thinking ladder. | `src/frontend/lib/client/state/resources.ts:51` |
| [`piCustomText`](lib/domain/threads.ts.md#interface-piCustomText) | function | ×2 | ×2 | The text of a Pi custom message's `content`: a string, or the text blocks of a block list. | `src/frontend/lib/domain/threads.ts:536-540` |
| [`plotTitleOf`](lib/domain/threads.ts.md#interface-plotTitleOf) | function | ×2 | ×2 | The name of the plot a part's content shows, null for any other content. | `src/frontend/lib/domain/threads.ts:380-382` |
| [`pointInPolygon`](lib/drawing.ts.md#interface-pointInPolygon) | function | ×2 | ×3 |  | `src/frontend/lib/drawing.ts:16-24` |
| [`polylineMidpoint`](lib/domain/edgeRouting.ts.md#interface-polylineMidpoint) | function | ×2 | ×2 | The point halfway along a polyline. | `src/frontend/lib/domain/edgeRouting.ts:294-306` |
| [`poolMessageOf`](lib/domain/threads.ts.md#interface-poolMessageOf) | function | ×2 | ×2 | A message of another agent as people read it: its sender, and its Markdown without the ids; null for any other… | `src/frontend/lib/domain/threads.ts:482-494` |
| [`postSideQuestion`](lib/client/api/threads.ts.md#interface-postSideQuestion) | function | ×2 | ×2 | A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. | `src/frontend/lib/client/api/threads.ts:255-257` |
| [`postSideQuestion`](lib/client/api/threads.ts.md#interface-postSideQuestion) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`prepareSearch`](lib/repo-map/palette-lib.ts.md#interface-prepareSearch) | function | ×2 | ×3 |  | `src/frontend/lib/repo-map/palette-lib.ts:67-69` |
| [`prepareWorkbench`](lib/client/api/workbench.ts.md#interface-prepareWorkbench) | function | ×2 | ×2 | Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back. | `src/frontend/lib/client/api/workbench.ts:13-15` |
| [`prepareWorkbench`](lib/client/api/workbench.ts.md#interface-prepareWorkbench) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`projectLead`](lib/workbenchLead.ts.md#interface-projectLead) | function | ×2 | ×2 |  | `src/frontend/lib/workbenchLead.ts:20-23` |
| [`rankEntries`](lib/repo-map/palette-lib.ts.md#interface-rankEntries) | function | ×2 | ×2 | Best first; none for a query without words. | `src/frontend/lib/repo-map/palette-lib.ts:72-82` |
| [`readStorageOrMemory`](lib/storage.ts.md#interface-readStorageOrMemory) | function | ×2 | ×3 | The value under `key`: the one this tab could not store, else the stored one. | `src/frontend/lib/storage.ts:71-73` |
| [`readThreadWorkspaceDiff`](lib/client/api/threadWorkspace.ts.md#interface-readThreadWorkspaceDiff) | function | ×2 | ×2 | The workspace's code changes, uncommitted ones included, against where its branch left the target or the thread started. | `src/frontend/lib/client/api/threadWorkspace.ts:81-83` |
| [`readThreadWorkspaceDiff`](lib/client/api/threadWorkspace.ts.md#interface-readThreadWorkspaceDiff) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`readUnsavedEdit`](lib/storage.ts.md#interface-readUnsavedEdit) | function | ×2 | ×5 |  | `src/frontend/lib/storage.ts:100-103` |
| [`refreshProviderUsage`](lib/client/state/resources.ts.md#interface-refreshProviderUsage) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`refreshProviderUsage`](lib/client/state/resources.ts.md#interface-refreshProviderUsage) | function | ×2 | ×3 | Read usage past the server's cache into `providerUsageResource`. | `src/frontend/lib/client/state/resources.ts:92-94` |
| [`refreshRootTree`](lib/client/state/resources.ts.md#interface-refreshRootTree) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`refreshRootTree`](lib/client/state/resources.ts.md#interface-refreshRootTree) | function | ×2 | ×3 | Read the file mount tree again, after this device mounted, unmounted or changed files on disk. | `src/frontend/lib/client/state/resources.ts:169-171` |
| [`removeStorage`](lib/storage.ts.md#interface-removeStorage) | function | ×2 | ×2 |  | `src/frontend/lib/storage.ts:24-30` |
| [`renameDocument`](lib/client/state/documentChanges.ts.md#interface-renameDocument) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:20` |
| [`renameDocument`](lib/client/state/documentChanges.ts.md#interface-renameDocument) | function | ×2 | ×2 | Rename `path` of project `scope` (a note when empty) and resolve with the renamed document. | `src/frontend/lib/client/state/documentChanges.ts:15-25` |
| [`renderPageToPng`](lib/canvasExport.ts.md#interface-renderPageToPng) | function | ×2 | ×2 | A page region as PNG on white; an image that cannot be fetched is left out. | `src/frontend/lib/canvasExport.ts:246-261` |
| [`reportWidgetError`](lib/client/api/threads.ts.md#interface-reportWidgetError) | function | ×2 | ×2 | Hand a script error of a shown widget to the thread's agent with the next message. | `src/frontend/lib/client/api/threads.ts:316-319` |
| [`reportWidgetError`](lib/client/api/threads.ts.md#interface-reportWidgetError) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`resolveLocalFileHref`](lib/fileLinks.ts.md#interface-resolveLocalFileHref) | function | ×2 | ×2 | Absolute path a markdown link or inline code names, null for anything else (URLs, anchors, API paths). Relative paths… | `src/frontend/lib/fileLinks.ts:20-35` |
| [`retryImport`](lib/retryImport.ts.md#interface-retryImport) | function | ×2 | ×2 | Calls `load` with backoff up to `ATTEMPTS` times, then rejects with the last error. | `src/frontend/lib/retryImport.ts:7-17` |
| [`retryThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-retryThreadWorkspace) | function | ×2 | ×2 | Merge the workspace again after a failed merge, checks included. | `src/frontend/lib/client/api/threadWorkspace.ts:55-57` |
| [`retryThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-retryThreadWorkspace) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`revalidateMounts`](lib/client/state/resources.ts.md#interface-revalidateMounts) | re-export | ×2 | ×4 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`revalidateMounts`](lib/client/state/resources.ts.md#interface-revalidateMounts) | function | ×2 | ×4 | Read every loaded mount tree and every mount's loaded worktrees again. | `src/frontend/lib/client/state/resources.ts:192-194` |
| [`runThreadShell`](lib/client/api/threads.ts.md#interface-runThreadShell) | function | ×2 | ×2 | Run a shell command in the thread's folder; with `context` its output goes to the agent with the next message. | `src/frontend/lib/client/api/threads.ts:159-161` |
| [`runThreadShell`](lib/client/api/threads.ts.md#interface-runThreadShell) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveChat`](lib/client/api/projects.ts.md#interface-saveChat) | function | ×2 | ×2 | Save a chat to `historyFile`, as a tab of project `projectSlug` when it belongs to that one. Resolves to the chat's new… | `src/frontend/lib/client/api/projects.ts:64-72` |
| [`saveChat`](lib/client/api/projects.ts.md#interface-saveChat) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveOverBase`](lib/chatTurn.ts.md#interface-saveOverBase) | function | ×2 | ×2 | Save `messages`, which this client made from `base`. Resolves to what the file holds now, the next save's base. | `src/frontend/lib/chatTurn.ts:259-276` |
| [`searchChats`](lib/client/api/chat.ts.md#interface-searchChats) | function | ×2 | ×2 | Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats. | `src/frontend/lib/client/api/chat.ts:108-111` |
| [`searchChats`](lib/client/api/chat.ts.md#interface-searchChats) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`searchSessionThreads`](lib/client/state/sessionRows.ts.md#interface-searchSessionThreads) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`searchSessionThreads`](lib/client/state/sessionRows.ts.md#interface-searchSessionThreads) | function | ×2 | ×2 | Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it. | `src/frontend/lib/client/state/sessionRows.ts:321-324` |
| [`sessionRowId`](lib/domain/threads.ts.md#interface-sessionRowId) | constant | ×2 | ×2 | Id of a session's sidebar row. | `src/frontend/lib/domain/threads.ts:23` |
| [`sessionRowsResource`](lib/client/state/sessionRows.ts.md#interface-sessionRowsResource) | re-export | ×2 | ×3 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`sessionRowsResource`](lib/client/state/sessionRows.ts.md#interface-sessionRowsResource) | constant | ×2 | ×3 | The rows of every session, newest first. A change re-reads the changed threads only. | `src/frontend/lib/client/state/sessionRows.ts:167` |
| [`sessionSkillText`](lib/domain/threads.ts.md#interface-sessionSkillText) | function | ×2 | ×2 | `text` with a `$&lt;name>` call of a skill only the session itself offers as `/skill:&lt;name>`, how the harness expands it. | `src/frontend/lib/domain/threads.ts:242-245` |
| [`sessionStatus`](lib/client/state/sessionRows.ts.md#interface-sessionStatus) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`sessionStatus`](lib/client/state/sessionRows.ts.md#interface-sessionStatus) | function | ×2 | ×2 | The dot of `row`. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change. | `src/frontend/lib/client/state/sessionRows.ts:116-128` |
| [`shellRunOf`](lib/domain/threads.ts.md#interface-shellRunOf) | function | ×2 | ×2 | The run a `shell` part's content holds; null for content without a command. | `src/frontend/lib/domain/threads.ts:362-372` |
| [`shownFiles`](lib/domain/threads.ts.md#interface-shownFiles) | function | ×2 | ×2 | The files the agent showed, each with its newest title. | `src/frontend/lib/domain/threads.ts:443-446` |
| [`splitAnswer`](lib/answerSegments.ts.md#interface-splitAnswer) | function | ×2 | ×2 | The answer's segments, none empty; reasoning blocks with nothing between them are one. A segment's index stays the same… | `src/frontend/lib/answerSegments.ts:26-55` |
| [`startPageRecording`](lib/perf/index.ts.md#interface-startPageRecording) | function | ×2 | ×2 | Turn recording on for this page load and start `app_load`; a repeated call and the prerender change nothing. | `src/frontend/lib/perf/index.ts:18-26` |
| [`startsWithConversation`](lib/chatTurn.ts.md#interface-startsWithConversation) | function | ×2 | ×4 | Compares role, content and failure only; an answer in `messages` may have grown from the one in `start`. | `src/frontend/lib/chatTurn.ts:224-227` |
| [`storeUnsavedEdit`](lib/storage.ts.md#interface-storeUnsavedEdit) | function | ×2 | ×6 | Keep `edit` as the unsaved one of `path`; null forgets it. | `src/frontend/lib/storage.ts:106-108` |
| [`strokeBounds`](lib/drawing.ts.md#interface-strokeBounds) | function | ×2 | ×2 | The space of a stroke's points, without its width; null for one without points. | `src/frontend/lib/drawing.ts:133-140` |
| [`switchColors`](lib/themeTransition.ts.md#interface-switchColors) | function | ×2 | ×2 | Apply a color change with the reveal, after one still running; at once without View Transitions or with reduced motion. | `src/frontend/lib/themeTransition.ts:11-17` |
| [`takeHostHandoff`](lib/hostHandoff.ts.md#interface-takeHostHandoff) | function | ×2 | ×2 | Read the hand-over and remove it from the address, so a reload does not repeat it. | `src/frontend/lib/hostHandoff.ts:23-27` |
| [`threadTurnKey`](lib/domain/threads.ts.md#interface-threadTurnKey) | function | ×2 | ×3 | The key of the turn that `firstItem` opens: a turn starts at each user item, or at the transcript's first item. | `src/frontend/lib/domain/threads.ts:210-212` |
| [`threadWidgetPageUrl`](lib/client/urls.ts.md#interface-threadWidgetPageUrl) | re-export | ×2 | ×2 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`threadWidgetPageUrl`](lib/client/urls.ts.md#interface-threadWidgetPageUrl) | function | ×2 | ×2 | A widget of a thread as a page of its own, in a sandbox without access to the app. | `src/frontend/lib/client/urls.ts:54-56` |
| [`unmergedThreadsResource`](lib/client/state/threadWorkspace.ts.md#interface-unmergedThreadsResource) | re-export | ×2 | ×4 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`unmergedThreadsResource`](lib/client/state/threadWorkspace.ts.md#interface-unmergedThreadsResource) | constant | ×2 | ×4 | The ids of the threads whose workspace holds work not merged yet, also once its worktree was released. | `src/frontend/lib/client/state/threadWorkspace.ts:73-76` |
| [`uploadFactoryImage`](lib/client/api/factory.ts.md#interface-uploadFactoryImage) | function | ×2 | ×2 | Store an image for a task's request or message on the host, resolves to its absolute path. | `src/frontend/lib/client/api/factory.ts:54-57` |
| [`uploadFactoryImage`](lib/client/api/factory.ts.md#interface-uploadFactoryImage) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`watchThreadWorkspace`](lib/client/state/threadWorkspace.ts.md#interface-watchThreadWorkspace) | re-export | ×2 | ×2 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`watchThreadWorkspace`](lib/client/state/threadWorkspace.ts.md#interface-watchThreadWorkspace) | function | ×2 | ×2 | Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this… | `src/frontend/lib/client/state/threadWorkspace.ts:171-185` |
| [`widgetErrorOf`](lib/domain/threads.ts.md#interface-widgetErrorOf) | function | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:415-419` |
| [`widgetOf`](lib/domain/threads.ts.md#interface-widgetOf) | function | ×2 | ×3 | The widget version a part's content holds, null for any other content. | `src/frontend/lib/domain/threads.ts:429-434` |
| [`withLead`](lib/workbenchLead.ts.md#interface-withLead) | function | ×2 | ×2 | `text` led by `lead`; a command (`/name`) or skill call (`$name`) goes without, as it must stay first. | `src/frontend/lib/workbenchLead.ts:59-62` |
| [`writeArchitectureSource`](lib/client/api/architecture.ts.md#interface-writeArchitectureSource) | function | ×2 | ×2 | Replaces `path` with `content`; rejected unless the model then parses without errors. | `src/frontend/lib/client/api/architecture.ts:32-35` |
| [`writeArchitectureSource`](lib/client/api/architecture.ts.md#interface-writeArchitectureSource) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:9` |
| [`writeReference`](lib/client/api/references.ts.md#interface-writeReference) | function | ×2 | ×2 | Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`) and tell every open view of it. | `src/frontend/lib/client/api/references.ts:36-42` |
| [`writeReference`](lib/client/api/references.ts.md#interface-writeReference) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/references.ts | `src/frontend/lib/client/index.ts:10` |
| [`writeStorageOrMemory`](lib/storage.ts.md#interface-writeStorageOrMemory) | function | ×2 | ×3 | Store `value` (null removes it); one the browser refuses stays in memory for this tab. | `src/frontend/lib/storage.ts:87-93` |
| [`writtenNoteOf`](lib/domain/threads.ts.md#interface-writtenNoteOf) | function | ×2 | ×2 | The zettelkasten note a part's content says was written, null for any other content. | `src/frontend/lib/domain/threads.ts:399-404` |
| [`zettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenNote) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/zettelkasten.ts:15-17` |
| [`zettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenNote) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`ACCENTS`](lib/theme/customTheme.ts.md#interface-ACCENTS) | constant | ×1 | ×1 |  | `src/frontend/lib/theme/customTheme.ts:21-25` |
| [`AgentRow`](lib/factory-answers/answers.ts.md#interface-AgentRow) | interface | ×1 | ×4 | One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it. | `src/frontend/lib/factory-answers/answers.ts:1357-1373` |
| [`ArchitectureTreeEntry`](../c4/wire.ts.md#interface-TreeEntry) | re-export | ×1 | ×3 | from src/c4/wire.ts | `src/frontend/lib/domain/architecture.ts:8` |
| [`AttachmentKind`](lib/domain/canvasDocument.ts.md#interface-AttachmentKind) | type | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:59` |
| [`BRAINSTORM_DIFF_TYPE`](lib/domain/brainstorm.ts.md#interface-BRAINSTORM_DIFF_TYPE) | constant | ×1 | ×1 | The Pi custom message type of the diff the supervisor received at a turn. | `src/frontend/lib/domain/brainstorm.ts:71` |
| [`BrainstormIdea`](lib/domain/brainstorm.ts.md#interface-BrainstormIdea) | type | ×1 | ×2 |  | `src/frontend/lib/domain/brainstorm.ts:44` |
| [`BrainstormPlan`](lib/domain/brainstorm.ts.md#interface-BrainstormPlan) | type | ×1 | ×4 |  | `src/frontend/lib/domain/brainstorm.ts:47` |
| [`BrainstormQuestion`](lib/domain/brainstorm.ts.md#interface-BrainstormQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:45` |
| [`BranchChild`](lib/domain/histories.ts.md#interface-BranchChild) | type | ×1 | ×1 |  | `src/frontend/lib/domain/histories.ts:12` |
| [`BrowserConnection`](lib/client/streams/threadBrowser.ts.md#interface-BrowserConnection) | re-export | ×1 | ×3 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserConnection`](lib/client/streams/threadBrowser.ts.md#interface-BrowserConnection) | interface | ×1 | ×3 |  | `src/frontend/lib/client/streams/threadBrowser.ts:58-62` |
| [`BrowserFrame`](lib/client/streams/threadBrowser.ts.md#interface-BrowserFrame) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserFrame`](lib/client/streams/threadBrowser.ts.md#interface-BrowserFrame) | interface | ×1 | ×1 | One screencast frame: a base64 JPEG of the page at its device size in CSS pixels. | `src/frontend/lib/client/streams/threadBrowser.ts:24-29` |
| [`BrowserInput`](lib/client/streams/threadBrowser.ts.md#interface-BrowserInput) | re-export | ×1 | ×2 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserInput`](lib/client/streams/threadBrowser.ts.md#interface-BrowserInput) | type | ×1 | ×2 | Owner input in page coordinates. | `src/frontend/lib/client/streams/threadBrowser.ts:48-53` |
| [`BrowserPageCopy`](lib/client/streams/threadBrowser.ts.md#interface-BrowserPageCopy) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`BrowserPageCopy`](lib/client/streams/threadBrowser.ts.md#interface-BrowserPageCopy) | interface | ×1 | ×1 | The shown page's address and `sessionStorage`: what a copy of it in another browser starts from. | `src/frontend/lib/client/streams/threadBrowser.ts:40-43` |
| [`CAMERA_REVEAL_EVENT`](lib/findInPage.ts.md#interface-CAMERA_REVEAL_EVENT) | constant | ×1 | ×1 | Sent by `revealHit` to a box that clips a hit without scrolling. A surface with a camera calls `preventDefault` and… | `src/frontend/lib/findInPage.ts:13` |
| [`CANVAS_ASPECT`](lib/domain/canvasDocument.ts.md#interface-CANVAS_ASPECT) | constant | ×1 | ×2 | Height / width of a nested canvas window. | `src/frontend/lib/domain/canvasDocument.ts:11` |
| [`CODEMODE_TOOL`](lib/domain/threads.ts.md#interface-CODEMODE_TOOL) | constant | ×1 | ×2 | Pi's tool that runs a JavaScript script, whose tool calls are the call's nested calls. | `src/frontend/lib/domain/threads.ts:503` |
| [`COLLECTION_KIND`](lib/domain/canvasDocument.ts.md#interface-COLLECTION_KIND) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:136-143` |
| [`CONTEXT_PART_KINDS`](lib/factory-answers/answers.ts.md#interface-CONTEXT_PART_KINDS) | constant | ×1 | ×1 | Every kind of part in an agent's first context. | `src/frontend/lib/factory-answers/answers.ts:981` |
| [`CORNER_RADIUS`](lib/domain/edgeRouting.ts.md#interface-CORNER_RADIUS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/edgeRouting.ts:318` |
| [`CanvasAcceptedBatch`](lib/domain/canvasDocument.ts.md#interface-CanvasAcceptedBatch) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:154-158` |
| [`CanvasEmbedRect`](lib/canvasExport.ts.md#interface-CanvasEmbedRect) | interface | ×1 | ×1 | An already decoded image, such as a rendered PDF page, drawn `width` wide and `width * aspect` high. | `src/frontend/lib/canvasExport.ts:156-162` |
| [`CanvasMutation`](lib/domain/canvasDocument.ts.md#interface-CanvasMutation) | interface | ×1 | ×6 | One canvas change: upsert sets `value` on entity `id`, delete omits it. | `src/frontend/lib/domain/canvasDocument.ts:146-152` |
| [`Capability`](lib/domain/threads.ts.md#interface-Capability) | re-export | ×1 | ×3 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ChatHistoryEntry`](lib/chatTurn.ts.md#interface-ChatHistoryEntry) | type | ×1 | ×1 |  | `src/frontend/lib/chatTurn.ts:18` |
| [`ChatSearchHit`](lib/client/api/chat.ts.md#interface-ChatSearchHit) | type | ×1 | ×1 | A chat holding the query, with its first matches. | `src/frontend/lib/client/api/chat.ts:99` |
| [`ChatSearchHit`](lib/client/api/chat.ts.md#interface-ChatSearchHit) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`ChatSearchMatch`](lib/client/api/chat.ts.md#interface-ChatSearchMatch) | type | ×1 | ×1 | One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text. | `src/frontend/lib/client/api/chat.ts:96` |
| [`ChatSearchMatch`](lib/client/api/chat.ts.md#interface-ChatSearchMatch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`ContextBreakdown`](lib/domain/threads.ts.md#interface-ContextBreakdown) | re-export | ×1 | ×5 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ContextPartKind`](lib/factory-answers/answers.ts.md#interface-ContextPartKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:982` |
| [`ContextUsage`](lib/domain/threads.ts.md#interface-ContextUsage) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ContextUsage`](lib/domain/threads.ts.md#interface-ContextUsage) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:43` |
| [`CustomTheme`](lib/theme/customTheme.ts.md#interface-CustomTheme) | type | ×1 | ×9 |  | `src/frontend/lib/theme/customTheme.ts:8` |
| [`DARK_PAPER_HEX`](lib/palette.ts.md#interface-DARK_PAPER_HEX) | constant | ×1 | ×1 | The dark theme's paper, for the browser's and phone's own bars, which read no CSS variable. | `src/frontend/lib/palette.ts:4` |
| [`DEFAULT_THEME`](lib/theme/customTheme.ts.md#interface-DEFAULT_THEME) | constant | ×1 | ×2 | The app's own look, as the values the controls start from. | `src/frontend/lib/theme/customTheme.ts:16` |
| [`DIAGRAM_COLORS_ON_WHITE`](lib/diagramDrawing.ts.md#interface-DIAGRAM_COLORS_ON_WHITE) | constant | ×1 | ×1 | The hues on white, for exports. On screen `--diagram-&lt;color>` follows the theme. | `src/frontend/lib/diagramDrawing.ts:22-24` |
| [`DIFF_RECORDS`](lib/domain/brainstorm.ts.md#interface-DIFF_RECORDS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/brainstorm.ts:76` |
| [`DecidedEntry`](lib/domain/decisions.ts.md#interface-DecidedEntry) | type | ×1 | ×5 |  | `src/frontend/lib/domain/decisions.ts:8` |
| [`Direction`](lib/findInPage.ts.md#interface-Direction) | type | ×1 | ×1 |  | `src/frontend/lib/findInPage.ts:89` |
| [`DirectoryListing`](lib/domain/files.ts.md#interface-DirectoryListing) | type | ×1 | ×1 | Subdirectories of `path` on the backend host; `parent` is null at the filesystem root. | `src/frontend/lib/domain/files.ts:42` |
| [`DirectoryPage`](../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-DirectoryPage) | re-export | ×1 | ×2 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/domain/repoMap.ts:2` |
| [`DrawnPath`](lib/diagramDrawing.ts.md#interface-DrawnPath) | interface | ×1 | ×1 | One path to paint. "paper" is the canvas's own colour, "hue" that of the shape or connection. | `src/frontend/lib/diagramDrawing.ts:7-13` |
| [`EDITABLE_FIELDS`](lib/domain/brainstorm.ts.md#interface-EDITABLE_FIELDS) | constant | ×1 | ×3 | The title field and text fields a card edits, per record. | `src/frontend/lib/domain/brainstorm.ts:85-98` |
| [`EditResult`](lib/domain/memory.ts.md#interface-EditResult) | type | ×1 | ×1 | Outcome of one edit, in batch order; `id` is the new fact's id of an add. | `src/frontend/lib/domain/memory.ts:24` |
| [`ErrorLog`](lib/factory-answers/answers.ts.md#interface-ErrorLog) | type | ×1 | ×3 | Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider`… | `src/frontend/lib/factory-answers/answers.ts:1051-1056` |
| [`Explanation`](lib/client/api/findings.ts.md#interface-Explanation) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:11` |
| [`Explanation`](lib/client/api/findings.ts.md#interface-Explanation) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`ExplorerEvent`](../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-ExplorerEvent) | re-export | ×1 | ×3 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/domain/repoMap.ts:2` |
| [`FACTORY_TIERS`](lib/domain/factory.ts.md#interface-FACTORY_TIERS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:40` |
| [`FactoryConfig`](lib/domain/factory.ts.md#interface-FactoryConfig) | interface | ×1 | ×2 | `config.get`: whether the repo has a `factory.yaml`. | `src/frontend/lib/domain/factory.ts:65-67` |
| [`FactoryModelList`](lib/domain/factory.ts.md#interface-FactoryModelList) | interface | ×1 | ×2 | `models.get` and `models.set`: the `provider/model` ids, the only ones a task may use. | `src/frontend/lib/domain/factory.ts:29-31` |
| [`FactoryOrchestrator`](lib/domain/factory.ts.md#interface-FactoryOrchestrator) | type | ×1 | ×1 | A wave's orchestrator; `wave`, its wave's id, is its key. | `src/frontend/lib/domain/factory.ts:153` |
| [`FactoryPlan`](lib/domain/factory.ts.md#interface-FactoryPlan) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:173` |
| [`FactoryPlanSpecification`](lib/domain/factory.ts.md#interface-FactoryPlanSpecification) | type | ×1 | ×1 | `cost` is in dollars, `waves` are tags, oldest first. | `src/frontend/lib/domain/factory.ts:175` |
| [`FactoryPlanWave`](lib/domain/factory.ts.md#interface-FactoryPlanWave) | type | ×1 | ×3 | `cost` is in dollars. | `src/frontend/lib/domain/factory.ts:177` |
| [`FactoryPreview`](lib/domain/factory.ts.md#interface-FactoryPreview) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:126` |
| [`FactoryPromotion`](lib/domain/factory.ts.md#interface-FactoryPromotion) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:19` |
| [`FactoryReadAction`](lib/client/state/factoryReads.ts.md#interface-FactoryReadAction) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`FactoryReadAction`](lib/client/state/factoryReads.ts.md#interface-FactoryReadAction) | type | ×1 | ×1 |  | `src/frontend/lib/client/state/factoryReads.ts:17` |
| [`FactoryReadAnswers`](lib/client/state/factoryReads.ts.md#interface-FactoryReadAnswers) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`FactoryReadAnswers`](lib/client/state/factoryReads.ts.md#interface-FactoryReadAnswers) | type | ×1 | ×2 | The factory reads views share, by action, with the answer each gives. | `src/frontend/lib/client/state/factoryReads.ts:15` |
| [`FactoryReleaseStatus`](lib/domain/factory.ts.md#interface-FactoryReleaseStatus) | type | ×1 | ×6 |  | `src/frontend/lib/domain/factory.ts:20` |
| [`FactoryRepoAdd`](lib/domain/factory.ts.md#interface-FactoryRepoAdd) | interface | ×1 | ×1 | `repos.add`: the repo it registered (the primary checkout of the path given) and every registered one. | `src/frontend/lib/domain/factory.ts:23-26` |
| [`FactoryRepoSettings`](lib/domain/factory.ts.md#interface-FactoryRepoSettings) | interface | ×1 | ×6 | `settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`. | `src/frontend/lib/domain/factory.ts:54-59` |
| [`FactoryResolvedSettings`](lib/domain/factory.ts.md#interface-FactoryResolvedSettings) | type | ×1 | ×1 | A repo's settings over the defaults. | `src/frontend/lib/domain/factory.ts:49` |
| [`FactoryRoles`](lib/domain/factory.ts.md#interface-FactoryRoles) | type | ×1 | ×2 | The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default. | `src/frontend/lib/domain/factory.ts:46` |
| [`FactoryTaskAction`](lib/domain/factory.ts.md#interface-FactoryTaskAction) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:17` |
| [`FactoryTaskCommand`](lib/domain/factory.ts.md#interface-FactoryTaskCommand) | type | ×1 | ×3 | The `tasks.&lt;command>` actions that take the task id alone. | `src/frontend/lib/domain/factory.ts:118` |
| [`FactoryTaskOverrides`](lib/domain/factory.ts.md#interface-FactoryTaskOverrides) | type | ×1 | ×1 | Settings over the repo's for one new task. | `src/frontend/lib/domain/factory.ts:106` |
| [`FactoryTaskRemoval`](lib/domain/factory.ts.md#interface-FactoryTaskRemoval) | interface | ×1 | ×1 | `tasks.remove`; `dropped` names the work that `force` discarded. | `src/frontend/lib/domain/factory.ts:121-124` |
| [`FactoryTaskStart`](lib/domain/factory.ts.md#interface-FactoryTaskStart) | interface | ×1 | ×3 |  | `src/frontend/lib/domain/factory.ts:108-115` |
| [`FactoryTier`](lib/domain/factory.ts.md#interface-FactoryTier) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:36` |
| [`FactoryTimeline`](lib/domain/factory.ts.md#interface-FactoryTimeline) | interface | ×1 | ×1 | `tasks.timeline`: the entries after `since`, `next` the cursor for the following read. | `src/frontend/lib/domain/factory.ts:135-138` |
| [`FactoryViewRead`](lib/client/state/factoryViews.ts.md#interface-FactoryViewRead) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryViews.ts | `src/frontend/lib/client/index.ts:22` |
| [`FactoryViewRead`](lib/client/state/factoryViews.ts.md#interface-FactoryViewRead) | interface | ×1 | ×1 | One read a view declares in `FACTORY_VIEWS`. | `src/frontend/lib/client/state/factoryViews.ts:22-29` |
| [`FactoryWaveList`](lib/domain/factory.ts.md#interface-FactoryWaveList) | type | ×1 | ×2 | `waves.list`; `brainstorm` is null outside a factory session. | `src/frontend/lib/domain/factory.ts:155` |
| [`FactoryWaveMessage`](lib/domain/factory.ts.md#interface-FactoryWaveMessage) | interface | ×1 | ×1 | `waves.message`; `question` is the orchestrator's question the message answered, null when none was open. | `src/frontend/lib/domain/factory.ts:180-183` |
| [`FactoryWaveReview`](lib/domain/factory.ts.md#interface-FactoryWaveReview) | type | ×1 | ×3 | A review of a wave's whole diff. | `src/frontend/lib/domain/factory.ts:145` |
| [`FactoryWaveTask`](lib/domain/factory.ts.md#interface-FactoryWaveTask) | type | ×1 | ×1 | A declared task of a wave; `taskId` is set once it started, its state is `pending` before. | `src/frontend/lib/domain/factory.ts:143` |
| [`FactoryWork`](lib/client/state/sessionRows.ts.md#interface-FactoryWork) | re-export | ×1 | ×8 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`FactoryWork`](lib/client/state/sessionRows.ts.md#interface-FactoryWork) | interface | ×1 | ×8 | What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one. | `src/frontend/lib/client/state/sessionRows.ts:44-47` |
| [`FileInterface`](../../packages/memory-store/ts/repo_map/notes/types.ts.md#interface-FileInterface) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/notes/types.ts | `src/frontend/lib/domain/repoMap.ts:2` |
| [`FileKind`](lib/paths.ts.md#interface-FileKind) | type | ×1 | ×1 |  | `src/frontend/lib/paths.ts:39` |
| [`FindingDetails`](lib/client/api/findings.ts.md#interface-FindingDetails) | type | ×1 | ×3 |  | `src/frontend/lib/client/api/findings.ts:10` |
| [`FindingDetails`](lib/client/api/findings.ts.md#interface-FindingDetails) | re-export | ×1 | ×3 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`FiveNumbers`](lib/factory-answers/answers.ts.md#interface-FiveNumbers) | type | ×1 | ×1 | Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default). | `src/frontend/lib/factory-answers/answers.ts:946` |
| [`FoldedHit`](lib/findInPage.ts.md#interface-FoldedHit) | interface | ×1 | ×3 | The `ordinal`-th hit in the text of a folded turn. | `src/frontend/lib/findInPage.ts:42-49` |
| [`FoldingColumn`](lib/findInPage.ts.md#interface-FoldingColumn) | interface | ×1 | ×1 | A column of turns, each in an element with its key as `data-turn-key`. | `src/frontend/lib/findInPage.ts:33-39` |
| [`Frequency`](lib/domain/schedules.ts.md#interface-Frequency) | type | ×1 | ×2 |  | `src/frontend/lib/domain/schedules.ts:11` |
| [`GateKind`](lib/factory-answers/answers.ts.md#interface-GateKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:985` |
| [`GateTime`](lib/factory-answers/answers.ts.md#interface-GateTime) | type | ×1 | ×1 | Summed over gate facts; parallel gates overlap, so not part of the partition. `failed`: runs a check failed, not those… | `src/frontend/lib/factory-answers/answers.ts:1008` |
| [`GraphNodeKind`](lib/factory-answers/answers.ts.md#interface-GraphNodeKind) | type | ×1 | ×2 |  | `src/frontend/lib/factory-answers/answers.ts:761` |
| [`GraphTokens`](lib/factory-answers/answers.ts.md#interface-GraphTokens) | type | ×1 | ×1 | `input` the uncached input: the four never overlap. | `src/frontend/lib/factory-answers/answers.ts:764` |
| [`HUNG_REQUEST_MS`](lib/client/state/resource.ts.md#interface-HUNG_REQUEST_MS) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`HUNG_REQUEST_MS`](lib/client/state/resource.ts.md#interface-HUNG_REQUEST_MS) | constant | ×1 | ×1 | How long a request may go unanswered before it counts as hanging on a dead connection. | `src/frontend/lib/client/state/resource.ts:47` |
| [`HandOverCounts`](lib/factory-answers/answers.ts.md#interface-HandOverCounts) | type | ×1 | ×3 | The hand-overs of one role on one path (contract hand-over-figures); null: the stored data cannot tell. | `src/frontend/lib/factory-answers/answers.ts:967-979` |
| [`Hit`](lib/findInPage.ts.md#interface-Hit) | type | ×1 | ×12 |  | `src/frontend/lib/findInPage.ts:51` |
| [`IDLE_SESSION_STATUS`](lib/client/state/sessionRows.ts.md#interface-IDLE_SESSION_STATUS) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`IDLE_SESSION_STATUS`](lib/client/state/sessionRows.ts.md#interface-IDLE_SESSION_STATUS) | constant | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:69` |
| [`InsightFinding`](lib/factory-answers/answers.ts.md#interface-InsightFinding) | type | ×1 | ×2 | One notable fact of the recent waves in words, with the comparison behind it. `worse`/`better`: against the baseline;… | `src/frontend/lib/factory-answers/answers.ts:1212` |
| [`InsightLane`](lib/factory-answers/answers.ts.md#interface-InsightLane) | type | ×1 | ×6 | One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown. | `src/frontend/lib/factory-answers/answers.ts:1067` |
| [`InsightOutlier`](lib/factory-answers/answers.ts.md#interface-InsightOutlier) | type | ×1 | ×4 | An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `&lt;type>:&lt;id>`… | `src/frontend/lib/factory-answers/answers.ts:950` |
| [`InsightSummary`](lib/factory-answers/answers.ts.md#interface-InsightSummary) | type | ×1 | ×3 | What stands out in the waves begun from `from` to the answer's `at`, against those from `baselineFrom` to `from`. | `src/frontend/lib/factory-answers/answers.ts:1216-1231` |
| [`KanbanColumnId`](lib/domain/projects.ts.md#interface-KanbanColumnId) | type | ×1 | ×12 |  | `src/frontend/lib/domain/projects.ts:17` |
| [`LEVEL_RANGE`](lib/theme/customTheme.ts.md#interface-LEVEL_RANGE) | constant | ×1 | ×1 | Range of both surface levels in percent, without the middle grays: no text color reads well on them. | `src/frontend/lib/theme/customTheme.ts:13` |
| [`LatexBuild`](lib/domain/latex.ts.md#interface-LatexBuild) | type | ×1 | ×1 | `pdf_path`: the newest PDF on disk, from an earlier build when this one failed, null when none exists. | `src/frontend/lib/domain/latex.ts:11` |
| [`LatexPrimitive`](lib/domain/latex.ts.md#interface-LatexPrimitive) | type | ×1 | ×4 | One slide of a template set: `id` is `&lt;group>/&lt;name>`, `text` the frame to insert, `preview` the version of its preview… | `src/frontend/lib/domain/latex.ts:42` |
| [`LatexTemplates`](lib/domain/latex.ts.md#interface-LatexTemplates) | type | ×1 | ×2 | The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty. | `src/frontend/lib/domain/latex.ts:45` |
| [`LegacySessionItems`](lib/client/api/threads.ts.md#interface-LegacySessionItems) | interface | ×1 | ×2 |  | `src/frontend/lib/client/api/threads.ts:104-108` |
| [`LegacySessionItems`](lib/client/api/threads.ts.md#interface-LegacySessionItems) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`LiveNotice`](lib/client/state/liveThread.ts.md#interface-LiveNotice) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:24` |
| [`LiveNotice`](lib/client/state/liveThread.ts.md#interface-LiveNotice) | interface | ×1 | ×1 | A notice shown live, as a toast: from the harness or a tool server. | `src/frontend/lib/client/state/liveThread.ts:20-25` |
| [`LiveThread`](lib/client/state/liveThread.ts.md#interface-LiveThread) | re-export | ×1 | ×3 | from src/frontend/lib/client/state/liveThread.ts | `src/frontend/lib/client/index.ts:24` |
| [`LiveThread`](lib/client/state/liveThread.ts.md#interface-LiveThread) | interface | ×1 | ×3 |  | `src/frontend/lib/client/state/liveThread.ts:44-54` |
| [`MAX_HITS`](lib/findInPage.ts.md#interface-MAX_HITS) | constant | ×1 | ×2 |  | `src/frontend/lib/findInPage.ts:4` |
| [`MODAL`](lib/findInPage.ts.md#interface-MODAL) | constant | ×1 | ×1 |  | `src/frontend/lib/findInPage.ts:68` |
| [`MONTH_DAYS`](lib/domain/schedules.ts.md#interface-MONTH_DAYS) | constant | ×1 | ×1 | The days every month has: cron skips the months without a 29th, 30th or 31st. | `src/frontend/lib/domain/schedules.ts:38` |
| [`Machine`](lib/client/api/system.ts.md#interface-Machine) | type | ×1 | ×12 |  | `src/frontend/lib/client/api/system.ts:113` |
| [`Machine`](lib/client/api/system.ts.md#interface-Machine) | re-export | ×1 | ×12 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`MaybeKnown`](lib/domain/factory.ts.md#interface-MaybeKnown) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:205` |
| [`Model`](lib/domain/threads.ts.md#interface-Model) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:48` |
| [`MouseButton`](lib/client/streams/threadBrowser.ts.md#interface-MouseButton) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`MouseButton`](lib/client/streams/threadBrowser.ts.md#interface-MouseButton) | type | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:45` |
| [`NestedToolCall`](lib/domain/threads.ts.md#interface-NestedToolCall) | re-export | ×1 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`NewThread`](lib/client/api/threads.ts.md#interface-NewThread) | type | ×1 | ×3 | A new coding thread. | `src/frontend/lib/client/api/threads.ts:16` |
| [`NewThread`](lib/client/api/threads.ts.md#interface-NewThread) | re-export | ×1 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`NoticeAction`](lib/domain/threads.ts.md#interface-NoticeAction) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`NoticeAction`](lib/domain/threads.ts.md#interface-NoticeAction) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:34` |
| [`OpenedWorkbenchChat`](lib/client/api/workbench.ts.md#interface-OpenedWorkbenchChat) | interface | ×1 | ×6 | An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute… | `src/frontend/lib/client/api/workbench.ts:59-66` |
| [`OpenedWorkbenchChat`](lib/client/api/workbench.ts.md#interface-OpenedWorkbenchChat) | re-export | ×1 | ×6 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`OrchestrationOverhead`](lib/factory-answers/answers.ts.md#interface-OrchestrationOverhead) | type | ×1 | ×2 | Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to… | `src/frontend/lib/factory-answers/answers.ts:1026-1029` |
| [`Overrule`](lib/domain/decisions.ts.md#interface-Overrule) | type | ×1 | ×2 |  | `src/frontend/lib/domain/decisions.ts:6` |
| [`PASTEL_CHROMA`](lib/theme/customTheme.ts.md#interface-PASTEL_CHROMA) | constant | ×1 | ×4 | Accent strength a hue starts with when there was no accent. | `src/frontend/lib/theme/customTheme.ts:19` |
| [`PHONE_QUERY`](lib/settings/phoneStart.ts.md#interface-PHONE_QUERY) | constant | ×1 | ×2 |  | `src/frontend/lib/settings/phoneStart.ts:4` |
| [`PI_LITELLM_ID`](lib/models.ts.md#interface-PI_LITELLM_ID) | constant | ×1 | ×1 | Prefix of a Pi model in stored selectors: `litellm_proxy/&lt;pi-provider>/&lt;id>`. | `src/frontend/lib/models.ts:5` |
| [`PI_MODEL_SOURCE`](lib/models.ts.md#interface-PI_MODEL_SOURCE) | constant | ×1 | ×2 | `source` of the catalog row that holds the models picked from Pi. | `src/frontend/lib/models.ts:7` |
| [`PRESETS`](lib/theme/customTheme.ts.md#interface-PRESETS) | constant | ×1 | ×1 |  | `src/frontend/lib/theme/customTheme.ts:30-39` |
| [`PacedRuns`](lib/client/streams/pacedRuns.ts.md#interface-PacedRuns) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/pacedRuns.ts | `src/frontend/lib/client/index.ts:16` |
| [`PacedRuns`](lib/client/streams/pacedRuns.ts.md#interface-PacedRuns) | interface | ×1 | ×1 |  | `src/frontend/lib/client/streams/pacedRuns.ts:6-11` |
| [`PanelSection`](lib/client/api/findings.ts.md#interface-PanelSection) | type | ×1 | ×1 | A collapsed section, filled only when asked for. | `src/frontend/lib/client/api/findings.ts:15` |
| [`PanelSection`](lib/client/api/findings.ts.md#interface-PanelSection) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`ParallelismInsight`](lib/factory-answers/answers.ts.md#interface-ParallelismInsight) | type | ×1 | ×2 |  | `src/frontend/lib/factory-answers/answers.ts:1033` |
| [`PathTreeNode`](lib/pathTree.ts.md#interface-PathTreeNode) | interface | ×1 | ×3 |  | `src/frontend/lib/pathTree.ts:5-10` |
| [`PickerKind`](lib/perf/interactions.ts.md#interface-PickerKind) | re-export | ×1 | ×3 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:13` |
| [`PickerKind`](lib/perf/interactions.ts.md#interface-PickerKind) | type | ×1 | ×3 |  | `src/frontend/lib/perf/interactions.ts:8` |
| [`PluginEntry`](lib/client/api/plugins.ts.md#interface-PluginEntry) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/plugins.ts:5` |
| [`PluginEntry`](lib/client/api/plugins.ts.md#interface-PluginEntry) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/plugins.ts | `src/frontend/lib/client/index.ts:9` |
| [`PreparedWorkbench`](lib/client/api/workbench.ts.md#interface-PreparedWorkbench) | interface | ×1 | ×2 |  | `src/frontend/lib/client/api/workbench.ts:7-10` |
| [`PreparedWorkbench`](lib/client/api/workbench.ts.md#interface-PreparedWorkbench) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`ProjectData`](lib/domain/projects.ts.md#interface-ProjectData) | type | ×1 | ×4 |  | `src/frontend/lib/domain/projects.ts:21` |
| [`PromptMeta`](lib/domain/types.ts.md#interface-PromptMeta) | type | ×1 | ×2 |  | `src/frontend/lib/domain/types.ts:154` |
| [`ProviderEventKind`](lib/factory-answers/answers.ts.md#interface-ProviderEventKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:987` |
| [`ProviderUsageReport`](lib/domain/types.ts.md#interface-ProviderUsageReport) | type | ×1 | ×5 |  | `src/frontend/lib/domain/types.ts:152` |
| [`RATE_LIMIT_WAIT_REASON`](lib/factory-answers/answers.ts.md#interface-RATE_LIMIT_WAIT_REASON) | constant | ×1 | ×1 | Starts the reason of a `running` task whose coder waits for the provider's rate limit; the time it goes on follows. | `src/frontend/lib/factory-answers/answers.ts:167` |
| [`RUNTIME_PARTS`](lib/factory-answers/answers.ts.md#interface-RUNTIME_PARTS) | constant | ×1 | ×1 | A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`. | `src/frontend/lib/factory-answers/answers.ts:1005` |
| [`RemoveTurnOptions`](lib/client/api/threads.ts.md#interface-RemoveTurnOptions) | interface | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:211-214` |
| [`RemoveTurnOptions`](lib/client/api/threads.ts.md#interface-RemoveTurnOptions) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`ReplyTextSink`](lib/chatTurn.ts.md#interface-ReplyTextSink) | interface | ×1 | ×1 | Takes the reply's text as it streams and hands it over at its own pace. | `src/frontend/lib/chatTurn.ts:64-70` |
| [`ResourceFamily`](lib/client/state/resource.ts.md#interface-ResourceFamily) | re-export | ×1 | ×5 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`ResourceFamily`](lib/client/state/resource.ts.md#interface-ResourceFamily) | interface | ×1 | ×5 | One resource per key, created on first use. | `src/frontend/lib/client/state/resource.ts:203-207` |
| [`RoleContext`](lib/factory-answers/answers.ts.md#interface-RoleContext) | type | ×1 | ×3 | Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no… | `src/frontend/lib/factory-answers/answers.ts:997-1002` |
| [`RoleInsight`](lib/factory-answers/answers.ts.md#interface-RoleInsight) | interface | ×1 | ×2 | One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a… | `src/frontend/lib/factory-answers/answers.ts:952-965` |
| [`RoleWaiting`](lib/factory-answers/answers.ts.md#interface-RoleWaiting) | type | ×1 | ×3 | waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first. | `src/frontend/lib/factory-answers/answers.ts:1041` |
| [`RouteEnds`](lib/domain/edgeRouting.ts.md#interface-RouteEnds) | interface | ×1 | ×1 | Two cards a route joins. | `src/frontend/lib/domain/edgeRouting.ts:116` |
| [`RouteInput`](lib/domain/edgeRouting.ts.md#interface-RouteInput) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/edgeRouting.ts:44-48` |
| [`RouterName`](lib/domain/edgeRouting.ts.md#interface-RouterName) | type | ×1 | ×2 | "settled" routes whole diagrams, "quick" the few connections a drag moves, which must not wait behind a whole diagram. | `src/frontend/lib/domain/edgeRouting.ts:54` |
| [`RuntimeBreakdown`](lib/factory-answers/answers.ts.md#interface-RuntimeBreakdown) | type | ×1 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:1009-1015` |
| [`SESSION_WAVE_PARTS`](lib/client/state/factoryViews.ts.md#interface-SESSION_WAVE_PARTS) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryViews.ts | `src/frontend/lib/client/index.ts:22` |
| [`SESSION_WAVE_PARTS`](lib/client/state/factoryViews.ts.md#interface-SESSION_WAVE_PARTS) | constant | ×1 | ×1 | The parts of `waves.list` a session's readers show. | `src/frontend/lib/client/state/factoryViews.ts:16` |
| [`SEVERITY_NAMES`](lib/domain/severities.ts.md#interface-SEVERITY_NAMES) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/severities.ts:8` |
| [`STROKE_OPTIONS`](lib/drawing.ts.md#interface-STROKE_OPTIONS) | constant | ×1 | ×1 |  | `src/frontend/lib/drawing.ts:47-52` |
| [`ScheduleDraft`](lib/domain/schedules.ts.md#interface-ScheduleDraft) | interface | ×1 | ×4 | What the form holds; only the fields of its `frequency` count. | `src/frontend/lib/domain/schedules.ts:14-28` |
| [`ScoutState`](lib/factory-answers/answers.ts.md#interface-ScoutState) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:258` |
| [`SearchKind`](lib/perf/interactions.ts.md#interface-SearchKind) | re-export | ×1 | ×1 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:13` |
| [`SearchKind`](lib/perf/interactions.ts.md#interface-SearchKind) | type | ×1 | ×1 |  | `src/frontend/lib/perf/interactions.ts:9` |
| [`SearchResult`](lib/repo-map/palette-lib.ts.md#interface-SearchResult) | interface | ×1 | ×1 |  | `src/frontend/lib/repo-map/palette-lib.ts:20-28` |
| [`SelectionSource`](../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-SelectionSource) | re-export | ×1 | ×2 | from packages/memory-store/ts/repo_map/visualize/types.ts | `src/frontend/lib/domain/repoMap.ts:2` |
| [`SendMode`](lib/domain/threads.ts.md#interface-SendMode) | re-export | ×1 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`SendMode`](lib/domain/threads.ts.md#interface-SendMode) | type | ×1 | ×2 | `prompt` starts a turn, `steer` goes into the running one, `followUp` waits for it to end. | `src/frontend/lib/domain/threads.ts:251` |
| [`SessionFigures`](lib/factory-answers/answers.ts.md#interface-SessionFigures) | interface | ×1 | ×1 | What an agent's session files give, summed over its sessions. | `src/frontend/lib/factory-answers/answers.ts:799-820` |
| [`SessionNode`](lib/client/state/sessionRows.ts.md#interface-SessionNode) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`SessionNode`](lib/client/state/sessionRows.ts.md#interface-SessionNode) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:35-38` |
| [`ShapeFill`](lib/domain/canvasDocument.ts.md#interface-ShapeFill) | type | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:76` |
| [`ShareAccess`](lib/client/api/shareLinks.ts.md#interface-ShareAccess) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:9` |
| [`ShareAccess`](lib/client/api/shareLinks.ts.md#interface-ShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`ShareTarget`](lib/client/api/shareLinks.ts.md#interface-ShareTarget) | type | ×1 | ×2 | One shareable resource of the owner: a document key or an asset path. | `src/frontend/lib/client/api/shareLinks.ts:12` |
| [`ShareTarget`](lib/client/api/shareLinks.ts.md#interface-ShareTarget) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`SharedResource`](lib/client/api/shareLinks.ts.md#interface-SharedResource) | type | ×1 | ×1 | What a link opens and how. Only the resource's name is shown, never the owner's key. | `src/frontend/lib/client/api/shareLinks.ts:15` |
| [`SharedResource`](lib/client/api/shareLinks.ts.md#interface-SharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`ShellRun`](lib/domain/threads.ts.md#interface-ShellRun) | interface | ×1 | ×2 | A finished `!` or `!!` run; `context`: its output is for the agent too, `contextPending` until the next message took it… | `src/frontend/lib/domain/threads.ts:351-359` |
| [`SignInQuestion`](lib/client/api/logins.ts.md#interface-SignInQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/logins.ts:9` |
| [`SignInQuestion`](lib/client/api/logins.ts.md#interface-SignInQuestion) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`SkillSummary`](lib/domain/threads.ts.md#interface-SkillSummary) | type | ×1 | ×1 | A skill of the user's library, called as `$&lt;name>`. | `src/frontend/lib/domain/threads.ts:248` |
| [`SpecificationOutcome`](lib/factory-answers/answers.ts.md#interface-SpecificationOutcome) | type | ×1 | ×4 | A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null… | `src/frontend/lib/factory-answers/answers.ts:1059-1065` |
| [`StandstillFigure`](lib/factory-answers/answers.ts.md#interface-StandstillFigure) | type | ×1 | ×5 | The standstills of a plan ("" without one) by one cause that began in one week; `ms`: summed. | `src/frontend/lib/factory-answers/answers.ts:1287-1294` |
| [`StandstillInsight`](lib/factory-answers/answers.ts.md#interface-StandstillInsight) | type | ×1 | ×1 | How often and how long waves stood still: stretches of at least 5 minutes in which nothing of a wave ran, nobody was… | `src/frontend/lib/factory-answers/answers.ts:1296-1302` |
| [`State`](lib/factory-answers/answers.ts.md#interface-State) | type | ×1 | ×1 | `waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a task… | `src/frontend/lib/factory-answers/answers.ts:30` |
| [`StoreItemIdentity`](lib/client/api/library.ts.md#interface-StoreItemIdentity) | type | ×1 | ×2 | What tells an item from every other, installed or not. | `src/frontend/lib/client/api/library.ts:11` |
| [`StoreItemIdentity`](lib/client/api/library.ts.md#interface-StoreItemIdentity) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`StoreItemKind`](lib/client/api/library.ts.md#interface-StoreItemKind) | type | ×1 | ×2 |  | `src/frontend/lib/client/api/library.ts:9` |
| [`StoreItemKind`](lib/client/api/library.ts.md#interface-StoreItemKind) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`SummaryWave`](lib/factory-answers/answers.ts.md#interface-SummaryWave) | type | ×1 | ×1 | A wave a finding or the costliest list names; `figure`: its own figure in words. | `src/frontend/lib/factory-answers/answers.ts:1210` |
| [`TEXT_DEFAULT_HEIGHT`](lib/domain/canvasDocument.ts.md#interface-TEXT_DEFAULT_HEIGHT) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:13` |
| [`TEXT_DEFAULT_WIDTH`](lib/domain/canvasDocument.ts.md#interface-TEXT_DEFAULT_WIDTH) | constant | ×1 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:12` |
| [`TaskDefinition`](lib/domain/schedules.ts.md#interface-TaskDefinition) | type | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:7` |
| [`TaskRun`](lib/domain/schedules.ts.md#interface-TaskRun) | type | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:8` |
| [`ThreadBrowserSession`](lib/client/streams/threadBrowser.ts.md#interface-ThreadBrowserSession) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`ThreadBrowserSession`](lib/client/streams/threadBrowser.ts.md#interface-ThreadBrowserSession) | interface | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:74-86` |
| [`ThreadCommand`](lib/domain/threads.ts.md#interface-ThreadCommand) | re-export | ×1 | ×3 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadContextFold`](lib/domain/threads.ts.md#interface-ThreadContextFold) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadContextFold`](lib/domain/threads.ts.md#interface-ThreadContextFold) | type | ×1 | ×1 | A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first. | `src/frontend/lib/domain/threads.ts:173-182` |
| [`ThreadId`](lib/domain/threads.ts.md#interface-ThreadId) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadStatus`](lib/domain/threads.ts.md#interface-ThreadStatus) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadUsage`](lib/domain/threads.ts.md#interface-ThreadUsage) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`ThreadUsage`](lib/domain/threads.ts.md#interface-ThreadUsage) | type | ×1 | ×1 | The thread's token and cost sums; `costUsd` is null when the harness reports none. | `src/frontend/lib/domain/threads.ts:72` |
| [`ToolFailures`](lib/factory-answers/answers.ts.md#interface-ToolFailures) | type | ×1 | ×2 | Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures. | `src/frontend/lib/factory-answers/answers.ts:1036` |
| [`ToolInputShare`](lib/factory-answers/answers.ts.md#interface-ToolInputShare) | type | ×1 | ×2 | Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first. | `src/frontend/lib/factory-answers/answers.ts:1023` |
| [`TopicEdit`](lib/domain/memory.ts.md#interface-TopicEdit) | type | ×1 | ×1 | One edit of a batch; `expect` on update is the text last seen, a different stored text fails with `conflict`. | `src/frontend/lib/domain/memory.ts:16-21` |
| [`TreeRow`](lib/repo-map/sidebar-lib.ts.md#interface-TreeRow) | interface | ×1 | ×5 |  | `src/frontend/lib/repo-map/sidebar-lib.ts:13-17` |
| [`TurnId`](lib/domain/threads.ts.md#interface-TurnId) | re-export | ×1 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/index.ts:30` |
| [`TurnId`](lib/domain/threads.ts.md#interface-TurnId) | type | ×1 | ×2 |  | `src/frontend/lib/domain/threads.ts:20` |
| [`TwoFingerGesture`](lib/twoFingerGesture.ts.md#interface-TwoFingerGesture) | interface | ×1 | ×1 |  | `src/frontend/lib/twoFingerGesture.ts:9-16` |
| [`UiPart`](lib/domain/threads.ts.md#interface-UiPart) | type | ×1 | ×1 | Tool output for people, which the agent never reads; `at` is an ISO time. | `src/frontend/lib/domain/threads.ts:215` |
| [`UnsavedEdit`](lib/storage.ts.md#interface-UnsavedEdit) | interface | ×1 | ×1 | An unsaved edit of a file and the stored text it began from. | `src/frontend/lib/storage.ts:96` |
| [`UsageBreakdownView`](lib/domain/usageReport.ts.md#interface-UsageBreakdownView) | type | ×1 | ×1 |  | `src/frontend/lib/domain/usageReport.ts:7` |
| [`UsageGranularity`](lib/domain/usageReport.ts.md#interface-UsageGranularity) | type | ×1 | ×2 |  | `src/frontend/lib/domain/usageReport.ts:5` |
| [`UsageMetricView`](lib/domain/usageReport.ts.md#interface-UsageMetricView) | type | ×1 | ×1 |  | `src/frontend/lib/domain/usageReport.ts:6` |
| [`UsageReport`](lib/domain/usageReport.ts.md#interface-UsageReport) | interface | ×1 | ×5 |  | `src/frontend/lib/domain/usageReport.ts:9-38` |
| [`UsageReset`](lib/client/api/system.ts.md#interface-UsageReset) | type | ×1 | ×4 |  | `src/frontend/lib/client/api/system.ts:19` |
| [`UsageReset`](lib/client/api/system.ts.md#interface-UsageReset) | re-export | ×1 | ×4 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`UsageTimeRange`](lib/domain/usageReport.ts.md#interface-UsageTimeRange) | type | ×1 | ×3 |  | `src/frontend/lib/domain/usageReport.ts:4` |
| [`VaultAccessEntry`](lib/client/api/vaultAccess.ts.md#interface-VaultAccessEntry) | type | ×1 | ×2 |  | `src/frontend/lib/client/api/vaultAccess.ts:5` |
| [`VaultAccessEntry`](lib/client/api/vaultAccess.ts.md#interface-VaultAccessEntry) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/vaultAccess.ts | `src/frontend/lib/client/index.ts:9` |
| [`WaveTable`](lib/factory-answers/answers.ts.md#interface-WaveTable) | interface | ×1 | ×2 |  | `src/frontend/lib/factory-answers/answers.ts:907-919` |
| [`WaveTableRow`](lib/factory-answers/answers.ts.md#interface-WaveTableRow) | interface | ×1 | ×5 | One agent of a wave. | `src/frontend/lib/factory-answers/answers.ts:870-890` |
| [`WheelGestures`](lib/wheelGestures.ts.md#interface-WheelGestures) | interface | ×1 | ×1 |  | `src/frontend/lib/wheelGestures.ts:34-43` |
| [`WorkAction`](lib/factory-answers/generated-answers.ts.md#interface-WorkAction) | re-export | ×1 | ×2 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkAction`](lib/factory-answers/generated-answers.ts.md#interface-WorkAction) | type | ×1 | ×2 | What the owner may do to the node now through `brainstorm.call`. `edit_links`: only in answers of older releases, no… | `src/frontend/lib/factory-answers/generated-answers.ts:214` |
| [`WorkKind`](lib/factory-answers/generated-answers.ts.md#interface-WorkKind) | re-export | ×1 | ×1 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkKind`](lib/factory-answers/generated-answers.ts.md#interface-WorkKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/generated-answers.ts:178` |
| [`WorkLink`](lib/factory-answers/generated-answers.ts.md#interface-WorkLink) | re-export | ×1 | ×1 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkLink`](lib/factory-answers/generated-answers.ts.md#interface-WorkLink) | type | ×1 | ×1 | `fulfilled`: the dependency no longer holds the node back; for a wave, no longer its next step (its start, then its… | `src/frontend/lib/factory-answers/generated-answers.ts:207-211` |
| [`WorkState`](lib/factory-answers/generated-answers.ts.md#interface-WorkState) | re-export | ×1 | ×6 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkState`](lib/factory-answers/generated-answers.ts.md#interface-WorkState) | type | ×1 | ×6 | draft: a plan the owner has not approved. parked: such a plan set aside by the owner. waiting: starts by itself once… | `src/frontend/lib/factory-answers/generated-answers.ts:189` |
| [`WorkspaceJob`](lib/client/state/sessionRows.ts.md#interface-WorkspaceJob) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`WorkspaceJob`](lib/client/state/sessionRows.ts.md#interface-WorkspaceJob) | type | ×1 | ×1 | The review or merge of a session's work that runs, or is due, without its agent. | `src/frontend/lib/client/state/sessionRows.ts:41` |
| [`Worktree`](lib/domain/files.ts.md#interface-Worktree) | type | ×1 | ×10 |  | `src/frontend/lib/domain/files.ts:44` |
| [`WorktreeList`](lib/domain/files.ts.md#interface-WorktreeList) | type | ×1 | ×1 | A mount's worktrees; `is_clone`: the mount holds a `.git` folder, only clones have worktrees. | `src/frontend/lib/domain/files.ts:47` |
| [`ZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-ZettelkastenNote) | type | ×1 | ×1 | A note with its Markdown text. | `src/frontend/lib/client/api/zettelkasten.ts:8` |
| [`ZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-ZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`accentFill`](lib/theme/customTheme.ts.md#interface-accentFill) | constant | ×1 | ×5 | The accent's fill at a strength of 0 to 100 percent. | `src/frontend/lib/theme/customTheme.ts:206` |
| [`addDocument`](lib/client/api/documents.ts.md#interface-addDocument) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/documents.ts:30-32` |
| [`addDocument`](lib/client/api/documents.ts.md#interface-addDocument) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:9` |
| [`addProjectCard`](lib/client/api/projects.ts.md#interface-addProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:39-42` |
| [`addProjectCard`](lib/client/api/projects.ts.md#interface-addProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`addRootFilesToProject`](lib/client/api/documents.ts.md#interface-addRootFilesToProject) | function | ×1 | ×1 | Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders… | `src/frontend/lib/client/api/documents.ts:14-16` |
| [`addRootFilesToProject`](lib/client/api/documents.ts.md#interface-addRootFilesToProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/index.ts:9` |
| [`announceFileClosed`](lib/client/state/fileEvents.ts.md#interface-announceFileClosed) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`announceFileClosed`](lib/client/state/fileEvents.ts.md#interface-announceFileClosed) | function | ×1 | ×1 | Tell every `onFileClosed` listener that no tab shows the file at `path` any more. | `src/frontend/lib/client/state/fileEvents.ts:74-76` |
| [`announceThread`](lib/client/api/threads.ts.md#interface-announceThread) | function | ×1 | ×1 | Have the backend prepare the thread the user is about to start; it answers before the preparation is done. | `src/frontend/lib/client/api/threads.ts:65-67` |
| [`announceThread`](lib/client/api/threads.ts.md#interface-announceThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`answerSignIn`](lib/client/api/logins.ts.md#interface-answerSignIn) | function | ×1 | ×1 | Answer an open question; rejects with ApiError 409 when it is no longer open. | `src/frontend/lib/client/api/logins.ts:27-29` |
| [`answerSignIn`](lib/client/api/logins.ts.md#interface-answerSignIn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`answerThreadDialog`](lib/client/api/threads.ts.md#interface-answerThreadDialog) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:206-209` |
| [`answerThreadDialog`](lib/client/api/threads.ts.md#interface-answerThreadDialog) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`answerThreadSecret`](lib/client/api/threads.ts.md#interface-answerThreadSecret) | function | ×1 | ×1 | Answer with a `bw://` or `op://` reference, which the backend resolves, or the literal value; rejects with ApiError 422… | `src/frontend/lib/client/api/threads.ts:287-292` |
| [`answerThreadSecret`](lib/client/api/threads.ts.md#interface-answerThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`apiWsUrl`](lib/client/urls.ts.md#interface-apiWsUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`apiWsUrl`](lib/client/urls.ts.md#interface-apiWsUrl) | function | ×1 | ×1 | WebSocket URL of the backend route at `path`, which starts with a slash below `/api`. | `src/frontend/lib/client/urls.ts:73-75` |
| [`applyCanvasMutations`](lib/domain/canvasDocument.ts.md#interface-applyCanvasMutations) | function | ×1 | ×3 | Copy of `document` with the upserts and deletes applied in order; unaffected collections stay the same arrays. | `src/frontend/lib/domain/canvasDocument.ts:166-182` |
| [`applyCustomTheme`](lib/theme/customTheme.ts.md#interface-applyCustomTheme) | function | ×1 | ×4 | Shows `theme` on `&lt;html>` at once, null the app's own look; `data-palette` follows once the colors rest, for views that… | `src/frontend/lib/theme/customTheme.ts:279-285` |
| [`approveThreadPasskey`](lib/client/api/threads.ts.md#interface-approveThreadPasskey) | function | ×1 | ×1 | Approve a passkey request; rejects with ApiError 422 and the reason when the vault cannot be used now. | `src/frontend/lib/client/api/threads.ts:295-298` |
| [`approveThreadPasskey`](lib/client/api/threads.ts.md#interface-approveThreadPasskey) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`archiveThread`](lib/client/api/threads.ts.md#interface-archiveThread) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:184-186` |
| [`archiveThread`](lib/client/api/threads.ts.md#interface-archiveThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`areaAt`](lib/findInPage.ts.md#interface-areaAt) | function | ×1 | ×1 | The innermost area around `target`, undefined for what floats over the page, e.g. a menu. | `src/frontend/lib/findInPage.ts:79-81` |
| [`areaBox`](lib/findInPage.ts.md#interface-areaBox) | function | ×1 | ×1 | The box of an area, of the shown tab for the main one. | `src/frontend/lib/findInPage.ts:84-87` |
| [`arrowHeadPath`](lib/domain/edgeRouting.ts.md#interface-arrowHeadPath) | function | ×1 | ×1 | Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side. | `src/frontend/lib/domain/edgeRouting.ts:309-316` |
| [`bendThrough`](lib/domain/edgeBend.ts.md#interface-bendThrough) | constant | ×1 | ×3 | The bend that makes a connection pass level with `point`. | `src/frontend/lib/domain/edgeBend.ts:29` |
| [`bendThrough`](lib/domain/edgeBend.ts.md#interface-bendThrough) | re-export | ×1 | ×3 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`boundsOverlap`](lib/drawing.ts.md#interface-boundsOverlap) | function | ×1 | ×1 | Whether two spaces share any point, touching edges included. | `src/frontend/lib/drawing.ts:125-127` |
| [`browseDirectories`](lib/client/api/fileroots.ts.md#interface-browseDirectories) | function | ×1 | ×1 | List a backend directory for picking a workspace; `~` is the backend user's home. | `src/frontend/lib/client/api/fileroots.ts:60-62` |
| [`browseDirectories`](lib/client/api/fileroots.ts.md#interface-browseDirectories) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`browserTimezone`](lib/domain/schedules.ts.md#interface-browserTimezone) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:42` |
| [`buildLatex`](lib/client/api/latex.ts.md#interface-buildLatex) | function | ×1 | ×1 | Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError… | `src/frontend/lib/client/api/latex.ts:6-8` |
| [`buildLatex`](lib/client/api/latex.ts.md#interface-buildLatex) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`buildPathTree`](lib/pathTree.ts.md#interface-buildPathTree) | function | ×1 | ×1 |  | `src/frontend/lib/pathTree.ts:30-50` |
| [`cacheHitRateOf`](lib/client/state/threadUsage.ts.md#interface-cacheHitRateOf) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadUsage.ts | `src/frontend/lib/client/index.ts:31` |
| [`cacheHitRateOf`](lib/client/state/threadUsage.ts.md#interface-cacheHitRateOf) | function | ×1 | ×1 | Share of the prompt tokens served from cache, null while there are none. | `src/frontend/lib/client/state/threadUsage.ts:53-56` |
| [`callPluginAction`](lib/client/api/plugins.ts.md#interface-callPluginAction) | function | ×1 | ×1 | The JSON result of `action`; a failure rejects with an `ApiError` that carries the plugin's message. | `src/frontend/lib/client/api/plugins.ts:18-21` |
| [`callPluginAction`](lib/client/api/plugins.ts.md#interface-callPluginAction) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/plugins.ts | `src/frontend/lib/client/index.ts:9` |
| [`cancelSignIn`](lib/client/api/logins.ts.md#interface-cancelSignIn) | function | ×1 | ×1 | Resolves once the sign-in has ended; one cancelled at the last moment can still be `done`. | `src/frontend/lib/client/api/logins.ts:32-34` |
| [`cancelSignIn`](lib/client/api/logins.ts.md#interface-cancelSignIn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`canvasLead`](lib/workbenchLead.ts.md#interface-canvasLead) | function | ×1 | ×1 |  | `src/frontend/lib/workbenchLead.ts:25-27` |
| [`catalogOffering`](lib/models.ts.md#interface-catalogOffering) | function | ×1 | ×1 | `models` with only the entries whose gateway id is in `gatewayIds`, for a pick list of what a runtime offers. | `src/frontend/lib/models.ts:32-39` |
| [`chatFileUrl`](lib/client/urls.ts.md#interface-chatFileUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`chatFileUrl`](lib/client/urls.ts.md#interface-chatFileUrl) | function | ×1 | ×1 |  | `src/frontend/lib/client/urls.ts:43-45` |
| [`choiceOnServedHarness`](lib/domain/threads.ts.md#interface-choiceOnServedHarness) | function | ×1 | ×1 | A stored model choice as Pi serves it: one on the retired Claude harness becomes Pi's `anthropic/&lt;slug>`, any other is… | `src/frontend/lib/domain/threads.ts:338-345` |
| [`chooseTexRoot`](lib/client/api/latex.ts.md#interface-chooseTexRoot) | function | ×1 | ×1 | Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project. | `src/frontend/lib/client/api/latex.ts:36-38` |
| [`chooseTexRoot`](lib/client/api/latex.ts.md#interface-chooseTexRoot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`cloneFileRoot`](lib/client/api/fileroots.ts.md#interface-cloneFileRoot) | function | ×1 | ×1 | Clone an https or ssh git link into `~/git/&lt;repository>` on the backend host and mount it. | `src/frontend/lib/client/api/fileroots.ts:51-53` |
| [`cloneFileRoot`](lib/client/api/fileroots.ts.md#interface-cloneFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`composeUserMessage`](lib/chatTurn.ts.md#interface-composeUserMessage) | function | ×1 | ×1 | A question as the model reads it; one of nothing but attachments asks for their review. | `src/frontend/lib/chatTurn.ts:41-44` |
| [`connectionState`](lib/client/streams/connection.ts.md#interface-connectionState) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/connection.ts | `src/frontend/lib/client/index.ts:13` |
| [`connectionState`](lib/client/streams/connection.ts.md#interface-connectionState) | function | ×1 | ×1 | The worst state among streams with subscribers, `open` when none has any. | `src/frontend/lib/client/streams/connection.ts:94-98` |
| [`createArchitectureSource`](lib/client/api/architecture.ts.md#interface-createArchitectureSource) | function | ×1 | ×1 | Adds a source file exactly as named, empty: for writing `.c4` by hand. | `src/frontend/lib/client/api/architecture.ts:38-41` |
| [`createArchitectureSource`](lib/client/api/architecture.ts.md#interface-createArchitectureSource) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:9` |
| [`createBranch`](lib/client/api/chat.ts.md#interface-createBranch) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:79-81` |
| [`createBranch`](lib/client/api/chat.ts.md#interface-createBranch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`createOCRStream`](lib/client/api/system.ts.md#interface-createOCRStream) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:95-100` |
| [`createOCRStream`](lib/client/api/system.ts.md#interface-createOCRStream) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`createProject`](lib/client/api/projects.ts.md#interface-createProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:23-25` |
| [`createProject`](lib/client/api/projects.ts.md#interface-createProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`createPrompt`](lib/client/api/models.ts.md#interface-createPrompt) | function | ×1 | ×1 | Store the new prompt `slug`, rejected with 409 when the slug is taken. | `src/frontend/lib/client/api/models.ts:50-52` |
| [`createPrompt`](lib/client/api/models.ts.md#interface-createPrompt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`createResource`](lib/client/state/resource.ts.md#interface-createResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`createResource`](lib/client/state/resource.ts.md#interface-createResource) | function | ×1 | ×1 | Share `read`'s result between every caller and subscriber. | `src/frontend/lib/client/state/resource.ts:59-200` |
| [`createScheduledTask`](lib/client/api/schedules.ts.md#interface-createScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:11-13` |
| [`createScheduledTask`](lib/client/api/schedules.ts.md#interface-createScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`createShare`](lib/client/api/shareLinks.ts.md#interface-createShare) | function | ×1 | ×1 | Issue the target's link secret, replacing any previous link. The backend never shows it again. | `src/frontend/lib/client/api/shareLinks.ts:27-29` |
| [`createShare`](lib/client/api/shareLinks.ts.md#interface-createShare) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`createTexProjectFile`](lib/client/api/latex.ts.md#interface-createTexProjectFile) | function | ×1 | ×1 | Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path. | `src/frontend/lib/client/api/latex.ts:41-44` |
| [`createTexProjectFile`](lib/client/api/latex.ts.md#interface-createTexProjectFile) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`createTextDraftStore`](lib/draftStore.ts.md#interface-createTextDraftStore) | function | ×1 | ×1 |  | `src/frontend/lib/draftStore.ts:98-106` |
| [`createWorkbenchDocument`](lib/client/api/workbench.ts.md#interface-createWorkbenchDocument) | function | ×1 | ×1 | Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path. | `src/frontend/lib/client/api/workbench.ts:22-25` |
| [`createWorkbenchDocument`](lib/client/api/workbench.ts.md#interface-createWorkbenchDocument) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`createWorktree`](lib/client/api/git.ts.md#interface-createWorktree) | function | ×1 | ×1 | Pull `base`, then branch worktree `name` off it, returns the new worktree's path. | `src/frontend/lib/client/api/git.ts:12-14` |
| [`createWorktree`](lib/client/api/git.ts.md#interface-createWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`createZettelkastenFolder`](lib/client/api/zettelkasten.ts.md#interface-createZettelkastenFolder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:47-49` |
| [`createZettelkastenFolder`](lib/client/api/zettelkasten.ts.md#interface-createZettelkastenFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`dayAndTime`](lib/domain/schedules.ts.md#interface-dayAndTime) | function | ×1 | ×4 | `Today 08:00`, `Tomorrow 08:00`, `Mon 08:00` within six days, else `12 May 08:00`, on this browser's clocks. | `src/frontend/lib/domain/schedules.ts:92-102` |
| [`decidedResource`](lib/client/state/threadLists.ts.md#interface-decidedResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadLists.ts | `src/frontend/lib/client/index.ts:29` |
| [`decidedResource`](lib/client/state/threadLists.ts.md#interface-decidedResource) | constant | ×1 | ×1 | The decisions taken for the owner by the session they were taken in, newest first. | `src/frontend/lib/client/state/threadLists.ts:17` |
| [`declineThreadSecret`](lib/client/api/threads.ts.md#interface-declineThreadSecret) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:300-303` |
| [`declineThreadSecret`](lib/client/api/threads.ts.md#interface-declineThreadSecret) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteArchitectureSources`](lib/client/api/architecture.ts.md#interface-deleteArchitectureSources) | function | ×1 | ×1 | Deletes the files together, rejected while the remaining files still use what they declare. | `src/frontend/lib/client/api/architecture.ts:44-47` |
| [`deleteArchitectureSources`](lib/client/api/architecture.ts.md#interface-deleteArchitectureSources) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteProject`](lib/client/api/projects.ts.md#interface-deleteProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:27-29` |
| [`deleteProject`](lib/client/api/projects.ts.md#interface-deleteProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteProjectCard`](lib/client/api/projects.ts.md#interface-deleteProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:49-52` |
| [`deleteProjectCard`](lib/client/api/projects.ts.md#interface-deleteProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`deletePrompt`](lib/client/api/models.ts.md#interface-deletePrompt) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:59-61` |
| [`deletePrompt`](lib/client/api/models.ts.md#interface-deletePrompt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteScheduledTask`](lib/client/api/schedules.ts.md#interface-deleteScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:27-29` |
| [`deleteScheduledTask`](lib/client/api/schedules.ts.md#interface-deleteScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteWorktreeBranch`](lib/client/api/git.ts.md#interface-deleteWorktreeBranch) | function | ×1 | ×1 | Throws ApiError 409 when the branch is not fully merged and `force` is off. | `src/frontend/lib/client/api/git.ts:27-30` |
| [`deleteWorktreeBranch`](lib/client/api/git.ts.md#interface-deleteWorktreeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteZettelkastenFolder`](lib/client/api/zettelkasten.ts.md#interface-deleteZettelkastenFolder) | function | ×1 | ×1 | Delete an empty folder; one that holds anything is refused. | `src/frontend/lib/client/api/zettelkasten.ts:56-58` |
| [`deleteZettelkastenFolder`](lib/client/api/zettelkasten.ts.md#interface-deleteZettelkastenFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`deleteZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-deleteZettelkastenNote) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:23-25` |
| [`deleteZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-deleteZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`deviceHeaders`](lib/client/http/deviceId.ts.md#interface-deviceHeaders) | function | ×1 | ×1 |  | `src/frontend/lib/client/http/deviceId.ts:10-12` |
| [`deviceHeaders`](lib/client/http/deviceId.ts.md#interface-deviceHeaders) | re-export | ×1 | ×1 | from src/frontend/lib/client/http/deviceId.ts | `src/frontend/lib/client/index.ts:6` |
| [`diagramTextMeasure`](lib/diagramDrawing.ts.md#interface-diagramTextMeasure) | function | ×1 | ×1 | Gives a text's width at `diagramFontSize`. | `src/frontend/lib/diagramDrawing.ts:229-234` |
| [`diffEntities`](lib/domain/canvasDocument.ts.md#interface-diffEntities) | function | ×1 | ×1 | The entities that differ between two lists, ignoring those `same` calls equal. Changed and new ones come first in… | `src/frontend/lib/domain/canvasDocument.ts:332-349` |
| [`dismissFindings`](lib/client/api/findings.ts.md#interface-dismissFindings) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:34-36` |
| [`dismissFindings`](lib/client/api/findings.ts.md#interface-dismissFindings) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`displayName`](lib/domain/projects.ts.md#interface-displayName) | function | ×1 | ×1 | The display name project `slug` gives its file `path`, undefined when it has none. | `src/frontend/lib/domain/projects.ts:32-34` |
| [`draftOf`](lib/domain/schedules.ts.md#interface-draftOf) | function | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:55-73` |
| [`drawingOf`](lib/domain/canvasDocument.ts.md#interface-drawingOf) | function | ×1 | ×3 | The strokes and shapes in `ids`, with the connections that lead from one of these shapes to another. | `src/frontend/lib/domain/canvasDocument.ts:196-202` |
| [`drawnShape`](lib/diagramDrawing.ts.md#interface-drawnShape) | function | ×1 | ×1 |  | `src/frontend/lib/diagramDrawing.ts:161-175` |
| [`edgeAttachments`](lib/domain/edgeRouting.ts.md#interface-edgeAttachments) | function | ×1 | ×2 | Unrouted ends for every edge, keyed by edge id: edges sharing a card side get their own point on it. An edge with an… | `src/frontend/lib/domain/edgeRouting.ts:240-273` |
| [`editTopics`](lib/client/api/memory.ts.md#interface-editTopics) | function | ×1 | ×1 | Apply `edits` as the user; edits on one topic are all-or-nothing, each reports its result in order. | `src/frontend/lib/client/api/memory.ts:16-19` |
| [`editTopics`](lib/client/api/memory.ts.md#interface-editTopics) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/memory.ts | `src/frontend/lib/client/index.ts:9` |
| [`editZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-editZettelkastenNote) | function | ×1 | ×1 | Replace a note's whole file, header included; refused when it no longer is `replaced`, the `source` it was read with. | `src/frontend/lib/client/api/zettelkasten.ts:28-30` |
| [`editZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-editZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`enableScheduledTask`](lib/client/api/schedules.ts.md#interface-enableScheduledTask) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/schedules.ts:19-21` |
| [`enableScheduledTask`](lib/client/api/schedules.ts.md#interface-enableScheduledTask) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`endInteraction`](lib/perf/interactions.ts.md#interface-endInteraction) | re-export | ×1 | ×1 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:12` |
| [`endInteraction`](lib/perf/interactions.ts.md#interface-endInteraction) | function | ×1 | ×1 | End a running `name` that waits for no further step: those marked already are still recorded. | `src/frontend/lib/perf/interactions.ts:160-165` |
| [`fetchChatSkills`](lib/client/api/chat.ts.md#interface-fetchChatSkills) | function | ×1 | ×1 | The skills a plain chat calls by opening a message with `$&lt;name>`. | `src/frontend/lib/client/api/chat.ts:25-27` |
| [`fetchChatSkills`](lib/client/api/chat.ts.md#interface-fetchChatSkills) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchHosts`](lib/client/api/system.ts.md#interface-fetchHosts) | function | ×1 | ×1 | The hosts of the network, each asked now whether its gigachad answers. | `src/frontend/lib/client/api/system.ts:121-123` |
| [`fetchHosts`](lib/client/api/system.ts.md#interface-fetchHosts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchKernelSpecs`](lib/client/api/jupyter.ts.md#interface-fetchKernelSpecs) | function | ×1 | ×1 | The kernel environments for the notebook at absolute `path`, and the one it opens with. | `src/frontend/lib/client/api/jupyter.ts:6-8` |
| [`fetchKernelSpecs`](lib/client/api/jupyter.ts.md#interface-fetchKernelSpecs) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/jupyter.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchLogins`](lib/client/api/logins.ts.md#interface-fetchLogins) | function | ×1 | ×1 | What can be signed in to, of one `kind` such as `provider`. | `src/frontend/lib/client/api/logins.ts:12-14` |
| [`fetchLogins`](lib/client/api/logins.ts.md#interface-fetchLogins) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchMachineStatuses`](lib/client/api/system.ts.md#interface-fetchMachineStatuses) | function | ×1 | ×1 | Asks every machine now; takes seconds when one does not answer. | `src/frontend/lib/client/api/system.ts:136-138` |
| [`fetchMachineStatuses`](lib/client/api/system.ts.md#interface-fetchMachineStatuses) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchMachines`](lib/client/api/system.ts.md#interface-fetchMachines) | function | ×1 | ×1 | The machines whose compute agents may use. | `src/frontend/lib/client/api/system.ts:126-128` |
| [`fetchMachines`](lib/client/api/system.ts.md#interface-fetchMachines) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchModels`](lib/client/api/models.ts.md#interface-fetchModels) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:5-7` |
| [`fetchModels`](lib/client/api/models.ts.md#interface-fetchModels) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPiCatalog`](lib/client/api/models.ts.md#interface-fetchPiCatalog) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/models.ts:24-26` |
| [`fetchPiCatalog`](lib/client/api/models.ts.md#interface-fetchPiCatalog) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPiFiles`](lib/client/api/pi.ts.md#interface-fetchPiFiles) | function | ×1 | ×1 | Up to 500 files of `scope`, unranked. | `src/frontend/lib/client/api/pi.ts:24-27` |
| [`fetchPiFiles`](lib/client/api/pi.ts.md#interface-fetchPiFiles) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPiPackages`](lib/client/api/pi.ts.md#interface-fetchPiPackages) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/pi.ts:41-43` |
| [`fetchPiPackages`](lib/client/api/pi.ts.md#interface-fetchPiPackages) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPlotFigure`](lib/client/api/chat.ts.md#interface-fetchPlotFigure) | function | ×1 | ×1 | The figure of a plot stored as the sandbox file `assetPath`, which never changes. | `src/frontend/lib/client/api/chat.ts:30-32` |
| [`fetchPlotFigure`](lib/client/api/chat.ts.md#interface-fetchPlotFigure) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPromptBlocks`](lib/client/api/models.ts.md#interface-fetchPromptBlocks) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:41-43` |
| [`fetchPromptBlocks`](lib/client/api/models.ts.md#interface-fetchPromptBlocks) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPromptList`](lib/client/api/models.ts.md#interface-fetchPromptList) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:37-39` |
| [`fetchPromptList`](lib/client/api/models.ts.md#interface-fetchPromptList) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPromptRaw`](lib/client/api/models.ts.md#interface-fetchPromptRaw) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:45-47` |
| [`fetchPromptRaw`](lib/client/api/models.ts.md#interface-fetchPromptRaw) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchPrompts`](lib/client/api/models.ts.md#interface-fetchPrompts) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:32-35` |
| [`fetchPrompts`](lib/client/api/models.ts.md#interface-fetchPrompts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchRootDiffContent`](lib/client/api/git.ts.md#interface-fetchRootDiffContent) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/git.ts:42-44` |
| [`fetchRootDiffContent`](lib/client/api/git.ts.md#interface-fetchRootDiffContent) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchRootFileDiff`](lib/client/api/git.ts.md#interface-fetchRootFileDiff) | function | ×1 | ×1 | Unified patch of one changed file, `supported` is false for binary or oversized files. | `src/frontend/lib/client/api/git.ts:38-40` |
| [`fetchRootFileDiff`](lib/client/api/git.ts.md#interface-fetchRootFileDiff) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchScheduledTasks`](lib/client/api/schedules.ts.md#interface-fetchScheduledTasks) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:7-9` |
| [`fetchScheduledTasks`](lib/client/api/schedules.ts.md#interface-fetchScheduledTasks) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchSideQuestions`](lib/client/api/threads.ts.md#interface-fetchSideQuestions) | function | ×1 | ×1 | The thread's side-question forks, oldest first. | `src/frontend/lib/client/api/threads.ts:260-262` |
| [`fetchSideQuestions`](lib/client/api/threads.ts.md#interface-fetchSideQuestions) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchSignIn`](lib/client/api/logins.ts.md#interface-fetchSignIn) | function | ×1 | ×2 | The state of a running sign-in; no event announces a change, so ask again. | `src/frontend/lib/client/api/logins.ts:22-24` |
| [`fetchSignIn`](lib/client/api/logins.ts.md#interface-fetchSignIn) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchSkills`](lib/client/api/threads.ts.md#interface-fetchSkills) | function | ×1 | ×1 | The user's skill library; it belongs to no thread. | `src/frontend/lib/client/api/threads.ts:198-200` |
| [`fetchSkills`](lib/client/api/threads.ts.md#interface-fetchSkills) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchStoreItem`](lib/client/api/library.ts.md#interface-fetchStoreItem) | function | ×1 | ×1 | An item that is not installed is downloaded first, which can take over a minute; ApiError 503 when it takes too long. | `src/frontend/lib/client/api/library.ts:21-23` |
| [`fetchStoreItem`](lib/client/api/library.ts.md#interface-fetchStoreItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchStoreItems`](lib/client/api/library.ts.md#interface-fetchStoreItems) | function | ×1 | ×1 | `source`: a catalogue's id, `installed` or `own`; absent: everything but the catalogues that only their own search… | `src/frontend/lib/client/api/library.ts:14-18` |
| [`fetchStoreItems`](lib/client/api/library.ts.md#interface-fetchStoreItems) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchTaskRuns`](lib/client/api/schedules.ts.md#interface-fetchTaskRuns) | function | ×1 | ×1 | The task's last runs, newest first. | `src/frontend/lib/client/api/schedules.ts:32-34` |
| [`fetchTaskRuns`](lib/client/api/schedules.ts.md#interface-fetchTaskRuns) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThread`](lib/client/api/threads.ts.md#interface-fetchThread) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:73-75` |
| [`fetchThread`](lib/client/api/threads.ts.md#interface-fetchThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadConfiguration`](lib/client/api/threads.ts.md#interface-fetchThreadConfiguration) | function | ×1 | ×1 | What the thread runs on now; rejects with ApiError 404 or 400 once its agent was deleted or became invalid. | `src/frontend/lib/client/api/threads.ts:46-48` |
| [`fetchThreadConfiguration`](lib/client/api/threads.ts.md#interface-fetchThreadConfiguration) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadContextBreakdown`](lib/client/api/threads.ts.md#interface-fetchThreadContextBreakdown) | function | ×1 | ×1 | Where the thread's context tokens go; rejects with ApiError 409 when the harness cannot tell. | `src/frontend/lib/client/api/threads.ts:244-246` |
| [`fetchThreadContextBreakdown`](lib/client/api/threads.ts.md#interface-fetchThreadContextBreakdown) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchThreadPlot`](lib/client/api/threads.ts.md#interface-fetchThreadPlot) | function | ×1 | ×1 | The figure of a plot the thread's agent showed, by the id of its part. | `src/frontend/lib/client/api/threads.ts:322-325` |
| [`fetchThreadPlot`](lib/client/api/threads.ts.md#interface-fetchThreadPlot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchToolOutput`](lib/client/api/threads.ts.md#interface-fetchToolOutput) | function | ×1 | ×1 | The whole text of a tool output that the items carry shortened. | `src/frontend/lib/client/api/threads.ts:99-102` |
| [`fetchToolOutput`](lib/client/api/threads.ts.md#interface-fetchToolOutput) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchUsageReport`](lib/client/api/threads.ts.md#interface-fetchUsageReport) | function | ×1 | ×1 | The usage dashboard's report; `refresh` counts sessions that changed since the last refresh too. | `src/frontend/lib/client/api/threads.ts:265-272` |
| [`fetchUsageReport`](lib/client/api/threads.ts.md#interface-fetchUsageReport) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchVaultAccess`](lib/client/api/vaultAccess.ts.md#interface-fetchVaultAccess) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/vaultAccess.ts:7-9` |
| [`fetchVaultAccess`](lib/client/api/vaultAccess.ts.md#interface-fetchVaultAccess) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/vaultAccess.ts | `src/frontend/lib/client/index.ts:9` |
| [`fetchWorkbenchChats`](lib/client/api/workbench.ts.md#interface-fetchWorkbenchChats) | function | ×1 | ×1 | The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order. | `src/frontend/lib/client/api/workbench.ts:90-93` |
| [`fetchWorkbenchChats`](lib/client/api/workbench.ts.md#interface-fetchWorkbenchChats) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`fileRootPaths`](lib/client/api/fileroots.ts.md#interface-fileRootPaths) | function | ×1 | ×1 | The absolute paths of the mounts that exist, without listing their files. | `src/frontend/lib/client/api/fileroots.ts:26-29` |
| [`fileRootPaths`](lib/client/api/fileroots.ts.md#interface-fileRootPaths) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`fileRootTree`](lib/client/api/fileroots.ts.md#interface-fileRootTree) | function | ×1 | ×1 | Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead. | `src/frontend/lib/client/api/fileroots.ts:42-44` |
| [`fileRootTree`](lib/client/api/fileroots.ts.md#interface-fileRootTree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`fileViewerRawETag`](lib/client/api/fileroots.ts.md#interface-fileViewerRawETag) | function | ×1 | ×1 | The ETag of the file's raw bytes, asked for with only the first of them; null when the answer names none. | `src/frontend/lib/client/api/fileroots.ts:87-91` |
| [`fileViewerRawETag`](lib/client/api/fileroots.ts.md#interface-fileViewerRawETag) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`findAreas`](lib/findInPage.ts.md#interface-findAreas) | function | ×1 | ×4 | The areas searched on their own: the innermost open modal alone, else the body as the main area, then the marked ones. | `src/frontend/lib/findInPage.ts:72-76` |
| [`findInPage`](lib/findInPage.ts.md#interface-findInPage) | function | ×1 | ×4 | The places of `query` in `area`, without the areas inside it, in document order. A hit may span inline markup, never… | `src/frontend/lib/findInPage.ts:148-226` |
| [`findSlideEnd`](lib/client/api/latex.ts.md#interface-findSlideEnd) | function | ×1 | ×1 | The source line where a new slide after the one on 1-based *page* goes. Rejects with ApiError 404 when there is none,… | `src/frontend/lib/client/api/latex.ts:31-33` |
| [`findSlideEnd`](lib/client/api/latex.ts.md#interface-findSlideEnd) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`findSynctexView`](lib/client/api/latex.ts.md#interface-findSynctexView) | function | ×1 | ×1 | The spot of 1-based *line* of *file* in the PDF built from *root*. Rejects with ApiError 404 when there is none, 403… | `src/frontend/lib/client/api/latex.ts:26-28` |
| [`findSynctexView`](lib/client/api/latex.ts.md#interface-findSynctexView) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`firstHitInView`](lib/findInPage.ts.md#interface-firstHitInView) | function | ×1 | ×3 | The first hit in view, else the first in a collapsed card there, else 0. `clearTop` as in `isInView`. | `src/frontend/lib/findInPage.ts:277-279` |
| [`fittingHeight`](lib/diagramDrawing.ts.md#interface-fittingHeight) | function | ×1 | ×1 | The height `shape` needs to hold its text. | `src/frontend/lib/diagramDrawing.ts:239-243` |
| [`forgetProjectDocuments`](lib/client/state/resources.ts.md#interface-forgetProjectDocuments) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`forgetProjectDocuments`](lib/client/state/resources.ts.md#interface-forgetProjectDocuments) | function | ×1 | ×2 | Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away. | `src/frontend/lib/client/state/resources.ts:163-166` |
| [`formatKnown`](lib/domain/factory.ts.md#interface-formatKnown) | function | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:207-209` |
| [`frameHeight`](lib/domain/canvasBounds.ts.md#interface-frameHeight) | function | ×1 | ×1 | Image frames store no height: their bounds assume the fallback aspect | `src/frontend/lib/domain/canvasBounds.ts:7-9` |
| [`getApiBase`](lib/client/setup.ts.md#interface-getApiBase) | re-export | ×1 | ×1 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:3` |
| [`getApiBase`](lib/client/setup.ts.md#interface-getApiBase) | function | ×1 | ×1 |  | `src/frontend/lib/client/setup.ts:41-43` |
| [`getFactoryPreview`](lib/client/api/factory.ts.md#interface-getFactoryPreview) | function | ×1 | ×1 | The task's preview, null when none was started. | `src/frontend/lib/client/api/factory.ts:41-43` |
| [`getFactoryPreview`](lib/client/api/factory.ts.md#interface-getFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`getFactoryTaskDiff`](lib/client/api/factory.ts.md#interface-getFactoryTaskDiff) | function | ×1 | ×1 | The task's code changes against its target branch or the commit it started on. | `src/frontend/lib/client/api/factory.ts:31-33` |
| [`getFactoryTaskDiff`](lib/client/api/factory.ts.md#interface-getFactoryTaskDiff) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`hasFileMoved`](lib/workbenchLead.ts.md#interface-hasFileMoved) | function | ×1 | ×1 | Whether the file moved away from the shown thread since it was last told the file's path. | `src/frontend/lib/workbenchLead.ts:45-47` |
| [`heldFactoryAnswers`](lib/client/state/factoryReads.ts.md#interface-heldFactoryAnswers) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`heldFactoryAnswers`](lib/client/state/factoryReads.ts.md#interface-heldFactoryAnswers) | function | ×1 | ×1 | The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there. | `src/frontend/lib/client/state/factoryReads.ts:179-182` |
| [`historiesResource`](lib/client/state/resources.ts.md#interface-historiesResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`historiesResource`](lib/client/state/resources.ts.md#interface-historiesResource) | constant | ×1 | ×2 | Every chat history file and the branch metadata of each, read together. | `src/frontend/lib/client/state/resources.ts:144-147` |
| [`historyChanges`](lib/domain/canvasDocument.ts.md#interface-historyChanges) | function | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:365-372` |
| [`holdsUnmergedWork`](lib/client/state/threadWorkspace.ts.md#interface-holdsUnmergedWork) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`holdsUnmergedWork`](lib/client/state/threadWorkspace.ts.md#interface-holdsUnmergedWork) | function | ×1 | ×1 | Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer… | `src/frontend/lib/client/state/threadWorkspace.ts:100-110` |
| [`holdsUserMessage`](lib/workbenchLead.ts.md#interface-holdsUserMessage) | function | ×1 | ×1 |  | `src/frontend/lib/workbenchLead.ts:49-51` |
| [`inGamut`](lib/theme/customTheme.ts.md#interface-inGamut) | function | ×1 | ×1 | The color with the most chroma up to `chroma` that sRGB can show. | `src/frontend/lib/theme/customTheme.ts:123-127` |
| [`inkAndNotesInView`](lib/domain/canvasBounds.ts.md#interface-inkAndNotesInView) | function | ×1 | ×1 | The strokes and text notes of `document` that `view` shows any part of. | `src/frontend/lib/domain/canvasBounds.ts:26-37` |
| [`installConnectorAt`](lib/client/api/library.ts.md#interface-installConnectorAt) | function | ×1 | ×1 | Install the MCP server that answers at `url`. | `src/frontend/lib/client/api/library.ts:31-33` |
| [`installConnectorAt`](lib/client/api/library.ts.md#interface-installConnectorAt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`installStoreItem`](lib/client/api/library.ts.md#interface-installStoreItem) | function | ×1 | ×1 | Install the item, or update it to its present version; as slow as `fetchStoreItem`. | `src/frontend/lib/client/api/library.ts:26-28` |
| [`installStoreItem`](lib/client/api/library.ts.md#interface-installStoreItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`isBackendReachable`](lib/client/api/system.ts.md#interface-isBackendReachable) | function | ×1 | ×1 | Whether the backend and its database answer requests right now; never rejects. | `src/frontend/lib/client/api/system.ts:72-81` |
| [`isBackendReachable`](lib/client/api/system.ts.md#interface-isBackendReachable) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`isBrowserTool`](lib/domain/threads.ts.md#interface-isBrowserTool) | constant | ×1 | ×3 |  | `src/frontend/lib/domain/threads.ts:153` |
| [`isClearOfCards`](lib/domain/edgeRouting.ts.md#interface-isClearOfCards) | function | ×1 | ×1 | Whether no segment of a right-angled route runs through a card. | `src/frontend/lib/domain/edgeRouting.ts:145-154` |
| [`isFolded`](lib/findInPage.ts.md#interface-isFolded) | constant | ×1 | ×12 |  | `src/frontend/lib/findInPage.ts:53` |
| [`isHtmlPath`](lib/domain/fileContent.ts.md#interface-isHtmlPath) | function | ×1 | ×1 |  | `src/frontend/lib/domain/fileContent.ts:10-12` |
| [`isInView`](lib/findInPage.ts.md#interface-isInView) | function | ×1 | ×2 | Whether the reader sees the middle of `hit`. What lies above `clearTop` in the window is covered. | `src/frontend/lib/findInPage.ts:268-274` |
| [`isLeadOwed`](lib/workbenchLead.ts.md#interface-isLeadOwed) | function | ×1 | ×1 | Whether the shown thread still has to be told its file: it holds no user message, or the file moved away from it. | `src/frontend/lib/workbenchLead.ts:54-56` |
| [`isModelSetByPlace`](lib/domain/threads.ts.md#interface-isModelSetByPlace) | function | ×1 | ×1 | Whether the model is set by a place the user's most recently used model does not override: project, agent or thread. | `src/frontend/lib/domain/threads.ts:111-113` |
| [`isPathOfProject`](lib/domain/workbench.ts.md#interface-isPathOfProject) | function | ×1 | ×1 | Whether renaming the project `slug` moves the file at `path`: a stored, architecture or workbench file of it. | `src/frontend/lib/domain/workbench.ts:49-51` |
| [`isPreview`](lib/paths.ts.md#interface-isPreview) | constant | ×1 | ×1 | Only a factory preview is served under a base path. | `src/frontend/lib/paths.ts:27` |
| [`isSameConversation`](lib/chatTurn.ts.md#interface-isSameConversation) | function | ×1 | ×3 | Compares role, content, failure, attachments and the number of tool calls. | `src/frontend/lib/chatTurn.ts:230-232` |
| [`isSeeThrough`](lib/domain/diagramGeometry.ts.md#interface-isSeeThrough) | constant | ×1 | ×1 | Whether what lies under the shape shows through it and can be pressed there. | `src/frontend/lib/domain/diagramGeometry.ts:119` |
| [`isShown`](lib/findInPage.ts.md#interface-isShown) | function | ×1 | ×1 |  | `src/frontend/lib/findInPage.ts:109-111` |
| [`isShownState`](lib/domain/factory.ts.md#interface-isShownState) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:87` |
| [`isTheirCopyKept`](lib/chatTurn.ts.md#interface-isTheirCopyKept) | function | ×1 | ×1 | Whether another device's copy `theirs` of the message `base` goes before this client's copy `mine`: this user changed… | `src/frontend/lib/chatTurn.ts:217-221` |
| [`isThreadSocketOpen`](lib/client/streams/threadSocket.ts.md#interface-isThreadSocketOpen) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadSocket.ts | `src/frontend/lib/client/index.ts:19` |
| [`isThreadSocketOpen`](lib/client/streams/threadSocket.ts.md#interface-isThreadSocketOpen) | function | ×1 | ×1 | Whether changes are heard now: one made while the socket is not open is announced to nobody here. | `src/frontend/lib/client/streams/threadSocket.ts:190-192` |
| [`isUnchanged`](lib/chatTurn.ts.md#interface-isUnchanged) | function | ×1 | ×1 | Compares role, content, failure, attachments and the number of tool calls. | `src/frontend/lib/chatTurn.ts:204-206` |
| [`jsonEqual`](lib/domain/canvasDocument.ts.md#interface-jsonEqual) | function | ×1 | ×7 | Whether two values are the same JSON. Key order does not count: the server returns stored entities with reordered keys. | `src/frontend/lib/domain/canvasDocument.ts:316-326` |
| [`keepLocalFile`](lib/client/api/uploads.ts.md#interface-keepLocalFile) | function | ×1 | ×1 | Show and read the attachment at `url` from `file` from now on. | `src/frontend/lib/client/api/uploads.ts:39-48` |
| [`keepLocalFile`](lib/client/api/uploads.ts.md#interface-keepLocalFile) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`keepThreadPreview`](lib/client/api/threadWorkspace.ts.md#interface-keepThreadPreview) | function | ×1 | ×1 | Count the running preview as used, so the backend does not stop it as idle; starts nothing. | `src/frontend/lib/client/api/threadWorkspace.ts:71-73` |
| [`keepThreadPreview`](lib/client/api/threadWorkspace.ts.md#interface-keepThreadPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`keyPairs`](lib/domain/pairs.ts.md#interface-keyPairs) | function | ×1 | ×2 | A key per pair that survives the delete of an earlier pair and the replacement of one of its two messages. | `src/frontend/lib/domain/pairs.ts:32-45` |
| [`labelGap`](lib/diagramDrawing.ts.md#interface-labelGap) | function | ×1 | ×1 | The gap a connection's line leaves for its label. | `src/frontend/lib/diagramDrawing.ts:185-189` |
| [`landThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-landThreadWorkspace) | function | ×1 | ×1 | Land the thread's workspace on its target branch. | `src/frontend/lib/client/api/threadWorkspace.ts:50-52` |
| [`landThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-landThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`latexPreviewUrl`](lib/client/urls.ts.md#interface-latexPreviewUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`latexPreviewUrl`](lib/client/urls.ts.md#interface-latexPreviewUrl) | function | ×1 | ×1 | The preview image of slide primitive `id` (`&lt;group>/&lt;name>`) of template set `theme`; `version` changes whenever it is… | `src/frontend/lib/client/urls.ts:59-61` |
| [`linearToSrgb`](lib/theme/customTheme.ts.md#interface-linearToSrgb) | constant | ×1 | ×1 | The sRGB channel, 0 to 1, of a linear one. | `src/frontend/lib/theme/customTheme.ts:107` |
| [`listenForReaderScroll`](lib/readerScroll.ts.md#interface-listenForReaderScroll) | function | ×1 | ×1 | Call `listener` before each `scrollForReader` of `scroller`, in place of a former listener. Returns the release. | `src/frontend/lib/readerScroll.ts:7-12` |
| [`listenToTwoFingerGesture`](lib/twoFingerGesture.ts.md#interface-listenToTwoFingerGesture) | function | ×1 | ×1 | Follows two fingers that land on the element. Returns what ends it. | `src/frontend/lib/twoFingerGesture.ts:19-78` |
| [`listenToWheelGestures`](lib/wheelGestures.ts.md#interface-listenToWheelGestures) | function | ×1 | ×1 | Pans with a trackpad's two fingers, zooms at the pointer with its pinch, ctrl+wheel or a mouse wheel. Returns what ends… | `src/frontend/lib/wheelGestures.ts:46-79` |
| [`loadBackendConfigAtStart`](lib/client/state/resources.ts.md#interface-loadBackendConfigAtStart) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`loadBackendConfigAtStart`](lib/client/state/resources.ts.md#interface-loadBackendConfigAtStart) | function | ×1 | ×1 | Load the config for a page without a `SettingsProvider`, again until it is read; a refused login (401, 403) is not… | `src/frontend/lib/client/state/resources.ts:37-43` |
| [`loadCanvasSnapshot`](lib/client/api/canvases.ts.md#interface-loadCanvasSnapshot) | function | ×1 | ×1 | The canvas and its `revision`, from which the change stream can go on without a gap. | `src/frontend/lib/client/api/canvases.ts:41-46` |
| [`loadCanvasSnapshot`](lib/client/api/canvases.ts.md#interface-loadCanvasSnapshot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadLatexTemplates`](lib/client/api/latex.ts.md#interface-loadLatexTemplates) | function | ×1 | ×1 | The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation. | `src/frontend/lib/client/api/latex.ts:53-55` |
| [`loadLatexTemplates`](lib/client/api/latex.ts.md#interface-loadLatexTemplates) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadPluginPage`](lib/client/api/plugins.ts.md#interface-loadPluginPage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/plugins.ts:13-15` |
| [`loadPluginPage`](lib/client/api/plugins.ts.md#interface-loadPluginPage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/plugins.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadProject`](lib/client/api/projects.ts.md#interface-loadProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:19-21` |
| [`loadProject`](lib/client/api/projects.ts.md#interface-loadProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`loadRouter`](lib/domain/edgeRouting.ts.md#interface-loadRouter) | function | ×1 | ×1 | Starts the settled router ahead of its first request; resolves false if it cannot route. | `src/frontend/lib/domain/edgeRouting.ts:70-73` |
| [`loadUserSettings`](lib/settings/userSettings.ts.md#interface-loadUserSettings) | function | ×1 | ×1 | Reads the user's settings from the server and follows their changes from then on; a change made meanwhile stays. | `src/frontend/lib/settings/userSettings.ts:137-161` |
| [`loadUserSettingsAtStart`](lib/settings/userSettings.ts.md#interface-loadUserSettingsAtStart) | function | ×1 | ×1 | Loads the settings on the first call of an app start; a failed load leaves the cached ones. | `src/frontend/lib/settings/userSettings.ts:164-168` |
| [`loadWithRetries`](lib/client/state/resource.ts.md#interface-loadWithRetries) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`loadWithRetries`](lib/client/state/resource.ts.md#interface-loadWithRetries) | function | ×1 | ×1 | Run the time-limited `load` until it succeeds, again after each failure for which `isRetryDue`. Rejects once `signal`… | `src/frontend/lib/client/state/resource.ts:269-283` |
| [`localFile`](lib/client/api/uploads.ts.md#interface-localFile) | function | ×1 | ×1 | The file this page uploaded as the attachment at `url`, undefined once it is no longer kept. | `src/frontend/lib/client/api/uploads.ts:51-53` |
| [`localFile`](lib/client/api/uploads.ts.md#interface-localFile) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`luminanceOfLinear`](lib/theme/customTheme.ts.md#interface-luminanceOfLinear) | constant | ×1 | ×1 | Relative luminance as WCAG defines it, of linear channels from 0 to 1. | `src/frontend/lib/theme/customTheme.ts:110` |
| [`mergeBranch`](lib/client/api/chat.ts.md#interface-mergeBranch) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:83-85` |
| [`mergeBranch`](lib/client/api/chat.ts.md#interface-mergeBranch) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`moveDocument`](lib/client/state/documentChanges.ts.md#interface-moveDocument) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:20` |
| [`moveDocument`](lib/client/state/documentChanges.ts.md#interface-moveDocument) | function | ×1 | ×1 | Move `path` from project `fromScope` into project `toScope`, "" being the loose notes. | `src/frontend/lib/client/state/documentChanges.ts:28-32` |
| [`moveDocumentToFolder`](lib/client/state/documentChanges.ts.md#interface-moveDocumentToFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/documentChanges.ts | `src/frontend/lib/client/index.ts:20` |
| [`moveDocumentToFolder`](lib/client/state/documentChanges.ts.md#interface-moveDocumentToFolder) | function | ×1 | ×1 | Move the stored project file `path` into the mounted `folder`, where it behaves as a mounted file. | `src/frontend/lib/client/state/documentChanges.ts:35-40` |
| [`moveHistoryItem`](lib/client/api/chat.ts.md#interface-moveHistoryItem) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:75-77` |
| [`moveHistoryItem`](lib/client/api/chat.ts.md#interface-moveHistoryItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/index.ts:9` |
| [`moveProjectCard`](lib/client/api/projects.ts.md#interface-moveProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:44-47` |
| [`moveProjectCard`](lib/client/api/projects.ts.md#interface-moveProjectCard) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`moveZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-moveZettelkastenNote) | function | ×1 | ×1 | Move a note into `folder`, "" for unsorted. | `src/frontend/lib/client/api/zettelkasten.ts:38-40` |
| [`moveZettelkastenNote`](lib/client/api/zettelkasten.ts.md#interface-moveZettelkastenNote) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`neighbourArea`](lib/findInPage.ts.md#interface-neighbourArea) | function | ×1 | ×1 | The nearest area in a direction, by the middles. Each area lies in one direction only, that of its longer way. | `src/frontend/lib/findInPage.ts:92-102` |
| [`neovimSessionUrl`](lib/client/urls.ts.md#interface-neovimSessionUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`neovimSessionUrl`](lib/client/urls.ts.md#interface-neovimSessionUrl) | function | ×1 | ×1 |  | `src/frontend/lib/client/urls.ts:81-83` |
| [`newScheduleDraft`](lib/domain/schedules.ts.md#interface-newScheduleDraft) | function | ×1 | ×1 |  | `src/frontend/lib/domain/schedules.ts:49-53` |
| [`objectUrlOf`](lib/client/api/uploads.ts.md#interface-objectUrlOf) | function | ×1 | ×1 | The `blob:` URL of `file`, the same one until `releaseObjectUrl`. | `src/frontend/lib/client/api/uploads.ts:22-28` |
| [`objectUrlOf`](lib/client/api/uploads.ts.md#interface-objectUrlOf) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`observeSessionThreads`](lib/client/state/sessionRows.ts.md#interface-observeSessionThreads) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`observeSessionThreads`](lib/client/state/sessionRows.ts.md#interface-observeSessionThreads) | function | ×1 | ×1 | Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the… | `src/frontend/lib/client/state/sessionRows.ts:221-233` |
| [`oklabToLinear`](lib/theme/customTheme.ts.md#interface-oklabToLinear) | function | ×1 | ×1 | Linear sRGB, outside 0 to 1 when the screen cannot show the color. | `src/frontend/lib/theme/customTheme.ts:95-104` |
| [`omitKey`](lib/domain/canvasDocument.ts.md#interface-omitKey) | function | ×1 | ×1 | Copy of `value` without `key`; the type stays that of `value`. | `src/frontend/lib/domain/canvasDocument.ts:245-247` |
| [`onFileChange`](lib/client/state/fileEvents.ts.md#interface-onFileChange) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`onFileChange`](lib/client/state/fileEvents.ts.md#interface-onFileChange) | function | ×1 | ×1 | Call `listener` with every accepted path whose content changed, on any device or on disk. Returns the unsubscribe. | `src/frontend/lib/client/state/fileEvents.ts:41-54` |
| [`onFileClosed`](lib/client/state/fileEvents.ts.md#interface-onFileClosed) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/fileEvents.ts | `src/frontend/lib/client/index.ts:23` |
| [`onFileClosed`](lib/client/state/fileEvents.ts.md#interface-onFileClosed) | function | ×1 | ×1 | Call `listener` with every file that no tab holds any more; one only hidden in its tab is not closed. Returns the… | `src/frontend/lib/client/state/fileEvents.ts:79-82` |
| [`onForeground`](lib/client/setup.ts.md#interface-onForeground) | re-export | ×1 | ×1 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:3` |
| [`onForeground`](lib/client/setup.ts.md#interface-onForeground) | function | ×1 | ×1 | `listener` on every return to the foreground; a no-op stop when the platform reports none. | `src/frontend/lib/client/setup.ts:70-72` |
| [`onOnline`](lib/client/setup.ts.md#interface-onOnline) | re-export | ×1 | ×2 | from src/frontend/lib/client/setup.ts | `src/frontend/lib/client/index.ts:3` |
| [`onOnline`](lib/client/setup.ts.md#interface-onOnline) | function | ×1 | ×2 | `listener` on every network return; a no-op stop when the platform reports none. | `src/frontend/lib/client/setup.ts:60-62` |
| [`openDefaultWorktree`](lib/client/api/git.ts.md#interface-openDefaultWorktree) | function | ×1 | ×1 | Open the inferred default branch without pulling or switching the main checkout. | `src/frontend/lib/client/api/git.ts:17-19` |
| [`openDefaultWorktree`](lib/client/api/git.ts.md#interface-openDefaultWorktree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`openPdfAnnotations`](lib/client/api/canvases.ts.md#interface-openPdfAnnotations) | function | ×1 | ×1 | Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use. | `src/frontend/lib/client/api/canvases.ts:7-10` |
| [`openPdfAnnotations`](lib/client/api/canvases.ts.md#interface-openPdfAnnotations) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:9` |
| [`openThreadBrowser`](lib/client/streams/threadBrowser.ts.md#interface-openThreadBrowser) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/threadBrowser.ts | `src/frontend/lib/client/index.ts:18` |
| [`openThreadBrowser`](lib/client/streams/threadBrowser.ts.md#interface-openThreadBrowser) | function | ×1 | ×1 | Follow the browser of `threadId`, reconnecting until `close()` or a refusal. | `src/frontend/lib/client/streams/threadBrowser.ts:132-300` |
| [`openWorkbenchChat`](lib/client/api/workbench.ts.md#interface-openWorkbenchChat) | function | ×1 | ×4 | Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the… | `src/frontend/lib/client/api/workbench.ts:80-87` |
| [`openWorkbenchChat`](lib/client/api/workbench.ts.md#interface-openWorkbenchChat) | re-export | ×1 | ×4 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`orchestratorText`](lib/factory-answers/detail-text.ts.md#interface-orchestratorText) | function | ×1 | ×1 | The contracts an orchestrator wrote, the tasks it wrote and the questions it was asked with its answers. | `src/frontend/lib/factory-answers/detail-text.ts:52-58` |
| [`orthogonalRoute`](lib/domain/edgeRouting.ts.md#interface-orthogonalRoute) | function | ×1 | ×1 | The unrouted elbow between two attach points: a Z between facing sides, whose middle lane `bend` shifts, else an L.… | `src/frontend/lib/domain/edgeRouting.ts:324-344` |
| [`overruleDecided`](lib/client/api/decisions.ts.md#interface-overruleDecided) | function | ×1 | ×1 | Overrule a decision and tell its decider. Rejects with ApiError 409 once overruled. | `src/frontend/lib/client/api/decisions.ts:12-14` |
| [`overruleDecided`](lib/client/api/decisions.ts.md#interface-overruleDecided) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/decisions.ts | `src/frontend/lib/client/index.ts:9` |
| [`parentId`](lib/repo-map/nodes.ts.md#interface-parentId) | function | ×1 | ×1 | The id of the directory directly holding `id` (a node id or a path); null for the root. | `src/frontend/lib/repo-map/nodes.ts:13-18` |
| [`parseFactoryAnswer`](lib/domain/factoryAnswers.ts.md#interface-parseFactoryAnswer) | function | ×1 | ×1 | Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a… | `src/frontend/lib/domain/factoryAnswers.ts:161-166` |
| [`parsePatchFiles`](lib/diff.ts.md#interface-parsePatchFiles) | function | ×1 | ×1 | The files of a unified patch. Lines outside hunks are dropped, `\ No newline at end of file` becomes a `note`. | `src/frontend/lib/diff.ts:24-62` |
| [`pastePiVideo`](lib/client/api/pi.ts.md#interface-pastePiVideo) | function | ×1 | ×1 | Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to the path that follows `@`. Absolute, as the session may… | `src/frontend/lib/client/api/pi.ts:33-36` |
| [`pastePiVideo`](lib/client/api/pi.ts.md#interface-pastePiVideo) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/index.ts:9` |
| [`pdfFileNameOf`](lib/domain/latex.ts.md#interface-pdfFileNameOf) | function | ×1 | ×1 | The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`. | `src/frontend/lib/domain/latex.ts:48-50` |
| [`phoneStartScript`](lib/settings/phoneStart.ts.md#interface-phoneStartScript) | function | ×1 | ×1 | The inline script; `basePath` is the one the app is served at, `phoneStart` the phone UI's first page under it. | `src/frontend/lib/settings/phoneStart.ts:14-17` |
| [`pickPreviewModel`](lib/client/api/system.ts.md#interface-pickPreviewModel) | function | ×1 | ×1 | Let this preview run `model`, a stored selector. Only for a pick in a model menu. | `src/frontend/lib/client/api/system.ts:61-63` |
| [`pickPreviewModel`](lib/client/api/system.ts.md#interface-pickPreviewModel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`planStageText`](lib/factory-answers/detail-text.ts.md#interface-planStageText) | function | ×1 | ×1 | The plan's stage in one line. | `src/frontend/lib/factory-answers/detail-text.ts:61-65` |
| [`pluginsResource`](lib/client/state/resources.ts.md#interface-pluginsResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`pluginsResource`](lib/client/state/resources.ts.md#interface-pluginsResource) | constant | ×1 | ×2 | The plugins of every project that has one, by project slug; their folders change without an event. | `src/frontend/lib/client/state/resources.ts:63` |
| [`postTaskQuestion`](lib/client/api/factory.ts.md#interface-postTaskQuestion) | function | ×1 | ×1 | A hidden thread that reads the task's folder, for a question about its changes; the caller deletes it. | `src/frontend/lib/client/api/factory.ts:36-38` |
| [`postTaskQuestion`](lib/client/api/factory.ts.md#interface-postTaskQuestion) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`previewModelsResource`](lib/client/state/resources.ts.md#interface-previewModelsResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`previewModelsResource`](lib/client/state/resources.ts.md#interface-previewModelsResource) | constant | ×1 | ×2 | What a preview's model calls run on, null outside a preview. | `src/frontend/lib/client/state/resources.ts:29` |
| [`promoteToTexProject`](lib/client/api/latex.ts.md#interface-promoteToTexProject) | function | ×1 | ×1 | Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder. | `src/frontend/lib/client/api/latex.ts:47-50` |
| [`promoteToTexProject`](lib/client/api/latex.ts.md#interface-promoteToTexProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/index.ts:9` |
| [`providerUsageResource`](lib/client/state/resources.ts.md#interface-providerUsageResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`providerUsageResource`](lib/client/state/resources.ts.md#interface-providerUsageResource) | constant | ×1 | ×2 |  | `src/frontend/lib/client/state/resources.ts:83` |
| [`putThreadModel`](lib/client/api/threads.ts.md#interface-putThreadModel) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:168-170` |
| [`putThreadModel`](lib/client/api/threads.ts.md#interface-putThreadModel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`readArchitecture`](lib/client/api/architecture.ts.md#interface-readArchitecture) | function | ×1 | ×1 | The whole model: every view, with saved positions applied; empty for a project without an architecture. | `src/frontend/lib/client/api/architecture.ts:14-16` |
| [`readArchitecture`](lib/client/api/architecture.ts.md#interface-readArchitecture) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/index.ts:9` |
| [`readFileRootRendered`](lib/client/api/fileroots.ts.md#interface-readFileRootRendered) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/fileroots.ts:64-67` |
| [`readFileRootRendered`](lib/client/api/fileroots.ts.md#interface-readFileRootRendered) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`readFindingDetails`](lib/client/api/findings.ts.md#interface-readFindingDetails) | function | ×1 | ×1 | The details of `findings` in the order asked. | `src/frontend/lib/client/api/findings.ts:28-32` |
| [`readFindingDetails`](lib/client/api/findings.ts.md#interface-readFindingDetails) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`readFindingsPanel`](lib/client/api/findings.ts.md#interface-readFindingsPanel) | function | ×1 | ×1 | With `sessions` narrowed to the findings these agent sessions saw; `open` names the collapsed sections to fill. | `src/frontend/lib/client/api/findings.ts:18-25` |
| [`readFindingsPanel`](lib/client/api/findings.ts.md#interface-readFindingsPanel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`readHostHandoff`](lib/hostHandoff.ts.md#interface-readHostHandoff) | function | ×1 | ×1 |  | `src/frontend/lib/hostHandoff.ts:16-20` |
| [`readRepoMapGraph`](lib/client/api/repoMap.ts.md#interface-readRepoMapGraph) | constant | ×1 | ×1 |  | `src/frontend/lib/client/api/repoMap.ts:22-23` |
| [`readRepoMapGraph`](lib/client/api/repoMap.ts.md#interface-readRepoMapGraph) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/repoMap.ts | `src/frontend/lib/client/index.ts:9` |
| [`readRepoMapPage`](lib/client/api/repoMap.ts.md#interface-readRepoMapPage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/repoMap.ts:25-27` |
| [`readRepoMapPage`](lib/client/api/repoMap.ts.md#interface-readRepoMapPage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/repoMap.ts | `src/frontend/lib/client/index.ts:9` |
| [`readRepoMapSearchIndex`](lib/client/api/repoMap.ts.md#interface-readRepoMapSearchIndex) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/repoMap.ts:29-31` |
| [`readRepoMapSearchIndex`](lib/client/api/repoMap.ts.md#interface-readRepoMapSearchIndex) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/repoMap.ts | `src/frontend/lib/client/index.ts:9` |
| [`readSessionTranscript`](lib/client/state/sessionRows.ts.md#interface-readSessionTranscript) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`readSessionTranscript`](lib/client/state/sessionRows.ts.md#interface-readSessionTranscript) | function | ×1 | ×1 | The newest page of `row`'s thread, or all that is loaded while it is held live. An imported thread's history leads it… | `src/frontend/lib/client/state/sessionRows.ts:308-318` |
| [`readSeverity`](lib/domain/severities.ts.md#interface-readSeverity) | function | ×1 | ×1 | The severity a name stands for, a former one included; null for a name that is none. | `src/frontend/lib/domain/severities.ts:16-18` |
| [`readShareAccess`](lib/client/api/shareLinks.ts.md#interface-readShareAccess) | function | ×1 | ×1 | What the target's live link allows, null without one. | `src/frontend/lib/client/api/shareLinks.ts:21-24` |
| [`readShareAccess`](lib/client/api/shareLinks.ts.md#interface-readShareAccess) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`readSharedResource`](lib/client/api/shareLinks.ts.md#interface-readSharedResource) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:35-37` |
| [`readSharedResource`](lib/client/api/shareLinks.ts.md#interface-readSharedResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`readTopic`](lib/client/api/memory.ts.md#interface-readTopic) | function | ×1 | ×1 | A topic with its facts. | `src/frontend/lib/client/api/memory.ts:11-13` |
| [`readTopic`](lib/client/api/memory.ts.md#interface-readTopic) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/memory.ts | `src/frontend/lib/client/index.ts:9` |
| [`readWorkspaceBeforeRemoval`](lib/client/state/threadWorkspace.ts.md#interface-readWorkspaceBeforeRemoval) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`readWorkspaceBeforeRemoval`](lib/client/state/threadWorkspace.ts.md#interface-readWorkspaceBeforeRemoval) | function | ×1 | ×1 | The thread's workspace, read anew within the same limit; null without one and after a failed or slow read. | `src/frontend/lib/client/state/threadWorkspace.ts:113-116` |
| [`reasoningLevelsResource`](lib/client/state/resources.ts.md#interface-reasoningLevelsResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`reasoningLevelsResource`](lib/client/state/resources.ts.md#interface-reasoningLevelsResource) | constant | ×1 | ×1 | Reasoning levels a model accepts, `[]` when it cannot reason. | `src/frontend/lib/client/state/resources.ts:60` |
| [`reframeCamera`](lib/domain/viewport.ts.md#interface-reframeCamera) | function | ×1 | ×1 | Carries a view across a frame resize and a host zoom `factor`, keeping the world point at the frame's center centered. | `src/frontend/lib/domain/viewport.ts:70-74` |
| [`refreshDocumentLists`](lib/client/state/resources.ts.md#interface-refreshDocumentLists) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`refreshDocumentLists`](lib/client/state/resources.ts.md#interface-refreshDocumentLists) | function | ×1 | ×1 | Read every document list again, after a change that can reach any project's list. | `src/frontend/lib/client/state/resources.ts:158-160` |
| [`refreshProjectDocuments`](lib/client/state/resources.ts.md#interface-refreshProjectDocuments) | re-export | ×1 | ×6 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`refreshProjectDocuments`](lib/client/state/resources.ts.md#interface-refreshProjectDocuments) | function | ×1 | ×6 | Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it. | `src/frontend/lib/client/state/resources.ts:150-152` |
| [`refreshShownFactoryReads`](lib/client/state/factoryReads.ts.md#interface-refreshShownFactoryReads) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/factoryReads.ts | `src/frontend/lib/client/index.ts:21` |
| [`refreshShownFactoryReads`](lib/client/state/factoryReads.ts.md#interface-refreshShownFactoryReads) | function | ×1 | ×1 | Read `action` again for every view showing it, without the rest after a notice: for a change the user just made. | `src/frontend/lib/client/state/factoryReads.ts:174-176` |
| [`registerFoldingColumn`](lib/findInPage.ts.md#interface-registerFoldingColumn) | function | ×1 | ×1 | Has the folded turns of `element` searched until the returned function is called. | `src/frontend/lib/findInPage.ts:63-66` |
| [`relativeName`](lib/pathTree.ts.md#interface-relativeName) | function | ×1 | ×2 | Label of `childPath` within `parentPath`, its base name when it does not lie below it. | `src/frontend/lib/pathTree.ts:53-58` |
| [`relativeTo`](lib/paths.ts.md#interface-relativeTo) | function | ×1 | ×1 | Unlike `relativeIn`, climbs with `..` to a path above or beside `folder`. | `src/frontend/lib/paths.ts:91-98` |
| [`releaseObjectUrl`](lib/client/api/uploads.ts.md#interface-releaseObjectUrl) | function | ×1 | ×1 | Drop the `blob:` URL of `file`, unless the file is kept for its attachment (`keepLocalFile`). | `src/frontend/lib/client/api/uploads.ts:31-36` |
| [`releaseObjectUrl`](lib/client/api/uploads.ts.md#interface-releaseObjectUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/uploads.ts | `src/frontend/lib/client/index.ts:9` |
| [`relocatedProjectPath`](lib/domain/workbench.ts.md#interface-relocatedProjectPath) | function | ×1 | ×1 | `path`, a file or a workbench folder of project `oldSlug`, as it is named once the project is `newSlug`; any other path… | `src/frontend/lib/domain/workbench.ts:41-46` |
| [`relocatedWorkbenchPath`](lib/domain/workbench.ts.md#interface-relocatedWorkbenchPath) | function | ×1 | ×1 | Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself. Only a path below… | `src/frontend/lib/domain/workbench.ts:27-38` |
| [`remarkInlineCodeFileLinks`](lib/fileLinks.ts.md#interface-remarkInlineCodeFileLinks) | function | ×1 | ×1 | Remark plugin: inline code holding one local path becomes a link to it, code already inside a link stays. | `src/frontend/lib/fileLinks.ts:52-63` |
| [`removeClaudeAccount`](lib/client/api/system.ts.md#interface-removeClaudeAccount) | function | ×1 | ×1 | Forget a subscription Pi does not use now. | `src/frontend/lib/client/api/system.ts:33-35` |
| [`removeClaudeAccount`](lib/client/api/system.ts.md#interface-removeClaudeAccount) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeClaudeApiKey`](lib/client/api/system.ts.md#interface-removeClaudeApiKey) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:49-51` |
| [`removeClaudeApiKey`](lib/client/api/system.ts.md#interface-removeClaudeApiKey) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeFileRoot`](lib/client/api/fileroots.ts.md#interface-removeFileRoot) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/fileroots.ts:55-57` |
| [`removeFileRoot`](lib/client/api/fileroots.ts.md#interface-removeFileRoot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeStorageUnder`](lib/storage.ts.md#interface-removeStorageUnder) | function | ×1 | ×1 |  | `src/frontend/lib/storage.ts:32-39` |
| [`removeStoreItem`](lib/client/api/library.ts.md#interface-removeStoreItem) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/library.ts:35-37` |
| [`removeStoreItem`](lib/client/api/library.ts.md#interface-removeStoreItem) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/library.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeThreadTurn`](lib/client/api/threads.ts.md#interface-removeThreadTurn) | function | ×1 | ×1 | Remove `turn` and every later turn; answers them, oldest first. Rejects with ApiError 409 while a turn runs. No event… | `src/frontend/lib/client/api/threads.ts:220-224` |
| [`removeThreadTurn`](lib/client/api/threads.ts.md#interface-removeThreadTurn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeVaultAccess`](lib/client/api/vaultAccess.ts.md#interface-removeVaultAccess) | function | ×1 | ×2 | Take the entry from agents on every host; the password manager keeps its item. | `src/frontend/lib/client/api/vaultAccess.ts:20-22` |
| [`removeVaultAccess`](lib/client/api/vaultAccess.ts.md#interface-removeVaultAccess) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/vaultAccess.ts | `src/frontend/lib/client/index.ts:9` |
| [`removeWorktree`](lib/client/api/git.ts.md#interface-removeWorktree) | function | ×1 | ×2 | Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off. | `src/frontend/lib/client/api/git.ts:22-24` |
| [`removeWorktree`](lib/client/api/git.ts.md#interface-removeWorktree) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/index.ts:9` |
| [`renameProject`](lib/client/api/projects.ts.md#interface-renameProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:35-37` |
| [`renameProject`](lib/client/api/projects.ts.md#interface-renameProject) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`renameSessionRow`](lib/client/state/sessionRows.ts.md#interface-renameSessionRow) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`renameSessionRow`](lib/client/state/sessionRows.ts.md#interface-renameSessionRow) | function | ×1 | ×1 | Names the session, also in Pi's terminal. | `src/frontend/lib/client/state/sessionRows.ts:281-284` |
| [`renameThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-renameThreadWorkspace) | function | ×1 | ×1 | Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or… | `src/frontend/lib/client/api/threadWorkspace.ts:60-62` |
| [`renameThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-renameThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`renameZettelkastenFolder`](lib/client/api/zettelkasten.ts.md#interface-renameZettelkastenFolder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:51-53` |
| [`renameZettelkastenFolder`](lib/client/api/zettelkasten.ts.md#interface-renameZettelkastenFolder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`renderCanvasTextToJpeg`](lib/canvasRender.ts.md#interface-renderCanvasTextToJpeg) | function | ×1 | ×1 | Null when the canvas holds no ink, text, shapes or images. | `src/frontend/lib/canvasRender.ts:19-26` |
| [`renderStrokesToJpeg`](lib/canvasExport.ts.md#interface-renderStrokesToJpeg) | function | ×1 | ×1 |  | `src/frontend/lib/canvasExport.ts:288-295` |
| [`reopenFindings`](lib/client/api/findings.ts.md#interface-reopenFindings) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:38-40` |
| [`reopenFindings`](lib/client/api/findings.ts.md#interface-reopenFindings) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`replaceScheduledTask`](lib/client/api/schedules.ts.md#interface-replaceScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:15-17` |
| [`replaceScheduledTask`](lib/client/api/schedules.ts.md#interface-replaceScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`requestRoutes`](lib/domain/edgeRouting.ts.md#interface-requestRoutes) | function | ×1 | ×1 | Routes in the background, in the order asked; null when routing is unavailable or failed. | `src/frontend/lib/domain/edgeRouting.ts:61-65` |
| [`resetProviderUsage`](lib/client/api/system.ts.md#interface-resetProviderUsage) | function | ×1 | ×1 | Spend a banked rate-limit reset of `account`, which Pi must still use; a repeated `requestId` spends it once. | `src/frontend/lib/client/api/system.ts:22-25` |
| [`resetProviderUsage`](lib/client/api/system.ts.md#interface-resetProviderUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`resetResources`](lib/client/state/resource.ts.md#interface-resetResources) | function | ×1 | ×1 | Forget every value and read in progress without notifying, so one test's values never reach the next. | `src/frontend/lib/client/state/resource.ts:291-294` |
| [`restoreHistory`](lib/domain/canvasDocument.ts.md#interface-restoreHistory) | function | ×1 | ×2 | Undoes or redoes a recorded delta on the live document. A change whose entity was edited since is skipped; removed… | `src/frontend/lib/domain/canvasDocument.ts:378-412` |
| [`resultRowHtml`](lib/repo-map/palette-lib.ts.md#interface-resultRowHtml) | function | ×1 | ×1 | `state` is null for an id the graph does not hold. | `src/frontend/lib/repo-map/palette-lib.ts:243-257` |
| [`retryWhenStale`](lib/client/state/resource.ts.md#interface-retryWhenStale) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resource.ts | `src/frontend/lib/client/index.ts:25` |
| [`retryWhenStale`](lib/client/state/resource.ts.md#interface-retryWhenStale) | function | ×1 | ×1 | Run `read` once at the next `revalidateStale`, unless `signal` aborted by then. | `src/frontend/lib/client/state/resource.ts:239-244` |
| [`revalidateCheckout`](lib/client/state/resources.ts.md#interface-revalidateCheckout) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`revalidateCheckout`](lib/client/state/resources.ts.md#interface-revalidateCheckout) | function | ×1 | ×1 | Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs… | `src/frontend/lib/client/state/resources.ts:186-189` |
| [`revalidateOnActivation`](lib/client/state/resources.ts.md#interface-revalidateOnActivation) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`revalidateOnActivation`](lib/client/state/resources.ts.md#interface-revalidateOnActivation) | function | ×1 | ×1 | Read again what can change without a change event, for a tab that comes to the front: project lists and architectures… | `src/frontend/lib/client/state/resources.ts:177-183` |
| [`revealHit`](lib/findInPage.ts.md#interface-revealHit) | function | ×1 | ×1 | Centers `hit` in every scroll container and camera surface around it that does not show it. `clearTop` as in `isInView`. | `src/frontend/lib/findInPage.ts:320-350` |
| [`reviewThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-reviewThreadWorkspace) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threadWorkspace.ts:45-47` |
| [`reviewThreadWorkspace`](lib/client/api/threadWorkspace.ts.md#interface-reviewThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`reviewsText`](lib/factory-answers/detail-text.ts.md#interface-reviewsText) | function | ×1 | ×1 | A wave's task reviews, then its own passes, each in the given order. | `src/frontend/lib/factory-answers/detail-text.ts:44-49` |
| [`revokeShare`](lib/client/api/shareLinks.ts.md#interface-revokeShare) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:31-33` |
| [`revokeShare`](lib/client/api/shareLinks.ts.md#interface-revokeShare) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`roundedPath`](lib/domain/edgeRouting.ts.md#interface-roundedPath) | function | ×1 | ×2 | A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment. | `src/frontend/lib/domain/edgeRouting.ts:276-291` |
| [`runScheduledTask`](lib/client/api/schedules.ts.md#interface-runScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:23-25` |
| [`runScheduledTask`](lib/client/api/schedules.ts.md#interface-runScheduledTask) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/schedules.ts | `src/frontend/lib/client/index.ts:9` |
| [`sandboxAssetUrl`](lib/client/urls.ts.md#interface-sandboxAssetUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`sandboxAssetUrl`](lib/client/urls.ts.md#interface-sandboxAssetUrl) | function | ×1 | ×1 |  | `src/frontend/lib/client/urls.ts:63-65` |
| [`saveAllowedSecret`](lib/client/api/vaultAccess.ts.md#interface-saveAllowedSecret) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/vaultAccess.ts:11-13` |
| [`saveAllowedSecret`](lib/client/api/vaultAccess.ts.md#interface-saveAllowedSecret) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/vaultAccess.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveClaudeApiKey`](lib/client/api/system.ts.md#interface-saveClaudeApiKey) | function | ×1 | ×1 | Store or replace the API key of `account`; its credit of `monthlyUsd` renews on `renewalDay` of each month. | `src/frontend/lib/client/api/system.ts:45-47` |
| [`saveClaudeApiKey`](lib/client/api/system.ts.md#interface-saveClaudeApiKey) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveMachines`](lib/client/api/system.ts.md#interface-saveMachines) | function | ×1 | ×1 | Replace the whole list. | `src/frontend/lib/client/api/system.ts:131-133` |
| [`saveMachines`](lib/client/api/system.ts.md#interface-saveMachines) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveModelDefaults`](lib/client/api/models.ts.md#interface-saveModelDefaults) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:28-30` |
| [`saveModelDefaults`](lib/client/api/models.ts.md#interface-saveModelDefaults) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveModelProviders`](lib/client/api/models.ts.md#interface-saveModelProviders) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:13-18` |
| [`saveModelProviders`](lib/client/api/models.ts.md#interface-saveModelProviders) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`saveModelTabOrder`](lib/client/api/models.ts.md#interface-saveModelTabOrder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:20-22` |
| [`saveModelTabOrder`](lib/client/api/models.ts.md#interface-saveModelTabOrder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`savePasskeyAccess`](lib/client/api/vaultAccess.ts.md#interface-savePasskeyAccess) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/vaultAccess.ts:15-17` |
| [`savePasskeyAccess`](lib/client/api/vaultAccess.ts.md#interface-savePasskeyAccess) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/vaultAccess.ts | `src/frontend/lib/client/index.ts:9` |
| [`savePrompt`](lib/client/api/models.ts.md#interface-savePrompt) | function | ×1 | ×1 | Save the prompt `slug`, over the stored one when it exists. | `src/frontend/lib/client/api/models.ts:55-57` |
| [`savePrompt`](lib/client/api/models.ts.md#interface-savePrompt) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`savePromptOrder`](lib/client/api/models.ts.md#interface-savePromptOrder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:63-65` |
| [`savePromptOrder`](lib/client/api/models.ts.md#interface-savePromptOrder) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/index.ts:9` |
| [`scheduleOf`](lib/domain/schedules.ts.md#interface-scheduleOf) | function | ×1 | ×1 | The schedule a draft stands for, null while a field it needs is empty. | `src/frontend/lib/domain/schedules.ts:76-89` |
| [`scrollForReader`](lib/readerScroll.ts.md#interface-scrollForReader) | function | ×1 | ×1 | Scroll `scroller` by a distance the reader asked for. | `src/frontend/lib/readerScroll.ts:15-18` |
| [`searchRootFiles`](lib/client/api/fileroots.ts.md#interface-searchRootFiles) | function | ×1 | ×2 | The files that match `query` best, ranked on the host; only those in `folder` when given. A blank query prepares the… | `src/frontend/lib/client/api/fileroots.ts:15-18` |
| [`searchRootFiles`](lib/client/api/fileroots.ts.md#interface-searchRootFiles) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/index.ts:9` |
| [`section`](lib/factory-answers/detail-text.ts.md#interface-section) | function | ×1 | ×1 |  | `src/frontend/lib/factory-answers/detail-text.ts:20-22` |
| [`segmentsHead`](lib/answerSegments.ts.md#interface-segmentsHead) | function | ×1 | ×1 | The first segments, up to a collapsed card's share of answer text; reasoning does not count. | `src/frontend/lib/answerSegments.ts:58-72` |
| [`selectThreadPreview`](lib/client/api/threadWorkspace.ts.md#interface-selectThreadPreview) | function | ×1 | ×2 | Start the preview of the thread's workspace because the user opens it; `hasFreshData` restarts it on a new copy of the… | `src/frontend/lib/client/api/threadWorkspace.ts:65-68` |
| [`selectThreadPreview`](lib/client/api/threadWorkspace.ts.md#interface-selectThreadPreview) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`serializeCanvasDoc`](lib/domain/canvasDocument.ts.md#interface-serializeCanvasDoc) | function | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:303-305` |
| [`sessionForest`](lib/client/state/sessionRows.ts.md#interface-sessionForest) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`sessionForest`](lib/client/state/sessionRows.ts.md#interface-sessionForest) | function | ×1 | ×1 | Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root. | `src/frontend/lib/client/state/sessionRows.ts:96-107` |
| [`setProjectArchived`](lib/client/api/projects.ts.md#interface-setProjectArchived) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:31-33` |
| [`setProjectArchived`](lib/client/api/projects.ts.md#interface-setProjectArchived) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/index.ts:9` |
| [`severityCountLabel`](lib/domain/severities.ts.md#interface-severityCountLabel) | constant | ×1 | ×1 | How many findings of a severity, e.g. "2 critical". | `src/frontend/lib/domain/severities.ts:21` |
| [`shapeTextBox`](lib/diagramDrawing.ts.md#interface-shapeTextBox) | function | ×1 | ×1 | The box around a shape's text, null without one. | `src/frontend/lib/diagramDrawing.ts:253-259` |
| [`shareLinkUrl`](lib/client/api/shareLinks.ts.md#interface-shareLinkUrl) | function | ×1 | ×1 | The page opening a link. The secret rides in the fragment, which browsers never send to the page's host. | `src/frontend/lib/client/api/shareLinks.ts:48-50` |
| [`shareLinkUrl`](lib/client/api/shareLinks.ts.md#interface-shareLinkUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`sharedCanvasEndpoint`](lib/client/api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:43-45` |
| [`sharedCanvasEndpoint`](lib/client/api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`sharedContentUrl`](lib/client/api/shareLinks.ts.md#interface-sharedContentUrl) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:39-41` |
| [`sharedContentUrl`](lib/client/api/shareLinks.ts.md#interface-sharedContentUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/shareLinks.ts | `src/frontend/lib/client/index.ts:9` |
| [`shutdownKernel`](lib/client/api/jupyter.ts.md#interface-shutdownKernel) | function | ×1 | ×1 | Shut the kernel of the notebook at `path` down, whether or not one runs. | `src/frontend/lib/client/api/jupyter.ts:16-18` |
| [`shutdownKernel`](lib/client/api/jupyter.ts.md#interface-shutdownKernel) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/jupyter.ts | `src/frontend/lib/client/index.ts:9` |
| [`sidePoint`](lib/domain/diagramGeometry.ts.md#interface-sidePoint) | function | ×1 | ×1 | The point on `side` of `box`, `share` of the way along it. | `src/frontend/lib/domain/diagramGeometry.ts:46-53` |
| [`signOut`](lib/client/api/logins.ts.md#interface-signOut) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/logins.ts:36-38` |
| [`signOut`](lib/client/api/logins.ts.md#interface-signOut) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`sketchedFrame`](lib/diagramDrawing.ts.md#interface-sketchedFrame) | function | ×1 | ×1 | The outline of a `width` x `height` card traced twice by hand, always the same for the same `id`. | `src/frontend/lib/diagramDrawing.ts:87-91` |
| [`startFactoryPreview`](lib/client/api/factory.ts.md#interface-startFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/factory.ts:45-47` |
| [`startFactoryPreview`](lib/client/api/factory.ts.md#interface-startFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`startFindingsCleanUp`](lib/client/api/findings.ts.md#interface-startFindingsCleanUp) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:42-44` |
| [`startFindingsCleanUp`](lib/client/api/findings.ts.md#interface-startFindingsCleanUp) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/findings.ts | `src/frontend/lib/client/index.ts:9` |
| [`startKernel`](lib/client/api/jupyter.ts.md#interface-startKernel) | function | ×1 | ×2 | Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one. | `src/frontend/lib/client/api/jupyter.ts:11-13` |
| [`startKernel`](lib/client/api/jupyter.ts.md#interface-startKernel) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/jupyter.ts | `src/frontend/lib/client/index.ts:9` |
| [`startRedeploy`](lib/client/api/system.ts.md#interface-startRedeploy) | function | ×1 | ×1 | Start the production redeploy, the backend restarts shortly after. Host-access logins only. | `src/frontend/lib/client/api/system.ts:109-111` |
| [`startRedeploy`](lib/client/api/system.ts.md#interface-startRedeploy) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`startSignIn`](lib/client/api/logins.ts.md#interface-startSignIn) | function | ×1 | ×1 | Start a sign-in, which cancels a running one of the same login. It asks nothing yet: read it again for its questions. | `src/frontend/lib/client/api/logins.ts:17-19` |
| [`startSignIn`](lib/client/api/logins.ts.md#interface-startSignIn) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/logins.ts | `src/frontend/lib/client/index.ts:9` |
| [`startupThemeScript`](lib/theme/startupTheme.ts.md#interface-startupThemeScript) | function | ×1 | ×1 | The inline script that shows the stored theme; dark without glass where none is stored. | `src/frontend/lib/theme/startupTheme.ts:44-46` |
| [`steerThreadMessage`](lib/client/api/threads.ts.md#interface-steerThreadMessage) | function | ×1 | ×1 | Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`. | `src/frontend/lib/client/api/threads.ts:238-241` |
| [`steerThreadMessage`](lib/client/api/threads.ts.md#interface-steerThreadMessage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`steppedRoute`](lib/domain/edgeRouting.ts.md#interface-steppedRoute) | function | ×1 | ×1 | A right-angled route from the right side of `source` to the left side of `target` that steps past the cards in between. | `src/frontend/lib/domain/edgeRouting.ts:188-204` |
| [`stopFactoryPreview`](lib/client/api/factory.ts.md#interface-stopFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/factory.ts:49-51` |
| [`stopFactoryPreview`](lib/client/api/factory.ts.md#interface-stopFactoryPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/index.ts:9` |
| [`stopThreadPreview`](lib/client/api/threadWorkspace.ts.md#interface-stopThreadPreview) | function | ×1 | ×1 | Stop the preview until the user or the agent opens it again. | `src/frontend/lib/client/api/threadWorkspace.ts:76-78` |
| [`stopThreadPreview`](lib/client/api/threadWorkspace.ts.md#interface-stopThreadPreview) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/index.ts:9` |
| [`storageKeysUnder`](lib/storage.ts.md#interface-storageKeysUnder) | function | ×1 | ×1 | The keys under `prefix` that `readStorageOrMemory` has a value for. | `src/frontend/lib/storage.ts:76-84` |
| [`storeWorkbenchDiagram`](lib/client/api/workbench.ts.md#interface-storeWorkbenchDiagram) | function | ×1 | ×1 | Store a diagram's drawing as PDF next to the LaTeX file at *path*, its file named after *name*. | `src/frontend/lib/client/api/workbench.ts:38-40` |
| [`storeWorkbenchDiagram`](lib/client/api/workbench.ts.md#interface-storeWorkbenchDiagram) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`storeWorkbenchImage`](lib/client/api/workbench.ts.md#interface-storeWorkbenchImage) | function | ×1 | ×1 | Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder… | `src/frontend/lib/client/api/workbench.ts:28-30` |
| [`storeWorkbenchImage`](lib/client/api/workbench.ts.md#interface-storeWorkbenchImage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`storeWorkbenchPlot`](lib/client/api/workbench.ts.md#interface-storeWorkbenchPlot) | function | ×1 | ×1 | Store the saved plot *plot* as a still image next to the workbench file at *path*: a PDF for LaTeX, a PNG for Markdown. | `src/frontend/lib/client/api/workbench.ts:33-35` |
| [`storeWorkbenchPlot`](lib/client/api/workbench.ts.md#interface-storeWorkbenchPlot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/workbench.ts | `src/frontend/lib/client/index.ts:9` |
| [`storeZettelkastenPlot`](lib/client/api/zettelkasten.ts.md#interface-storeZettelkastenPlot) | function | ×1 | ×1 | Store the saved plot *plot* as a still image for the notes, resolving to the Markdown that shows it in any of them. | `src/frontend/lib/client/api/zettelkasten.ts:33-35` |
| [`storeZettelkastenPlot`](lib/client/api/zettelkasten.ts.md#interface-storeZettelkastenPlot) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`stretchedRoute`](lib/domain/edgeRouting.ts.md#interface-stretchedRoute) | function | ×1 | ×1 | A right-angled route after its cards moved: still attached and right-angled, but ignoring cards in the way. | `src/frontend/lib/domain/edgeRouting.ts:119-142` |
| [`strokeOutlinePath`](lib/drawing.ts.md#interface-strokeOutlinePath) | function | ×1 | ×2 | SVG path of a freehand stroke's outline, "" when the stroke is too short to outline. | `src/frontend/lib/drawing.ts:79-81` |
| [`subagentReportResource`](lib/client/state/threadWorkspace.ts.md#interface-subagentReportResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`subagentReportResource`](lib/client/state/threadWorkspace.ts.md#interface-subagentReportResource) | constant | ×1 | ×1 | The whole report of a completed subagent, by `&lt;thread id>/&lt;subagent id>`. | `src/frontend/lib/client/state/threadWorkspace.ts:91-94` |
| [`submitCanvasMutations`](lib/client/api/canvases.ts.md#interface-submitCanvasMutations) | function | ×1 | ×1 | Resolves with the revision holding these mutations; the stream delivers their content. | `src/frontend/lib/client/api/canvases.ts:49-51` |
| [`submitCanvasMutations`](lib/client/api/canvases.ts.md#interface-submitCanvasMutations) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/canvases.ts | `src/frontend/lib/client/index.ts:9` |
| [`subscribeConnectionState`](lib/client/streams/connection.ts.md#interface-subscribeConnectionState) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/connection.ts | `src/frontend/lib/client/index.ts:13` |
| [`subscribeConnectionState`](lib/client/streams/connection.ts.md#interface-subscribeConnectionState) | function | ×1 | ×1 | Call `listener` whenever `connectionState()` changes. Returns the unsubscribe. | `src/frontend/lib/client/streams/connection.ts:101-106` |
| [`subscribeToCanvasMutationBatches`](lib/client/streams/canvas.ts.md#interface-subscribeToCanvasMutationBatches) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/canvas.ts | `src/frontend/lib/client/index.ts:11` |
| [`subscribeToCanvasMutationBatches`](lib/client/streams/canvas.ts.md#interface-subscribeToCanvasMutationBatches) | function | ×1 | ×1 | Receive every batch of a canvas after `sinceRevision` (the snapshot's revision) once and in order. Returns the… | `src/frontend/lib/client/streams/canvas.ts:117-146` |
| [`subscribeToChanges`](lib/client/streams/changes.ts.md#interface-subscribeToChanges) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/changes.ts | `src/frontend/lib/client/index.ts:12` |
| [`subscribeToChanges`](lib/client/streams/changes.ts.md#interface-subscribeToChanges) | function | ×1 | ×1 | Hear of the changes other devices make, with `ownDevice` also of this device's own. Returns the unsubscribe. | `src/frontend/lib/client/streams/changes.ts:106-115` |
| [`switchClaudeAccount`](lib/client/api/system.ts.md#interface-switchClaudeAccount) | function | ×1 | ×1 | Have Pi use another subscription, on every host and in running threads too. | `src/frontend/lib/client/api/system.ts:28-30` |
| [`switchClaudeAccount`](lib/client/api/system.ts.md#interface-switchClaudeAccount) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`takeBackThreadMessage`](lib/client/api/threads.ts.md#interface-takeBackThreadMessage) | function | ×1 | ×1 | Take a waiting message off the queue and answer its content; rejects with ApiError 409 once the agent is taking it, 404… | `src/frontend/lib/client/api/threads.ts:232-235` |
| [`takeBackThreadMessage`](lib/client/api/threads.ts.md#interface-takeBackThreadMessage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/index.ts:9` |
| [`taskText`](lib/factory-answers/detail-text.ts.md#interface-taskText) | function | ×1 | ×1 | A task's brief, final message and open question, then what was said to and by its agent, oldest first: every message to… | `src/frontend/lib/factory-answers/detail-text.ts:116-130` |
| [`templateSetsResource`](lib/client/state/resources.ts.md#interface-templateSetsResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`templateSetsResource`](lib/client/state/resources.ts.md#interface-templateSetsResource) | constant | ×1 | ×1 | The LaTeX template sets a new file can start from. | `src/frontend/lib/client/state/resources.ts:135` |
| [`terminalSessionUrl`](lib/client/urls.ts.md#interface-terminalSessionUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/urls.ts | `src/frontend/lib/client/index.ts:4` |
| [`terminalSessionUrl`](lib/client/urls.ts.md#interface-terminalSessionUrl) | function | ×1 | ×1 |  | `src/frontend/lib/client/urls.ts:85-87` |
| [`themeColors`](lib/theme/customTheme.ts.md#interface-themeColors) | function | ×1 | ×3 | The colors `theme` gives one mode. | `src/frontend/lib/theme/customTheme.ts:220-233` |
| [`themeStylesheetScript`](lib/clientSetup.ts.md#interface-themeStylesheetScript) | function | ×1 | ×1 | The inline head script that loads the backend's color scheme without blocking the page; nothing in a desktop app… | `src/frontend/lib/clientSetup.ts:50-52` |
| [`threadAgentName`](lib/domain/threads.ts.md#interface-threadAgentName) | function | ×1 | ×1 | The agent a thread's header names: its agent's stored name, else `Coding`; null where neither is true (a role or an… | `src/frontend/lib/domain/threads.ts:105-108` |
| [`threadOfSession`](lib/client/state/sessionRows.ts.md#interface-threadOfSession) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`threadOfSession`](lib/client/state/sessionRows.ts.md#interface-threadOfSession) | function | ×1 | ×2 | The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is… | `src/frontend/lib/client/state/sessionRows.ts:236-240` |
| [`threadSecretsResource`](lib/client/state/threadLists.ts.md#interface-threadSecretsResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadLists.ts | `src/frontend/lib/client/index.ts:29` |
| [`threadSecretsResource`](lib/client/state/threadLists.ts.md#interface-threadSecretsResource) | constant | ×1 | ×1 | The open secret requests by thread. Changes are announced by the thread socket's `onSecretsChanged`. | `src/frontend/lib/client/state/threadLists.ts:14` |
| [`threadSubagentsResource`](lib/client/state/threadWorkspace.ts.md#interface-threadSubagentsResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadWorkspace.ts | `src/frontend/lib/client/index.ts:32` |
| [`threadSubagentsResource`](lib/client/state/threadWorkspace.ts.md#interface-threadSubagentsResource) | constant | ×1 | ×1 | The subagents each thread started, by its id. | `src/frontend/lib/client/state/threadWorkspace.ts:85-88` |
| [`threadUsageResource`](lib/client/state/threadUsage.ts.md#interface-threadUsageResource) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/threadUsage.ts | `src/frontend/lib/client/index.ts:31` |
| [`threadUsageResource`](lib/client/state/threadUsage.ts.md#interface-threadUsageResource) | function | ×1 | ×1 |  | `src/frontend/lib/client/state/threadUsage.ts:19-21` |
| [`toCss`](lib/theme/customTheme.ts.md#interface-toCss) | constant | ×1 | ×13 |  | `src/frontend/lib/theme/customTheme.ts:129` |
| [`toSplitRows`](lib/diff.ts.md#interface-toSplitRows) | function | ×1 | ×1 | Pairs each run of removed lines with the added run after it; context lines appear on both sides. | `src/frontend/lib/diff.ts:73-89` |
| [`toolPayload`](lib/toolCalls.ts.md#interface-toolPayload) | function | ×1 | ×2 |  | `src/frontend/lib/toolCalls.ts:12-43` |
| [`topicTree`](lib/client/api/memory.ts.md#interface-topicTree) | function | ×1 | ×1 | The topics below `path` with all levels under them, the whole tree without it. | `src/frontend/lib/client/api/memory.ts:6-8` |
| [`topicTree`](lib/client/api/memory.ts.md#interface-topicTree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/memory.ts | `src/frontend/lib/client/index.ts:9` |
| [`transcribeDictation`](lib/client/api/system.ts.md#interface-transcribeDictation) | function | ×1 | ×2 | Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence. | `src/frontend/lib/client/api/system.ts:103-106` |
| [`transcribeDictation`](lib/client/api/system.ts.md#interface-transcribeDictation) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/index.ts:9` |
| [`turnKeyOf`](lib/findInPage.ts.md#interface-turnKeyOf) | function | ×1 | ×3 |  | `src/frontend/lib/findInPage.ts:55-57` |
| [`untaggedAnswer`](lib/answerSegments.ts.md#interface-untaggedAnswer) | function | ×1 | ×1 | The answer with its reasoning tags as line breaks: the text the chat search counts its hits in. | `src/frontend/lib/answerSegments.ts:75-77` |
| [`visibleRows`](lib/repo-map/sidebar-lib.ts.md#interface-visibleRows) | function | ×1 | ×1 | The root, then depth-first the children of every open directory. | `src/frontend/lib/repo-map/sidebar-lib.ts:36-45` |
| [`watchFiles`](lib/client/streams/fileWatch.ts.md#interface-watchFiles) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/fileWatch.ts | `src/frontend/lib/client/index.ts:15` |
| [`watchFiles`](lib/client/streams/fileWatch.ts.md#interface-watchFiles) | function | ×1 | ×1 | Announce disk changes of files and folders to the `onFileChange` listeners until the returned function is called. A… | `src/frontend/lib/client/streams/fileWatch.ts:139-153` |
| [`watchPlugin`](lib/client/streams/pluginLive.ts.md#interface-watchPlugin) | re-export | ×1 | ×1 | from src/frontend/lib/client/streams/pluginLive.ts | `src/frontend/lib/client/index.ts:17` |
| [`watchPlugin`](lib/client/streams/pluginLive.ts.md#interface-watchPlugin) | function | ×1 | ×1 | Report the plugin's events to `onEvent` until the returned function is called, after a reconnect a `changed`. | `src/frontend/lib/client/streams/pluginLive.ts:14-20` |
| [`watchSessionRows`](lib/client/state/sessionRows.ts.md#interface-watchSessionRows) | re-export | ×1 | ×1 | from src/frontend/lib/client/state/sessionRows.ts | `src/frontend/lib/client/index.ts:27` |
| [`watchSessionRows`](lib/client/state/sessionRows.ts.md#interface-watchSessionRows) | function | ×1 | ×1 | Keep the session rows live while anything watches; returns the stop. | `src/frontend/lib/client/state/sessionRows.ts:208-218` |
| [`withDrawing`](lib/domain/canvasDocument.ts.md#interface-withDrawing) | function | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:204-211` |
| [`withoutFileLead`](lib/workbenchLead.ts.md#interface-withoutFileLead) | function | ×1 | ×1 | `text`, a first message or a title cut from one, without its lead. | `src/frontend/lib/workbenchLead.ts:33-35` |
| [`withoutToolHeading`](lib/domain/fileContent.ts.md#interface-withoutToolHeading) | function | ×1 | ×1 | A diagram tool's document without its heading, for a view that has no room for it. | `src/frontend/lib/domain/fileContent.ts:50-52` |
| [`workbenchLead`](lib/workbenchLead.ts.md#interface-workbenchLead) | function | ×1 | ×1 |  | `src/frontend/lib/workbenchLead.ts:37-42` |
| [`worktreesKey`](lib/client/state/resources.ts.md#interface-worktreesKey) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`worktreesKey`](lib/client/state/resources.ts.md#interface-worktreesKey) | constant | ×1 | ×2 | The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too. | `src/frontend/lib/client/state/resources.ts:126` |
| [`worktreesResource`](lib/client/state/resources.ts.md#interface-worktreesResource) | re-export | ×1 | ×2 | from src/frontend/lib/client/state/resources.ts | `src/frontend/lib/client/index.ts:26` |
| [`worktreesResource`](lib/client/state/resources.ts.md#interface-worktreesResource) | constant | ×1 | ×2 | Worktrees of each mount, by `worktreesKey`. | `src/frontend/lib/client/state/resources.ts:129-132` |
| [`writeDeviceSetting`](lib/settings/deviceSettings.ts.md#interface-writeDeviceSetting) | function | ×1 | ×1 |  | `src/frontend/lib/settings/deviceSettings.ts:114-116` |
| [`zettelkastenFolders`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenFolders) | function | ×1 | ×1 | The names of all folders, the empty ones too. | `src/frontend/lib/client/api/zettelkasten.ts:43-45` |
| [`zettelkastenFolders`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenFolders) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`zettelkastenNotes`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenNotes) | function | ×1 | ×2 | The notes that hold every word of `query`, the last changed first; all of them for an empty one. | `src/frontend/lib/client/api/zettelkasten.ts:11-13` |
| [`zettelkastenNotes`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenNotes) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/zettelkasten.ts | `src/frontend/lib/client/index.ts:9` |
| [`zoomCamera`](lib/domain/viewport.ts.md#interface-zoomCamera) | function | ×1 | ×2 | Scale the camera by `factor`. A "cursor" anchor keeps the world point under `cursor` fixed on screen. | `src/frontend/lib/domain/viewport.ts:42-58` |

**`cn`** · `src/frontend/lib/utils.ts:7-9` · function · ×175 files · ×453 uses

```ts
export function cn(...inputs: ClassValue[])
```

**`errorMessage`** · `src/frontend/lib/utils.ts:36-38` · function · ×76 files · ×100 uses

```ts
export function errorMessage(cause: unknown, fallback: string): string
```

`fallback` unless `cause` is an `Error` with a non-empty message.

**`baseName`** · `src/frontend/lib/paths.ts:4-7` · function · ×53 files · ×89 uses

```ts
export function baseName(path: string): string
```

**`describeError`** · `src/frontend/lib/utils.ts:31-33` · function · ×50 files · ×70 uses

```ts
export function describeError(error: unknown): string
```

**`cancelInteraction`** · `src/frontend/lib/perf/index.ts:12` · re-export · ×33 files · ×58 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](lib/perf/interactions.ts.md#interface-cancelInteraction)

**`cancelInteraction`** · `src/frontend/lib/perf/interactions.ts:168-170` · function · ×33 files · ×58 uses

```ts
export function cancelInteraction(name: InteractionName): void
```

Drop a running `name` with the steps marked but not painted yet, e.g. of a view closed before its content came.

**`createStore`** · `src/frontend/lib/store.ts:10-24` · function · ×25 files · ×35 uses

```ts
export function createStore<T>(initial: T): Store<T>
```

**`Point`** · `src/frontend/lib/domain/edgeBend.ts:4` · interface · ×24 files · ×80 uses

```ts
export interface Point
```

**`Point`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×23 files · ×79 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](lib/domain/edgeBend.ts.md#interface-Point)

**`interactionPainted`** · `src/frontend/lib/perf/index.ts:12` · re-export · ×23 files · ×40 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](lib/perf/interactions.ts.md#interface-interactionPainted)

**`interactionPainted`** · `src/frontend/lib/perf/interactions.ts:118-128` · function · ×23 files · ×40 uses

```ts
export function interactionPainted(name: InteractionName, step: Step, { key, count }: { key?: string; count?: number } = {}): void
```

Record `step` of a running `name` after the next paint, once; call it from an effect that committed the step's content.

**`Attachment`** · `src/frontend/lib/domain/types.ts:14-33` · interface · ×22 files · ×113 uses

```ts
export interface Attachment
```

**`LiveThreadState`** · `src/frontend/lib/client/index.ts:24` · re-export · ×21 files · ×65 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](lib/client/state/liveThread.ts.md#interface-LiveThreadState)

**`LiveThreadState`** · `src/frontend/lib/client/state/liveThread.ts:27-42` · interface · ×21 files · ×65 uses

```ts
export interface LiveThreadState
```

**`ApiError`** · `src/frontend/lib/client/http/request.ts:14-19` · class · ×20 files · ×32 uses

```ts
export class ApiError extends Error
```

A non-2xx answer: its status, and the `code` and `detail` where the backend's refusal names them.

**`ApiError`** · `src/frontend/lib/client/index.ts:9` · re-export · ×20 files · ×32 uses

Defined in [`src/frontend/lib/client/http/request.ts`](lib/client/http/request.ts.md#interface-ApiError)

**`DEVICE_SETTINGS`** · `src/frontend/lib/settings/deviceSettings.ts:62-102` · constant · ×20 files · ×32 uses

```ts
export const DEVICE_SETTINGS
```

**`startInteraction`** · `src/frontend/lib/perf/index.ts:12` · re-export · ×20 files · ×28 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](lib/perf/interactions.ts.md#interface-startInteraction)

**`startInteraction`** · `src/frontend/lib/perf/interactions.ts:95-104` · function · ×20 files · ×28 uses

```ts
export function startInteraction(name: InteractionName, { key }: { key?: string } = {}): void
```

Start `name` at the press being handled, else now, in place of a running one; `key` tells two targets apart.

**`callFactory`** · `src/frontend/lib/client/api/factory.ts:16-26` · function · ×19 files · ×26 uses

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

**`callFactory`** · `src/frontend/lib/client/index.ts:9` · re-export · ×19 files · ×26 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](lib/client/api/factory.ts.md#interface-callFactory)

**`isModKey`** · `src/frontend/lib/utils.ts:52-54` · function · ×18 files · ×18 uses

```ts
export function isModKey(event: { ctrlKey: boolean; metaKey: boolean }): boolean
```

Whether Ctrl or Cmd is held.

**`liveThread`** · `src/frontend/lib/client/index.ts:24` · re-export · ×17 files · ×22 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](lib/client/state/liveThread.ts.md#interface-liveThread)

**`liveThread`** · `src/frontend/lib/client/state/liveThread.ts:89-96` · function · ×17 files · ×22 uses

```ts
export function liveThread(threadId: string): LiveThread
```

**`CanvasDocument`** · `src/frontend/lib/domain/canvasDocument.ts:107-116` · interface · ×16 files · ×58 uses

```ts
export interface CanvasDocument
```

**`isInside`** · `src/frontend/lib/paths.ts:79-82` · function · ×16 files · ×25 uses

```ts
export function isInside(path: string, root: string): boolean
```

Whether `path` is `root` or below it.

**`dirName`** · `src/frontend/lib/paths.ts:10-13` · function · ×15 files · ×22 uses

```ts
export function dirName(path: string): string
```

Everything before the last slash, "" when there is none.

**`SessionRow`** · `src/frontend/lib/client/index.ts:27` · re-export · ×14 files · ×61 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-SessionRow)

**`SessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:25-33` · interface · ×14 files · ×61 uses

```ts
export interface SessionRow
```

One row of a session list: a thread.

**`ThreadItem`** · `src/frontend/lib/domain/threads.ts:185-207` · type · ×14 files · ×61 uses

```ts
export type ThreadItem
```

One item of a transcript as every agent view shows it, whatever harness ran the thread.

**`ThreadSummary`** · `src/frontend/lib/domain/threads.ts:227` · type · ×14 files · ×26 uses

```ts
export type ThreadSummary
```

A thread as lists and headers show it.
- `role` is null for a plain coding thread
- `harnessSessionId` is the harness's own id of the session, null until the harness started it
- `isSupervisor`: it started a factory wave
- `imported` is set for a thread made from an old Pi or OMP session

**`formatDuration`** · `src/frontend/lib/domain/factory.ts:237-244` · function · ×14 files · ×29 uses

```ts
export function formatDuration(ms: MaybeKnown): string
```

`42s`, `12m 34s`, `1h 5m`.

**`kindOf`** · `src/frontend/lib/paths.ts:55-65` · function · ×14 files · ×22 uses

```ts
export function kindOf(path: string): FileKind
```

The one rule for what kind of file `path` is, by which every view that opens files chooses. What a text holds: `fileContentOf`.

- `notebook`: on disk only, as kernels and saves need the host path; a stored `.ipynb` is text
- `architecture`: a stored `.c4` source of a project's diagram; on disk it is text
- `plot`: the plot tool's `.plot.json`; any other `.json` is text

**`ThreadItem`** · `src/frontend/lib/client/index.ts:30` · re-export · ×13 files · ×59 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadItem)

**`formatCost`** · `src/frontend/lib/domain/factory.ts:214-216` · function · ×13 files · ×21 uses

```ts
export function formatCost(dollars: MaybeKnown): string
```

`$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two.

**`isRecord`** · `src/frontend/lib/utils.ts:85-87` · function · ×13 files · ×37 uses

```ts
export function isRecord<V = unknown>(value: unknown): value is Record<string, V>
```

Whether `value` is an object, not null or an array; the value type `V` is not checked.

**`useUserSetting`** · `src/frontend/lib/settings/userSettings.ts:227-230` · function · ×13 files · ×25 uses

```ts
export function useUserSetting<K extends UserSettingName>(name: K): [UserSettings[K], (value: UserSettings[K]) => void]
```

**`FactoryTask`** · `src/frontend/lib/domain/factory.ts:98` · type · ×12 files · ×36 uses

```ts
export type FactoryTask
```

A row of `tasks.list`.

**`isEditableTarget`** · `src/frontend/lib/utils.ts:40-44` · function · ×12 files · ×12 uses

```ts
export function isEditableTarget(target: EventTarget | null, { includeSelect = false }: { includeSelect?: boolean } = {}): boolean
```

**`fileViewerRawUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×11 files · ×14 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-fileViewerRawUrl)

**`fileViewerRawUrl`** · `src/frontend/lib/client/urls.ts:48-51` · function · ×11 files · ×14 uses

```ts
export function fileViewerRawUrl(path: string, version = 0): string
```

Direct URL to a file's raw bytes (images, PDFs), usable as an `<img>`/PDF src; a new `version` makes the browser read a changed file again.

**`shortPath`** · `src/frontend/lib/paths.ts:15-17` · function · ×11 files · ×19 uses

```ts
export function shortPath(path: string): string
```

**`useDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:119-123` · function · ×11 files · ×16 uses

```ts
export function useDeviceSetting<T>(setting: DeviceSetting<T>): [T, (value: T) => void]
```

The value and its setter, in sync across components and tabs.

**`FactoryWaveRow`** · `src/frontend/lib/domain/factory.ts:157` · type · ×10 files · ×24 uses

```ts
export type FactoryWaveRow
```

A row of part `waveRows` of `waves.list`; the factory always sends the fields its published type leaves optional.

**`ProjectListItem`** · `src/frontend/lib/domain/projects.ts:27` · type · ×10 files · ×18 uses

```ts
export type ProjectListItem
```

`file_names` holds the display names the project gives its files, by path. `folder` is its folder on disk:
`linked_root`, what the user linked, else the mount named like its slug.

**`ThreadWorkspace`** · `src/frontend/lib/domain/threads.ts:264` · type · ×10 files · ×31 uses

```ts
export type ThreadWorkspace
```

The factory workspace a thread works in; `follow_up` is what the backend does next by itself.

**`WorkGraph`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×10 files · ×16 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](lib/factory-answers/generated-answers.ts.md#interface-WorkGraph)

**`WorkGraph`** · `src/frontend/lib/factory-answers/generated-answers.ts:248-250` · type · ×10 files · ×16 uses

```ts
export type WorkGraph
```

**`WorkNode`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×10 files · ×56 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](lib/factory-answers/generated-answers.ts.md#interface-WorkNode)

**`WorkNode`** · `src/frontend/lib/factory-answers/generated-answers.ts:222-246` · type · ×10 files · ×56 uses

```ts
export type WorkNode
```

**`isKeyOwnedByTarget`** · `src/frontend/lib/utils.ts:18-20` · function · ×10 files · ×11 uses

```ts
export function isKeyOwnedByTarget(event: Event): boolean
```

True for key events typed into an element that takes every key while focused (`data-owns-keys`): Neovim, a shell, the agent's browser.

**`readStorage`** · `src/frontend/lib/storage.ts:6-12` · function · ×10 files · ×11 uses

```ts
export function readStorage(key: string): string | null
```

**`AgentType`** · `src/frontend/lib/factory-answers/answers.ts:786` · type · ×9 files · ×21 uses

```ts
export type AgentType
```

**`Message`** · `src/frontend/lib/domain/types.ts:120-129` · type · ×9 files · ×75 uses

```ts
export type Message
```

**`ModelRef`** · `src/frontend/lib/domain/threads.ts:81` · type · ×9 files · ×25 uses

```ts
export type ModelRef
```

The model a thread runs; `thinking` is null for the harness's own level.

**`StrokeData`** · `src/frontend/lib/drawing.ts:4-14` · interface · ×9 files · ×25 uses

```ts
export interface StrokeData
```

**`ThreadSummary`** · `src/frontend/lib/client/index.ts:30` · re-export · ×9 files · ×17 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadSummary)

**`copyText`** · `src/frontend/lib/copyText.ts:2` · re-export · ×9 files · ×10 uses

Defined in [`src/frontend/packages/chat-ui/src/copyText.ts`](packages/chat-ui/src/copyText.ts.md#interface-copyText)

**`isDiskPath`** · `src/frontend/lib/paths.ts:68` · constant · ×9 files · ×12 uses

```ts
export const isDiskPath
```

A relative path like `project/notes.md` is a stored key, not a file on disk.

**`loadFileViewerText`** · `src/frontend/lib/client/api/fileroots.ts:81-84` · function · ×9 files · ×17 uses

```ts
export async function loadFileViewerText(path: string): Promise<string>
```

**`loadFileViewerText`** · `src/frontend/lib/client/index.ts:9` · re-export · ×9 files · ×17 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-loadFileViewerText)

**`prefersReducedMotion`** · `src/frontend/lib/utils.ts:47-49` · function · ×9 files · ×11 uses

```ts
export function prefersReducedMotion(): boolean
```

Whether the system asks for reduced motion, read anew on each call.

**`CanvasShape`** · `src/frontend/lib/domain/canvasDocument.ts:85-95` · interface · ×8 files · ×33 uses

```ts
export interface CanvasShape
```

A labelled shape of a diagram, part of the export.

**`FACTORY_VIEWS`** · `src/frontend/lib/client/index.ts:22` · re-export · ×8 files · ×14 uses

Defined in [`src/frontend/lib/client/state/factoryViews.ts`](lib/client/state/factoryViews.ts.md#interface-FACTORY_VIEWS)

**`FACTORY_VIEWS`** · `src/frontend/lib/client/state/factoryViews.ts:40-72` · constant · ×8 files · ×14 uses

```ts
export const FACTORY_VIEWS
```

**`ModelRef`** · `src/frontend/lib/client/index.ts:30` · re-export · ×8 files · ×23 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ModelRef)

**`ProjectDocument`** · `src/frontend/lib/domain/projects.ts:12-15` · type · ×8 files · ×17 uses

```ts
export type ProjectDocument
```

A project file; `name` is its display name, else its file name.
A folder entry (`mime` "inode/directory", a promoted LaTeX project) carries its file tree in `children`, null for a file.
A PDF's extraction, listed in a project, names the PDF's path in `extraction_of`.

**`RootDiffFiles`** · `src/frontend/lib/domain/files.ts:55` · type · ×8 files · ×12 uses

```ts
export type RootDiffFiles
```

The changed files of a working tree; a file's line counts are null without a text diff.

**`TakenBackMessage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×8 files · ×11 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-TakenBackMessage)

**`TakenBackMessage`** · `src/frontend/lib/domain/threads.ts:75` · type · ×8 files · ×11 uses

```ts
export type TakenBackMessage
```

A waiting message taken off the queue, to change and send again.

**`formatCount`** · `src/frontend/lib/utils.ts:70-76` · function · ×8 files · ×29 uses

```ts
export function formatCount(value: number): string
```

`950`, `11.5k`, `388k`, `1.05M`, `1.23B`: three significant digits at most.

**`platform`** · `src/frontend/lib/platform/index.ts:46` · constant · ×8 files · ×19 uses

```ts
export const platform: Platform
```

**`relativeIn`** · `src/frontend/lib/paths.ts:85-88` · function · ×8 files · ×9 uses

```ts
export function relativeIn(base: string, path: string): string
```

Unchanged when `path` is not below `base`.

**`BrainstormRef`** · `src/frontend/lib/domain/brainstorm.ts:68` · type · ×7 files · ×7 uses

```ts
export type BrainstormRef
```

The repository and store of a session's brainstorm.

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

**`ModelsResponse`** · `src/frontend/lib/domain/types.ts:139` · type · ×7 files · ×16 uses

```ts
export type ModelsResponse
```

**`Rect`** · `src/frontend/lib/domain/edgeBend.ts:6-9` · interface · ×7 files · ×16 uses

```ts
export interface Rect extends Point
```

**`Rect`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×7 files · ×16 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](lib/domain/edgeBend.ts.md#interface-Rect)

**`SessionStatus`** · `src/frontend/lib/client/index.ts:27` · re-export · ×7 files · ×18 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-SessionStatus)

**`SessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:50-67` · interface · ×7 files · ×18 uses

```ts
export interface SessionStatus
```

What a row's dot shows.

**`Transcript`** · `src/frontend/lib/client/index.ts:30` · re-export · ×7 files · ×10 uses

Defined in [`src/frontend/lib/client/state/threadTypes.ts`](lib/client/state/threadTypes.ts.md#interface-Transcript)

**`Transcript`** · `src/frontend/lib/client/state/threadTypes.ts:16-23` · interface · ×7 files · ×10 uses

```ts
export interface Transcript
```

**`capturePointerDrag`** · `src/frontend/lib/pointer.ts:11-41` · function · ×7 files · ×10 uses

```ts
export function capturePointerDrag(
  handle: HTMLElement,
  pointerId: number,
  { onMove, onEnd, pageCursor }: { onMove: (event: PointerEvent) => void; onEnd?: () => void; pageCursor?: string },
): () => void
```

Captures the pointer on `handle`, also over embedded pages, and reports its moves until release, cancel or lost capture, then runs `onEnd` once.

- `pageCursor` shows on the whole page while dragging, which then selects no text
- The returned function stops the drag without calling `onEnd`

**`onFileMove`** · `src/frontend/lib/client/index.ts:23` · re-export · ×7 files · ×8 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](lib/client/state/fileEvents.ts.md#interface-onFileMove)

**`onFileMove`** · `src/frontend/lib/client/state/fileEvents.ts:24-33` · function · ×7 files · ×8 uses

```ts
export function onFileMove(listener: FileMoveListener): () => void
```

Call `listener` for every file moved on any device. Returns the unsubscribe.

**`projectDocumentsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×7 files · ×7 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-projectDocumentsResource)

**`projectDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:105-113` · constant · ×7 files · ×7 uses

```ts
export const projectDocumentsResource
```

The files each project lists, by project slug, none for a project that no longer exists.

**`refresh`** · `src/frontend/lib/client/index.ts:25` · re-export · ×7 files · ×7 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-refresh)

**`refresh`** · `src/frontend/lib/client/state/resource.ts:227-231` · function · ×7 files · ×7 uses

```ts
export async function refresh<T>(resource: Resource<T>): Promise<void>
```

Invalidate `resource` and wait for the re-read of a held, subscribed value. A failed read keeps the value and rejects nothing.

**`syncCursorReady`** · `src/frontend/lib/client/index.ts:12` · re-export · ×7 files · ×7 uses

Defined in [`src/frontend/lib/client/streams/changes.ts`](lib/client/streams/changes.ts.md#interface-syncCursorReady)

**`syncCursorReady`** · `src/frontend/lib/client/streams/changes.ts:97-103` · function · ×7 files · ×7 uses

```ts
export function syncCursorReady(): Promise<void>
```

Resolves once the change feed delivers every later change. Await it before reading state that change events refresh, or
a change made during the read is missed. It never rejects, and resolves after a few seconds also without a connection.

**`trimSlash`** · `src/frontend/lib/paths.ts:74-76` · function · ×7 files · ×14 uses

```ts
export function trimSlash(path: string): string
```

Drops trailing slashes, the root `/` stays.

**`writeStorage`** · `src/frontend/lib/storage.ts:15-22` · function · ×7 files · ×8 uses

```ts
export function writeStorage(key: string, value: string): boolean
```

Store `value`; false when storage is unavailable or full.

**`PATH_COLLATOR`** · `src/frontend/lib/paths.ts:71` · constant · ×6 files · ×7 uses

```ts
export const PATH_COLLATOR
```

Natural, case-insensitive order: "file2" before "file10".

**`PatchLine`** · `src/frontend/lib/diff.ts:3-8` · interface · ×6 files · ×18 uses

```ts
export interface PatchLine
```

**`PiRepository`** · `src/frontend/lib/client/api/pi.ts:8` · type · ×6 files · ×22 uses

```ts
export type PiRepository
```

**`PiRepository`** · `src/frontend/lib/client/index.ts:9` · re-export · ×6 files · ×22 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](lib/client/api/pi.ts.md#interface-PiRepository)

**`ThreadCommand`** · `src/frontend/lib/domain/threads.ts:236` · type · ×6 files · ×17 uses

```ts
export type ThreadCommand
```

A command of the harness or its extensions, such as Pi's `/compact`; `description` is empty when it has none.

**`appPath`** · `src/frontend/lib/paths.ts:30-32` · function · ×6 files · ×10 uses

```ts
export function appPath(path: string): string
```

`path` under the base path the app is served at, for `public/` files and hand-opened URLs, which Next does not prefix.

**`factoryRead`** · `src/frontend/lib/client/index.ts:21` · re-export · ×6 files · ×7 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](lib/client/state/factoryReads.ts.md#interface-factoryRead)

**`factoryRead`** · `src/frontend/lib/client/state/factoryReads.ts:164-171` · function · ×6 files · ×7 uses

```ts
export function factoryRead<A extends FactoryReadAction>({ action, params, topics }: FactoryViewRead<A>): FactoryRead<FactoryReadAnswers[A]>
```

The shared read of a view's declaration: equal action and params give the same one.

**`formatTokens`** · `src/frontend/lib/domain/factory.ts:219-221` · function · ×6 files · ×14 uses

```ts
export function formatTokens(count: MaybeKnown): string
```

`950`, `48.2k`, `3.14M`.

**`inkColor`** · `src/frontend/lib/drawing.ts:37-39` · function · ×6 files · ×8 uses

```ts
export function inkColor(color: string): string
```

Display colour of stored ink: the pen's presets follow the theme, so that they stay readable on a dark canvas.

**`isAltOnly`** · `src/frontend/lib/utils.ts:56-58` · function · ×6 files · ×7 uses

```ts
export function isAltOnly(event: { altKey: boolean; ctrlKey: boolean; metaKey: boolean; shiftKey: boolean }): boolean
```

**`isTurnInProgress`** · `src/frontend/lib/domain/threads.ts:119` · constant · ×6 files · ×9 uses

```ts
export const isTurnInProgress
```

A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up.

**`parseHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:4-10` · function · ×6 files · ×10 uses

```ts
export function parseHistoryFile(historyFile: string): { slug: string | null; filename: string }
```

A bare filename has no slug.

**`projectsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×6 files · ×9 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-projectsResource)

**`projectsResource`** · `src/frontend/lib/client/state/resources.ts:99` · constant · ×6 files · ×9 uses

```ts
export const projectsResource
```

**`showSurface`** · `src/frontend/lib/perf/index.ts:14` · re-export · ×6 files · ×6 uses

Defined in [`src/frontend/lib/perf/view.ts`](lib/perf/view.ts.md#interface-showSurface)

**`showSurface`** · `src/frontend/lib/perf/view.ts:20-28` · function · ×6 files · ×6 uses

```ts
export function showSurface(surface: Surface, count?: number): () => void
```

Note `surface` as shown, with the `count` of what it lists. Returns the release.

**`threadWorkspaceResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×6 files · ×14 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](lib/client/state/threadWorkspace.ts.md#interface-threadWorkspaceResource)

**`threadWorkspaceResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:9-14` · constant · ×6 files · ×14 uses

```ts
export const threadWorkspaceResource: ResourceFamily<ThreadWorkspaceState>
```

The workspace and preview of each thread, by its id. A thread without a value is read by itself, held ones share a request.

**`useDraftValue`** · `src/frontend/lib/draftStore.ts:120-131` · function · ×6 files · ×7 uses

```ts
export function useDraftValue<Value>(store: DraftStore<Value>, draftKey: string | null): { key: string; value: Value }
```

The value of `draftKey` in `store` and the key to write it under; null keeps it in memory until the component unmounts.

**`workbenchKindOf`** · `src/frontend/lib/domain/workbench.ts:10-15` · function · ×6 files · ×10 uses

```ts
export function workbenchKindOf(path: string): WorkbenchKind | null
```

**`writeRootFile`** · `src/frontend/lib/client/api/fileroots.ts:76-79` · function · ×6 files · ×6 uses

```ts
export async function writeRootFile(path: string, content: string, base: string | undefined): Promise<string | undefined>
```

Write a mounted file.
- With `base`, the text `content` was made from, changes the file got since are merged in and the stored text is answered;
  rejects with ApiError 409, without writing, when they touch the same lines or the file is a `.canvas` or `.ipynb`
- With a `base` that is not empty a file that is gone is not written anew: rejects with ApiError 409 and code `file_gone`
- Without `base` the file is overwritten whatever it holds

**`writeRootFile`** · `src/frontend/lib/client/index.ts:9` · re-export · ×6 files · ×6 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-writeRootFile)

**`CanvasConnection`** · `src/frontend/lib/domain/canvasDocument.ts:98-105` · interface · ×5 files · ×8 uses

```ts
export interface CanvasConnection
```

An arrow that stays attached to the shapes `from` and `to`.

**`ChatListing`** · `src/frontend/lib/client/api/chat.ts:93` · type · ×5 files · ×16 uses

```ts
export type ChatListing
```

A chat of the user, project chats included.

**`ChatListing`** · `src/frontend/lib/client/index.ts:9` · re-export · ×5 files · ×16 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-ChatListing)

**`ChatRequest`** · `src/frontend/lib/domain/types.ts:135-137` · type · ×5 files · ×11 uses

```ts
export type ChatRequest
```

The request of `POST /api/chat`. The server ignores tools it does not offer; no `tools` means a tool-free completion.

**`ConnectionLine`** · `src/frontend/lib/domain/diagramGeometry.ts:16-24` · interface · ×5 files · ×6 uses

```ts
export interface ConnectionLine
```

A drawn connection: its SVG path, where its label sits and where its arrow head points.

**`ContextBreakdown`** · `src/frontend/lib/domain/threads.ts:57` · type · ×5 files · ×13 uses

```ts
export type ContextBreakdown
```

Where the thread's context tokens go; `estimated` parts are not measured.

**`Harness`** · `src/frontend/lib/domain/threads.ts:51` · type · ×5 files · ×9 uses

```ts
export type Harness
```

An agent program such as Pi and what it can do; `available` false: it cannot start threads now.

**`OffsetCamera`** · `src/frontend/lib/domain/viewport.ts:61` · interface · ×5 files · ×8 uses

```ts
export interface OffsetCamera
```

Shows world point `p` at screen point `p * scale + (x, y)`.

**`OutgoingImage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×5 files · ×8 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-OutgoingImage)

**`OutgoingImage`** · `src/frontend/lib/domain/threads.ts:254` · type · ×5 files · ×8 uses

```ts
export type OutgoingImage
```

An image the user attaches to a message, its bytes base64-encoded.

**`STATE_LABELS`** · `src/frontend/lib/repo-map/nodes.ts:37-42` · constant · ×5 files · ×8 uses

```ts
export const STATE_LABELS: Readonly<Record<FileState, string>>
```

**`TASK_STATE_LABELS`** · `src/frontend/lib/domain/factory.ts:74-85` · constant · ×5 files · ×5 uses

```ts
export const TASK_STATE_LABELS: Record<FactoryShownState, string>
```

**`ZettelkastenEntry`** · `src/frontend/lib/client/api/zettelkasten.ts:6` · type · ×5 files · ×11 uses

```ts
export type ZettelkastenEntry
```

A note as the list shows it; `name` identifies it and is what `[[name]]` links to.

**`ZettelkastenEntry`** · `src/frontend/lib/client/index.ts:9` · re-export · ×5 files · ×11 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-ZettelkastenEntry)

**`architectureSlug`** · `src/frontend/lib/domain/architecturePaths.ts:5` · constant · ×5 files · ×5 uses

```ts
export const architectureSlug
```

**`architectureSource`** · `src/frontend/lib/domain/architecturePaths.ts:7` · constant · ×5 files · ×5 uses

```ts
export const architectureSource
```

`graph/<slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace.

**`attachReference`** · `src/frontend/lib/client/api/references.ts:20-26` · function · ×5 files · ×5 uses

```ts
export async function attachReference(path: string): Promise<Attachment>
```

Attach any document as a live reference, which is read again on every send. `path` is an absolute path or a stored document's key.

**`attachReference`** · `src/frontend/lib/client/index.ts:10` · re-export · ×5 files · ×5 uses

Defined in [`src/frontend/lib/client/api/references.ts`](lib/client/api/references.ts.md#interface-attachReference)

**`attachmentTraits`** · `src/frontend/lib/domain/canvasAttachments.ts:18-24` · constant · ×5 files · ×5 uses

```ts
export const attachmentTraits: Record<AttachmentKind, AttachmentTraits>
```

**`blobToDataUrl`** · `src/frontend/lib/utils.ts:98-105` · function · ×5 files · ×5 uses

```ts
export function blobToDataUrl(blob: Blob): Promise<string>
```

**`browserClientPlatform`** · `src/frontend/lib/clientSetup.ts:92-102` · constant · ×5 files · ×5 uses

```ts
export const browserClientPlatform: ClientPlatform
```

**`canvasEndpoint`** · `src/frontend/lib/client/api/canvases.ts:15-17` · function · ×5 files · ×5 uses

```ts
export function canvasEndpoint(canvasKey: string): CanvasEndpoint
```

**`canvasEndpoint`** · `src/frontend/lib/client/index.ts:9` · re-export · ×5 files · ×5 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](lib/client/api/canvases.ts.md#interface-canvasEndpoint)

**`canvasEntityId`** · `src/frontend/lib/domain/canvasDocument.ts:188-190` · function · ×5 files · ×10 uses

```ts
export function canvasEntityId(): string
```

**`compactElapsed`** · `src/frontend/lib/utils.ts:61-67` · function · ×5 files · ×6 uses

```ts
export function compactElapsed(thenMs: number, nowMs: number): string
```

`now`, `5m`, `3h`, `2d`.

**`configureClient`** · `src/frontend/lib/client/setup.ts:31-33` · function · ×5 files · ×5 uses

```ts
export function configureClient(platform: ClientPlatform): void
```

**`fetchBytes`** · `src/frontend/lib/client/http/bytes.ts:6-8` · function · ×5 files · ×5 uses

```ts
export async function fetchBytes(url: string, init: ApiInit = {}): Promise<Blob>
```

The bytes behind `url`, absolute (also `blob:` and `data:`) or a backend path from `/api` on. Rejects with `ApiError` on a non-2xx.

**`fetchBytes`** · `src/frontend/lib/client/index.ts:5` · re-export · ×5 files · ×5 uses

Defined in [`src/frontend/lib/client/http/bytes.ts`](lib/client/http/bytes.ts.md#interface-fetchBytes)

**`fileContentOf`** · `src/frontend/lib/domain/fileContent.ts:127-136` · function · ×5 files · ×5 uses

```ts
export function fileContentOf(path: string, text: string): FileContent
```

**`fileLead`** · `src/frontend/lib/workbenchLead.ts:16-18` · function · ×5 files · ×5 uses

```ts
export function fileLead(path: string, cwd: string): string
```

**`gatewayModelId`** · `src/frontend/lib/models.ts:12-18` · function · ×5 files · ×5 uses

```ts
export function gatewayModelId(selector: string): string
```

The gateway's `<provider>/<id>` of a stored selector: `litellm_proxy/x` -> `x`, `gemini/m` -> `google/m`.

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

**`setUserSetting`** · `src/frontend/lib/settings/userSettings.ts:171-184` · function · ×5 files · ×5 uses

```ts
export function setUserSetting<K extends UserSettingName>(name: K, value: UserSettings[K])
```

Changes one setting: shown at once and stored on the server, back to the server's value when storing fails.

**`strokePath`** · `src/frontend/lib/drawing.ts:90-97` · function · ×5 files · ×7 uses

```ts
export function strokePath(stroke: StrokeData): string
```

**`$`** · `src/frontend/lib/repo-map/dom.ts:4-6` · function · ×4 files · ×37 uses

```ts
export function $(selector: string, root: ParentNode = document): HTMLElement
```

Only for elements that are sure to exist: a missing one is not reported.

**`ArchitectureOperation`** · `src/frontend/lib/domain/architecture.ts:21` · type · ×4 files · ×6 uses

```ts
export type ArchitectureOperation
```

**`ArchitectureWorkspace`** · `src/frontend/lib/domain/architecture.ts:16-19` · type · ×4 files · ×6 uses

```ts
export type ArchitectureWorkspace
```

`created`: per operation, the element id or new file path it created.

**`Bounds`** · `src/frontend/lib/drawing.ts:111` · interface · ×4 files · ×8 uses

```ts
export interface Bounds
```

**`BrainstormGraphNode`** · `src/frontend/lib/domain/brainstorm.ts:52` · type · ×4 files · ×23 uses

```ts
export type BrainstormGraphNode
```

**`BrainstormItem`** · `src/frontend/lib/domain/brainstorm.ts:40-43` · type · ×4 files · ×7 uses

```ts
export type BrainstormItem<R extends BrainstormRecordName>
```

An item of record `R`. Record fields are optional: an item written before a field existed lacks it.

**`CANVAS_LOOK`** · `src/frontend/lib/domain/diagramGeometry.ts:10` · constant · ×4 files · ×8 uses

```ts
export const CANVAS_LOOK: DiagramLook
```

Canvases are always hand-drawn, graphs let the user choose.

**`CanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:58` · type · ×4 files · ×8 uses

```ts
export type CanvasAttachment
```

A live window on a file or nested canvas, not part of the export.

**`ConnectionState`** · `src/frontend/lib/client/index.ts:13` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/streams/connection.ts`](lib/client/streams/connection.ts.md#interface-ConnectionState)

**`ConnectionState`** · `src/frontend/lib/client/streams/connection.ts:6` · type · ×4 files · ×6 uses

```ts
export type ConnectionState
```

**`DiffStart`** · `src/frontend/lib/domain/files.ts:10` · type · ×4 files · ×5 uses

```ts
export type DiffStart
```

What a branch's diff starts from: its target branch, or the commit its task or workspace started on.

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

**`InteractionName`** · `src/frontend/lib/perf/index.ts:13` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](lib/perf/interactions.ts.md#interface-InteractionName)

**`InteractionName`** · `src/frontend/lib/perf/interactions.ts:10-11` · type · ×4 files · ×4 uses

```ts
export type InteractionName
```

**`Json`** · `src/frontend/lib/client/index.ts:30` · re-export · ×4 files · ×7 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-Json)

**`Json`** · `src/frontend/lib/domain/threads.ts:28` · type · ×4 files · ×7 uses

```ts
export type Json
```

**`OpenSecretRequest`** · `src/frontend/lib/domain/threads.ts:295` · type · ×4 files · ×7 uses

```ts
export type OpenSecretRequest
```

A secret or passkey an agent asked for, open until the user answers or declines it. For a passkey `name` is the host of the page that asks.

**`PI_HARNESS`** · `src/frontend/lib/domain/threads.ts:313` · constant · ×4 files · ×7 uses

```ts
export const PI_HARNESS
```

The id of Pi as gigachad runs it, loading only what the thread's role lists.

**`PasskeyApprovalAnswer`** · `src/frontend/lib/domain/threads.ts:296` · type · ×4 files · ×6 uses

```ts
export type PasskeyApprovalAnswer
```

**`ROOT_ID`** · `src/frontend/lib/repo-map/nodes.ts:6` · constant · ×4 files · ×6 uses

```ts
export const ROOT_ID
```

**`RouteCard`** · `src/frontend/lib/domain/edgeRouting.ts:14-19` · interface · ×4 files · ×14 uses

```ts
export interface RouteCard extends Rect
```

**`Store`** · `src/frontend/lib/store.ts:4-8` · interface · ×4 files · ×4 uses

```ts
export interface Store<T>
```

`set` replaces the value and calls every subscriber before it returns.

**`ThreadId`** · `src/frontend/lib/domain/threads.ts:19` · type · ×4 files · ×7 uses

```ts
export type ThreadId
```

**`ThreadImage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×4 files · ×10 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadImage)

**`ThreadImage`** · `src/frontend/lib/domain/threads.ts:122-127` · interface · ×4 files · ×10 uses

```ts
export interface ThreadImage
```

An image a transcript item shows, `url` under `/api/threads`.

**`Usage`** · `src/frontend/lib/domain/types.ts:8-12` · type · ×4 files · ×13 uses

```ts
export type Usage
```

`Usage` and `Message` are type aliases, not interfaces: only those fit the schema's loose dicts of a saved chat

**`answerText`** · `src/frontend/lib/answerSegments.ts:80-82` · function · ×4 files · ×6 uses

```ts
export function answerText(content: string, isStreaming = false): string
```

The answer without its reasoning. While it streams, the beginning of a tag at its end is left out too.

**`centre`** · `src/frontend/lib/domain/edgeBend.ts:11` · constant · ×4 files · ×4 uses

```ts
export const centre
```

**`centre`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](lib/domain/edgeBend.ts.md#interface-centre)

**`configureClient`** · `src/frontend/lib/client/index.ts:3` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/client/setup.ts`](lib/client/setup.ts.md#interface-configureClient)

**`directoryId`** · `src/frontend/lib/repo-map/nodes.ts:8-10` · function · ×4 files · ×14 uses

```ts
export function directoryId(directoryPath: string): string
```

**`escapeHtml`** · `src/frontend/lib/repo-map/nodes.ts:53-55` · function · ×4 files · ×31 uses

```ts
export function escapeHtml(value: string): string
```

Safe as HTML text and as a quoted attribute value.

**`extOf`** · `src/frontend/lib/paths.ts:42-46` · function · ×4 files · ×4 uses

```ts
export function extOf(path: string): string
```

Lowercase extension without the dot, "" for none, also for dotfiles like `.env`.

**`fetchThreadBranches`** · `src/frontend/lib/client/api/threads.ts:51-53` · function · ×4 files · ×5 uses

```ts
export function fetchThreadBranches(cwd: string): Promise<ThreadBranches | null>
```

The branches a new thread in `cwd` can start from; null when it gets no workspace of its own.

**`fetchThreadBranches`** · `src/frontend/lib/client/index.ts:9` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThreadBranches)

**`formatAge`** · `src/frontend/lib/domain/factory.ts:226-234` · function · ×4 files · ×5 uses

```ts
export function formatAge(at: string, nowMs: number): string
```

How long ago `at` was, in the largest unit that fits: `5min`, `3h`, `2d` or `4w`; "" for an unreadable time.

**`inkPoint`** · `src/frontend/lib/drawing.ts:107-109` · function · ×4 files · ×4 uses

```ts
export function inkPoint(x: number, y: number, pressure: number): number[]
```

A stroke point as stored: x/y rounded to 0.01 units, pressure to 0.001.

**`insertHtml`** · `src/frontend/lib/repo-map/dom.ts:9-12` · function · ×4 files · ×19 uses

```ts
export function insertHtml(element: HTMLElement, html: string): void
```

The one place HTML reaches the DOM: every string in `html` must be escaped, and markdown sanitised, before.

**`loadChatHistory`** · `src/frontend/lib/client/api/chat.ts:47-51` · function · ×4 files · ×6 uses

```ts
export async function loadChatHistory(filename: string): Promise<ChatHistory>
```

**`loadChatHistory`** · `src/frontend/lib/client/index.ts:9` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-loadChatHistory)

**`mediaSource`** · `src/frontend/lib/client/api/uploads.ts:56-59` · function · ×4 files · ×7 uses

```ts
export function mediaSource(url: string): string
```

The source to show an attachment from: the uploaded file while this page has it, else `url`.

**`mediaSource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×4 files · ×7 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-mediaSource)

**`modelsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-modelsResource)

**`modelsResource`** · `src/frontend/lib/client/state/resources.ts:48` · constant · ×4 files · ×5 uses

```ts
export const modelsResource
```

**`notesResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-notesResource)

**`notesResource`** · `src/frontend/lib/client/state/resources.ts:102` · constant · ×4 files · ×5 uses

```ts
export const notesResource
```

Canvases and notes outside any project.

**`onFileRemoval`** · `src/frontend/lib/client/index.ts:23` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](lib/client/state/fileEvents.ts.md#interface-onFileRemoval)

**`onFileRemoval`** · `src/frontend/lib/client/state/fileEvents.ts:62-71` · function · ×4 files · ×4 uses

```ts
export function onFileRemoval(listener: (path: string) => void): () => void
```

Call `listener` with every path (a file or a folder) deleted on any device. Returns the unsubscribe.

**`opensInWorkbench`** · `src/frontend/lib/domain/workbench.ts:18-21` · function · ×4 files · ×7 uses

```ts
export function opensInWorkbench(path: string, available: readonly WorkbenchKind[] = WORKBENCH_KINDS): boolean
```

Takes a storage key or disk path and the kinds that can open. Notes (`note/<name>`) stay in the document editor.

**`pointsBounds`** · `src/frontend/lib/drawing.ts:113-122` · function · ×4 files · ×6 uses

```ts
export function pointsBounds(points: Iterable<readonly number[]>): Bounds | null
```

**`rankByScore`** · `src/frontend/lib/fuzzy.ts:39-45` · function · ×4 files · ×4 uses

```ts
export function rankByScore<T>(items: readonly T[], score: (item: T) => number | null): T[]
```

The `items` `score` matches, best first.

**`readFactoryAnswer`** · `src/frontend/lib/client/index.ts:21` · re-export · ×4 files · ×9 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](lib/client/state/factoryReads.ts.md#interface-readFactoryAnswer)

**`readFactoryAnswer`** · `src/frontend/lib/client/state/factoryReads.ts:51-58` · function · ×4 files · ×9 uses

```ts
export async function readFactoryAnswer<A extends FactoryAnswerAction>(action: A, params: Readonly<Record<string, unknown>>): Promise<FactoryAnswers[A]>
```

The core's answer; one the parser rejects throws its problem line.

**`rememberLastModel`** · `src/frontend/lib/settings/userSettings.ts:186-188` · function · ×4 files · ×4 uses

```ts
export function rememberLastModel(model: string)
```

**`rootTreeKey`** · `src/frontend/lib/client/index.ts:26` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-rootTreeKey)

**`rootTreeKey`** · `src/frontend/lib/client/state/resources.ts:119-120` · constant · ×4 files · ×6 uses

```ts
export const rootTreeKey
```

The key of `rootTreeResource`; the same folders in another order are the same key.

**`rootTreeResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-rootTreeResource)

**`rootTreeResource`** · `src/frontend/lib/client/state/resources.ts:123` · constant · ×4 files · ×6 uses

```ts
export const rootTreeResource
```

The file mounts' tree by `rootTreeKey`. A folder without `children` is not listed yet: its key names it once it is shown.

**`selectorIdOf`** · `src/frontend/lib/models.ts:26-29` · function · ×4 files · ×4 uses

```ts
export function selectorIdOf(models: ModelsResponse, gatewayId: string): string
```

The catalog's selector id for the gateway's `<provider>/<id>`, that id itself when no catalog entry names it.

**`sendToThread`** · `src/frontend/lib/client/api/threads.ts:150-153` · function · ×4 files · ×6 uses

```ts
export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode, messageKey?: string): Promise<void>
```

Send a message; one with a `messageKey` can be sent again with it, in mode `prompt` only, without arriving twice.

**`sendToThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×4 files · ×6 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-sendToThread)

**`servedModel`** · `src/frontend/lib/models.ts:93-97` · function · ×4 files · ×5 uses

```ts
export function servedModel(catalog: ModelsResponse | null | undefined, model: string | null): string | null
```

`model` if the catalog serves it, else null; unchanged while the catalog is still loading.

**`splitHighlights`** · `src/frontend/lib/drawing.ts:43-45` · function · ×4 files · ×4 uses

```ts
export function splitHighlights<Stroke extends StrokeData>(strokes: readonly Stroke[]): { highlights: Stroke[]; pen: Stroke[] }
```

**`toggled`** · `src/frontend/lib/utils.ts:78-82` · function · ×4 files · ×5 uses

```ts
export function toggled<T>(set: ReadonlySet<T>, value: T): Set<T>
```

**`uploadFile`** · `src/frontend/lib/client/api/uploads.ts:72-78` · function · ×4 files · ×5 uses

```ts
export async function uploadFile(chatId: string, file: File, slug: string | null = null, overwrite = false): Promise<Attachment>
```

**`uploadFile`** · `src/frontend/lib/client/index.ts:9` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-uploadFile)

**`watchCheckouts`** · `src/frontend/lib/client/index.ts:15` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/client/streams/fileWatch.ts`](lib/client/streams/fileWatch.ts.md#interface-watchCheckouts)

**`watchCheckouts`** · `src/frontend/lib/client/streams/fileWatch.ts:160-175` · function · ×4 files · ×4 uses

```ts
export function watchCheckouts(checkouts: readonly string[], onChange: (path: string) => void, listeners: CheckoutListeners = {}): () => void
```

Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its changed
files, commit or branches. Also once per checkout when its watch starts and after a reconnect. A folder outside a git
repository is never reported. Returns the unwatch.

**`AgentChoice`** · `src/frontend/lib/domain/threads.ts:93` · type · ×3 files · ×8 uses

```ts
export type AgentChoice
```

An agent a new thread can start with; `source` may hold values this client does not know.

**`ArchitectureView`** · `src/frontend/lib/domain/architecture.ts:9` · re-export · ×3 files · ×5 uses

Defined in [`src/c4/wire.ts`](../c4/wire.ts.md#interface-ViewPayload)

**`ArchitectureViewNode`** · `src/frontend/lib/domain/architecture.ts:7` · re-export · ×3 files · ×3 uses

Defined in [`src/c4/wire.ts`](../c4/wire.ts.md#interface-NodePayload)

**`BrainstormDecision`** · `src/frontend/lib/domain/brainstorm.ts:46` · type · ×3 files · ×12 uses

```ts
export type BrainstormDecision
```

**`BranchMeta`** · `src/frontend/lib/domain/histories.ts:10` · type · ×3 files · ×8 uses

```ts
export type BranchMeta
```

Empty for a chat that cannot be read; `qa_count` is null when its messages are malformed.

**`CanvasDrawing`** · `src/frontend/lib/domain/canvasDocument.ts:193` · type · ×3 files · ×7 uses

```ts
export type CanvasDrawing
```

What is drawn on a canvas and gets selected, erased and handed to another canvas together.

**`CanvasFrame`** · `src/frontend/lib/domain/canvasDocument.ts:16-23` · interface · ×3 files · ×3 uses

```ts
export interface CanvasFrame
```

A page or image that is part of the artwork and so of the export.

**`DEFAULT_PEN_COLOR`** · `src/frontend/lib/drawing.ts:26` · constant · ×3 files · ×3 uses

```ts
export const DEFAULT_PEN_COLOR
```

**`DiagramColor`** · `src/frontend/lib/domain/canvasDocument.ts:78` · type · ×3 files · ×9 uses

```ts
export type DiagramColor
```

**`DiagramLook`** · `src/frontend/lib/domain/diagramGeometry.ts:7` · type · ×3 files · ×7 uses

```ts
export type DiagramLook
```

How diagrams are drawn: with hand-traced outlines and handwriting, or exact.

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

**`FindingRef`** · `src/frontend/lib/client/api/findings.ts:8` · type · ×3 files · ×21 uses

```ts
export type FindingRef
```

**`FindingRef`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×21 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-FindingRef)

**`FindingsPanel`** · `src/frontend/lib/client/api/findings.ts:6` · type · ×3 files · ×11 uses

```ts
export type FindingsPanel
```

**`FindingsPanel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×11 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-FindingsPanel)

**`Login`** · `src/frontend/lib/client/api/logins.ts:6` · type · ×3 files · ×7 uses

```ts
export type Login
```

**`Login`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×7 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-Login)

**`MapViewRole`** · `src/frontend/lib/factory-answers/answers.ts:1671` · type · ×3 files · ×8 uses

```ts
export type MapViewRole
```

**`ModelDefaults`** · `src/frontend/lib/domain/types.ts:144` · type · ×3 files · ×10 uses

```ts
export type ModelDefaults
```

**`ModelProvider`** · `src/frontend/lib/domain/types.ts:146` · type · ×3 files · ×14 uses

```ts
export type ModelProvider
```

**`NestedToolCall`** · `src/frontend/lib/domain/threads.ts:156-164` · interface · ×3 files · ×4 uses

```ts
export interface NestedToolCall
```

A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept.

**`PLOT_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:377` · constant · ×3 files · ×3 uses

```ts
export const PLOT_UI_PART_TOOL
```

**`PiView`** · `src/frontend/lib/domain/types.ts:160-163` · type · ×3 files · ×4 uses

```ts
export type PiView
```

What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null
until its first message creates one.

**`PlotFigure`** · `src/frontend/lib/domain/types.ts:43-47` · interface · ×3 files · ×4 uses

```ts
export interface PlotFigure
```

Plotly figure JSON as `fig.to_json()` writes it.

**`RIGHTWARD_ROUTING`** · `src/frontend/lib/domain/edgeRouting.ts:42` · constant · ×3 files · ×3 uses

```ts
export const RIGHTWARD_ROUTING: RoutingStyle
```

For a left-to-right diagram with narrow gaps between its columns.

**`Resource`** · `src/frontend/lib/client/index.ts:25` · re-export · ×3 files · ×11 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-Resource)

**`Resource`** · `src/frontend/lib/client/state/resource.ts:6-22` · interface · ×3 files · ×11 uses

```ts
export interface Resource<T>
```

One backend value shared by every subscriber.

**`SEVERITIES`** · `src/frontend/lib/domain/severities.ts:4` · constant · ×3 files · ×4 uses

```ts
export const SEVERITIES
```

Most severe first.

**`STATE_COLORS`** · `src/frontend/lib/repo-map/nodes.ts:30-35` · constant · ×3 files · ×3 uses

```ts
export const STATE_COLORS: Readonly<Record<FileState, string>>
```

**`STATE_ORDER`** · `src/frontend/lib/repo-map/nodes.ts:28` · constant · ×3 files · ×5 uses

```ts
export const STATE_ORDER: readonly FileState[]
```

What needs attention first.

**`Severity`** · `src/frontend/lib/domain/severities.ts:6` · type · ×3 files · ×3 uses

```ts
export type Severity
```

**`ShortenedOutput`** · `src/frontend/lib/domain/threads.ts:130-134` · interface · ×3 files · ×3 uses

```ts
export interface ShortenedOutput
```

Where the whole of a shortened tool output is read (`fetchToolOutput`), and how long it is.

**`Subagent`** · `src/frontend/lib/domain/threads.ts:257` · type · ×3 files · ×7 uses

```ts
export type Subagent
```

A subagent a thread started; a completed one has a report.

**`Surface`** · `src/frontend/lib/perf/index.ts:15` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/perf/view.ts`](lib/perf/view.ts.md#interface-Surface)

**`Surface`** · `src/frontend/lib/perf/view.ts:6-7` · type · ×3 files · ×3 uses

```ts
export type Surface
```

**`TexProject`** · `src/frontend/lib/domain/latex.ts:19` · type · ×3 files · ×4 uses

```ts
export type TexProject
```

The LaTeX project a file belongs to.

- `root` is the `.tex` that builds, null when none was found; `folder` holds it
- `candidates` are the root `.tex` files to choose from when `root` is null (empty for non-`.tex` files)

**`ThreadBranches`** · `src/frontend/lib/domain/threads.ts:87` · type · ×3 files · ×4 uses

```ts
export type ThreadBranches
```

The branches a new thread can start from, `current` preselected.

**`ThreadDefaults`** · `src/frontend/lib/domain/threads.ts:84` · type · ×3 files · ×4 uses

```ts
export type ThreadDefaults
```

What a new thread starts on without a model pick; `modelPlace` is the place whose settings chose the model.

**`ThreadWorkspaceState`** · `src/frontend/lib/domain/threads.ts:261` · type · ×3 files · ×4 uses

```ts
export type ThreadWorkspaceState
```

A thread's factory workspace, null when it has none, and its preview.

**`ToolCallRecord`** · `src/frontend/lib/domain/types.ts:108-118` · interface · ×3 files · ×7 uses

```ts
export interface ToolCallRecord
```

A tool call the model made mid-answer. It belongs to that assistant message and is no pair of its own.

**`TopicNode`** · `src/frontend/lib/domain/memory.ts:7` · type · ×3 files · ×13 uses

```ts
export type TopicNode
```

A topic in the tree: `path` is slash-separated from the top (`coding/python`), `descriptor` its one-line description.

**`UserSettings`** · `src/frontend/lib/settings/userSettings.ts:13-35` · interface · ×3 files · ×4 uses

```ts
export interface UserSettings
```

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

**`agentsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-agentsResource)

**`agentsResource`** · `src/frontend/lib/client/state/resources.ts:54` · constant · ×3 files · ×3 uses

```ts
export const agentsResource
```

The agents a new thread can start with, whose files the owner edits outside the app.

**`buildHistory`** · `src/frontend/lib/chatTurn.ts:50-61` · function · ×3 files · ×3 uses

```ts
export function buildHistory(messages: Message[]): ChatHistoryEntry[]
```

The prior messages as the model reads them: questions as they were sent, answers without their reasoning and failure but with
the source of the latest mind map, diagram and plot. An answer of nothing but reasoning is left out.

**`claudeApiKeysResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×3 files · ×5 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-claudeApiKeysResource)

**`claudeApiKeysResource`** · `src/frontend/lib/client/state/resources.ts:89` · constant · ×3 files · ×5 uses

```ts
export const claudeApiKeysResource: Resource<ApiCredit[]>
```

The API credits of the Claude accounts, spent once all subscriptions are used up. Host-access logins only.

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

**`contentBounds`** · `src/frontend/lib/domain/canvasBounds.ts:40-50` · function · ×3 files · ×3 uses

```ts
export function contentBounds(document: CanvasDocument, ink = inkBounds(document.strokes)): Bounds | null
```

Null for an empty canvas. `ink` takes bounds of its strokes that are already known.

**`createDocument`** · `src/frontend/lib/client/api/documents.ts:59-61` · function · ×3 files · ×3 uses

```ts
export async function createDocument(slug: string, name: string, content: string = ""): Promise<ProjectDocument>
```

Store the new document `name`, rejected with 409 when the name is taken.

**`createDocument`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](lib/client/api/documents.ts.md#interface-createDocument)

**`createDraftStore`** · `src/frontend/lib/draftStore.ts:32-96` · function · ×3 files · ×3 uses

```ts
export function createDraftStore<Value>({ storagePrefix, empty, isEmpty, parse, serialize }: DraftFormat<Value>): DraftStore<Value>
```

A store under `format.storagePrefix`; a value `localStorage` refuses stays in this tab's memory.

**`displayName`** · `src/frontend/lib/models.ts:42-46` · function · ×3 files · ×5 uses

```ts
export function displayName(m: string): string
```

A selector without its provider prefix; a Pi model keeps its Pi provider (`anthropic/claude-opus-5`).

**`dropSentDraft`** · `src/frontend/lib/draftStore.ts:115-117` · function · ×3 files · ×4 uses

```ts
export function dropSentDraft(store: DraftStore<string>, key: string, sent: string): void
```

Empty the draft of `key` once `sent` went out, unless it was changed meanwhile.

**`emptyCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:184-186` · function · ×3 files · ×3 uses

```ts
export function emptyCanvasDoc(): CanvasDocument
```

**`fuzzyPathScore`** · `src/frontend/lib/fuzzy.ts:32-36` · function · ×3 files · ×3 uses

```ts
export function fuzzyPathScore(path: string, query: string, name: string = baseName(path)): number | null
```

Score of `path` for `query`: a match in `name`, its last segment by default, outranks the same match spread over the folders.

**`interruptThread`** · `src/frontend/lib/client/api/threads.ts:164-166` · function · ×3 files · ×3 uses

```ts
export function interruptThread(threadId: ThreadId): Promise<Interruption | undefined>
```

Stop the running turn; the answer alone still holds the messages that waited. A host with an older backend answers nothing.

**`interruptThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-interruptThread)

**`isArchitecturePath`** · `src/frontend/lib/domain/architecturePaths.ts:4` · constant · ×3 files · ×4 uses

```ts
export const isArchitecturePath
```

**`isFolderNode`** · `src/frontend/lib/domain/files.ts:23` · constant · ×3 files · ×8 uses

```ts
export const isFolderNode
```

Whether a tree node can hold others; a folder that was not listed yet has no `children`.

**`markThreadRead`** · `src/frontend/lib/client/index.ts:27` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-markThreadRead)

**`markThreadRead`** · `src/frontend/lib/client/state/sessionRows.ts:246-258` · function · ×3 files · ×3 uses

```ts
export function markThreadRead(threadId: string): void
```

Record that the user reads `threadId` now, e.g. while it is in view; shown at once and on all their devices.

**`modelGroups`** · `src/frontend/lib/models.ts:69-78` · function · ×3 files · ×4 uses

```ts
export function modelGroups(catalog: ModelsResponse): ModelGroup[]
```

The served models, one group per provider (Pi's split by Pi provider) in the saved tab order, sorted by display name, without empty groups.

**`mountOf`** · `src/frontend/lib/domain/files.ts:15` · constant · ×3 files · ×7 uses

```ts
export const mountOf
```

**`pairMessages`** · `src/frontend/lib/domain/pairs.ts:15-22` · function · ×3 files · ×4 uses

```ts
export function pairMessages(messages: Message[]): Pair[]
```

A missing assistant reply is padded with an empty one.

**`parseCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:291-301` · function · ×3 files · ×3 uses

```ts
export function parseCanvasDoc(text: string): CanvasDocument
```

Reads a saved canvas, adding missing stroke ids and note sizes; blank text is a new, empty one. Throws for anything else
that is no version 1 canvas, and for one of the earliest shape.

**`pinSessionRow`** · `src/frontend/lib/client/index.ts:27` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-pinSessionRow)

**`pinSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:263-278` · function · ×3 files · ×3 uses

```ts
export async function pinSessionRow(row: SessionRow, pinned: boolean): Promise<void>
```

**`promptsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-promptsResource)

**`promptsResource`** · `src/frontend/lib/client/state/resources.ts:57` · constant · ×3 files · ×3 uses

```ts
export const promptsResource
```

Resolved system prompt per prompt slug.

**`readDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:110-112` · function · ×3 files · ×5 uses

```ts
export function readDeviceSetting<T>(setting: DeviceSetting<T>): T
```

The value now, for event handlers whose rendered value may be stale.

**`readOneAtATime`** · `src/frontend/lib/domain/readOneAtATime.ts:4-19` · function · ×3 files · ×3 uses

```ts
export function readOneAtATime<T>(read: () => Promise<T>): () => Promise<T>
```

`read` one at a time: a call's answer is from a read begun after it, so what changed meanwhile is in it.

**`readSessionState`** · `src/frontend/lib/storage.ts:51-57` · function · ×3 files · ×3 uses

```ts
export function readSessionState(name: string): string | null
```

What this window last stored under `name` with `writeSessionState`, also after a reload and, in the desktop app, a restart.

**`readToken`** · `src/frontend/lib/palette.ts:26-34` · function · ×3 files · ×6 uses

```ts
export function readToken(name: ColorToken): string
```

The role's color in the active theme; a neutral one where no stylesheet applies.

**`resourceFamily`** · `src/frontend/lib/client/index.ts:25` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-resourceFamily)

**`resourceFamily`** · `src/frontend/lib/client/state/resource.ts:210-224` · function · ×3 files · ×3 uses

```ts
export function resourceFamily<T>(
  read: (key: string, signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): ResourceFamily<T>
```

Share `read`'s result per key, e.g. the reasoning levels of each model.

**`rewriteImages`** · `src/frontend/lib/client/index.ts:4` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-rewriteImages)

**`rewriteImages`** · `src/frontend/lib/client/urls.ts:38-41` · function · ×3 files · ×3 uses

```ts
export function rewriteImages(content: string, pdfName: string): string
```

Point MinerU's relative `images/<name>` markdown refs at the per-user library cache, keyed by the PDF's stem.

**`runThreadCommand`** · `src/frontend/lib/client/api/threads.ts:202-204` · function · ×3 files · ×3 uses

```ts
export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void>
```

**`runThreadCommand`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-runThreadCommand)

**`saveBlob`** · `src/frontend/lib/download.ts:5-14` · function · ×3 files · ×3 uses

```ts
export function saveBlob(blob: Blob, fileName: string)
```

**`setStreaming`** · `src/frontend/lib/perf/index.ts:29-32` · function · ×3 files · ×6 uses

```ts
export function setStreaming(isStreaming: boolean): void
```

Note whether an answer streams in the view in front.

**`shapeAt`** · `src/frontend/lib/domain/diagramGeometry.ts:122-131` · function · ×3 files · ×4 uses

```ts
export function shapeAt(shapes: readonly CanvasShape[], { x, y }: Point, margin = 0): CanvasShape | undefined
```

The topmost shape under a point, `margin` around it included; a see-through one yields to a smaller shape it surrounds.

**`shapeOutline`** · `src/frontend/lib/diagramDrawing.ts:111-113` · function · ×3 files · ×3 uses

```ts
export function shapeOutline(shape: CanvasShape, wobble: () => number = NO_WOBBLE): string
```

**`streamChatReply`** · `src/frontend/lib/chatTurn.ts:113-173` · function · ×3 files · ×3 uses

```ts
export async function streamChatReply(request: ChatRequest, answer: Message, handlers: ChatReplyHandlers): Promise<boolean>
```

Stream the reply to `request` into `answer`. Resolves to whether the backend completed it. A reply that failed or was cut
off has its `failure` set, an aborted one has none; both keep what streamed. No tool call is left running.

**`subagentThreadsResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×3 files · ×4 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](lib/client/state/threadWorkspace.ts.md#interface-subagentThreadsResource)

**`subagentThreadsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:79-82` · constant · ×3 files · ×4 uses

```ts
export const subagentThreadsResource
```

The ids of the threads whose subagents still work.

**`subscribeFactoryReads`** · `src/frontend/lib/client/index.ts:21` · re-export · ×3 files · ×4 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](lib/client/state/factoryReads.ts.md#interface-subscribeFactoryReads)

**`subscribeFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:185-188` · function · ×3 files · ×4 uses

```ts
export function subscribeFactoryReads(listener: () => void): () => void
```

Run `listener` when the value or failure of any factory read changed.

**`textDrafts`** · `src/frontend/lib/draftStore.ts:109` · constant · ×3 files · ×25 uses

```ts
export const textDrafts
```

The unsent texts of the desktop, by draft key.

**`trackPointer`** · `src/frontend/lib/pointer.ts:44-60` · function · ×3 files · ×3 uses

```ts
export function trackPointer(move: ((event: PointerEvent) => void) | null, end: (cancelled: boolean) => void): () => void
```

Follows the pointer until it lifts or is cancelled, then runs `end`. The returned function ends it early, as a cancel.

**`useUserSettingsReady`** · `src/frontend/lib/settings/userSettings.ts:233-235` · function · ×3 files · ×3 uses

```ts
export function useUserSettingsReady(): boolean
```

False only on a browser's first visit, until the server answers.

**`watchDocumentLists`** · `src/frontend/lib/client/index.ts:26` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-watchDocumentLists)

**`watchDocumentLists`** · `src/frontend/lib/client/state/resources.ts:229-301` · function · ×3 files · ×3 uses

```ts
export function watchDocumentLists(): () => void
```

Keep the projects, the document lists, the file mounts, the chat histories, the models and the prompts current with changes made on any device, this one included. Returns the stop.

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

**`writeBinaryDocument`** · `src/frontend/lib/client/api/documents.ts:74-77` · function · ×3 files · ×3 uses

```ts
export async function writeBinaryDocument(slug: string, filename: string, blob: Blob): Promise<ProjectDocument>
```

**`writeBinaryDocument`** · `src/frontend/lib/client/index.ts:9` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](lib/client/api/documents.ts.md#interface-writeBinaryDocument)

**`writeSessionState`** · `src/frontend/lib/storage.ts:60-66` · function · ×3 files · ×3 uses

```ts
export function writeSessionState(name: string, value: string): void
```

Keep `value` for `readSessionState`; with storage unavailable or full it is not kept.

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

**`ApiCredit`** · `src/frontend/lib/client/api/system.ts:37` · type · ×2 files · ×5 uses

```ts
export type ApiCredit
```

**`ApiCredit`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-ApiCredit)

**`ArchitectureElement`** · `src/frontend/lib/domain/architecture.ts:6` · re-export · ×2 files · ×3 uses

Defined in [`src/c4/wire.ts`](../c4/wire.ts.md#interface-ElementPayload)

**`AttachmentPatch`** · `src/frontend/lib/domain/canvasDocument.ts:61` · type · ×2 files · ×3 uses

```ts
export type AttachmentPatch
```

**`Brainstorm`** · `src/frontend/lib/domain/brainstorm.ts:55-59` · type · ×2 files · ×9 uses

```ts
export type Brainstorm
```

The `brainstorm.get` answer, also part of `waves.list`.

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

**`BrainstormRecordName`** · `src/frontend/lib/factory-answers/answers.ts:713` · type · ×2 files · ×7 uses

```ts
export type BrainstormRecordName
```

**`BrainstormSettledPlan`** · `src/frontend/lib/factory-answers/answers.ts:1399-1410` · type · ×2 files · ×3 uses

```ts
export type BrainstormSettledPlan
```

An ended plan as its closed row shows it.

**`BrainstormSpecification`** · `src/frontend/lib/domain/brainstorm.ts:48` · type · ×2 files · ×3 uses

```ts
export type BrainstormSpecification
```

**`BranchChanges`** · `src/frontend/lib/domain/files.ts:52` · type · ×2 files · ×4 uses

```ts
export type BranchChanges
```

A branch's changes against its `DiffStart`.

**`BrowserPage`** · `src/frontend/lib/client/index.ts:18` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-BrowserPage)

**`BrowserPage`** · `src/frontend/lib/client/streams/threadBrowser.ts:32-37` · interface · ×2 files · ×3 uses

```ts
export interface BrowserPage
```

A page the agent has open in its browser; the stream shows the active one.

**`BrowserStatus`** · `src/frontend/lib/client/index.ts:18` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-BrowserStatus)

**`BrowserStatus`** · `src/frontend/lib/client/streams/threadBrowser.ts:11-21` · interface · ×2 files · ×4 uses

```ts
export interface BrowserStatus
```

Whether a browser runs and who controls it.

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

**`COMMIT_TITLE_RE`** · `src/frontend/lib/factory-answers/answers.ts:718` · constant · ×2 files · ×2 uses

```ts
export const COMMIT_TITLE_RE
```

A conventional commit subject: the form the title of a task or wave must have.

**`CanvasEndpoint`** · `src/frontend/lib/client/api/canvases.ts:13` · type · ×2 files · ×5 uses

```ts
export type CanvasEndpoint
```

The encoded API path of one canvas, as its owner or a share link reaches it.

**`CanvasEndpoint`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](lib/client/api/canvases.ts.md#interface-CanvasEndpoint)

**`CanvasText`** · `src/frontend/lib/domain/canvasDocument.ts:64-73` · interface · ×2 files · ×3 uses

```ts
export interface CanvasText
```

A note in a resizable box, part of the export.

**`Capability`** · `src/frontend/lib/domain/threads.ts:29` · type · ×2 files · ×4 uses

```ts
export type Capability
```

**`ChatBase`** · `src/frontend/lib/chatTurn.ts:176` · interface · ×2 files · ×6 uses

```ts
export interface ChatBase
```

The chat as this client last read or saved it.

**`ChatContinuedElsewhere`** · `src/frontend/lib/chatTurn.ts:181-186` · class · ×2 files · ×2 uses

```ts
export class ChatContinuedElsewhere extends Error
```

The stored chat was continued elsewhere and `messages` changes what was there: nothing was written.

**`ConfigForm`** · `src/frontend/lib/domain/factory.ts:62` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](lib/factory-answers/answers.ts.md#interface-ConfigForm)

**`ConfigForm`** · `src/frontend/lib/factory-answers/answers.ts:1716-1734` · interface · ×2 files · ×5 uses

```ts
export interface ConfigForm
```

**`DIAGRAM_COLORS`** · `src/frontend/lib/domain/canvasDocument.ts:77` · constant · ×2 files · ×2 uses

```ts
export const DIAGRAM_COLORS
```

**`DialogRequest`** · `src/frontend/lib/domain/threads.ts:44` · type · ×2 files · ×3 uses

```ts
export type DialogRequest
```

**`EdgeAttachment`** · `src/frontend/lib/domain/edgeRouting.ts:213-216` · interface · ×2 files · ×4 uses

```ts
export interface EdgeAttachment
```

**`EditableRecordKind`** · `src/frontend/lib/domain/brainstorm.ts:12` · type · ×2 files · ×4 uses

```ts
export type EditableRecordKind
```

The records a card edits; plan notes are only shown.

**`FactoryInsights`** · `src/frontend/lib/domain/factoryAnswers.ts:10` · type · ×2 files · ×6 uses

```ts
export type FactoryInsights
```

**`FactoryNotice`** · `src/frontend/lib/domain/factoryNotices.ts:12-23` · interface · ×2 files · ×6 uses

```ts
export interface FactoryNotice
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

**`FactoryTopic`** · `src/frontend/lib/client/index.ts:14` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/streams/factoryChanges.ts`](lib/client/streams/factoryChanges.ts.md#interface-FactoryTopic)

**`FactoryTopic`** · `src/frontend/lib/client/streams/factoryChanges.ts:12-20` · type · ×2 files · ×3 uses

```ts
export type FactoryTopic
```

What a notice says changed; a wave goes by the first 8 characters of its id, a task and a session by the whole id.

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

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](../../packages/memory-store/ts/repo_map/notes/types.ts.md#interface-FileState)

**`FindingHead`** · `src/frontend/lib/client/api/findings.ts:9` · type · ×2 files · ×16 uses

```ts
export type FindingHead
```

**`FindingHead`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×16 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-FindingHead)

**`FormChange`** · `src/frontend/lib/domain/factory.ts:62` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](lib/factory-answers/answers.ts.md#interface-FormChange)

**`FormChange`** · `src/frontend/lib/factory-answers/answers.ts:1710-1714` · interface · ×2 files · ×2 uses

```ts
export interface FormChange
```

One changed value: `yaml` is a section's text, `value` any other; neither or null takes the key out of the file.

**`GraphCommit`** · `src/frontend/lib/factory-answers/answers.ts:768` · type · ×2 files · ×3 uses

```ts
export type GraphCommit
```

A merged task's commit: git's short hash and its subject line.

**`HIGHLIGHT_OPACITY`** · `src/frontend/lib/drawing.ts:41` · constant · ×2 files · ×2 uses

```ts
export const HIGHLIGHT_OPACITY
```

**`Harness`** · `src/frontend/lib/client/index.ts:30` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-Harness)

**`HostChoice`** · `src/frontend/lib/client/api/system.ts:115` · type · ×2 files · ×3 uses

```ts
export type HostChoice
```

**`HostChoice`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-HostChoice)

**`INHERITED_MODEL`** · `src/frontend/lib/domain/threads.ts:316` · constant · ×2 files · ×2 uses

```ts
export const INHERITED_MODEL
```

The model id a harness lists for its own pick, which names no model.

**`KernelSpecInfo`** · `src/frontend/lib/domain/jupyter.ts:7` · type · ×2 files · ×2 uses

```ts
export type KernelSpecInfo
```

A kernel environment offered for a notebook; `needs_ipykernel`: starting a kernel in it installs ipykernel first.

**`KernelSpecs`** · `src/frontend/lib/domain/jupyter.ts:10` · type · ×2 files · ×5 uses

```ts
export type KernelSpecs
```

`default`: the spec a notebook opens with when it names none.

**`LatexIssue`** · `src/frontend/lib/domain/latex.ts:8` · type · ×2 files · ×2 uses

```ts
export type LatexIssue
```

A TeX error: `file` (absolute) and `line` are null when the log names none.

**`LoginMethod`** · `src/frontend/lib/client/api/logins.ts:7` · type · ×2 files · ×4 uses

```ts
export type LoginMethod
```

**`LoginMethod`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-LoginMethod)

**`MAIN_OPENED_EVENT`** · `src/frontend/lib/findInPage.ts:16` · constant · ×2 files · ×2 uses

```ts
export const MAIN_OPENED_EVENT
```

Sent on the window once the user opened something in a tab.

**`MIN_SHAPE_HEIGHT`** · `src/frontend/lib/domain/canvasDocument.ts:82` · constant · ×2 files · ×3 uses

```ts
export const MIN_SHAPE_HEIGHT
```

**`MIN_SHAPE_WIDTH`** · `src/frontend/lib/domain/canvasDocument.ts:81` · constant · ×2 files · ×3 uses

```ts
export const MIN_SHAPE_WIDTH
```

Resizing makes a shape no smaller.

**`MachineStatus`** · `src/frontend/lib/client/api/system.ts:114` · type · ×2 files · ×4 uses

```ts
export type MachineStatus
```

**`MachineStatus`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-MachineStatus)

**`MapAgentView`** · `src/frontend/lib/factory-answers/answers.ts:1677-1685` · interface · ×2 files · ×3 uses

```ts
export interface MapAgentView
```

`note` only when the map cannot be read: then `parts` is empty.

**`MapGraph`** · `src/frontend/lib/domain/repoMap.ts:2` · re-export · ×2 files · ×4 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-MapGraph)

**`MapViewPart`** · `src/frontend/lib/factory-answers/answers.ts:1675` · type · ×2 files · ×5 uses

```ts
export type MapViewPart
```

One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always part.

**`NOTICE_REST_MS`** · `src/frontend/lib/client/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/pacedRuns.ts`](lib/client/streams/pacedRuns.ts.md#interface-NOTICE_REST_MS)

**`NOTICE_REST_MS`** · `src/frontend/lib/client/streams/pacedRuns.ts:4` · constant · ×2 files · ×2 uses

```ts
export const NOTICE_REST_MS
```

The rest between two reads of factory state: each takes seconds and starts a process on the host.

**`NestedCallState`** · `src/frontend/lib/domain/threads.ts:511` · type · ×2 files · ×3 uses

```ts
export type NestedCallState
```

**`NestedCanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:40-44` · type · ×2 files · ×3 uses

```ts
export type NestedCanvasAttachment
```

**`NodePage`** · `src/frontend/lib/domain/repoMap.ts:2` · re-export · ×2 files · ×5 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-NodePage)

**`OWN_WHEEL_ATTRIBUTE`** · `src/frontend/lib/wheelGestures.ts:5` · constant · ×2 files · ×2 uses

```ts
export const OWN_WHEEL_ATTRIBUTE
```

Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the zoom of a desktop app alone.

**`PDF_WORKER_URL`** · `src/frontend/lib/paths.ts:35` · constant · ×2 files · ×2 uses

```ts
export const PDF_WORKER_URL
```

pdf.js's worker, which next.config.mjs copies into public/.

**`PHONE_DRAFT_PREFIX`** · `src/frontend/lib/draftStore.ts:112` · constant · ×2 files · ×3 uses

```ts
export const PHONE_DRAFT_PREFIX
```

The phone's composers keep their unsent texts under this prefix.

**`PREVIEW_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:376` · constant · ×2 files · ×3 uses

```ts
export const PREVIEW_UI_PART_TOOL
```

**`Pair`** · `src/frontend/lib/domain/pairs.ts:5-12` · interface · ×2 files · ×5 uses

```ts
export interface Pair
```

One question and its answer. Messages alternate user, assistant, so a pair starts at an even message index.

**`PatchFile`** · `src/frontend/lib/diff.ts:11-15` · interface · ×2 files · ×6 uses

```ts
export interface PatchFile
```

One file of a unified patch; its paths are absent for a bare hunk list.

**`PendingMessage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×2 files · ×6 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-PendingMessage)

**`PendingMessage`** · `src/frontend/lib/domain/threads.ts:54` · type · ×2 files · ×6 uses

```ts
export type PendingMessage
```

A message to a running thread that the agent has not read yet.

**`PiCatalog`** · `src/frontend/lib/domain/types.ts:148` · type · ×2 files · ×7 uses

```ts
export type PiCatalog
```

**`PiFileScope`** · `src/frontend/lib/client/api/pi.ts:11` · type · ×2 files · ×4 uses

```ts
export type PiFileScope
```

Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder.

**`PiFileScope`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](lib/client/api/pi.ts.md#interface-PiFileScope)

**`PreparedEntry`** · `src/frontend/lib/repo-map/palette-lib.ts:31-41` · interface · ×2 files · ×4 uses

```ts
export interface PreparedEntry
```

An entry with what every query compares, so that it is computed once.

**`REVEAL_EVENT`** · `src/frontend/lib/findInPage.ts:7` · constant · ×2 files · ×3 uses

```ts
export const REVEAL_EVENT
```

Sent to a scroll container right before `revealHit` moves it: one that follows its end or holds a place has to let go.

**`RoleSum`** · `src/frontend/lib/factory-answers/answers.ts:892-897` · interface · ×2 files · ×3 uses

```ts
export interface RoleSum
```

Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and `cost` as `sumKnown`.

**`RootFile`** · `src/frontend/lib/domain/files.ts:7` · type · ×2 files · ×4 uses

```ts
export type RootFile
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

**`SKILL_CALL`** · `src/frontend/lib/domain/threads.ts:239` · constant · ×2 files · ×2 uses

```ts
export const SKILL_CALL
```

Matches a text that opens with `$<name>`, whether or not a skill has that name.

**`ScheduledTask`** · `src/frontend/lib/domain/schedules.ts:6` · type · ×2 files · ×16 uses

```ts
export type ScheduledTask
```

**`ShapeKind`** · `src/frontend/lib/domain/canvasDocument.ts:75` · type · ×2 files · ×5 uses

```ts
export type ShapeKind
```

**`ShownField`** · `src/frontend/lib/domain/factory.ts:62` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](lib/factory-answers/answers.ts.md#interface-ShownField)

**`ShownField`** · `src/frontend/lib/factory-answers/answers.ts:1707` · type · ×2 files · ×7 uses

```ts
export type ShownField
```

One field: where it stands in the file, how it is shown and what holds while it is not set (null: nothing).

**`Side`** · `src/frontend/lib/domain/edgeRouting.ts:12` · type · ×2 files · ×2 uses

```ts
export type Side
```

**`SignInFlow`** · `src/frontend/lib/client/api/logins.ts:8` · type · ×2 files · ×6 uses

```ts
export type SignInFlow
```

**`SignInFlow`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×6 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-SignInFlow)

**`StoreItem`** · `src/frontend/lib/client/api/library.ts:6` · type · ×2 files · ×7 uses

```ts
export type StoreItem
```

**`StoreItem`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-StoreItem)

**`StoreItemDetail`** · `src/frontend/lib/client/api/library.ts:7` · type · ×2 files · ×2 uses

```ts
export type StoreItemDetail
```

**`StoreItemDetail`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-StoreItemDetail)

**`StoredImage`** · `src/frontend/lib/domain/latex.ts:36` · type · ×2 files · ×7 uses

```ts
export type StoredImage
```

A picture stored next to a document.
- `path` is absolute, `placeholder_path` its image folder and file name
- `reference` is the line to insert into the document
- `changed` are the absolute paths of other files that were rewritten for it

**`TIERS`** · `src/frontend/lib/factory-answers/answers.ts:205` · constant · ×2 files · ×2 uses

```ts
export const TIERS
```

The model tiers a project names, the least capable first; `roles` say which role runs on which. `cheap` is no agent's: gigachad runs small one-shot chores on it.

**`ThemeName`** · `src/frontend/lib/palette.ts:11` · type · ×2 files · ×2 uses

```ts
export type ThemeName
```

**`ThreadStatus`** · `src/frontend/lib/domain/threads.ts:116` · type · ×2 files · ×4 uses

```ts
export type ThreadStatus
```

`waiting`: a dialog or secret request is open.

**`Tier`** · `src/frontend/lib/factory-answers/answers.ts:206` · type · ×2 files · ×2 uses

```ts
export type Tier
```

**`TopicFact`** · `src/frontend/lib/domain/memory.ts:10` · type · ×2 files · ×2 uses

```ts
export type TopicFact
```

A fact of a topic; `at`, `by` and `why` belong to its last change.

**`TreeEntry`** · `src/frontend/lib/repo-map/sidebar-lib.ts:5-11` · interface · ×2 files · ×2 uses

```ts
export interface TreeEntry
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

**`ZETTELKASTEN_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:396` · constant · ×2 files · ×2 uses

```ts
export const ZETTELKASTEN_UI_PART_TOOL
```

**`ZoomAnchor`** · `src/frontend/lib/domain/viewport.ts:15` · type · ×2 files · ×2 uses

```ts
export type ZoomAnchor
```

**`abbreviatePath`** · `src/frontend/lib/paths.ts:20-24` · function · ×2 files · ×4 uses

```ts
export function abbreviatePath(path: string): string
```

E.g. `~/git/.../feat`; paths with fewer than three directories stay whole.

**`activeThemeName`** · `src/frontend/lib/palette.ts:20-23` · function · ×2 files · ×2 uses

```ts
export function activeThemeName(): ThemeName
```

**`addFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:46-48` · function · ×2 files · ×2 uses

```ts
export async function addFileRoot(path: string): Promise<void>
```

**`addFileRoot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-addFileRoot)

**`allDocumentsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-allDocumentsResource)

**`allDocumentsResource`** · `src/frontend/lib/client/state/resources.ts:116` · constant · ×2 files · ×2 uses

```ts
export const allDocumentsResource
```

Every document any project references, the document picker's global list.

**`ambientCanvas`** · `src/frontend/lib/ambientCanvas.ts:4` · constant · ×2 files · ×3 uses

```ts
export const ambientCanvas
```

**`ancestorIds`** · `src/frontend/lib/repo-map/nodes.ts:21-25` · function · ×2 files · ×3 uses

```ts
export function ancestorIds(id: string): string[]
```

The directories above `id`, outermost first; [] for the root.

**`announceFileChange`** · `src/frontend/lib/client/index.ts:23` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](lib/client/state/fileEvents.ts.md#interface-announceFileChange)

**`announceFileChange`** · `src/frontend/lib/client/state/fileEvents.ts:36-38` · function · ×2 files · ×2 uses

```ts
export function announceFileChange(path: string): void
```

Tell every `onFileChange` listener that the file at `path` changed on disk or by this device, whose own change events never come back.

**`apiRoot`** · `src/frontend/lib/client/index.ts:4` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-apiRoot)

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

Defined in [`src/frontend/lib/client/api/architecture.ts`](lib/client/api/architecture.ts.md#interface-applyArchitectureOperations)

**`architectureResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-architectureResource)

**`architectureResource`** · `src/frontend/lib/client/state/resources.ts:138-141` · constant · ×2 files · ×7 uses

```ts
export const architectureResource
```

A project's architecture workspace by slug, read after the change feed holds its head so a racing change still arrives.

**`archiveSessionRow`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-archiveSessionRow)

**`archiveSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:293-299` · function · ×2 files · ×3 uses

```ts
export async function archiveSessionRow(row: SessionRow, archived: boolean): Promise<ThreadSummary>
```

**`attachmentHeight`** · `src/frontend/lib/domain/canvasBounds.ts:11-15` · function · ×2 files · ×2 uses

```ts
export function attachmentHeight(attachment: CanvasAttachment): number
```

**`attachmentName`** · `src/frontend/lib/domain/canvasAttachments.ts:27-30` · function · ×2 files · ×2 uses

```ts
export function attachmentName(attachment: CanvasAttachment, shownName?: string): string
```

Title shown on an attachment window; `shownName` is the display name its project gives the file, if any.

**`backendConfigResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-backendConfigResource)

**`backendConfigResource`** · `src/frontend/lib/client/state/resources.ts:26` · constant · ×2 files · ×3 uses

```ts
export const backendConfigResource
```

The backend's config for this login: default models, host access, Neovim, the animated background.

**`bendPoint`** · `src/frontend/lib/domain/edgeBend.ts:26` · constant · ×2 files · ×2 uses

```ts
export const bendPoint
```

Where a connection with this bend passes.

**`bendPoint`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](lib/domain/edgeBend.ts.md#interface-bendPoint)

**`buildHistoryFile`** · `src/frontend/lib/domain/historyFile.ts:12-14` · function · ×2 files · ×2 uses

```ts
export function buildHistoryFile(filename: string, slug: string | null): string
```

**`buildTree`** · `src/frontend/lib/repo-map/sidebar-lib.ts:20-33` · function · ×2 files · ×2 uses

```ts
export function buildTree(graph: MapGraph): TreeEntry
```

Answers the root; throws for a graph without one or with a node whose directory is missing.

**`cameraToOffset`** · `src/frontend/lib/domain/viewport.ts:18-23` · function · ×2 files · ×3 uses

```ts
export function cameraToOffset(camera: InfiniteViewportCamera, viewport: ViewportSize): Point
```

Screen offset of the world origin for a camera centered on `centerX/centerY`.

**`cascadeDelete`** · `src/frontend/lib/client/api/chat.ts:87-90` · function · ×2 files · ×2 uses

```ts
export async function cascadeDelete(filename: string): Promise<Schemas["CascadeDeleted"]>
```

**`cascadeDelete`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-cascadeDelete)

**`chatToolsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-chatToolsResource)

**`chatToolsResource`** · `src/frontend/lib/client/state/resources.ts:46` · constant · ×2 files · ×3 uses

```ts
export const chatToolsResource
```

The names of the tools a chat may enable.

**`claudeAccountsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-claudeAccountsResource)

**`claudeAccountsResource`** · `src/frontend/lib/client/state/resources.ts:86` · constant · ×2 files · ×4 uses

```ts
export const claudeAccountsResource: Resource<ClaudeAccounts>
```

The Claude subscriptions Pi can use; a switch on another host shows with the next read.

**`commitTitleFaults`** · `src/frontend/lib/factory-answers/answers.ts:754-758` · function · ×2 files · ×2 uses

```ts
export function commitTitleFaults(title: string): string[]
```

Every fault of a commit title, [] for none.

**`comparePropsBy`** · `src/frontend/lib/utils.ts:92-96` · function · ×2 files · ×2 uses

```ts
export function comparePropsBy<Props extends object>(comparisons: PropComparisons<Props>): (previous: Props, next: Props) => boolean
```

A `memo` comparison whose type demands one for every prop, so a new prop cannot be left out.

**`connectionEnds`** · `src/frontend/lib/domain/diagramGeometry.ts:66-96` · function · ×2 files · ×2 uses

```ts
export function connectionEnds(shapes: readonly CanvasShape[], connections: readonly CanvasConnection[]): Map<string, ConnectionEnds>
```

Where every connection meets its shapes. Several on one side share it evenly, in the order of the shapes they lead to.

**`connectionLine`** · `src/frontend/lib/domain/diagramGeometry.ts:99-116` · function · ×2 files · ×2 uses

```ts
export function connectionLine({ start, end }: ConnectionEnds): ConnectionLine
```

A line in right angles, straight between ends that lie on one axis.

**`contextTone`** · `src/frontend/lib/utils.ts:12-15` · function · ×2 files · ×2 uses

```ts
export function contextTone(tokens: number | null): string
```

Classes of a context readout, by tokens whatever the window: bold past 200k, yellow past 400k.

**`createFlush`** · `src/frontend/lib/chatTurn.ts:83-99` · function · ×2 files · ×2 uses

```ts
export function createFlush(onFlush: () => void)
```

Paces `onFlush`: `schedule` asks for a call soon, `final` runs a pending one at once.

**`createThread`** · `src/frontend/lib/client/index.ts:29` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/threadLists.ts`](lib/client/state/threadLists.ts.md#interface-createThread)

**`createThread`** · `src/frontend/lib/client/state/threadLists.ts:20-24` · function · ×2 files · ×2 uses

```ts
export async function createThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

**`defaultArchitectureEntry`** · `src/frontend/lib/domain/architecturePaths.ts:9-10` · constant · ×2 files · ×3 uses

```ts
export const defaultArchitectureEntry
```

The entry a window opens without a file: the first system, else the first entry that has a view.

**`deleteAttachment`** · `src/frontend/lib/client/api/uploads.ts:93-96` · function · ×2 files · ×4 uses

```ts
export async function deleteAttachment(chatId: string, filename: string, slug: string | null = null): Promise<void>
```

**`deleteAttachment`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-deleteAttachment)

**`deleteDocument`** · `src/frontend/lib/client/index.ts:20` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](lib/client/state/documentChanges.ts.md#interface-deleteDocument)

**`deleteDocument`** · `src/frontend/lib/client/state/documentChanges.ts:9-12` · function · ×2 files · ×2 uses

```ts
export async function deleteDocument(scope: string, path: string): Promise<void>
```

Delete `path` from project `scope` (the loose notes for "").

**`deleteSessionRow`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-deleteSessionRow)

**`deleteSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:301-305` · function · ×2 files · ×2 uses

```ts
export async function deleteSessionRow(row: SessionRow): Promise<ThreadSummary>
```

**`deleteThread`** · `src/frontend/lib/client/api/threads.ts:188-190` · function · ×2 files · ×3 uses

```ts
export function deleteThread(threadId: ThreadId): Promise<void>
```

**`deleteThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-deleteThread)

**`diagramFontFamily`** · `src/frontend/lib/diagramDrawing.ts:214-216` · function · ×2 files · ×3 uses

```ts
export function diagramFontFamily(look: DiagramLook): string
```

As a CSS value.

**`diagramFontSize`** · `src/frontend/lib/diagramDrawing.ts:209-211` · function · ×2 files · ×3 uses

```ts
export function diagramFontSize(look: DiagramLook): number
```

**`drawnConnection`** · `src/frontend/lib/diagramDrawing.ts:177-180` · function · ×2 files · ×2 uses

```ts
export function drawnConnection({ path, tip, behindTip }: ConnectionLine, isDashed: boolean): DrawnPath[]
```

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

**`fetchLegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:131-140` · function · ×2 files · ×3 uses

```ts
export async function fetchLegacySessionItems(sessionId: string, held: ThreadItem[] = []): Promise<LegacySessionItems>
```

The whole transcript of a Pi or OMP session file that is not a thread.
`held`, the items of an earlier read, saves sending those that can no longer change.

**`fetchLegacySessionItems`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchLegacySessionItems)

**`fetchPiRepositories`** · `src/frontend/lib/client/api/pi.ts:14-16` · function · ×2 files · ×2 uses

```ts
export async function fetchPiRepositories(): Promise<PiRepository[]>
```

Git checkouts directly under `~/git` a Pi session may start in.

**`fetchPiRepositories`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](lib/client/api/pi.ts.md#interface-fetchPiRepositories)

**`fetchRootDiffFiles`** · `src/frontend/lib/client/api/git.ts:33-35` · function · ×2 files · ×2 uses

```ts
export async function fetchRootDiffFiles(root: string, counts = true): Promise<RootDiffFiles>
```

Files of the git working tree at a mounted root that differ from HEAD.

**`fetchRootDiffFiles`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/git.ts`](lib/client/api/git.ts.md#interface-fetchRootDiffFiles)

**`fetchThreadCommands`** · `src/frontend/lib/client/api/threads.ts:192-195` · function · ×2 files · ×2 uses

```ts
export async function fetchThreadCommands(threadId: ThreadId): Promise<ThreadCommand[]>
```

**`fetchThreadCommands`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThreadCommands)

**`fetchThreadDefaults`** · `src/frontend/lib/client/api/threads.ts:41-43` · function · ×2 files · ×2 uses

```ts
export function fetchThreadDefaults(cwd: string, agent?: string | null): Promise<ThreadDefaults>
```

The harness, model and thinking a new coding thread in `cwd`, with `agent` if given, starts on when created without a model.

**`fetchThreadDefaults`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThreadDefaults)

**`filePreviewOf`** · `src/frontend/lib/domain/threads.ts:390-394` · function · ×2 files · ×3 uses

```ts
export function filePreviewOf(content: unknown): ShownFilePreview | null
```

**`fileRootsEnabledResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-fileRootsEnabledResource)

**`fileRootsEnabledResource`** · `src/frontend/lib/client/state/resources.ts:66` · constant · ×2 files · ×3 uses

```ts
export const fileRootsEnabledResource
```

Whether any file root is mounted.

**`filesOfBase64Images`** · `src/frontend/lib/utils.ts:108-113` · function · ×2 files · ×2 uses

```ts
export function filesOfBase64Images(images: readonly { data: string; mimeType: string }[]): File[]
```

Files of base64 images that carry no name, named `image-<position>.<subtype>`.

**`findSynctexSource`** · `src/frontend/lib/client/api/latex.ts:20-23` · function · ×2 files · ×2 uses

```ts
export function findSynctexSource(root: string, page: number, x: number, y: number, word = "", offset = 0, occurrence = 0): Promise<SynctexClickedSource>
```

The source spot of a double-click in the PDF built from *root*. Rejects with ApiError 404 when there is none, 503 without `synctex`.
- *page* is 1-based, *x* and *y* are PDF points from its top-left corner
- *word* is the clicked word, *offset* the 0-based clicked character in it, *occurrence* its 0-based place among equal words of its line

**`findSynctexSource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-findSynctexSource)

**`firstNamedModel`** · `src/frontend/lib/domain/threads.ts:319-321` · function · ×2 files · ×2 uses

```ts
export function firstNamedModel(harness: Harness): Model | undefined
```

A harness's first model that names a model, else its first.

**`fuzzyScore`** · `src/frontend/lib/fuzzy.ts:9-29` · function · ×2 files · ×2 uses

```ts
export function fuzzyScore(text: string, query: string): number | null
```

Scores `query` as a case-insensitive subsequence of `text`: higher ranks better, `null` is no match (0 is a score).
Adjacent characters and word starts count more, longer texts slightly less.

**`handOutTrace`** · `src/frontend/lib/perf/index.ts:12` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](lib/perf/interactions.ts.md#interface-handOutTrace)

**`handOutTrace`** · `src/frontend/lib/perf/interactions.ts:107-115` · function · ×2 files · ×2 uses

```ts
export function handOutTrace(name: InteractionName): void
```

Let the running `name` mark the requests from now on, in place of one started after it.

**`handoffUrl`** · `src/frontend/lib/hostHandoff.ts:12-14` · function · ×2 files · ×2 uses

```ts
export function handoffUrl(origin: string, { repo, text }: HostHandoff, page = "/"): string
```

**`harnessesResource`** · `src/frontend/lib/client/index.ts:29` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/threadLists.ts`](lib/client/state/threadLists.ts.md#interface-harnessesResource)

**`harnessesResource`** · `src/frontend/lib/client/state/threadLists.ts:11` · constant · ×2 files · ×3 uses

```ts
export const harnessesResource
```

Every harness and its models: feeds the model picker, `capabilities` gate optional controls.

**`hasWaveSummary`** · `src/frontend/lib/domain/factoryNotices.ts:128-130` · function · ×2 files · ×3 uses

```ts
export function hasWaveSummary(notice: FactoryNotice): boolean
```

Whether the notice's body is a merged wave's summary, written for the user.

**`hostKey`** · `src/frontend/lib/client/api/system.ts:118` · constant · ×2 files · ×5 uses

```ts
export const hostKey
```

Tells hosts of one name apart.

**`hostKey`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-hostKey)

**`hostsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-hostsResource)

**`hostsResource`** · `src/frontend/lib/client/state/resources.ts:97` · constant · ×2 files · ×2 uses

```ts
export const hostsResource
```

The hosts of the network; each read asks them again whether they answer.

**`imageFrameEmbeds`** · `src/frontend/lib/canvasRender.ts:7-11` · function · ×2 files · ×2 uses

```ts
export function imageFrameEmbeds(frames: readonly CanvasFrame[]): EmbedRect[]
```

**`injectedContextLabel`** · `src/frontend/lib/domain/threads.ts:497-500` · function · ×2 files · ×2 uses

```ts
export function injectedContextLabel(item: InjectedContextItem): string
```

The one line an injected context shows.

**`inkBounds`** · `src/frontend/lib/domain/canvasBounds.ts:17-23` · function · ×2 files · ×2 uses

```ts
export function inkBounds(strokes: readonly StrokeData[]): Bounds | null
```

**`inkOutlinePath`** · `src/frontend/lib/drawing.ts:83-85` · function · ×2 files · ×2 uses

```ts
export function inkOutlinePath(points: number[][], size: number, highlight: boolean): string
```

**`isRejecting`** · `src/frontend/lib/domain/severities.ts:10` · constant · ×2 files · ×2 uses

```ts
export const isRejecting
```

**`isUnwatched`** · `src/frontend/lib/perf/requestHeaders.ts:15` · constant · ×2 files · ×2 uses

```ts
export const isUnwatched
```

A preview or a browser an agent drives.

**`layoutShapeText`** · `src/frontend/lib/diagramDrawing.ts:246-250` · function · ×2 files · ×2 uses

```ts
export function layoutShapeText(shape: CanvasShape, look: DiagramLook, measure: (text: string) => number): TextLayout
```

`measure` gives a text's width at `diagramFontSize`.

**`listAllChats`** · `src/frontend/lib/client/api/chat.ts:102-105` · function · ×2 files · ×2 uses

```ts
export async function listAllChats(signal?: AbortSignal): Promise<ChatListing[]>
```

Every chat of the user, newest first.

**`listAllChats`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-listAllChats)

**`listRootFiles`** · `src/frontend/lib/client/api/fileroots.ts:10-12` · function · ×2 files · ×2 uses

```ts
export async function listRootFiles(): Promise<{ enabled: boolean; files: RootFile[] }>
```

**`listRootFiles`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-listRootFiles)

**`loadTexProject`** · `src/frontend/lib/client/api/latex.ts:11-13` · function · ×2 files · ×2 uses

```ts
export function loadTexProject(path: string): Promise<TexProject>
```

The LaTeX project the file at absolute *path* belongs to.

**`loadTexProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-loadTexProject)

**`markWorkbenchChatInformed`** · `src/frontend/lib/client/api/workbench.ts:96-99` · function · ×2 files · ×2 uses

```ts
export async function markWorkbenchChatInformed(path: string, threadId: string): Promise<WorkbenchChatLink>
```

Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link.

**`markWorkbenchChatInformed`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-markWorkbenchChatInformed)

**`markZettelkastenNoteRead`** · `src/frontend/lib/client/api/zettelkasten.ts:19-21` · function · ×2 files · ×2 uses

```ts
export async function markZettelkastenNoteRead(name: string): Promise<void>
```

**`markZettelkastenNoteRead`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-markZettelkastenNoteRead)

**`mountCanvas`** · `src/frontend/lib/repo-map/canvas.ts:170-1093` · function · ×2 files · ×2 uses

```ts
export function mountCanvas(region: HTMLElement, app: CanvasHost, { hasFitKey = false }: CanvasOptions = {}): () => void
```

Draws the map into `region`, which needs a position. Returns what removes it again.

**`moveFocus`** · `src/frontend/lib/utils.ts:23-29` · function · ×2 files · ×2 uses

```ts
export function moveFocus(event: ReactKeyboardEvent<HTMLElement>, selector: string, step: 1 | -1)
```

Moves the focus `step` places on among the `selector` elements of the handling element, round the ends.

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

**`observeFactoryChanges`** · `src/frontend/lib/client/index.ts:14` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/factoryChanges.ts`](lib/client/streams/factoryChanges.ts.md#interface-observeFactoryChanges)

**`observeFactoryChanges`** · `src/frontend/lib/client/streams/factoryChanges.ts:49-62` · function · ×2 files · ×2 uses

```ts
export function observeFactoryChanges(listener: () => unknown, topics?: readonly FactoryTopic[]): () => void
```

Run `listener` after each change notice, with `topics` only after those that may concern one of them, and after a
reconnect. Returns the unobserve.

A listener that reads must return its promise: runs never overlap and rest in between, so notices meanwhile become one
run. One that returns undefined read nothing, and the next notice runs it at once.

**`observeThreadSocket`** · `src/frontend/lib/client/index.ts:19` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/threadSocket.ts`](lib/client/streams/threadSocket.ts.md#interface-observeThreadSocket)

**`observeThreadSocket`** · `src/frontend/lib/client/streams/threadSocket.ts:214-224` · function · ×2 files · ×2 uses

```ts
export function observeThreadSocket(observer: SocketObserver, { hold = false }: { hold?: boolean } = {}): () => void
```

Hear of changes in any thread while a thread is watched, with `hold` also otherwise. Returns the unobserve.

**`offsetToCamera`** · `src/frontend/lib/domain/viewport.ts:25-31` · function · ×2 files · ×3 uses

```ts
export function offsetToCamera(offset: Point, scale: number, viewport: ViewportSize): InfiniteViewportCamera
```

**`onChatChange`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-onChatChange)

**`onChatChange`** · `src/frontend/lib/client/state/resources.ts:209-214` · function · ×2 files · ×2 uses

```ts
export function onChatChange(listener: (historyFile: string) => void): () => void
```

Call `listener` with the history file of every chat another device wrote, moved away or deleted. Returns the unsubscribe.

**`onResourcesReset`** · `src/frontend/lib/client/index.ts:25` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-onResourcesReset)

**`onResourcesReset`** · `src/frontend/lib/client/state/resource.ts:286-288` · function · ×2 files · ×2 uses

```ts
export function onResourcesReset(forget: () => void): void
```

Run `forget` with every `resetResources`, for state kept beside a resource.

**`outlinePoints`** · `src/frontend/lib/diagramDrawing.ts:118-128` · function · ×2 files · ×2 uses

```ts
export function outlinePoints(shape: CanvasShape): number[][]
```

The closed outline of `shape` as [x, y] points, joined by straight segments.

**`owedLeads`** · `src/frontend/lib/workbenchLead.ts:14` · constant · ×2 files · ×5 uses

```ts
export const owedLeads
```

**`pacedRuns`** · `src/frontend/lib/client/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/pacedRuns.ts`](lib/client/streams/pacedRuns.ts.md#interface-pacedRuns)

**`pacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:14-50` · function · ×2 files · ×2 uses

```ts
export function pacedRuns(run: () => unknown, restMs: () => number): PacedRuns
```

`run` with at least `restMs` between the end of a run and the next one. A run that answers undefined did nothing and takes no rest.

**`parseFiles`** · `src/frontend/lib/client/api/uploads.ts:87-91` · function · ×2 files · ×2 uses

```ts
export async function parseFiles(chatId: string, filenames: string[], slug: string | null = null): Promise<ParsedAttachment[]>
```

**`parseFiles`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-parseFiles)

**`parsePatch`** · `src/frontend/lib/diff.ts:65-67` · function · ×2 files · ×2 uses

```ts
export function parsePatch(patch: string): PatchLine[]
```

The lines of all files of a unified patch in order, without file headers.

**`penPressure`** · `src/frontend/lib/drawing.ts:100-102` · function · ×2 files · ×2 uses

```ts
export function penPressure(e: { pressure: number }): number
```

Pen pressure of a pointer event, with a mid value for mice and pens that report none.

**`piCatalogResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-piCatalogResource)

**`piCatalogResource`** · `src/frontend/lib/client/state/resources.ts:51` · constant · ×2 files · ×2 uses

```ts
export const piCatalogResource
```

Models the Pi gateway serves, with each one's context window and thinking ladder.

**`piCustomText`** · `src/frontend/lib/domain/threads.ts:536-540` · function · ×2 files · ×2 uses

```ts
export function piCustomText(content: unknown): string
```

The text of a Pi custom message's `content`: a string, or the text blocks of a block list.

**`plotTitleOf`** · `src/frontend/lib/domain/threads.ts:380-382` · function · ×2 files · ×2 uses

```ts
export function plotTitleOf(content: unknown): string | null
```

The name of the plot a part's content shows, null for any other content.

**`pointInPolygon`** · `src/frontend/lib/drawing.ts:16-24` · function · ×2 files · ×3 uses

```ts
export function pointInPolygon(x: number, y: number, poly: [number, number][]): boolean
```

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

**`postSideQuestion`** · `src/frontend/lib/client/api/threads.ts:255-257` · function · ×2 files · ×2 uses

```ts
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary>
```

A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it.

**`postSideQuestion`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-postSideQuestion)

**`prepareSearch`** · `src/frontend/lib/repo-map/palette-lib.ts:67-69` · function · ×2 files · ×3 uses

```ts
export function prepareSearch(entries: readonly SearchEntry[]): PreparedEntry[]
```

**`prepareWorkbench`** · `src/frontend/lib/client/api/workbench.ts:13-15` · function · ×2 files · ×2 uses

```ts
export function prepareWorkbench(path: string): Promise<PreparedWorkbench>
```

Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back.

**`prepareWorkbench`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-prepareWorkbench)

**`projectLead`** · `src/frontend/lib/workbenchLead.ts:20-23` · function · ×2 files · ×2 uses

```ts
export function projectLead(folder: string, root: string | null, cwd: string): string
```

**`rankEntries`** · `src/frontend/lib/repo-map/palette-lib.ts:72-82` · function · ×2 files · ×2 uses

```ts
export function rankEntries(prepared: readonly PreparedEntry[], query: string, limit = Number.POSITIVE_INFINITY): SearchResult[]
```

Best first; none for a query without words.

**`readStorageOrMemory`** · `src/frontend/lib/storage.ts:71-73` · function · ×2 files · ×3 uses

```ts
export function readStorageOrMemory(key: string): string | null
```

The value under `key`: the one this tab could not store, else the stored one.

**`readThreadWorkspaceDiff`** · `src/frontend/lib/client/api/threadWorkspace.ts:81-83` · function · ×2 files · ×2 uses

```ts
export function readThreadWorkspaceDiff(threadId: ThreadId, since: DiffStart = "target"): Promise<BranchChanges>
```

The workspace's code changes, uncommitted ones included, against where its branch left the target or the thread started.

**`readThreadWorkspaceDiff`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-readThreadWorkspaceDiff)

**`readUnsavedEdit`** · `src/frontend/lib/storage.ts:100-103` · function · ×2 files · ×5 uses

```ts
export function readUnsavedEdit(editor: UnsavedEditor, path: string): UnsavedEdit | null
```

**`refreshProviderUsage`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-refreshProviderUsage)

**`refreshProviderUsage`** · `src/frontend/lib/client/state/resources.ts:92-94` · function · ×2 files · ×3 uses

```ts
export async function refreshProviderUsage(): Promise<void>
```

Read usage past the server's cache into `providerUsageResource`.

**`refreshRootTree`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-refreshRootTree)

**`refreshRootTree`** · `src/frontend/lib/client/state/resources.ts:169-171` · function · ×2 files · ×3 uses

```ts
export async function refreshRootTree(): Promise<void>
```

Read the file mount tree again, after this device mounted, unmounted or changed files on disk.

**`removeStorage`** · `src/frontend/lib/storage.ts:24-30` · function · ×2 files · ×2 uses

```ts
export function removeStorage(key: string): void
```

**`renameDocument`** · `src/frontend/lib/client/index.ts:20` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](lib/client/state/documentChanges.ts.md#interface-renameDocument)

**`renameDocument`** · `src/frontend/lib/client/state/documentChanges.ts:15-25` · function · ×2 files · ×2 uses

```ts
export async function renameDocument(scope: string, path: string, name: string): Promise<requests.RenamedDocument>
```

Rename `path` of project `scope` (a note when empty) and resolve with the renamed document.

**`renderPageToPng`** · `src/frontend/lib/canvasExport.ts:246-261` · function · ×2 files · ×2 uses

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
  diagram?: DiagramData,
): Promise<Uint8Array>
```

A page region as PNG on white; an image that cannot be fetched is left out.

**`reportWidgetError`** · `src/frontend/lib/client/api/threads.ts:316-319` · function · ×2 files · ×2 uses

```ts
export async function reportWidgetError(threadId: string, widget: string, message: string): Promise<void>
```

Hand a script error of a shown widget to the thread's agent with the next message.

**`reportWidgetError`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-reportWidgetError)

**`resolveLocalFileHref`** · `src/frontend/lib/fileLinks.ts:20-35` · function · ×2 files · ×2 uses

```ts
export function resolveLocalFileHref(href: string, base: string): string | null
```

Absolute path a markdown link or inline code names, null for anything else (URLs, anchors, API paths).
Relative paths resolve against `base`, `:line[:col]` is dropped, and `~` stays where `base` lies in no home directory.

**`retryImport`** · `src/frontend/lib/retryImport.ts:7-17` · function · ×2 files · ×2 uses

```ts
export async function retryImport<T>(load: () => Promise<T>): Promise<T>
```

Calls `load` with backoff up to `ATTEMPTS` times, then rejects with the last error.

**`retryThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:55-57` · function · ×2 files · ×2 uses

```ts
export function retryThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Merge the workspace again after a failed merge, checks included.

**`retryThreadWorkspace`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-retryThreadWorkspace)

**`revalidateMounts`** · `src/frontend/lib/client/index.ts:26` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-revalidateMounts)

**`revalidateMounts`** · `src/frontend/lib/client/state/resources.ts:192-194` · function · ×2 files · ×4 uses

```ts
export function revalidateMounts(): void
```

Read every loaded mount tree and every mount's loaded worktrees again.

**`runThreadShell`** · `src/frontend/lib/client/api/threads.ts:159-161` · function · ×2 files · ×2 uses

```ts
export function runThreadShell(threadId: ThreadId, command: string, context: boolean): Promise<ThreadShellRun>
```

Run a shell command in the thread's folder; with `context` its output goes to the agent with the next message.

**`runThreadShell`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-runThreadShell)

**`saveChat`** · `src/frontend/lib/client/api/projects.ts:64-72` · function · ×2 files · ×2 uses

```ts
export async function saveChat(
  historyFile: string, projectSlug: string | null, messages: Message[],
  options: SaveChatOptions & { chatId: string; title: string },
): Promise<string>
```

Save a chat to `historyFile`, as a tab of project `projectSlug` when it belongs to that one.
Resolves to the chat's new revision. With an `expectedRevision` the file no longer has, rejects with an `ApiError` of status 412.

**`saveChat`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-saveChat)

**`saveOverBase`** · `src/frontend/lib/chatTurn.ts:259-276` · function · ×2 files · ×2 uses

```ts
export async function saveOverBase(target: ChatTarget, base: ChatBase, messages: Message[]): Promise<ChatBase>
```

Save `messages`, which this client made from `base`. Resolves to what the file holds now, the next save's base.

- Turns an earlier save of this client stored, its answer lost, are not added again
- Continued elsewhere: added messages go behind the stored ones, a grown answer and changed attachments stay in their
  place, any other change rejects with `ChatContinuedElsewhere`
- Rejects with the read's `ApiError` when the file is gone, and with the last 412 when the chat keeps changing

**`searchChats`** · `src/frontend/lib/client/api/chat.ts:108-111` · function · ×2 files · ×2 uses

```ts
export async function searchChats(query: string, limit = 20, signal?: AbortSignal): Promise<ChatSearchHit[]>
```

Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats.

**`searchChats`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-searchChats)

**`searchSessionThreads`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-searchSessionThreads)

**`searchSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:321-324` · function · ×2 files · ×2 uses

```ts
export async function searchSessionThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it.

**`sessionRowId`** · `src/frontend/lib/domain/threads.ts:23` · constant · ×2 files · ×2 uses

```ts
export const sessionRowId
```

Id of a session's sidebar row.

**`sessionRowsResource`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-sessionRowsResource)

**`sessionRowsResource`** · `src/frontend/lib/client/state/sessionRows.ts:167` · constant · ×2 files · ×3 uses

```ts
export const sessionRowsResource
```

The rows of every session, newest first. A change re-reads the changed threads only.

**`sessionSkillText`** · `src/frontend/lib/domain/threads.ts:242-245` · function · ×2 files · ×2 uses

```ts
export function sessionSkillText(text: string, commands: readonly Pick<ThreadCommand, "name">[]): string
```

`text` with a `$<name>` call of a skill only the session itself offers as `/skill:<name>`, how the harness expands it.

**`sessionStatus`** · `src/frontend/lib/client/index.ts:27` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-sessionStatus)

**`sessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:116-128` · function · ×2 files · ×2 uses

```ts
export function sessionStatus(row: SessionRow): SessionStatus
```

The dot of `row`. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change.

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

**`splitAnswer`** · `src/frontend/lib/answerSegments.ts:26-55` · function · ×2 files · ×2 uses

```ts
export function splitAnswer(content: string, isStreaming = false): AnswerSegment[]
```

The answer's segments, none empty; reasoning blocks with nothing between them are one.
A segment's index stays the same while the answer streams.

**`startPageRecording`** · `src/frontend/lib/perf/index.ts:18-26` · function · ×2 files · ×2 uses

```ts
export function startPageRecording(): void
```

Turn recording on for this page load and start `app_load`; a repeated call and the prerender change nothing.

**`startsWithConversation`** · `src/frontend/lib/chatTurn.ts:224-227` · function · ×2 files · ×4 uses

```ts
export function startsWithConversation(messages: Message[], start: Message[]): boolean
```

Compares role, content and failure only; an answer in `messages` may have grown from the one in `start`.

**`storeUnsavedEdit`** · `src/frontend/lib/storage.ts:106-108` · function · ×2 files · ×6 uses

```ts
export function storeUnsavedEdit(editor: UnsavedEditor, path: string, edit: UnsavedEdit | null): void
```

Keep `edit` as the unsaved one of `path`; null forgets it.

**`strokeBounds`** · `src/frontend/lib/drawing.ts:133-140` · function · ×2 files · ×2 uses

```ts
export function strokeBounds(stroke: StrokeData): Bounds | null
```

The space of a stroke's points, without its width; null for one without points.

**`switchColors`** · `src/frontend/lib/themeTransition.ts:11-17` · function · ×2 files · ×2 uses

```ts
export function switchColors(applyColors: () => void)
```

Apply a color change with the reveal, after one still running; at once without View Transitions or with reduced motion.

`applyColors` must update the DOM synchronously (wrap React state in `flushSync`).

**`takeHostHandoff`** · `src/frontend/lib/hostHandoff.ts:23-27` · function · ×2 files · ×2 uses

```ts
export function takeHostHandoff(): HostHandoff | null
```

Read the hand-over and remove it from the address, so a reload does not repeat it.

**`threadTurnKey`** · `src/frontend/lib/domain/threads.ts:210-212` · function · ×2 files · ×3 uses

```ts
export function threadTurnKey(firstItem: ThreadItem): string
```

The key of the turn that `firstItem` opens: a turn starts at each user item, or at the transcript's first item.

**`threadWidgetPageUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-threadWidgetPageUrl)

**`threadWidgetPageUrl`** · `src/frontend/lib/client/urls.ts:54-56` · function · ×2 files · ×2 uses

```ts
export function threadWidgetPageUrl(threadId: string, widget: string): string
```

A widget of a thread as a page of its own, in a sandbox without access to the app.

**`unmergedThreadsResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](lib/client/state/threadWorkspace.ts.md#interface-unmergedThreadsResource)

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

Defined in [`src/frontend/lib/client/api/factory.ts`](lib/client/api/factory.ts.md#interface-uploadFactoryImage)

**`watchThreadWorkspace`** · `src/frontend/lib/client/index.ts:32` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](lib/client/state/threadWorkspace.ts.md#interface-watchThreadWorkspace)

**`watchThreadWorkspace`** · `src/frontend/lib/client/state/threadWorkspace.ts:171-185` · function · ×2 files · ×2 uses

```ts
export function watchThreadWorkspace(threadId: string): () => void
```

Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this caller's watch.

**`widgetErrorOf`** · `src/frontend/lib/domain/threads.ts:415-419` · function · ×2 files · ×2 uses

```ts
export function widgetErrorOf(content: unknown): ThreadWidgetError | null
```

**`widgetOf`** · `src/frontend/lib/domain/threads.ts:429-434` · function · ×2 files · ×3 uses

```ts
export function widgetOf(content: unknown): ThreadWidget | null
```

The widget version a part's content holds, null for any other content.

**`withLead`** · `src/frontend/lib/workbenchLead.ts:59-62` · function · ×2 files · ×2 uses

```ts
export function withLead(text: string, lead: string | undefined): string
```

`text` led by `lead`; a command (`/name`) or skill call (`$name`) goes without, as it must stay first.

**`writeArchitectureSource`** · `src/frontend/lib/client/api/architecture.ts:32-35` · function · ×2 files · ×2 uses

```ts
export function writeArchitectureSource(slug: string, path: string, content: string, base?: string): Promise<ArchitectureWorkspace>
```

Replaces `path` with `content`; rejected unless the model then parses without errors.
- With `base`, the text `content` was made from, changes the file got since are merged in; rejects with ApiError 409,
  without writing, when they touch the same lines
- Without `base` the file is overwritten whatever it holds

**`writeArchitectureSource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](lib/client/api/architecture.ts.md#interface-writeArchitectureSource)

**`writeReference`** · `src/frontend/lib/client/api/references.ts:36-42` · function · ×2 files · ×2 uses

```ts
export async function writeReference(path: string, content: string, base: string | undefined): Promise<string>
```

Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`) and tell every open view of it.

- Answers the text the source holds afterwards
- `base` is the text `content` was made from: changes the source got since are merged in; rejects with ApiError 409, without
  writing, when they cannot be
- Throws for a source that is no text document

**`writeReference`** · `src/frontend/lib/client/index.ts:10` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/references.ts`](lib/client/api/references.ts.md#interface-writeReference)

**`writeStorageOrMemory`** · `src/frontend/lib/storage.ts:87-93` · function · ×2 files · ×3 uses

```ts
export function writeStorageOrMemory(key: string, value: string | null): void
```

Store `value` (null removes it); one the browser refuses stays in memory for this tab.

**`writtenNoteOf`** · `src/frontend/lib/domain/threads.ts:399-404` · function · ×2 files · ×2 uses

```ts
export function writtenNoteOf(content: unknown): { name: string; title: string; summary: string } | null
```

The zettelkasten note a part's content says was written, null for any other content.

**`zettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:15-17` · function · ×2 files · ×3 uses

```ts
export async function zettelkastenNote(name: string, signal?: AbortSignal): Promise<ZettelkastenNote>
```

**`zettelkastenNote`** · `src/frontend/lib/client/index.ts:9` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenNote)

**`ACCENTS`** · `src/frontend/lib/theme/customTheme.ts:21-25` · constant · ×1 files · ×1 uses

```ts
export const ACCENTS: { name: string; hue: number }[]
```

**`AgentRow`** · `src/frontend/lib/factory-answers/answers.ts:1357-1373` · interface · ×1 files · ×4 uses

```ts
export interface AgentRow extends AgentRun
```

One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it.

**`ArchitectureTreeEntry`** · `src/frontend/lib/domain/architecture.ts:8` · re-export · ×1 files · ×3 uses

Defined in [`src/c4/wire.ts`](../c4/wire.ts.md#interface-TreeEntry)

**`AttachmentKind`** · `src/frontend/lib/domain/canvasDocument.ts:59` · type · ×1 files · ×2 uses

```ts
export type AttachmentKind
```

**`BRAINSTORM_DIFF_TYPE`** · `src/frontend/lib/domain/brainstorm.ts:71` · constant · ×1 files · ×1 uses

```ts
export const BRAINSTORM_DIFF_TYPE
```

The Pi custom message type of the diff the supervisor received at a turn.

**`BrainstormIdea`** · `src/frontend/lib/domain/brainstorm.ts:44` · type · ×1 files · ×2 uses

```ts
export type BrainstormIdea
```

**`BrainstormPlan`** · `src/frontend/lib/domain/brainstorm.ts:47` · type · ×1 files · ×4 uses

```ts
export type BrainstormPlan
```

**`BrainstormQuestion`** · `src/frontend/lib/domain/brainstorm.ts:45` · type · ×1 files · ×1 uses

```ts
export type BrainstormQuestion
```

**`BranchChild`** · `src/frontend/lib/domain/histories.ts:12` · type · ×1 files · ×1 uses

```ts
export type BranchChild
```

**`BrowserConnection`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-BrowserConnection)

**`BrowserConnection`** · `src/frontend/lib/client/streams/threadBrowser.ts:58-62` · interface · ×1 files · ×3 uses

```ts
export interface BrowserConnection
```

**`BrowserFrame`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-BrowserFrame)

**`BrowserFrame`** · `src/frontend/lib/client/streams/threadBrowser.ts:24-29` · interface · ×1 files · ×1 uses

```ts
export interface BrowserFrame
```

One screencast frame: a base64 JPEG of the page at its device size in CSS pixels.

**`BrowserInput`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-BrowserInput)

**`BrowserInput`** · `src/frontend/lib/client/streams/threadBrowser.ts:48-53` · type · ×1 files · ×2 uses

```ts
export type BrowserInput
```

Owner input in page coordinates.

**`BrowserPageCopy`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-BrowserPageCopy)

**`BrowserPageCopy`** · `src/frontend/lib/client/streams/threadBrowser.ts:40-43` · interface · ×1 files · ×1 uses

```ts
export interface BrowserPageCopy
```

The shown page's address and `sessionStorage`: what a copy of it in another browser starts from.

**`CAMERA_REVEAL_EVENT`** · `src/frontend/lib/findInPage.ts:13` · constant · ×1 files · ×1 uses

```ts
export const CAMERA_REVEAL_EVENT
```

Sent by `revealHit` to a box that clips a hit without scrolling. A surface with a camera calls `preventDefault` and
glides by `detail`, in screen px; zero ends a glide to a former hit.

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

**`CONTEXT_PART_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:981` · constant · ×1 files · ×1 uses

```ts
export const CONTEXT_PART_KINDS
```

Every kind of part in an agent's first context.

**`CORNER_RADIUS`** · `src/frontend/lib/domain/edgeRouting.ts:318` · constant · ×1 files · ×1 uses

```ts
export const CORNER_RADIUS
```

**`CanvasAcceptedBatch`** · `src/frontend/lib/domain/canvasDocument.ts:154-158` · interface · ×1 files · ×1 uses

```ts
export interface CanvasAcceptedBatch
```

**`CanvasEmbedRect`** · `src/frontend/lib/canvasExport.ts:156-162` · interface · ×1 files · ×1 uses

```ts
export interface CanvasEmbedRect
```

An already decoded image, such as a rendered PDF page, drawn `width` wide and `width * aspect` high.

**`CanvasMutation`** · `src/frontend/lib/domain/canvasDocument.ts:146-152` · interface · ×1 files · ×6 uses

```ts
export interface CanvasMutation
```

One canvas change: upsert sets `value` on entity `id`, delete omits it.

**`Capability`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-Capability)

**`ChatHistoryEntry`** · `src/frontend/lib/chatTurn.ts:18` · type · ×1 files · ×1 uses

```ts
export type ChatHistoryEntry
```

**`ChatSearchHit`** · `src/frontend/lib/client/api/chat.ts:99` · type · ×1 files · ×1 uses

```ts
export type ChatSearchHit
```

A chat holding the query, with its first matches.

**`ChatSearchHit`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-ChatSearchHit)

**`ChatSearchMatch`** · `src/frontend/lib/client/api/chat.ts:96` · type · ×1 files · ×1 uses

```ts
export type ChatSearchMatch
```

One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text.

**`ChatSearchMatch`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-ChatSearchMatch)

**`ContextBreakdown`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×5 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ContextBreakdown)

**`ContextPartKind`** · `src/frontend/lib/factory-answers/answers.ts:982` · type · ×1 files · ×1 uses

```ts
export type ContextPartKind
```

**`ContextUsage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ContextUsage)

**`ContextUsage`** · `src/frontend/lib/domain/threads.ts:43` · type · ×1 files · ×1 uses

```ts
export type ContextUsage
```

**`CustomTheme`** · `src/frontend/lib/theme/customTheme.ts:8` · type · ×1 files · ×9 uses

```ts
export type CustomTheme
```

**`DARK_PAPER_HEX`** · `src/frontend/lib/palette.ts:4` · constant · ×1 files · ×1 uses

```ts
export const DARK_PAPER_HEX
```

The dark theme's paper, for the browser's and phone's own bars, which read no CSS variable.

**`DEFAULT_THEME`** · `src/frontend/lib/theme/customTheme.ts:16` · constant · ×1 files · ×2 uses

```ts
export const DEFAULT_THEME: CustomTheme
```

The app's own look, as the values the controls start from.

**`DIAGRAM_COLORS_ON_WHITE`** · `src/frontend/lib/diagramDrawing.ts:22-24` · constant · ×1 files · ×1 uses

```ts
export const DIAGRAM_COLORS_ON_WHITE: Record<DiagramColor, string>
```

The hues on white, for exports. On screen `--diagram-<color>` follows the theme.

**`DIFF_RECORDS`** · `src/frontend/lib/domain/brainstorm.ts:76` · constant · ×1 files · ×1 uses

```ts
export const DIFF_RECORDS
```

**`DecidedEntry`** · `src/frontend/lib/domain/decisions.ts:8` · type · ×1 files · ×5 uses

```ts
export type DecidedEntry
```

**`Direction`** · `src/frontend/lib/findInPage.ts:89` · type · ×1 files · ×1 uses

```ts
export type Direction
```

**`DirectoryListing`** · `src/frontend/lib/domain/files.ts:42` · type · ×1 files · ×1 uses

```ts
export type DirectoryListing
```

Subdirectories of `path` on the backend host; `parent` is null at the filesystem root.

**`DirectoryPage`** · `src/frontend/lib/domain/repoMap.ts:2` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-DirectoryPage)

**`DrawnPath`** · `src/frontend/lib/diagramDrawing.ts:7-13` · interface · ×1 files · ×1 uses

```ts
export interface DrawnPath
```

One path to paint. "paper" is the canvas's own colour, "hue" that of the shape or connection.

**`EDITABLE_FIELDS`** · `src/frontend/lib/domain/brainstorm.ts:85-98` · constant · ×1 files · ×3 uses

```ts
export const EDITABLE_FIELDS: EditableFields
```

The title field and text fields a card edits, per record.

**`EditResult`** · `src/frontend/lib/domain/memory.ts:24` · type · ×1 files · ×1 uses

```ts
export type EditResult
```

Outcome of one edit, in batch order; `id` is the new fact's id of an add.

**`ErrorLog`** · `src/frontend/lib/factory-answers/answers.ts:1051-1056` · type · ×1 files · ×3 uses

```ts
export type ErrorLog
```

Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider` them per provider ("unknown" for null).

**`Explanation`** · `src/frontend/lib/client/api/findings.ts:11` · type · ×1 files · ×1 uses

```ts
export type Explanation
```

**`Explanation`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-Explanation)

**`ExplorerEvent`** · `src/frontend/lib/domain/repoMap.ts:2` · re-export · ×1 files · ×3 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-ExplorerEvent)

**`FACTORY_TIERS`** · `src/frontend/lib/domain/factory.ts:40` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_TIERS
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

**`FactoryPreview`** · `src/frontend/lib/domain/factory.ts:126` · type · ×1 files · ×1 uses

```ts
export type FactoryPreview
```

**`FactoryPromotion`** · `src/frontend/lib/domain/factory.ts:19` · type · ×1 files · ×1 uses

```ts
export type FactoryPromotion
```

**`FactoryReadAction`** · `src/frontend/lib/client/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](lib/client/state/factoryReads.ts.md#interface-FactoryReadAction)

**`FactoryReadAction`** · `src/frontend/lib/client/state/factoryReads.ts:17` · type · ×1 files · ×1 uses

```ts
export type FactoryReadAction
```

**`FactoryReadAnswers`** · `src/frontend/lib/client/index.ts:21` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](lib/client/state/factoryReads.ts.md#interface-FactoryReadAnswers)

**`FactoryReadAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:15` · type · ×1 files · ×2 uses

```ts
export type FactoryReadAnswers
```

The factory reads views share, by action, with the answer each gives.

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

**`FactoryViewRead`** · `src/frontend/lib/client/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryViews.ts`](lib/client/state/factoryViews.ts.md#interface-FactoryViewRead)

**`FactoryViewRead`** · `src/frontend/lib/client/state/factoryViews.ts:22-29` · interface · ×1 files · ×1 uses

```ts
export interface FactoryViewRead<A extends FactoryReadAction = FactoryReadAction>
```

One read a view declares in `FACTORY_VIEWS`.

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

**`FactoryWork`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×8 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-FactoryWork)

**`FactoryWork`** · `src/frontend/lib/client/state/sessionRows.ts:44-47` · interface · ×1 files · ×8 uses

```ts
export interface FactoryWork
```

What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one.

**`FileInterface`** · `src/frontend/lib/domain/repoMap.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](../../packages/memory-store/ts/repo_map/notes/types.ts.md#interface-FileInterface)

**`FileKind`** · `src/frontend/lib/paths.ts:39` · type · ×1 files · ×1 uses

```ts
export type FileKind
```

**`FindingDetails`** · `src/frontend/lib/client/api/findings.ts:10` · type · ×1 files · ×3 uses

```ts
export type FindingDetails
```

**`FindingDetails`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-FindingDetails)

**`FiveNumbers`** · `src/frontend/lib/factory-answers/answers.ts:946` · type · ×1 files · ×1 uses

```ts
export type FiveNumbers
```

Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default).

**`FoldedHit`** · `src/frontend/lib/findInPage.ts:42-49` · interface · ×1 files · ×3 uses

```ts
export interface FoldedHit
```

The `ordinal`-th hit in the text of a folded turn.

**`FoldingColumn`** · `src/frontend/lib/findInPage.ts:33-39` · interface · ×1 files · ×1 uses

```ts
export interface FoldingColumn
```

A column of turns, each in an element with its key as `data-turn-key`.

**`Frequency`** · `src/frontend/lib/domain/schedules.ts:11` · type · ×1 files · ×2 uses

```ts
export type Frequency
```

**`GateKind`** · `src/frontend/lib/factory-answers/answers.ts:985` · type · ×1 files · ×1 uses

```ts
export type GateKind
```

**`GateTime`** · `src/frontend/lib/factory-answers/answers.ts:1008` · type · ×1 files · ×1 uses

```ts
export type GateTime
```

Summed over gate facts; parallel gates overlap, so not part of the partition. `failed`: runs a check failed, not those killed or on a broken environment.

**`GraphNodeKind`** · `src/frontend/lib/factory-answers/answers.ts:761` · type · ×1 files · ×2 uses

```ts
export type GraphNodeKind
```

**`GraphTokens`** · `src/frontend/lib/factory-answers/answers.ts:764` · type · ×1 files · ×1 uses

```ts
export type GraphTokens
```

`input` the uncached input: the four never overlap.

**`HUNG_REQUEST_MS`** · `src/frontend/lib/client/index.ts:25` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-HUNG_REQUEST_MS)

**`HUNG_REQUEST_MS`** · `src/frontend/lib/client/state/resource.ts:47` · constant · ×1 files · ×1 uses

```ts
export const HUNG_REQUEST_MS
```

How long a request may go unanswered before it counts as hanging on a dead connection.

**`HandOverCounts`** · `src/frontend/lib/factory-answers/answers.ts:967-979` · type · ×1 files · ×3 uses

```ts
export type HandOverCounts
```

The hand-overs of one role on one path (contract hand-over-figures); null: the stored data cannot tell.

**`Hit`** · `src/frontend/lib/findInPage.ts:51` · type · ×1 files · ×12 uses

```ts
export type Hit
```

**`IDLE_SESSION_STATUS`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-IDLE_SESSION_STATUS)

**`IDLE_SESSION_STATUS`** · `src/frontend/lib/client/state/sessionRows.ts:69` · constant · ×1 files · ×1 uses

```ts
export const IDLE_SESSION_STATUS: SessionStatus
```

**`InsightFinding`** · `src/frontend/lib/factory-answers/answers.ts:1212` · type · ×1 files · ×2 uses

```ts
export type InsightFinding
```

One notable fact of the recent waves in words, with the comparison behind it. `worse`/`better`: against the baseline; `note`: within the recent waves.

**`InsightLane`** · `src/frontend/lib/factory-answers/answers.ts:1067` · type · ×1 files · ×6 uses

```ts
export type InsightLane
```

One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown.

**`InsightOutlier`** · `src/frontend/lib/factory-answers/answers.ts:950` · type · ×1 files · ×4 uses

```ts
export type InsightOutlier
```

An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `<type>:<id>` handle. Never on cost.

**`InsightSummary`** · `src/frontend/lib/factory-answers/answers.ts:1216-1231` · type · ×1 files · ×3 uses

```ts
export type InsightSummary
```

What stands out in the waves begun from `from` to the answer's `at`, against those from `baselineFrom` to `from`.

**`KanbanColumnId`** · `src/frontend/lib/domain/projects.ts:17` · type · ×1 files · ×12 uses

```ts
export type KanbanColumnId
```

**`LEVEL_RANGE`** · `src/frontend/lib/theme/customTheme.ts:13` · constant · ×1 files · ×1 uses

```ts
export const LEVEL_RANGE: Record<ThemeName, { min: number; max: number }>
```

Range of both surface levels in percent, without the middle grays: no text color reads well on them.

**`LatexBuild`** · `src/frontend/lib/domain/latex.ts:11` · type · ×1 files · ×1 uses

```ts
export type LatexBuild
```

`pdf_path`: the newest PDF on disk, from an earlier build when this one failed, null when none exists.

**`LatexPrimitive`** · `src/frontend/lib/domain/latex.ts:42` · type · ×1 files · ×4 uses

```ts
export type LatexPrimitive
```

One slide of a template set: `id` is `<group>/<name>`, `text` the frame to insert, `preview` the version of its preview image, null without one.

**`LatexTemplates`** · `src/frontend/lib/domain/latex.ts:45` · type · ×1 files · ×2 uses

```ts
export type LatexTemplates
```

The template set of a LaTeX root: `theme` is null when the root is not a presentation, then `primitives` is empty.

**`LegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:104-108` · interface · ×1 files · ×2 uses

```ts
export interface LegacySessionItems
```

**`LegacySessionItems`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-LegacySessionItems)

**`LiveNotice`** · `src/frontend/lib/client/index.ts:24` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](lib/client/state/liveThread.ts.md#interface-LiveNotice)

**`LiveNotice`** · `src/frontend/lib/client/state/liveThread.ts:20-25` · interface · ×1 files · ×1 uses

```ts
export interface LiveNotice
```

A notice shown live, as a toast: from the harness or a tool server.

**`LiveThread`** · `src/frontend/lib/client/index.ts:24` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/state/liveThread.ts`](lib/client/state/liveThread.ts.md#interface-LiveThread)

**`LiveThread`** · `src/frontend/lib/client/state/liveThread.ts:44-54` · interface · ×1 files · ×3 uses

```ts
export interface LiveThread
```

**`MAX_HITS`** · `src/frontend/lib/findInPage.ts:4` · constant · ×1 files · ×2 uses

```ts
export const MAX_HITS
```

**`MODAL`** · `src/frontend/lib/findInPage.ts:68` · constant · ×1 files · ×1 uses

```ts
export const MODAL
```

**`MONTH_DAYS`** · `src/frontend/lib/domain/schedules.ts:38` · constant · ×1 files · ×1 uses

```ts
export const MONTH_DAYS
```

The days every month has: cron skips the months without a 29th, 30th or 31st.

**`Machine`** · `src/frontend/lib/client/api/system.ts:113` · type · ×1 files · ×12 uses

```ts
export type Machine
```

**`Machine`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×12 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-Machine)

**`MaybeKnown`** · `src/frontend/lib/domain/factory.ts:205` · type · ×1 files · ×1 uses

```ts
export type MaybeKnown
```

**`Model`** · `src/frontend/lib/domain/threads.ts:48` · type · ×1 files · ×1 uses

```ts
export type Model
```

**`MouseButton`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-MouseButton)

**`MouseButton`** · `src/frontend/lib/client/streams/threadBrowser.ts:45` · type · ×1 files · ×1 uses

```ts
export type MouseButton
```

**`NestedToolCall`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-NestedToolCall)

**`NewThread`** · `src/frontend/lib/client/api/threads.ts:16` · type · ×1 files · ×3 uses

```ts
export type NewThread
```

A new coding thread.

**`NewThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-NewThread)

**`NoticeAction`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-NoticeAction)

**`NoticeAction`** · `src/frontend/lib/domain/threads.ts:34` · type · ×1 files · ×1 uses

```ts
export type NoticeAction
```

**`OpenedWorkbenchChat`** · `src/frontend/lib/client/api/workbench.ts:59-66` · interface · ×1 files · ×6 uses

```ts
export interface OpenedWorkbenchChat
```

An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute folder of the template sets.

**`OpenedWorkbenchChat`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×6 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-OpenedWorkbenchChat)

**`OrchestrationOverhead`** · `src/frontend/lib/factory-answers/answers.ts:1026-1029` · type · ×1 files · ×2 uses

```ts
export type OrchestrationOverhead
```

Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to its first task's start.

**`Overrule`** · `src/frontend/lib/domain/decisions.ts:6` · type · ×1 files · ×2 uses

```ts
export type Overrule
```

**`PASTEL_CHROMA`** · `src/frontend/lib/theme/customTheme.ts:19` · constant · ×1 files · ×4 uses

```ts
export const PASTEL_CHROMA
```

Accent strength a hue starts with when there was no accent.

**`PHONE_QUERY`** · `src/frontend/lib/settings/phoneStart.ts:4` · constant · ×1 files · ×2 uses

```ts
export const PHONE_QUERY
```

**`PI_LITELLM_ID`** · `src/frontend/lib/models.ts:5` · constant · ×1 files · ×1 uses

```ts
export const PI_LITELLM_ID
```

Prefix of a Pi model in stored selectors: `litellm_proxy/<pi-provider>/<id>`.

**`PI_MODEL_SOURCE`** · `src/frontend/lib/models.ts:7` · constant · ×1 files · ×2 uses

```ts
export const PI_MODEL_SOURCE
```

`source` of the catalog row that holds the models picked from Pi.

**`PRESETS`** · `src/frontend/lib/theme/customTheme.ts:30-39` · constant · ×1 files · ×1 uses

```ts
export const PRESETS: { name: string; theme: CustomTheme }[]
```

**`PacedRuns`** · `src/frontend/lib/client/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/pacedRuns.ts`](lib/client/streams/pacedRuns.ts.md#interface-PacedRuns)

**`PacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:6-11` · interface · ×1 files · ×1 uses

```ts
export interface PacedRuns
```

**`PanelSection`** · `src/frontend/lib/client/api/findings.ts:15` · type · ×1 files · ×1 uses

```ts
export type PanelSection
```

A collapsed section, filled only when asked for.

**`PanelSection`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-PanelSection)

**`ParallelismInsight`** · `src/frontend/lib/factory-answers/answers.ts:1033` · type · ×1 files · ×2 uses

```ts
export type ParallelismInsight
```

**`PathTreeNode`** · `src/frontend/lib/pathTree.ts:5-10` · interface · ×1 files · ×3 uses

```ts
export interface PathTreeNode
```

**`PickerKind`** · `src/frontend/lib/perf/index.ts:13` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](lib/perf/interactions.ts.md#interface-PickerKind)

**`PickerKind`** · `src/frontend/lib/perf/interactions.ts:8` · type · ×1 files · ×3 uses

```ts
export type PickerKind
```

**`PluginEntry`** · `src/frontend/lib/client/api/plugins.ts:5` · type · ×1 files · ×1 uses

```ts
export type PluginEntry
```

**`PluginEntry`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/plugins.ts`](lib/client/api/plugins.ts.md#interface-PluginEntry)

**`PreparedWorkbench`** · `src/frontend/lib/client/api/workbench.ts:7-10` · interface · ×1 files · ×2 uses

```ts
export interface PreparedWorkbench
```

**`PreparedWorkbench`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-PreparedWorkbench)

**`ProjectData`** · `src/frontend/lib/domain/projects.ts:21` · type · ×1 files · ×4 uses

```ts
export type ProjectData
```

**`PromptMeta`** · `src/frontend/lib/domain/types.ts:154` · type · ×1 files · ×2 uses

```ts
export type PromptMeta
```

**`ProviderEventKind`** · `src/frontend/lib/factory-answers/answers.ts:987` · type · ×1 files · ×1 uses

```ts
export type ProviderEventKind
```

**`ProviderUsageReport`** · `src/frontend/lib/domain/types.ts:152` · type · ×1 files · ×5 uses

```ts
export type ProviderUsageReport
```

**`RATE_LIMIT_WAIT_REASON`** · `src/frontend/lib/factory-answers/answers.ts:167` · constant · ×1 files · ×1 uses

```ts
export const RATE_LIMIT_WAIT_REASON
```

Starts the reason of a `running` task whose coder waits for the provider's rate limit; the time it goes on follows.

**`RUNTIME_PARTS`** · `src/frontend/lib/factory-answers/answers.ts:1005` · constant · ×1 files · ×1 uses

```ts
export const RUNTIME_PARTS
```

A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`.

**`RemoveTurnOptions`** · `src/frontend/lib/client/api/threads.ts:211-214` · interface · ×1 files · ×1 uses

```ts
export interface RemoveTurnOptions
```

**`RemoveTurnOptions`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-RemoveTurnOptions)

**`ReplyTextSink`** · `src/frontend/lib/chatTurn.ts:64-70` · interface · ×1 files · ×1 uses

```ts
export interface ReplyTextSink
```

Takes the reply's text as it streams and hands it over at its own pace.

**`ResourceFamily`** · `src/frontend/lib/client/index.ts:25` · re-export · ×1 files · ×5 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-ResourceFamily)

**`ResourceFamily`** · `src/frontend/lib/client/state/resource.ts:203-207` · interface · ×1 files · ×5 uses

```ts
export interface ResourceFamily<T>
```

One resource per key, created on first use.

**`RoleContext`** · `src/frontend/lib/factory-answers/answers.ts:997-1002` · type · ×1 files · ×3 uses

```ts
export type RoleContext
```

Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no launch recorded in scope.

**`RoleInsight`** · `src/frontend/lib/factory-answers/answers.ts:952-965` · interface · ×1 files · ×2 uses

```ts
export interface RoleInsight
```

One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a separate total.

**`RoleWaiting`** · `src/frontend/lib/factory-answers/answers.ts:1041` · type · ×1 files · ×3 uses

```ts
export type RoleWaiting
```

waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first.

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

**`RuntimeBreakdown`** · `src/frontend/lib/factory-answers/answers.ts:1009-1015` · type · ×1 files · ×3 uses

```ts
export type RuntimeBreakdown
```

**`SESSION_WAVE_PARTS`** · `src/frontend/lib/client/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryViews.ts`](lib/client/state/factoryViews.ts.md#interface-SESSION_WAVE_PARTS)

**`SESSION_WAVE_PARTS`** · `src/frontend/lib/client/state/factoryViews.ts:16` · constant · ×1 files · ×1 uses

```ts
export const SESSION_WAVE_PARTS
```

The parts of `waves.list` a session's readers show.

**`SEVERITY_NAMES`** · `src/frontend/lib/domain/severities.ts:8` · constant · ×1 files · ×2 uses

```ts
export const SEVERITY_NAMES: Record<Severity, string>
```

**`STROKE_OPTIONS`** · `src/frontend/lib/drawing.ts:47-52` · constant · ×1 files · ×1 uses

```ts
export const STROKE_OPTIONS
```

**`ScheduleDraft`** · `src/frontend/lib/domain/schedules.ts:14-28` · interface · ×1 files · ×4 uses

```ts
export interface ScheduleDraft
```

What the form holds; only the fields of its `frequency` count.

**`ScoutState`** · `src/frontend/lib/factory-answers/answers.ts:258` · type · ×1 files · ×1 uses

```ts
export type ScoutState
```

**`SearchKind`** · `src/frontend/lib/perf/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](lib/perf/interactions.ts.md#interface-SearchKind)

**`SearchKind`** · `src/frontend/lib/perf/interactions.ts:9` · type · ×1 files · ×1 uses

```ts
export type SearchKind
```

**`SearchResult`** · `src/frontend/lib/repo-map/palette-lib.ts:20-28` · interface · ×1 files · ×1 uses

```ts
export interface SearchResult
```

**`SelectionSource`** · `src/frontend/lib/domain/repoMap.ts:2` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/repo_map/visualize/types.ts`](../../packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-SelectionSource)

**`SendMode`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-SendMode)

**`SendMode`** · `src/frontend/lib/domain/threads.ts:251` · type · ×1 files · ×2 uses

```ts
export type SendMode
```

`prompt` starts a turn, `steer` goes into the running one, `followUp` waits for it to end.

**`SessionFigures`** · `src/frontend/lib/factory-answers/answers.ts:799-820` · interface · ×1 files · ×1 uses

```ts
export interface SessionFigures
```

What an agent's session files give, summed over its sessions.

**`SessionNode`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-SessionNode)

**`SessionNode`** · `src/frontend/lib/client/state/sessionRows.ts:35-38` · interface · ×1 files · ×1 uses

```ts
export interface SessionNode
```

**`ShapeFill`** · `src/frontend/lib/domain/canvasDocument.ts:76` · type · ×1 files · ×1 uses

```ts
export type ShapeFill
```

**`ShareAccess`** · `src/frontend/lib/client/api/shareLinks.ts:9` · type · ×1 files · ×1 uses

```ts
export type ShareAccess
```

**`ShareAccess`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-ShareAccess)

**`ShareTarget`** · `src/frontend/lib/client/api/shareLinks.ts:12` · type · ×1 files · ×2 uses

```ts
export type ShareTarget
```

One shareable resource of the owner: a document key or an asset path.

**`ShareTarget`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-ShareTarget)

**`SharedResource`** · `src/frontend/lib/client/api/shareLinks.ts:15` · type · ×1 files · ×1 uses

```ts
export type SharedResource
```

What a link opens and how. Only the resource's name is shown, never the owner's key.

**`SharedResource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-SharedResource)

**`ShellRun`** · `src/frontend/lib/domain/threads.ts:351-359` · interface · ×1 files · ×2 uses

```ts
export interface ShellRun
```

A finished `!` or `!!` run; `context`: its output is for the agent too, `contextPending` until the next message took it along.

**`SignInQuestion`** · `src/frontend/lib/client/api/logins.ts:9` · type · ×1 files · ×1 uses

```ts
export type SignInQuestion
```

**`SignInQuestion`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-SignInQuestion)

**`SkillSummary`** · `src/frontend/lib/domain/threads.ts:248` · type · ×1 files · ×1 uses

```ts
export type SkillSummary
```

A skill of the user's library, called as `$<name>`.

**`SpecificationOutcome`** · `src/frontend/lib/factory-answers/answers.ts:1059-1065` · type · ×1 files · ×4 uses

```ts
export type SpecificationOutcome
```

A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null while a wave runs.

**`StandstillFigure`** · `src/frontend/lib/factory-answers/answers.ts:1287-1294` · type · ×1 files · ×5 uses

```ts
export type StandstillFigure
```

The standstills of a plan ("" without one) by one cause that began in one week; `ms`: summed.

**`StandstillInsight`** · `src/frontend/lib/factory-answers/answers.ts:1296-1302` · type · ×1 files · ×1 uses

```ts
export type StandstillInsight
```

How often and how long waves stood still: stretches of at least 5 minutes in which nothing of a wave ran, nobody was asked and it waited for no other wave.

**`State`** · `src/frontend/lib/factory-answers/answers.ts:30` · type · ×1 files · ×1 uses

```ts
export type State
```

`waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a
task of a wave passed its gates and waits for the wave's reviewer (`review-each.ts`), whose
verdict comes as `/factory reviewed`.

**`StoreItemIdentity`** · `src/frontend/lib/client/api/library.ts:11` · type · ×1 files · ×2 uses

```ts
export type StoreItemIdentity
```

What tells an item from every other, installed or not.

**`StoreItemIdentity`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-StoreItemIdentity)

**`StoreItemKind`** · `src/frontend/lib/client/api/library.ts:9` · type · ×1 files · ×2 uses

```ts
export type StoreItemKind
```

**`StoreItemKind`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-StoreItemKind)

**`SummaryWave`** · `src/frontend/lib/factory-answers/answers.ts:1210` · type · ×1 files · ×1 uses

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

**`TaskDefinition`** · `src/frontend/lib/domain/schedules.ts:7` · type · ×1 files · ×1 uses

```ts
export type TaskDefinition
```

**`TaskRun`** · `src/frontend/lib/domain/schedules.ts:8` · type · ×1 files · ×1 uses

```ts
export type TaskRun
```

**`ThreadBrowserSession`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-ThreadBrowserSession)

**`ThreadBrowserSession`** · `src/frontend/lib/client/streams/threadBrowser.ts:74-86` · interface · ×1 files · ×1 uses

```ts
export interface ThreadBrowserSession
```

**`ThreadCommand`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadCommand)

**`ThreadContextFold`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadContextFold)

**`ThreadContextFold`** · `src/frontend/lib/domain/threads.ts:173-182` · type · ×1 files · ×1 uses

```ts
export type ThreadContextFold
```

A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first.

**`ThreadId`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadId)

**`ThreadStatus`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadStatus)

**`ThreadUsage`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-ThreadUsage)

**`ThreadUsage`** · `src/frontend/lib/domain/threads.ts:72` · type · ×1 files · ×1 uses

```ts
export type ThreadUsage
```

The thread's token and cost sums; `costUsd` is null when the harness reports none.

**`ToolFailures`** · `src/frontend/lib/factory-answers/answers.ts:1036` · type · ×1 files · ×2 uses

```ts
export type ToolFailures
```

Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures.

**`ToolInputShare`** · `src/frontend/lib/factory-answers/answers.ts:1023` · type · ×1 files · ×2 uses

```ts
export type ToolInputShare
```

Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first.

**`TopicEdit`** · `src/frontend/lib/domain/memory.ts:16-21` · type · ×1 files · ×1 uses

```ts
export type TopicEdit
```

One edit of a batch; `expect` on update is the text last seen, a different stored text fails with `conflict`.

**`TreeRow`** · `src/frontend/lib/repo-map/sidebar-lib.ts:13-17` · interface · ×1 files · ×5 uses

```ts
export interface TreeRow
```

**`TurnId`** · `src/frontend/lib/client/index.ts:30` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](lib/domain/threads.ts.md#interface-TurnId)

**`TurnId`** · `src/frontend/lib/domain/threads.ts:20` · type · ×1 files · ×2 uses

```ts
export type TurnId
```

**`TwoFingerGesture`** · `src/frontend/lib/twoFingerGesture.ts:9-16` · interface · ×1 files · ×1 uses

```ts
export interface TwoFingerGesture<S>
```

**`UiPart`** · `src/frontend/lib/domain/threads.ts:215` · type · ×1 files · ×1 uses

```ts
export type UiPart
```

Tool output for people, which the agent never reads; `at` is an ISO time.

**`UnsavedEdit`** · `src/frontend/lib/storage.ts:96` · interface · ×1 files · ×1 uses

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

**`UsageReport`** · `src/frontend/lib/domain/usageReport.ts:9-38` · interface · ×1 files · ×5 uses

```ts
export interface UsageReport
```

**`UsageReset`** · `src/frontend/lib/client/api/system.ts:19` · type · ×1 files · ×4 uses

```ts
export type UsageReset
```

**`UsageReset`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-UsageReset)

**`UsageTimeRange`** · `src/frontend/lib/domain/usageReport.ts:4` · type · ×1 files · ×3 uses

```ts
export type UsageTimeRange
```

**`VaultAccessEntry`** · `src/frontend/lib/client/api/vaultAccess.ts:5` · type · ×1 files · ×2 uses

```ts
export type VaultAccessEntry
```

**`VaultAccessEntry`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/vaultAccess.ts`](lib/client/api/vaultAccess.ts.md#interface-VaultAccessEntry)

**`WaveTable`** · `src/frontend/lib/factory-answers/answers.ts:907-919` · interface · ×1 files · ×2 uses

```ts
export interface WaveTable
```

**`WaveTableRow`** · `src/frontend/lib/factory-answers/answers.ts:870-890` · interface · ×1 files · ×5 uses

```ts
export interface WaveTableRow
```

One agent of a wave.

**`WheelGestures`** · `src/frontend/lib/wheelGestures.ts:34-43` · interface · ×1 files · ×1 uses

```ts
export interface WheelGestures
```

**`WorkAction`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](lib/factory-answers/generated-answers.ts.md#interface-WorkAction)

**`WorkAction`** · `src/frontend/lib/factory-answers/generated-answers.ts:214` · type · ×1 files · ×2 uses

```ts
export type WorkAction
```

What the owner may do to the node now through `brainstorm.call`. `edit_links`: only in answers of older releases, no node offers it.

**`WorkKind`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](lib/factory-answers/generated-answers.ts.md#interface-WorkKind)

**`WorkKind`** · `src/frontend/lib/factory-answers/generated-answers.ts:178` · type · ×1 files · ×1 uses

```ts
export type WorkKind
```

**`WorkLink`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](lib/factory-answers/generated-answers.ts.md#interface-WorkLink)

**`WorkLink`** · `src/frontend/lib/factory-answers/generated-answers.ts:207-211` · type · ×1 files · ×1 uses

```ts
export type WorkLink
```

`fulfilled`: the dependency no longer holds the node back; for a wave, no longer its next step (its start, then its merge).
`reason`: the text stored with the link between the goals; null without one and for tasks.

**`WorkState`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×1 files · ×6 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](lib/factory-answers/generated-answers.ts.md#interface-WorkState)

**`WorkState`** · `src/frontend/lib/factory-answers/generated-answers.ts:189` · type · ×1 files · ×6 uses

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

**`WorkspaceJob`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-WorkspaceJob)

**`WorkspaceJob`** · `src/frontend/lib/client/state/sessionRows.ts:41` · type · ×1 files · ×1 uses

```ts
export type WorkspaceJob
```

The review or merge of a session's work that runs, or is due, without its agent.

**`Worktree`** · `src/frontend/lib/domain/files.ts:44` · type · ×1 files · ×10 uses

```ts
export type Worktree
```

**`WorktreeList`** · `src/frontend/lib/domain/files.ts:47` · type · ×1 files · ×1 uses

```ts
export type WorktreeList
```

A mount's worktrees; `is_clone`: the mount holds a `.git` folder, only clones have worktrees.

**`ZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:8` · type · ×1 files · ×1 uses

```ts
export type ZettelkastenNote
```

A note with its Markdown text.

**`ZettelkastenNote`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-ZettelkastenNote)

**`accentFill`** · `src/frontend/lib/theme/customTheme.ts:206` · constant · ×1 files · ×5 uses

```ts
export const accentFill
```

The accent's fill at a strength of 0 to 100 percent.

**`addDocument`** · `src/frontend/lib/client/api/documents.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function addDocument(slug: string, path: string): Promise<ProjectDocument>
```

**`addDocument`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](lib/client/api/documents.ts.md#interface-addDocument)

**`addProjectCard`** · `src/frontend/lib/client/api/projects.ts:39-42` · function · ×1 files · ×1 uses

```ts
export async function addProjectCard(name: string, title: string, description: string = "", state: string = "backlog"): Promise<KanbanCard>
```

**`addProjectCard`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-addProjectCard)

**`addRootFilesToProject`** · `src/frontend/lib/client/api/documents.ts:14-16` · function · ×1 files · ×1 uses

```ts
export async function addRootFilesToProject(slug: string, paths: string[]): Promise<ProjectDocument[]>
```

Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders expand to their valid files.

**`addRootFilesToProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](lib/client/api/documents.ts.md#interface-addRootFilesToProject)

**`announceFileClosed`** · `src/frontend/lib/client/index.ts:23` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](lib/client/state/fileEvents.ts.md#interface-announceFileClosed)

**`announceFileClosed`** · `src/frontend/lib/client/state/fileEvents.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function announceFileClosed(path: string): void
```

Tell every `onFileClosed` listener that no tab shows the file at `path` any more.

**`announceThread`** · `src/frontend/lib/client/api/threads.ts:65-67` · function · ×1 files · ×1 uses

```ts
export function announceThread(thread: components["schemas"]["ExpectedThreadBody"]): Promise<void>
```

Have the backend prepare the thread the user is about to start; it answers before the preparation is done.

**`announceThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-announceThread)

**`answerSignIn`** · `src/frontend/lib/client/api/logins.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function answerSignIn(flow: string, question: string, value: string): Promise<void>
```

Answer an open question; rejects with ApiError 409 when it is no longer open.

**`answerSignIn`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-answerSignIn)

**`answerThreadDialog`** · `src/frontend/lib/client/api/threads.ts:206-209` · function · ×1 files · ×1 uses

```ts
export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void>
```

**`answerThreadDialog`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-answerThreadDialog)

**`answerThreadSecret`** · `src/frontend/lib/client/api/threads.ts:287-292` · function · ×1 files · ×1 uses

```ts
export function answerThreadSecret(threadId: ThreadId, requestId: string, answer: string): Promise<void>
```

Answer with a `bw://` or `op://` reference, which the backend resolves, or the literal value; rejects with ApiError 422 and the reason when refused.

**`answerThreadSecret`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-answerThreadSecret)

**`apiWsUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-apiWsUrl)

**`apiWsUrl`** · `src/frontend/lib/client/urls.ts:73-75` · function · ×1 files · ×1 uses

```ts
export function apiWsUrl(path: string): string
```

WebSocket URL of the backend route at `path`, which starts with a slash below `/api`.

**`applyCanvasMutations`** · `src/frontend/lib/domain/canvasDocument.ts:166-182` · function · ×1 files · ×3 uses

```ts
export function applyCanvasMutations(document: CanvasDocument, mutations: CanvasMutation[]): CanvasDocument
```

Copy of `document` with the upserts and deletes applied in order; unaffected collections stay the same arrays.

**`applyCustomTheme`** · `src/frontend/lib/theme/customTheme.ts:279-285` · function · ×1 files · ×4 uses

```ts
export function applyCustomTheme(theme: CustomTheme | null)
```

Shows `theme` on `<html>` at once, null the app's own look; `data-palette` follows once the colors rest, for views that redraw expensively.

**`approveThreadPasskey`** · `src/frontend/lib/client/api/threads.ts:295-298` · function · ×1 files · ×1 uses

```ts
export function approveThreadPasskey(threadId: ThreadId, requestId: string, approval: PasskeyApprovalAnswer): Promise<void>
```

Approve a passkey request; rejects with ApiError 422 and the reason when the vault cannot be used now.

**`approveThreadPasskey`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-approveThreadPasskey)

**`archiveThread`** · `src/frontend/lib/client/api/threads.ts:184-186` · function · ×1 files · ×1 uses

```ts
export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void>
```

**`archiveThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-archiveThread)

**`areaAt`** · `src/frontend/lib/findInPage.ts:79-81` · function · ×1 files · ×1 uses

```ts
export function areaAt(target: Element, areas: readonly Element[]): Element | undefined
```

The innermost area around `target`, undefined for what floats over the page, e.g. a menu.

**`areaBox`** · `src/frontend/lib/findInPage.ts:84-87` · function · ×1 files · ×1 uses

```ts
export function areaBox(area: Element): DOMRect
```

The box of an area, of the shown tab for the main one.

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

Defined in [`src/frontend/lib/domain/edgeBend.ts`](lib/domain/edgeBend.ts.md#interface-bendThrough)

**`boundsOverlap`** · `src/frontend/lib/drawing.ts:125-127` · function · ×1 files · ×1 uses

```ts
export function boundsOverlap(first: Bounds, second: Bounds): boolean
```

Whether two spaces share any point, touching edges included.

**`browseDirectories`** · `src/frontend/lib/client/api/fileroots.ts:60-62` · function · ×1 files · ×1 uses

```ts
export async function browseDirectories(path: string): Promise<DirectoryListing>
```

List a backend directory for picking a workspace; `~` is the backend user's home.

**`browseDirectories`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-browseDirectories)

**`browserTimezone`** · `src/frontend/lib/domain/schedules.ts:42` · constant · ×1 files · ×1 uses

```ts
export const browserTimezone
```

**`buildLatex`** · `src/frontend/lib/client/api/latex.ts:6-8` · function · ×1 files · ×1 uses

```ts
export function buildLatex(path: string): Promise<LatexBuild>
```

Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError 503.

**`buildLatex`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-buildLatex)

**`buildPathTree`** · `src/frontend/lib/pathTree.ts:30-50` · function · ×1 files · ×1 uses

```ts
export function buildPathTree(paths: string[]): PathTreeNode
```

**`cacheHitRateOf`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadUsage.ts`](lib/client/state/threadUsage.ts.md#interface-cacheHitRateOf)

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

Defined in [`src/frontend/lib/client/api/plugins.ts`](lib/client/api/plugins.ts.md#interface-callPluginAction)

**`cancelSignIn`** · `src/frontend/lib/client/api/logins.ts:32-34` · function · ×1 files · ×1 uses

```ts
export async function cancelSignIn(flow: string): Promise<void>
```

Resolves once the sign-in has ended; one cancelled at the last moment can still be `done`.

**`cancelSignIn`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-cancelSignIn)

**`canvasLead`** · `src/frontend/lib/workbenchLead.ts:25-27` · function · ×1 files · ×1 uses

```ts
export function canvasLead(key: string): string
```

**`catalogOffering`** · `src/frontend/lib/models.ts:32-39` · function · ×1 files · ×1 uses

```ts
export function catalogOffering(models: ModelsResponse, gatewayIds: ReadonlySet<string>): ModelsResponse
```

`models` with only the entries whose gateway id is in `gatewayIds`, for a pick list of what a runtime offers.

**`chatFileUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-chatFileUrl)

**`chatFileUrl`** · `src/frontend/lib/client/urls.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function chatFileUrl(chatId: string, filename: string, slug: string | null = null): string
```

**`choiceOnServedHarness`** · `src/frontend/lib/domain/threads.ts:338-345` · function · ×1 files · ×1 uses

```ts
export function choiceOnServedHarness(choice: ModelRef, harnesses: Harness[]): ModelRef | null
```

A stored model choice as Pi serves it: one on the retired Claude harness becomes Pi's `anthropic/<slug>`, any other is unchanged.
Thinking the Pi model does not offer is dropped; null when Pi lists no such model.

**`chooseTexRoot`** · `src/frontend/lib/client/api/latex.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function chooseTexRoot(path: string, root: string): Promise<TexProject>
```

Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project.

**`chooseTexRoot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-chooseTexRoot)

**`cloneFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function cloneFileRoot(url: string): Promise<void>
```

Clone an https or ssh git link into `~/git/<repository>` on the backend host and mount it.

**`cloneFileRoot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-cloneFileRoot)

**`composeUserMessage`** · `src/frontend/lib/chatTurn.ts:41-44` · function · ×1 files · ×1 uses

```ts
export function composeUserMessage(text: string, hiddenContent = ""): string
```

A question as the model reads it; one of nothing but attachments asks for their review.

**`connectionState`** · `src/frontend/lib/client/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/connection.ts`](lib/client/streams/connection.ts.md#interface-connectionState)

**`connectionState`** · `src/frontend/lib/client/streams/connection.ts:94-98` · function · ×1 files · ×1 uses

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

Defined in [`src/frontend/lib/client/api/architecture.ts`](lib/client/api/architecture.ts.md#interface-createArchitectureSource)

**`createBranch`** · `src/frontend/lib/client/api/chat.ts:79-81` · function · ×1 files · ×1 uses

```ts
export async function createBranch(parentFile: string, branchMessageIdx: number): Promise<Schemas["CreatedBranch"]>
```

**`createBranch`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-createBranch)

**`createOCRStream`** · `src/frontend/lib/client/api/system.ts:95-100` · function · ×1 files · ×1 uses

```ts
export function createOCRStream(
  imgBase64: string,
  model?: string
): SSEStreamResult
```

**`createOCRStream`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-createOCRStream)

**`createProject`** · `src/frontend/lib/client/api/projects.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function createProject(name: string): Promise<ProjectData>
```

**`createProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-createProject)

**`createPrompt`** · `src/frontend/lib/client/api/models.ts:50-52` · function · ×1 files · ×1 uses

```ts
export async function createPrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

Store the new prompt `slug`, rejected with 409 when the slug is taken.

**`createPrompt`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-createPrompt)

**`createResource`** · `src/frontend/lib/client/index.ts:25` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-createResource)

**`createResource`** · `src/frontend/lib/client/state/resource.ts:59-200` · function · ×1 files · ×1 uses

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

Defined in [`src/frontend/lib/client/api/schedules.ts`](lib/client/api/schedules.ts.md#interface-createScheduledTask)

**`createShare`** · `src/frontend/lib/client/api/shareLinks.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function createShare(target: ShareTarget): Promise<{ secret: string; access: ShareAccess }>
```

Issue the target's link secret, replacing any previous link. The backend never shows it again.

**`createShare`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-createShare)

**`createTexProjectFile`** · `src/frontend/lib/client/api/latex.ts:41-44` · function · ×1 files · ×1 uses

```ts
export async function createTexProjectFile(folder: string, name: string): Promise<string>
```

Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path.

**`createTexProjectFile`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-createTexProjectFile)

**`createTextDraftStore`** · `src/frontend/lib/draftStore.ts:98-106` · function · ×1 files · ×1 uses

```ts
export function createTextDraftStore(storagePrefix: string): DraftStore<string>
```

**`createWorkbenchDocument`** · `src/frontend/lib/client/api/workbench.ts:22-25` · function · ×1 files · ×1 uses

```ts
export async function createWorkbenchDocument(slug: string, name: string, template?: string): Promise<string>
```

Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path.

- *template* names a LaTeX template set: the document becomes a presentation folder `<stem>/main.tex` with the theme beside it

**`createWorkbenchDocument`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-createWorkbenchDocument)

**`createWorktree`** · `src/frontend/lib/client/api/git.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function createWorktree(root: string, name: string, base: string): Promise<RootFile>
```

Pull `base`, then branch worktree `name` off it, returns the new worktree's path.

**`createWorktree`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](lib/client/api/git.ts.md#interface-createWorktree)

**`createZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:47-49` · function · ×1 files · ×1 uses

```ts
export async function createZettelkastenFolder(folder: string): Promise<void>
```

**`createZettelkastenFolder`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-createZettelkastenFolder)

**`dayAndTime`** · `src/frontend/lib/domain/schedules.ts:92-102` · function · ×1 files · ×4 uses

```ts
export function dayAndTime(iso: string, now: number): string
```

`Today 08:00`, `Tomorrow 08:00`, `Mon 08:00` within six days, else `12 May 08:00`, on this browser's clocks.

**`decidedResource`** · `src/frontend/lib/client/index.ts:29` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadLists.ts`](lib/client/state/threadLists.ts.md#interface-decidedResource)

**`decidedResource`** · `src/frontend/lib/client/state/threadLists.ts:17` · constant · ×1 files · ×1 uses

```ts
export const decidedResource
```

The decisions taken for the owner by the session they were taken in, newest first.

**`declineThreadSecret`** · `src/frontend/lib/client/api/threads.ts:300-303` · function · ×1 files · ×1 uses

```ts
export function declineThreadSecret(threadId: ThreadId, requestId: string): Promise<void>
```

**`declineThreadSecret`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-declineThreadSecret)

**`deleteArchitectureSources`** · `src/frontend/lib/client/api/architecture.ts:44-47` · function · ×1 files · ×1 uses

```ts
export function deleteArchitectureSources(slug: string, paths: string[]): Promise<ArchitectureWorkspace>
```

Deletes the files together, rejected while the remaining files still use what they declare.

**`deleteArchitectureSources`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](lib/client/api/architecture.ts.md#interface-deleteArchitectureSources)

**`deleteProject`** · `src/frontend/lib/client/api/projects.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function deleteProject(name: string): Promise<void>
```

**`deleteProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-deleteProject)

**`deleteProjectCard`** · `src/frontend/lib/client/api/projects.ts:49-52` · function · ×1 files · ×1 uses

```ts
export async function deleteProjectCard(name: string, cardId: string): Promise<void>
```

**`deleteProjectCard`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-deleteProjectCard)

**`deletePrompt`** · `src/frontend/lib/client/api/models.ts:59-61` · function · ×1 files · ×1 uses

```ts
export async function deletePrompt(slug: string): Promise<void>
```

**`deletePrompt`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-deletePrompt)

**`deleteScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function deleteScheduledTask(taskId: string): Promise<void>
```

**`deleteScheduledTask`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](lib/client/api/schedules.ts.md#interface-deleteScheduledTask)

**`deleteWorktreeBranch`** · `src/frontend/lib/client/api/git.ts:27-30` · function · ×1 files · ×1 uses

```ts
export async function deleteWorktreeBranch(root: string, branch: string, force = false): Promise<void>
```

Throws ApiError 409 when the branch is not fully merged and `force` is off.

**`deleteWorktreeBranch`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](lib/client/api/git.ts.md#interface-deleteWorktreeBranch)

**`deleteZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:56-58` · function · ×1 files · ×1 uses

```ts
export async function deleteZettelkastenFolder(folder: string): Promise<void>
```

Delete an empty folder; one that holds anything is refused.

**`deleteZettelkastenFolder`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-deleteZettelkastenFolder)

**`deleteZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function deleteZettelkastenNote(name: string): Promise<void>
```

**`deleteZettelkastenNote`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-deleteZettelkastenNote)

**`deviceHeaders`** · `src/frontend/lib/client/http/deviceId.ts:10-12` · function · ×1 files · ×1 uses

```ts
export function deviceHeaders(): Record<string, string>
```

**`deviceHeaders`** · `src/frontend/lib/client/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/http/deviceId.ts`](lib/client/http/deviceId.ts.md#interface-deviceHeaders)

**`diagramTextMeasure`** · `src/frontend/lib/diagramDrawing.ts:229-234` · function · ×1 files · ×1 uses

```ts
export function diagramTextMeasure(look: DiagramLook): (text: string) => number
```

Gives a text's width at `diagramFontSize`.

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

**`dismissFindings`** · `src/frontend/lib/client/api/findings.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function dismissFindings(repo: string, findings: readonly FindingRef[], reason: string): Promise<void>
```

**`dismissFindings`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-dismissFindings)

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

**`drawnShape`** · `src/frontend/lib/diagramDrawing.ts:161-175` · function · ×1 files · ×1 uses

```ts
export function drawnShape(shape: CanvasShape, look: DiagramLook): DrawnPath[]
```

**`edgeAttachments`** · `src/frontend/lib/domain/edgeRouting.ts:240-273` · function · ×1 files · ×2 uses

```ts
export function edgeAttachments(cards: readonly RouteCard[], edges: ReadonlyArray<Pick<RouteEdge, "id" | "source" | "target">>): Map<string, EdgeAttachment>
```

Unrouted ends for every edge, keyed by edge id: edges sharing a card side get their own point on it. An edge with an
endpoint missing from `cards` is omitted.

**`editTopics`** · `src/frontend/lib/client/api/memory.ts:16-19` · function · ×1 files · ×1 uses

```ts
export async function editTopics(edits: TopicEdit[]): Promise<EditResult[]>
```

Apply `edits` as the user; edits on one topic are all-or-nothing, each reports its result in order.

**`editTopics`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/memory.ts`](lib/client/api/memory.ts.md#interface-editTopics)

**`editZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function editZettelkastenNote(name: string, source: string, replaced: string): Promise<void>
```

Replace a note's whole file, header included; refused when it no longer is `replaced`, the `source` it was read with.

**`editZettelkastenNote`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-editZettelkastenNote)

**`enableScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:19-21` · function · ×1 files · ×2 uses

```ts
export function enableScheduledTask(taskId: string, enabled: boolean): Promise<ScheduledTask>
```

**`enableScheduledTask`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](lib/client/api/schedules.ts.md#interface-enableScheduledTask)

**`endInteraction`** · `src/frontend/lib/perf/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](lib/perf/interactions.ts.md#interface-endInteraction)

**`endInteraction`** · `src/frontend/lib/perf/interactions.ts:160-165` · function · ×1 files · ×1 uses

```ts
export function endInteraction(name: InteractionName): void
```

End a running `name` that waits for no further step: those marked already are still recorded.

**`fetchChatSkills`** · `src/frontend/lib/client/api/chat.ts:25-27` · function · ×1 files · ×1 uses

```ts
export function fetchChatSkills(): Promise<Schemas["ChatSkillEntry"][]>
```

The skills a plain chat calls by opening a message with `$<name>`.

**`fetchChatSkills`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-fetchChatSkills)

**`fetchHosts`** · `src/frontend/lib/client/api/system.ts:121-123` · function · ×1 files · ×1 uses

```ts
export async function fetchHosts(signal?: AbortSignal): Promise<HostChoice[]>
```

The hosts of the network, each asked now whether its gigachad answers.

**`fetchHosts`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-fetchHosts)

**`fetchKernelSpecs`** · `src/frontend/lib/client/api/jupyter.ts:6-8` · function · ×1 files · ×1 uses

```ts
export function fetchKernelSpecs(path: string, signal?: AbortSignal): Promise<KernelSpecs>
```

The kernel environments for the notebook at absolute `path`, and the one it opens with.

**`fetchKernelSpecs`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/jupyter.ts`](lib/client/api/jupyter.ts.md#interface-fetchKernelSpecs)

**`fetchLogins`** · `src/frontend/lib/client/api/logins.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function fetchLogins(kind: string, signal?: AbortSignal): Promise<Login[]>
```

What can be signed in to, of one `kind` such as `provider`.

**`fetchLogins`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-fetchLogins)

**`fetchMachineStatuses`** · `src/frontend/lib/client/api/system.ts:136-138` · function · ×1 files · ×1 uses

```ts
export async function fetchMachineStatuses(): Promise<MachineStatus[]>
```

Asks every machine now; takes seconds when one does not answer.

**`fetchMachineStatuses`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-fetchMachineStatuses)

**`fetchMachines`** · `src/frontend/lib/client/api/system.ts:126-128` · function · ×1 files · ×1 uses

```ts
export async function fetchMachines(): Promise<Machine[]>
```

The machines whose compute agents may use.

**`fetchMachines`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-fetchMachines)

**`fetchModels`** · `src/frontend/lib/client/api/models.ts:5-7` · function · ×1 files · ×1 uses

```ts
export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse>
```

**`fetchModels`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-fetchModels)

**`fetchPiCatalog`** · `src/frontend/lib/client/api/models.ts:24-26` · function · ×1 files · ×2 uses

```ts
export async function fetchPiCatalog(refresh = false): Promise<PiCatalog>
```

**`fetchPiCatalog`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-fetchPiCatalog)

**`fetchPiFiles`** · `src/frontend/lib/client/api/pi.ts:24-27` · function · ×1 files · ×1 uses

```ts
export async function fetchPiFiles(scope: PiFileScope): Promise<string[]>
```

Up to 500 files of `scope`, unranked.

**`fetchPiFiles`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](lib/client/api/pi.ts.md#interface-fetchPiFiles)

**`fetchPiPackages`** · `src/frontend/lib/client/api/pi.ts:41-43` · function · ×1 files · ×1 uses

```ts
export async function fetchPiPackages(signal?: AbortSignal): Promise<PiInstalledPackage[]>
```

**`fetchPiPackages`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](lib/client/api/pi.ts.md#interface-fetchPiPackages)

**`fetchPlotFigure`** · `src/frontend/lib/client/api/chat.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function fetchPlotFigure(assetPath: string): Promise<PlotFigure>
```

The figure of a plot stored as the sandbox file `assetPath`, which never changes.

**`fetchPlotFigure`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-fetchPlotFigure)

**`fetchPromptBlocks`** · `src/frontend/lib/client/api/models.ts:41-43` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptBlocks(): Promise<Record<string, string>>
```

**`fetchPromptBlocks`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-fetchPromptBlocks)

**`fetchPromptList`** · `src/frontend/lib/client/api/models.ts:37-39` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptList(): Promise<PromptMeta[]>
```

**`fetchPromptList`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-fetchPromptList)

**`fetchPromptRaw`** · `src/frontend/lib/client/api/models.ts:45-47` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptRaw(slug: string): Promise<{ slug: string; content: string }>
```

**`fetchPromptRaw`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-fetchPromptRaw)

**`fetchPrompts`** · `src/frontend/lib/client/api/models.ts:32-35` · function · ×1 files · ×1 uses

```ts
export async function fetchPrompts(signal?: AbortSignal): Promise<Record<string, string>>
```

**`fetchPrompts`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-fetchPrompts)

**`fetchRootDiffContent`** · `src/frontend/lib/client/api/git.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function fetchRootDiffContent(root: string, path: string): Promise<{ base_content: string; content: string }>
```

**`fetchRootDiffContent`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](lib/client/api/git.ts.md#interface-fetchRootDiffContent)

**`fetchRootFileDiff`** · `src/frontend/lib/client/api/git.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function fetchRootFileDiff(root: string, path: string): Promise<components["schemas"]["FileDiffResponse"]>
```

Unified patch of one changed file, `supported` is false for binary or oversized files.

**`fetchRootFileDiff`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](lib/client/api/git.ts.md#interface-fetchRootFileDiff)

**`fetchScheduledTasks`** · `src/frontend/lib/client/api/schedules.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function fetchScheduledTasks(signal?: AbortSignal): Promise<ScheduledTask[]>
```

**`fetchScheduledTasks`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](lib/client/api/schedules.ts.md#interface-fetchScheduledTasks)

**`fetchSideQuestions`** · `src/frontend/lib/client/api/threads.ts:260-262` · function · ×1 files · ×1 uses

```ts
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]>
```

The thread's side-question forks, oldest first.

**`fetchSideQuestions`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchSideQuestions)

**`fetchSignIn`** · `src/frontend/lib/client/api/logins.ts:22-24` · function · ×1 files · ×2 uses

```ts
export async function fetchSignIn(flow: string, signal?: AbortSignal): Promise<SignInFlow>
```

The state of a running sign-in; no event announces a change, so ask again.

**`fetchSignIn`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-fetchSignIn)

**`fetchSkills`** · `src/frontend/lib/client/api/threads.ts:198-200` · function · ×1 files · ×1 uses

```ts
export function fetchSkills(): Promise<SkillSummary[]>
```

The user's skill library; it belongs to no thread.

**`fetchSkills`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchSkills)

**`fetchStoreItem`** · `src/frontend/lib/client/api/library.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function fetchStoreItem({ kind, catalogue, entry }: StoreItemIdentity, signal?: AbortSignal): Promise<StoreItemDetail>
```

An item that is not installed is downloaded first, which can take over a minute; ApiError 503 when it takes too long.

**`fetchStoreItem`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-fetchStoreItem)

**`fetchStoreItems`** · `src/frontend/lib/client/api/library.ts:14-18` · function · ×1 files · ×1 uses

```ts
export async function fetchStoreItems(
  request: { kind: StoreItemKind; source?: string; query?: string; cursor?: string }, signal?: AbortSignal,
): Promise<StoreItemPage>
```

`source`: a catalogue's id, `installed` or `own`; absent: everything but the catalogues that only their own search reaches.

**`fetchStoreItems`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-fetchStoreItems)

**`fetchTaskRuns`** · `src/frontend/lib/client/api/schedules.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function fetchTaskRuns(taskId: string, signal?: AbortSignal): Promise<TaskRun[]>
```

The task's last runs, newest first.

**`fetchTaskRuns`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](lib/client/api/schedules.ts.md#interface-fetchTaskRuns)

**`fetchThread`** · `src/frontend/lib/client/api/threads.ts:73-75` · function · ×1 files · ×1 uses

```ts
export function fetchThread(threadId: ThreadId): Promise<ThreadSummary>
```

**`fetchThread`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThread)

**`fetchThreadConfiguration`** · `src/frontend/lib/client/api/threads.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function fetchThreadConfiguration(threadId: ThreadId): Promise<ThreadConfiguration>
```

What the thread runs on now; rejects with ApiError 404 or 400 once its agent was deleted or became invalid.

**`fetchThreadConfiguration`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThreadConfiguration)

**`fetchThreadContextBreakdown`** · `src/frontend/lib/client/api/threads.ts:244-246` · function · ×1 files · ×1 uses

```ts
export function fetchThreadContextBreakdown(threadId: ThreadId, signal?: AbortSignal): Promise<ContextBreakdown>
```

Where the thread's context tokens go; rejects with ApiError 409 when the harness cannot tell.

**`fetchThreadContextBreakdown`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThreadContextBreakdown)

**`fetchThreadPlot`** · `src/frontend/lib/client/api/threads.ts:322-325` · function · ×1 files · ×1 uses

```ts
export function fetchThreadPlot(threadId: ThreadId, callId: string): Promise<PlotFigure>
```

The figure of a plot the thread's agent showed, by the id of its part.

**`fetchThreadPlot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchThreadPlot)

**`fetchToolOutput`** · `src/frontend/lib/client/api/threads.ts:99-102` · function · ×1 files · ×1 uses

```ts
export async function fetchToolOutput(threadId: ThreadId, callId: string): Promise<string>
```

The whole text of a tool output that the items carry shortened.

**`fetchToolOutput`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchToolOutput)

**`fetchUsageReport`** · `src/frontend/lib/client/api/threads.ts:265-272` · function · ×1 files · ×1 uses

```ts
export async function fetchUsageReport(
  range: UsageTimeRange,
  granularity: UsageGranularity,
  { refresh = false, signal }: { refresh?: boolean, signal?: AbortSignal } = {},
): Promise<UsageReport>
```

The usage dashboard's report; `refresh` counts sessions that changed since the last refresh too.

**`fetchUsageReport`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-fetchUsageReport)

**`fetchVaultAccess`** · `src/frontend/lib/client/api/vaultAccess.ts:7-9` · function · ×1 files · ×2 uses

```ts
export function fetchVaultAccess(): Promise<VaultAccessEntry[]>
```

**`fetchVaultAccess`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/vaultAccess.ts`](lib/client/api/vaultAccess.ts.md#interface-fetchVaultAccess)

**`fetchWorkbenchChats`** · `src/frontend/lib/client/api/workbench.ts:90-93` · function · ×1 files · ×1 uses

```ts
export async function fetchWorkbenchChats(path: string): Promise<{ link: WorkbenchChatLink; threads: ThreadSummary[] }>
```

The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order.

**`fetchWorkbenchChats`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-fetchWorkbenchChats)

**`fileRootPaths`** · `src/frontend/lib/client/api/fileroots.ts:26-29` · function · ×1 files · ×1 uses

```ts
export async function fileRootPaths(): Promise<string[]>
```

The absolute paths of the mounts that exist, without listing their files.

**`fileRootPaths`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-fileRootPaths)

**`fileRootTree`** · `src/frontend/lib/client/api/fileroots.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function fileRootTree({ worktrees = [], expanded = [], whole = [] }: ShownFolders = {}, signal?: AbortSignal): Promise<RootTree>
```

Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead.

**`fileRootTree`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-fileRootTree)

**`fileViewerRawETag`** · `src/frontend/lib/client/api/fileroots.ts:87-91` · function · ×1 files · ×1 uses

```ts
export async function fileViewerRawETag(path: string): Promise<string | null>
```

The ETag of the file's raw bytes, asked for with only the first of them; null when the answer names none.

**`fileViewerRawETag`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-fileViewerRawETag)

**`findAreas`** · `src/frontend/lib/findInPage.ts:72-76` · function · ×1 files · ×4 uses

```ts
export function findAreas(): Element[]
```

The areas searched on their own: the innermost open modal alone, else the body as the main area, then the marked ones.

**`findInPage`** · `src/frontend/lib/findInPage.ts:148-226` · function · ×1 files · ×4 uses

```ts
export function findInPage(query: string, area: Element = findAreas()[0]): Hit[]
```

The places of `query` in `area`, without the areas inside it, in document order. A hit may span inline markup, never two
blocks. Of more than `MAX_HITS` those around the text on screen.

**`findSlideEnd`** · `src/frontend/lib/client/api/latex.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function findSlideEnd(root: string, page: number): Promise<SynctexSource>
```

The source line where a new slide after the one on 1-based *page* goes. Rejects with ApiError 404 when there is none, 403 for a file outside the file roots.

**`findSlideEnd`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-findSlideEnd)

**`findSynctexView`** · `src/frontend/lib/client/api/latex.ts:26-28` · function · ×1 files · ×1 uses

```ts
export function findSynctexView(root: string, file: string, line: number): Promise<SynctexView>
```

The spot of 1-based *line* of *file* in the PDF built from *root*. Rejects with ApiError 404 when there is none, 403 for a file outside the file roots, 503 without `synctex`.

**`findSynctexView`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-findSynctexView)

**`firstHitInView`** · `src/frontend/lib/findInPage.ts:277-279` · function · ×1 files · ×3 uses

```ts
export function firstHitInView(hits: readonly Hit[], clearTop = 0): number
```

The first hit in view, else the first in a collapsed card there, else 0. `clearTop` as in `isInView`.

**`fittingHeight`** · `src/frontend/lib/diagramDrawing.ts:239-243` · function · ×1 files · ×1 uses

```ts
export function fittingHeight(shape: CanvasShape, look: DiagramLook, measure: (text: string) => number): number
```

The height `shape` needs to hold its text.

**`forgetProjectDocuments`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-forgetProjectDocuments)

**`forgetProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:163-166` · function · ×1 files · ×2 uses

```ts
export function forgetProjectDocuments(slug: string): void
```

Empty project `slug`'s documents and read all documents again, once the project was deleted or renamed away.

**`formatKnown`** · `src/frontend/lib/domain/factory.ts:207-209` · function · ×1 files · ×1 uses

```ts
export function formatKnown(value: MaybeKnown, format: (known: number) => string): string
```

**`frameHeight`** · `src/frontend/lib/domain/canvasBounds.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function frameHeight(frame: CanvasFrame): number
```

Image frames store no height: their bounds assume the fallback aspect

**`getApiBase`** · `src/frontend/lib/client/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/setup.ts`](lib/client/setup.ts.md#interface-getApiBase)

**`getApiBase`** · `src/frontend/lib/client/setup.ts:41-43` · function · ×1 files · ×1 uses

```ts
export function getApiBase(): string
```

**`getFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:41-43` · function · ×1 files · ×1 uses

```ts
export function getFactoryPreview(id: string): Promise<FactoryPreview | null>
```

The task's preview, null when none was started.

**`getFactoryPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](lib/client/api/factory.ts.md#interface-getFactoryPreview)

**`getFactoryTaskDiff`** · `src/frontend/lib/client/api/factory.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function getFactoryTaskDiff(id: string, since: DiffStart): Promise<BranchChanges>
```

The task's code changes against its target branch or the commit it started on.

**`getFactoryTaskDiff`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](lib/client/api/factory.ts.md#interface-getFactoryTaskDiff)

**`hasFileMoved`** · `src/frontend/lib/workbenchLead.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function hasFileMoved(chat: OpenedWorkbenchChat): boolean
```

Whether the file moved away from the shown thread since it was last told the file's path.

**`heldFactoryAnswers`** · `src/frontend/lib/client/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](lib/client/state/factoryReads.ts.md#interface-heldFactoryAnswers)

**`heldFactoryAnswers`** · `src/frontend/lib/client/state/factoryReads.ts:179-182` · function · ×1 files · ×1 uses

```ts
export function heldFactoryAnswers<A extends FactoryReadAction>(action: A): FactoryReadAnswers[A][]
```

The held answers of `action`, whatever their params, the last read first: an entry in several is the newest there.

**`historiesResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-historiesResource)

**`historiesResource`** · `src/frontend/lib/client/state/resources.ts:144-147` · constant · ×1 files · ×2 uses

```ts
export const historiesResource
```

Every chat history file and the branch metadata of each, read together.

**`historyChanges`** · `src/frontend/lib/domain/canvasDocument.ts:365-372` · function · ×1 files · ×2 uses

```ts
export function historyChanges(before: CanvasDocument, after: CanvasDocument): CanvasHistoryChange[]
```

**`holdsUnmergedWork`** · `src/frontend/lib/client/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](lib/client/state/threadWorkspace.ts.md#interface-holdsUnmergedWork)

**`holdsUnmergedWork`** · `src/frontend/lib/client/state/threadWorkspace.ts:100-110` · function · ×1 files · ×1 uses

```ts
export async function holdsUnmergedWork(threadId: string): Promise<boolean>
```

Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer counts, false without one.

**`holdsUserMessage`** · `src/frontend/lib/workbenchLead.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function holdsUserMessage(items: ThreadItem[]): boolean
```

**`inGamut`** · `src/frontend/lib/theme/customTheme.ts:123-127` · function · ×1 files · ×1 uses

```ts
export function inGamut(lightness: number, chroma: number, hue: number): Oklch
```

The color with the most chroma up to `chroma` that sRGB can show.

**`inkAndNotesInView`** · `src/frontend/lib/domain/canvasBounds.ts:26-37` · function · ×1 files · ×1 uses

```ts
export function inkAndNotesInView({ strokes, texts }: CanvasDocument, view: Bounds): Pick<CanvasDocument, "strokes" | "texts">
```

The strokes and text notes of `document` that `view` shows any part of.

**`installConnectorAt`** · `src/frontend/lib/client/api/library.ts:31-33` · function · ×1 files · ×1 uses

```ts
export async function installConnectorAt(url: string, name?: string): Promise<StoreItemDetail>
```

Install the MCP server that answers at `url`.

**`installConnectorAt`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-installConnectorAt)

**`installStoreItem`** · `src/frontend/lib/client/api/library.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function installStoreItem({ kind, catalogue, entry }: StoreItemIdentity): Promise<StoreItemDetail>
```

Install the item, or update it to its present version; as slow as `fetchStoreItem`.

**`installStoreItem`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-installStoreItem)

**`isBackendReachable`** · `src/frontend/lib/client/api/system.ts:72-81` · function · ×1 files · ×1 uses

```ts
export async function isBackendReachable(): Promise<boolean>
```

Whether the backend and its database answer requests right now; never rejects.

**`isBackendReachable`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-isBackendReachable)

**`isBrowserTool`** · `src/frontend/lib/domain/threads.ts:153` · constant · ×1 files · ×3 uses

```ts
export const isBrowserTool
```

**`isClearOfCards`** · `src/frontend/lib/domain/edgeRouting.ts:145-154` · function · ×1 files · ×1 uses

```ts
export function isClearOfCards(route: readonly Point[], cards: readonly Rect[]): boolean
```

Whether no segment of a right-angled route runs through a card.

**`isFolded`** · `src/frontend/lib/findInPage.ts:53` · constant · ×1 files · ×12 uses

```ts
export const isFolded
```

**`isHtmlPath`** · `src/frontend/lib/domain/fileContent.ts:10-12` · function · ×1 files · ×1 uses

```ts
export function isHtmlPath(path: string): boolean
```

**`isInView`** · `src/frontend/lib/findInPage.ts:268-274` · function · ×1 files · ×2 uses

```ts
export function isInView(hit: Hit, clearTop = 0): boolean
```

Whether the reader sees the middle of `hit`. What lies above `clearTop` in the window is covered.

**`isLeadOwed`** · `src/frontend/lib/workbenchLead.ts:54-56` · function · ×1 files · ×1 uses

```ts
export function isLeadOwed(chat: OpenedWorkbenchChat, hasUserMessage: boolean): boolean
```

Whether the shown thread still has to be told its file: it holds no user message, or the file moved away from it.

**`isModelSetByPlace`** · `src/frontend/lib/domain/threads.ts:111-113` · function · ×1 files · ×1 uses

```ts
export function isModelSetByPlace({ modelPlace }: ThreadDefaults): boolean
```

Whether the model is set by a place the user's most recently used model does not override: project, agent or thread.

**`isPathOfProject`** · `src/frontend/lib/domain/workbench.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function isPathOfProject(path: string, slug: string): boolean
```

Whether renaming the project `slug` moves the file at `path`: a stored, architecture or workbench file of it.

**`isPreview`** · `src/frontend/lib/paths.ts:27` · constant · ×1 files · ×1 uses

```ts
export const isPreview
```

Only a factory preview is served under a base path.

**`isSameConversation`** · `src/frontend/lib/chatTurn.ts:230-232` · function · ×1 files · ×3 uses

```ts
export function isSameConversation(left: Message[], right: Message[]): boolean
```

Compares role, content, failure, attachments and the number of tool calls.

**`isSeeThrough`** · `src/frontend/lib/domain/diagramGeometry.ts:119` · constant · ×1 files · ×1 uses

```ts
export const isSeeThrough
```

Whether what lies under the shape shows through it and can be pressed there.

**`isShown`** · `src/frontend/lib/findInPage.ts:109-111` · function · ×1 files · ×1 uses

```ts
export function isShown(element: Element): boolean
```

**`isShownState`** · `src/frontend/lib/domain/factory.ts:87` · constant · ×1 files · ×1 uses

```ts
export const isShownState
```

**`isTheirCopyKept`** · `src/frontend/lib/chatTurn.ts:217-221` · function · ×1 files · ×1 uses

```ts
export function isTheirCopyKept(theirs: Message, base: Message, mine: Message): boolean
```

Whether another device's copy `theirs` of the message `base` goes before this client's copy `mine`: this user changed
nothing. The re-read text of a live reference is no change by the user, yet stays when they changed nothing else either.

**`isThreadSocketOpen`** · `src/frontend/lib/client/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadSocket.ts`](lib/client/streams/threadSocket.ts.md#interface-isThreadSocketOpen)

**`isThreadSocketOpen`** · `src/frontend/lib/client/streams/threadSocket.ts:190-192` · function · ×1 files · ×1 uses

```ts
export function isThreadSocketOpen(): boolean
```

Whether changes are heard now: one made while the socket is not open is announced to nobody here.

**`isUnchanged`** · `src/frontend/lib/chatTurn.ts:204-206` · function · ×1 files · ×1 uses

```ts
export function isUnchanged(left: Message, right: Message): boolean
```

Compares role, content, failure, attachments and the number of tool calls.

**`jsonEqual`** · `src/frontend/lib/domain/canvasDocument.ts:316-326` · function · ×1 files · ×7 uses

```ts
export function jsonEqual(a: unknown, b: unknown): boolean
```

Whether two values are the same JSON. Key order does not count: the server returns stored entities with reordered keys.

**`keepLocalFile`** · `src/frontend/lib/client/api/uploads.ts:39-48` · function · ×1 files · ×1 uses

```ts
export function keepLocalFile(url: string, file: File): void
```

Show and read the attachment at `url` from `file` from now on.

**`keepLocalFile`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-keepLocalFile)

**`keepThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:71-73` · function · ×1 files · ×1 uses

```ts
export function keepThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Count the running preview as used, so the backend does not stop it as idle; starts nothing.

**`keepThreadPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-keepThreadPreview)

**`keyPairs`** · `src/frontend/lib/domain/pairs.ts:32-45` · function · ×1 files · ×2 uses

```ts
export function keyPairs(pairs: readonly Pair[], previous?: PairKeys): PairKeys
```

A key per pair that survives the delete of an earlier pair and the replacement of one of its two messages.

**`labelGap`** · `src/frontend/lib/diagramDrawing.ts:185-189` · function · ×1 files · ×1 uses

```ts
export function labelGap(label: string, { x, y }: Point, look: DiagramLook, measure: (text: string) => number): Rect
```

The gap a connection's line leaves for its label.

**`landThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:50-52` · function · ×1 files · ×1 uses

```ts
export function landThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Land the thread's workspace on its target branch.

**`landThreadWorkspace`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-landThreadWorkspace)

**`latexPreviewUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-latexPreviewUrl)

**`latexPreviewUrl`** · `src/frontend/lib/client/urls.ts:59-61` · function · ×1 files · ×1 uses

```ts
export function latexPreviewUrl(theme: string, id: string, version: number): string
```

The preview image of slide primitive `id` (`<group>/<name>`) of template set `theme`; `version` changes whenever it is re-rendered.

**`linearToSrgb`** · `src/frontend/lib/theme/customTheme.ts:107` · constant · ×1 files · ×1 uses

```ts
export const linearToSrgb
```

The sRGB channel, 0 to 1, of a linear one.

**`listenForReaderScroll`** · `src/frontend/lib/readerScroll.ts:7-12` · function · ×1 files · ×1 uses

```ts
export function listenForReaderScroll(scroller: Element, listener: () => void): () => void
```

Call `listener` before each `scrollForReader` of `scroller`, in place of a former listener. Returns the release.

**`listenToTwoFingerGesture`** · `src/frontend/lib/twoFingerGesture.ts:19-78` · function · ×1 files · ×1 uses

```ts
export function listenToTwoFingerGesture<S>(el: HTMLElement, { ignoreTarget, begin, update }: TwoFingerGesture<S>): () => void
```

Follows two fingers that land on the element. Returns what ends it.

**`listenToWheelGestures`** · `src/frontend/lib/wheelGestures.ts:46-79` · function · ×1 files · ×1 uses

```ts
export function listenToWheelGestures(box: Element & GlobalEventHandlers, { isZoomOnly = false, ignoreTarget, onPan, onZoom }: WheelGestures): () => void
```

Pans with a trackpad's two fingers, zooms at the pointer with its pinch, ctrl+wheel or a mouse wheel. Returns what ends it.

**`loadBackendConfigAtStart`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-loadBackendConfigAtStart)

**`loadBackendConfigAtStart`** · `src/frontend/lib/client/state/resources.ts:37-43` · function · ×1 files · ×1 uses

```ts
export function loadBackendConfigAtStart(): () => void
```

Load the config for a page without a `SettingsProvider`, again until it is read; a refused login (401, 403) is not
repeated. Returns the stop.

**`loadCanvasSnapshot`** · `src/frontend/lib/client/api/canvases.ts:41-46` · function · ×1 files · ×1 uses

```ts
export async function loadCanvasSnapshot(endpoint: CanvasEndpoint): Promise<CanvasSnapshot>
```

The canvas and its `revision`, from which the change stream can go on without a gap.

**`loadCanvasSnapshot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](lib/client/api/canvases.ts.md#interface-loadCanvasSnapshot)

**`loadLatexTemplates`** · `src/frontend/lib/client/api/latex.ts:53-55` · function · ×1 files · ×1 uses

```ts
export function loadLatexTemplates(root: string): Promise<LatexTemplates>
```

The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation.

**`loadLatexTemplates`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-loadLatexTemplates)

**`loadPluginPage`** · `src/frontend/lib/client/api/plugins.ts:13-15` · function · ×1 files · ×1 uses

```ts
export function loadPluginPage(slug: string, name: string, signal?: AbortSignal): Promise<PluginPage>
```

**`loadPluginPage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/plugins.ts`](lib/client/api/plugins.ts.md#interface-loadPluginPage)

**`loadProject`** · `src/frontend/lib/client/api/projects.ts:19-21` · function · ×1 files · ×1 uses

```ts
export async function loadProject(name: string): Promise<ProjectData>
```

**`loadProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-loadProject)

**`loadRouter`** · `src/frontend/lib/domain/edgeRouting.ts:70-73` · function · ×1 files · ×1 uses

```ts
export function loadRouter(): Promise<boolean>
```

Starts the settled router ahead of its first request; resolves false if it cannot route.

**`loadUserSettings`** · `src/frontend/lib/settings/userSettings.ts:137-161` · function · ×1 files · ×1 uses

```ts
export function loadUserSettings(): Promise<void>
```

Reads the user's settings from the server and follows their changes from then on; a change made meanwhile stays.

**`loadUserSettingsAtStart`** · `src/frontend/lib/settings/userSettings.ts:164-168` · function · ×1 files · ×1 uses

```ts
export function loadUserSettingsAtStart()
```

Loads the settings on the first call of an app start; a failed load leaves the cached ones.

**`loadWithRetries`** · `src/frontend/lib/client/index.ts:25` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-loadWithRetries)

**`loadWithRetries`** · `src/frontend/lib/client/state/resource.ts:269-283` · function · ×1 files · ×1 uses

```ts
export async function loadWithRetries<T>(
  load: (signal: AbortSignal) => Promise<T>,
  signal: AbortSignal,
  isRetryDue: (cause: unknown, failureCount: number) => boolean,
): Promise<T>
```

Run the time-limited `load` until it succeeds, again after each failure for which `isRetryDue`. Rejects once `signal` aborts.

**`localFile`** · `src/frontend/lib/client/api/uploads.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function localFile(url: string): File | undefined
```

The file this page uploaded as the attachment at `url`, undefined once it is no longer kept.

**`localFile`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-localFile)

**`luminanceOfLinear`** · `src/frontend/lib/theme/customTheme.ts:110` · constant · ×1 files · ×1 uses

```ts
export const luminanceOfLinear
```

Relative luminance as WCAG defines it, of linear channels from 0 to 1.

**`mergeBranch`** · `src/frontend/lib/client/api/chat.ts:83-85` · function · ×1 files · ×1 uses

```ts
export async function mergeBranch(childFile: string): Promise<void>
```

**`mergeBranch`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-mergeBranch)

**`moveDocument`** · `src/frontend/lib/client/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](lib/client/state/documentChanges.ts.md#interface-moveDocument)

**`moveDocument`** · `src/frontend/lib/client/state/documentChanges.ts:28-32` · function · ×1 files · ×1 uses

```ts
export async function moveDocument(path: string, fromScope: string, toScope: string): Promise<void>
```

Move `path` from project `fromScope` into project `toScope`, "" being the loose notes.

**`moveDocumentToFolder`** · `src/frontend/lib/client/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/documentChanges.ts`](lib/client/state/documentChanges.ts.md#interface-moveDocumentToFolder)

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

Defined in [`src/frontend/lib/client/api/chat.ts`](lib/client/api/chat.ts.md#interface-moveHistoryItem)

**`moveProjectCard`** · `src/frontend/lib/client/api/projects.ts:44-47` · function · ×1 files · ×1 uses

```ts
export async function moveProjectCard(name: string, cardId: string, state: string): Promise<KanbanCard>
```

**`moveProjectCard`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-moveProjectCard)

**`moveZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function moveZettelkastenNote(name: string, folder: string): Promise<void>
```

Move a note into `folder`, "" for unsorted.

**`moveZettelkastenNote`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-moveZettelkastenNote)

**`neighbourArea`** · `src/frontend/lib/findInPage.ts:92-102` · function · ×1 files · ×1 uses

```ts
export function neighbourArea(from: Element, direction: Direction, areas: readonly Element[]): Element | undefined
```

The nearest area in a direction, by the middles. Each area lies in one direction only, that of its longer way.

**`neovimSessionUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-neovimSessionUrl)

**`neovimSessionUrl`** · `src/frontend/lib/client/urls.ts:81-83` · function · ×1 files · ×1 uses

```ts
export function neovimSessionUrl(): string
```

**`newScheduleDraft`** · `src/frontend/lib/domain/schedules.ts:49-53` · function · ×1 files · ×1 uses

```ts
export function newScheduleDraft(now: number): ScheduleDraft
```

**`objectUrlOf`** · `src/frontend/lib/client/api/uploads.ts:22-28` · function · ×1 files · ×1 uses

```ts
export function objectUrlOf(file: File): string
```

The `blob:` URL of `file`, the same one until `releaseObjectUrl`.

**`objectUrlOf`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-objectUrlOf)

**`observeSessionThreads`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-observeSessionThreads)

**`observeSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:221-233` · function · ×1 files · ×1 uses

```ts
export function observeSessionThreads(listener: (threads: ThreadSummary[]) => void): () => void
```

Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the stop.

**`oklabToLinear`** · `src/frontend/lib/theme/customTheme.ts:95-104` · function · ×1 files · ×1 uses

```ts
export function oklabToLinear([lightness, a, b]: Channels): Channels
```

Linear sRGB, outside 0 to 1 when the screen cannot show the color.

**`omitKey`** · `src/frontend/lib/domain/canvasDocument.ts:245-247` · function · ×1 files · ×1 uses

```ts
export function omitKey<T extends object>(value: T, key: string): T
```

Copy of `value` without `key`; the type stays that of `value`.

**`onFileChange`** · `src/frontend/lib/client/index.ts:23` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](lib/client/state/fileEvents.ts.md#interface-onFileChange)

**`onFileChange`** · `src/frontend/lib/client/state/fileEvents.ts:41-54` · function · ×1 files · ×1 uses

```ts
export function onFileChange(match: string | ((path: string) => boolean), listener: (path: string) => void): () => void
```

Call `listener` with every accepted path whose content changed, on any device or on disk. Returns the unsubscribe.

**`onFileClosed`** · `src/frontend/lib/client/index.ts:23` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/fileEvents.ts`](lib/client/state/fileEvents.ts.md#interface-onFileClosed)

**`onFileClosed`** · `src/frontend/lib/client/state/fileEvents.ts:79-82` · function · ×1 files · ×1 uses

```ts
export function onFileClosed(listener: (path: string) => void): () => void
```

Call `listener` with every file that no tab holds any more; one only hidden in its tab is not closed. Returns the unsubscribe.

**`onForeground`** · `src/frontend/lib/client/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/setup.ts`](lib/client/setup.ts.md#interface-onForeground)

**`onForeground`** · `src/frontend/lib/client/setup.ts:70-72` · function · ×1 files · ×1 uses

```ts
export function onForeground(listener: () => void): () => void
```

`listener` on every return to the foreground; a no-op stop when the platform reports none.

**`onOnline`** · `src/frontend/lib/client/index.ts:3` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/setup.ts`](lib/client/setup.ts.md#interface-onOnline)

**`onOnline`** · `src/frontend/lib/client/setup.ts:60-62` · function · ×1 files · ×2 uses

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

Defined in [`src/frontend/lib/client/api/git.ts`](lib/client/api/git.ts.md#interface-openDefaultWorktree)

**`openPdfAnnotations`** · `src/frontend/lib/client/api/canvases.ts:7-10` · function · ×1 files · ×1 uses

```ts
export async function openPdfAnnotations(path: string): Promise<string>
```

Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use.

**`openPdfAnnotations`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/canvases.ts`](lib/client/api/canvases.ts.md#interface-openPdfAnnotations)

**`openThreadBrowser`** · `src/frontend/lib/client/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/threadBrowser.ts`](lib/client/streams/threadBrowser.ts.md#interface-openThreadBrowser)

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

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-openWorkbenchChat)

**`orchestratorText`** · `src/frontend/lib/factory-answers/detail-text.ts:52-58` · function · ×1 files · ×1 uses

```ts
export function orchestratorText({ contracts, tasks, questions }: Pick<OrchestratorView, "contracts" | "tasks" | "questions">): string
```

The contracts an orchestrator wrote, the tasks it wrote and the questions it was asked with its answers.

**`orthogonalRoute`** · `src/frontend/lib/domain/edgeRouting.ts:324-344` · function · ×1 files · ×1 uses

```ts
export function orthogonalRoute(from: AttachPoint, to: AttachPoint, bend: number)
```

The unrouted elbow between two attach points: a Z between facing sides, whose middle lane `bend` shifts, else an L.
`axis` is the way that lane slides, null for a route without one.

**`overruleDecided`** · `src/frontend/lib/client/api/decisions.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function overruleDecided(overrule: OverruleRequest): Promise<DecidedEntry>
```

Overrule a decision and tell its decider. Rejects with ApiError 409 once overruled.

**`overruleDecided`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/decisions.ts`](lib/client/api/decisions.ts.md#interface-overruleDecided)

**`parentId`** · `src/frontend/lib/repo-map/nodes.ts:13-18` · function · ×1 files · ×1 uses

```ts
export function parentId(id: string): string | null
```

The id of the directory directly holding `id` (a node id or a path); null for the root.

**`parseFactoryAnswer`** · `src/frontend/lib/domain/factoryAnswers.ts:161-166` · function · ×1 files · ×1 uses

```ts
export function parseFactoryAnswer<A extends FactoryAnswerAction>(action: A, value: unknown, waveListParts: readonly WavesListPart[] = WAVES_LIST_FULL_PARTS): ParsedAnswer<FactoryAnswers[A]>
```

Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a `waves.list` call named.

**`parsePatchFiles`** · `src/frontend/lib/diff.ts:24-62` · function · ×1 files · ×1 uses

```ts
export function parsePatchFiles(patch: string): PatchFile[]
```

The files of a unified patch. Lines outside hunks are dropped, `\ No newline at end of file` becomes a `note`.

**`pastePiVideo`** · `src/frontend/lib/client/api/pi.ts:33-36` · function · ×1 files · ×1 uses

```ts
export async function pastePiVideo(video: File, scope: PiFileScope): Promise<string>
```

Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to the path that follows `@`.
Absolute, as the session may work in a worktree of that folder; relative where a space would end the mention early.

**`pastePiVideo`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](lib/client/api/pi.ts.md#interface-pastePiVideo)

**`pdfFileNameOf`** · `src/frontend/lib/domain/latex.ts:48-50` · function · ×1 files · ×1 uses

```ts
export function pdfFileNameOf(root: string): string
```

The file name the PDF of the LaTeX `root` is saved under: the root's name with `.pdf` for `.tex`.

**`phoneStartScript`** · `src/frontend/lib/settings/phoneStart.ts:14-17` · function · ×1 files · ×1 uses

```ts
export function phoneStartScript(basePath: string, phoneStart: string): string
```

The inline script; `basePath` is the one the app is served at, `phoneStart` the phone UI's first page under it.

**`pickPreviewModel`** · `src/frontend/lib/client/api/system.ts:61-63` · function · ×1 files · ×1 uses

```ts
export async function pickPreviewModel(model: string): Promise<PreviewModels>
```

Let this preview run `model`, a stored selector. Only for a pick in a model menu.

**`pickPreviewModel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-pickPreviewModel)

**`planStageText`** · `src/frontend/lib/factory-answers/detail-text.ts:61-65` · function · ×1 files · ×1 uses

```ts
export function planStageText({ stage, landed, landingFailure }: Pick<PlanStageFields, "stage" | "landed" | "landingFailure">): string
```

The plan's stage in one line.

**`pluginsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-pluginsResource)

**`pluginsResource`** · `src/frontend/lib/client/state/resources.ts:63` · constant · ×1 files · ×2 uses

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

Defined in [`src/frontend/lib/client/api/factory.ts`](lib/client/api/factory.ts.md#interface-postTaskQuestion)

**`previewModelsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-previewModelsResource)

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

Defined in [`src/frontend/lib/client/api/latex.ts`](lib/client/api/latex.ts.md#interface-promoteToTexProject)

**`providerUsageResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-providerUsageResource)

**`providerUsageResource`** · `src/frontend/lib/client/state/resources.ts:83` · constant · ×1 files · ×2 uses

```ts
export const providerUsageResource: Resource<ProviderUsageState>
```

**`putThreadModel`** · `src/frontend/lib/client/api/threads.ts:168-170` · function · ×1 files · ×1 uses

```ts
export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void>
```

**`putThreadModel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-putThreadModel)

**`readArchitecture`** · `src/frontend/lib/client/api/architecture.ts:14-16` · function · ×1 files · ×1 uses

```ts
export function readArchitecture(slug: string): Promise<ArchitectureWorkspace>
```

The whole model: every view, with saved positions applied; empty for a project without an architecture.

**`readArchitecture`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](lib/client/api/architecture.ts.md#interface-readArchitecture)

**`readFileRootRendered`** · `src/frontend/lib/client/api/fileroots.ts:64-67` · function · ×1 files · ×1 uses

```ts
export async function readFileRootRendered(path: string): Promise<string>
```

**`readFileRootRendered`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-readFileRootRendered)

**`readFindingDetails`** · `src/frontend/lib/client/api/findings.ts:28-32` · function · ×1 files · ×1 uses

```ts
export async function readFindingDetails(repo: string, findings: readonly FindingRef[]): Promise<FindingDetails[]>
```

The details of `findings` in the order asked.

**`readFindingDetails`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-readFindingDetails)

**`readFindingsPanel`** · `src/frontend/lib/client/api/findings.ts:18-25` · function · ×1 files · ×1 uses

```ts
export async function readFindingsPanel(
  repo: string,
  request: { sessions?: readonly string[]; exploration?: string; open?: readonly PanelSection[] },
): Promise<FindingsPanel>
```

With `sessions` narrowed to the findings these agent sessions saw; `open` names the collapsed sections to fill.

**`readFindingsPanel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-readFindingsPanel)

**`readHostHandoff`** · `src/frontend/lib/hostHandoff.ts:16-20` · function · ×1 files · ×1 uses

```ts
export function readHostHandoff(): HostHandoff | null
```

**`readRepoMapGraph`** · `src/frontend/lib/client/api/repoMap.ts:22-23` · constant · ×1 files · ×1 uses

```ts
export const readRepoMapGraph
```

**`readRepoMapGraph`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/repoMap.ts`](lib/client/api/repoMap.ts.md#interface-readRepoMapGraph)

**`readRepoMapPage`** · `src/frontend/lib/client/api/repoMap.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function readRepoMapPage(repository: string, nodeId: string): Promise<NodePage>
```

**`readRepoMapPage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/repoMap.ts`](lib/client/api/repoMap.ts.md#interface-readRepoMapPage)

**`readRepoMapSearchIndex`** · `src/frontend/lib/client/api/repoMap.ts:29-31` · function · ×1 files · ×1 uses

```ts
export async function readRepoMapSearchIndex(repository: string): Promise<SearchIndex>
```

**`readRepoMapSearchIndex`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/repoMap.ts`](lib/client/api/repoMap.ts.md#interface-readRepoMapSearchIndex)

**`readSessionTranscript`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-readSessionTranscript)

**`readSessionTranscript`** · `src/frontend/lib/client/state/sessionRows.ts:308-318` · function · ×1 files · ×1 uses

```ts
export async function readSessionTranscript(row: SessionRow, signal?: AbortSignal): Promise<Transcript>
```

The newest page of `row`'s thread, or all that is loaded while it is held live. An imported thread's history leads it once the page reaches the thread's start.

**`readSeverity`** · `src/frontend/lib/domain/severities.ts:16-18` · function · ×1 files · ×1 uses

```ts
export function readSeverity(name: unknown): Severity | null
```

The severity a name stands for, a former one included; null for a name that is none.

**`readShareAccess`** · `src/frontend/lib/client/api/shareLinks.ts:21-24` · function · ×1 files · ×1 uses

```ts
export async function readShareAccess(target: ShareTarget): Promise<ShareAccess | null>
```

What the target's live link allows, null without one.

**`readShareAccess`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-readShareAccess)

**`readSharedResource`** · `src/frontend/lib/client/api/shareLinks.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function readSharedResource(secret: string): Promise<SharedResource>
```

**`readSharedResource`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-readSharedResource)

**`readTopic`** · `src/frontend/lib/client/api/memory.ts:11-13` · function · ×1 files · ×1 uses

```ts
export async function readTopic(path: string): Promise<Topic>
```

A topic with its facts.

**`readTopic`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/memory.ts`](lib/client/api/memory.ts.md#interface-readTopic)

**`readWorkspaceBeforeRemoval`** · `src/frontend/lib/client/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](lib/client/state/threadWorkspace.ts.md#interface-readWorkspaceBeforeRemoval)

**`readWorkspaceBeforeRemoval`** · `src/frontend/lib/client/state/threadWorkspace.ts:113-116` · function · ×1 files · ×1 uses

```ts
export async function readWorkspaceBeforeRemoval(threadId: string): Promise<ThreadWorkspace | null>
```

The thread's workspace, read anew within the same limit; null without one and after a failed or slow read.

**`reasoningLevelsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-reasoningLevelsResource)

**`reasoningLevelsResource`** · `src/frontend/lib/client/state/resources.ts:60` · constant · ×1 files · ×1 uses

```ts
export const reasoningLevelsResource
```

Reasoning levels a model accepts, `[]` when it cannot reason.

**`reframeCamera`** · `src/frontend/lib/domain/viewport.ts:70-74` · function · ×1 files · ×1 uses

```ts
export function reframeCamera(offset: Point, scale: number, previous: ViewportSize, next: ViewportSize, factor = 1): { offset: Point, scale: number }
```

Carries a view across a frame resize and a host zoom `factor`, keeping the world point at the frame's center centered.

**`refreshDocumentLists`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-refreshDocumentLists)

**`refreshDocumentLists`** · `src/frontend/lib/client/state/resources.ts:158-160` · function · ×1 files · ×1 uses

```ts
export async function refreshDocumentLists(): Promise<void>
```

Read every document list again, after a change that can reach any project's list.

**`refreshProjectDocuments`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×6 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-refreshProjectDocuments)

**`refreshProjectDocuments`** · `src/frontend/lib/client/state/resources.ts:150-152` · function · ×1 files · ×6 uses

```ts
export async function refreshProjectDocuments(scope: string): Promise<void>
```

Read project `scope`'s documents again (the loose notes for ""), with all documents, after a file was added to it.

**`refreshShownFactoryReads`** · `src/frontend/lib/client/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/factoryReads.ts`](lib/client/state/factoryReads.ts.md#interface-refreshShownFactoryReads)

**`refreshShownFactoryReads`** · `src/frontend/lib/client/state/factoryReads.ts:174-176` · function · ×1 files · ×1 uses

```ts
export function refreshShownFactoryReads(action: FactoryReadAction): void
```

Read `action` again for every view showing it, without the rest after a notice: for a change the user just made.

**`registerFoldingColumn`** · `src/frontend/lib/findInPage.ts:63-66` · function · ×1 files · ×1 uses

```ts
export function registerFoldingColumn(element: Element, column: FoldingColumn): () => void
```

Has the folded turns of `element` searched until the returned function is called.

**`relativeName`** · `src/frontend/lib/pathTree.ts:53-58` · function · ×1 files · ×2 uses

```ts
export function relativeName(parentPath: string, childPath: string): string
```

Label of `childPath` within `parentPath`, its base name when it does not lie below it.

**`relativeTo`** · `src/frontend/lib/paths.ts:91-98` · function · ×1 files · ×1 uses

```ts
export function relativeTo(folder: string, path: string): string
```

Unlike `relativeIn`, climbs with `..` to a path above or beside `folder`.

**`releaseObjectUrl`** · `src/frontend/lib/client/api/uploads.ts:31-36` · function · ×1 files · ×1 uses

```ts
export function releaseObjectUrl(file: File): void
```

Drop the `blob:` URL of `file`, unless the file is kept for its attachment (`keepLocalFile`).

**`releaseObjectUrl`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/uploads.ts`](lib/client/api/uploads.ts.md#interface-releaseObjectUrl)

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

**`remarkInlineCodeFileLinks`** · `src/frontend/lib/fileLinks.ts:52-63` · function · ×1 files · ×1 uses

```ts
export function remarkInlineCodeFileLinks()
```

Remark plugin: inline code holding one local path becomes a link to it, code already inside a link stays.

**`removeClaudeAccount`** · `src/frontend/lib/client/api/system.ts:33-35` · function · ×1 files · ×1 uses

```ts
export async function removeClaudeAccount(account: string): Promise<void>
```

Forget a subscription Pi does not use now.

**`removeClaudeAccount`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-removeClaudeAccount)

**`removeClaudeApiKey`** · `src/frontend/lib/client/api/system.ts:49-51` · function · ×1 files · ×1 uses

```ts
export async function removeClaudeApiKey(account: string): Promise<void>
```

**`removeClaudeApiKey`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-removeClaudeApiKey)

**`removeFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:55-57` · function · ×1 files · ×1 uses

```ts
export async function removeFileRoot(path: string): Promise<void>
```

**`removeFileRoot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-removeFileRoot)

**`removeStorageUnder`** · `src/frontend/lib/storage.ts:32-39` · function · ×1 files · ×1 uses

```ts
export function removeStorageUnder(prefix: string, keptKeys: ReadonlySet<string>): void
```

**`removeStoreItem`** · `src/frontend/lib/client/api/library.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function removeStoreItem(installedId: string): Promise<void>
```

**`removeStoreItem`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/library.ts`](lib/client/api/library.ts.md#interface-removeStoreItem)

**`removeThreadTurn`** · `src/frontend/lib/client/api/threads.ts:220-224` · function · ×1 files · ×1 uses

```ts
export async function removeThreadTurn(threadId: ThreadId, turn: TurnId, { restoreFiles = true }: RemoveTurnOptions = {}): Promise<TurnId[]>
```

Remove `turn` and every later turn; answers them, oldest first. Rejects with ApiError 409 while a turn runs.
No event announces the removed items: read the items again afterwards.

**`removeThreadTurn`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-removeThreadTurn)

**`removeVaultAccess`** · `src/frontend/lib/client/api/vaultAccess.ts:20-22` · function · ×1 files · ×2 uses

```ts
export function removeVaultAccess({ kind, name }: VaultAccessEntry): Promise<void>
```

Take the entry from agents on every host; the password manager keeps its item.

**`removeVaultAccess`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/vaultAccess.ts`](lib/client/api/vaultAccess.ts.md#interface-removeVaultAccess)

**`removeWorktree`** · `src/frontend/lib/client/api/git.ts:22-24` · function · ×1 files · ×2 uses

```ts
export async function removeWorktree(root: string, path: string, force = false): Promise<void>
```

Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off.

**`removeWorktree`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/git.ts`](lib/client/api/git.ts.md#interface-removeWorktree)

**`renameProject`** · `src/frontend/lib/client/api/projects.ts:35-37` · function · ×1 files · ×1 uses

```ts
export function renameProject(slug: string, name: string): Promise<{ name: string; slug: string; archived: boolean }>
```

**`renameProject`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-renameProject)

**`renameSessionRow`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-renameSessionRow)

**`renameSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:281-284` · function · ×1 files · ×1 uses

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

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-renameThreadWorkspace)

**`renameZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function renameZettelkastenFolder(folder: string, to: string): Promise<void>
```

**`renameZettelkastenFolder`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-renameZettelkastenFolder)

**`renderCanvasTextToJpeg`** · `src/frontend/lib/canvasRender.ts:19-26` · function · ×1 files · ×1 uses

```ts
export async function renderCanvasTextToJpeg(text: string): Promise<CanvasPicture | null>
```

Null when the canvas holds no ink, text, shapes or images.

**`renderStrokesToJpeg`** · `src/frontend/lib/canvasExport.ts:288-295` · function · ×1 files · ×1 uses

```ts
export async function renderStrokesToJpeg(
  strokes: StrokeData[],
  width: number,
  height: number,
  bgColor: string,
): Promise<Blob>
```

**`reopenFindings`** · `src/frontend/lib/client/api/findings.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function reopenFindings(repo: string, findings: readonly FindingRef[]): Promise<void>
```

**`reopenFindings`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-reopenFindings)

**`replaceScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function replaceScheduledTask(taskId: string, task: TaskDefinition): Promise<ScheduledTask>
```

**`replaceScheduledTask`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](lib/client/api/schedules.ts.md#interface-replaceScheduledTask)

**`requestRoutes`** · `src/frontend/lib/domain/edgeRouting.ts:61-65` · function · ×1 files · ×1 uses

```ts
export function requestRoutes(name: RouterName, input: RouteInput): Promise<Routes | null>
```

Routes in the background, in the order asked; null when routing is unavailable or failed.

**`resetProviderUsage`** · `src/frontend/lib/client/api/system.ts:22-25` · function · ×1 files · ×1 uses

```ts
export async function resetProviderUsage(account: string, grantId: string, requestId: string): Promise<string>
```

Spend a banked rate-limit reset of `account`, which Pi must still use; a repeated `requestId` spends it once.

**`resetProviderUsage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-resetProviderUsage)

**`resetResources`** · `src/frontend/lib/client/state/resource.ts:291-294` · function · ×1 files · ×1 uses

```ts
export function resetResources(): void
```

Forget every value and read in progress without notifying, so one test's values never reach the next.

**`restoreHistory`** · `src/frontend/lib/domain/canvasDocument.ts:378-412` · function · ×1 files · ×2 uses

```ts
export function restoreHistory(doc: CanvasDocument, changes: CanvasHistoryChange[], direction: "undo" | "redo"): CanvasDocument
```

Undoes or redoes a recorded delta on the live document. A change whose entity was edited since is skipped; removed
entities return at their recorded index.

**`resultRowHtml`** · `src/frontend/lib/repo-map/palette-lib.ts:243-257` · function · ×1 files · ×1 uses

```ts
export function resultRowHtml(result: SearchResult, state: FileState | null, rowIndex: number, rowId: string): string
```

`state` is null for an id the graph does not hold.

**`retryWhenStale`** · `src/frontend/lib/client/index.ts:25` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resource.ts`](lib/client/state/resource.ts.md#interface-retryWhenStale)

**`retryWhenStale`** · `src/frontend/lib/client/state/resource.ts:239-244` · function · ×1 files · ×1 uses

```ts
export function retryWhenStale(read: () => void, signal: AbortSignal): void
```

Run `read` once at the next `revalidateStale`, unless `signal` aborted by then.

**`revalidateCheckout`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-revalidateCheckout)

**`revalidateCheckout`** · `src/frontend/lib/client/state/resources.ts:186-189` · function · ×1 files · ×1 uses

```ts
export function revalidateCheckout(mount: string, checkout: string): void
```

Read every loaded mount tree again and the worktrees of `mount` alone, whose shown `checkout` changed: each list costs a git status.

**`revalidateOnActivation`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-revalidateOnActivation)

**`revalidateOnActivation`** · `src/frontend/lib/client/state/resources.ts:177-183` · function · ×1 files · ×1 uses

```ts
export function revalidateOnActivation(): void
```

Read again what can change without a change event, for a tab that comes to the front: project lists and architectures
that show files on disk, plugins, and every value whose latest re-read failed.

**`revealHit`** · `src/frontend/lib/findInPage.ts:320-350` · function · ×1 files · ×1 uses

```ts
export function revealHit(hit: Range, clearTop = 0): void
```

Centers `hit` in every scroll container and camera surface around it that does not show it. `clearTop` as in `isInView`.

**`reviewThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function reviewThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

**`reviewThreadWorkspace`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-reviewThreadWorkspace)

**`reviewsText`** · `src/frontend/lib/factory-answers/detail-text.ts:44-49` · function · ×1 files · ×1 uses

```ts
export function reviewsText(taskReviews: readonly (WaveReview & { key: string })[], waveReviews: readonly WaveReview[]): string
```

A wave's task reviews, then its own passes, each in the given order.

**`revokeShare`** · `src/frontend/lib/client/api/shareLinks.ts:31-33` · function · ×1 files · ×1 uses

```ts
export async function revokeShare(target: ShareTarget): Promise<void>
```

**`revokeShare`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-revokeShare)

**`roundedPath`** · `src/frontend/lib/domain/edgeRouting.ts:276-291` · function · ×1 files · ×2 uses

```ts
export function roundedPath(points: readonly Point[], radius: number): string
```

A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment.

**`runScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:23-25` · function · ×1 files · ×1 uses

```ts
export function runScheduledTask(taskId: string): Promise<ScheduledTask>
```

**`runScheduledTask`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/schedules.ts`](lib/client/api/schedules.ts.md#interface-runScheduledTask)

**`sandboxAssetUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-sandboxAssetUrl)

**`sandboxAssetUrl`** · `src/frontend/lib/client/urls.ts:63-65` · function · ×1 files · ×1 uses

```ts
export function sandboxAssetUrl(assetPath: string): string
```

**`saveAllowedSecret`** · `src/frontend/lib/client/api/vaultAccess.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function saveAllowedSecret(name: string, reference: string): Promise<void>
```

**`saveAllowedSecret`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/vaultAccess.ts`](lib/client/api/vaultAccess.ts.md#interface-saveAllowedSecret)

**`saveClaudeApiKey`** · `src/frontend/lib/client/api/system.ts:45-47` · function · ×1 files · ×1 uses

```ts
export async function saveClaudeApiKey(account: string, key: string, monthlyUsd: number, renewalDay: number): Promise<void>
```

Store or replace the API key of `account`; its credit of `monthlyUsd` renews on `renewalDay` of each month.

**`saveClaudeApiKey`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-saveClaudeApiKey)

**`saveMachines`** · `src/frontend/lib/client/api/system.ts:131-133` · function · ×1 files · ×1 uses

```ts
export async function saveMachines(machines: Machine[]): Promise<Machine[]>
```

Replace the whole list.

**`saveMachines`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-saveMachines)

**`saveModelDefaults`** · `src/frontend/lib/client/api/models.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function saveModelDefaults(defaults: ModelDefaults): Promise<ModelsResponse>
```

**`saveModelDefaults`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-saveModelDefaults)

**`saveModelProviders`** · `src/frontend/lib/client/api/models.ts:13-18` · function · ×1 files · ×1 uses

```ts
export async function saveModelProviders(providers: ModelProvider[]): Promise<ModelsResponse>
```

**`saveModelProviders`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-saveModelProviders)

**`saveModelTabOrder`** · `src/frontend/lib/client/api/models.ts:20-22` · function · ×1 files · ×1 uses

```ts
export async function saveModelTabOrder(order: string[]): Promise<ModelsResponse>
```

**`saveModelTabOrder`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-saveModelTabOrder)

**`savePasskeyAccess`** · `src/frontend/lib/client/api/vaultAccess.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function savePasskeyAccess(site: string, isAlwaysAllowed: boolean): Promise<void>
```

**`savePasskeyAccess`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/vaultAccess.ts`](lib/client/api/vaultAccess.ts.md#interface-savePasskeyAccess)

**`savePrompt`** · `src/frontend/lib/client/api/models.ts:55-57` · function · ×1 files · ×1 uses

```ts
export async function savePrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

Save the prompt `slug`, over the stored one when it exists.

**`savePrompt`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-savePrompt)

**`savePromptOrder`** · `src/frontend/lib/client/api/models.ts:63-65` · function · ×1 files · ×1 uses

```ts
export async function savePromptOrder(order: string[]): Promise<void>
```

**`savePromptOrder`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](lib/client/api/models.ts.md#interface-savePromptOrder)

**`scheduleOf`** · `src/frontend/lib/domain/schedules.ts:76-89` · function · ×1 files · ×1 uses

```ts
export function scheduleOf(draft: ScheduleDraft): Schedule | null
```

The schedule a draft stands for, null while a field it needs is empty.

**`scrollForReader`** · `src/frontend/lib/readerScroll.ts:15-18` · function · ×1 files · ×1 uses

```ts
export function scrollForReader(scroller: Element, distance: { top: number; left: number }): void
```

Scroll `scroller` by a distance the reader asked for.

**`searchRootFiles`** · `src/frontend/lib/client/api/fileroots.ts:15-18` · function · ×1 files · ×2 uses

```ts
export async function searchRootFiles(query: string, folder: string | null, signal?: AbortSignal): Promise<RootFile[]>
```

The files that match `query` best, ranked on the host; only those in `folder` when given. A blank query prepares the next search.

**`searchRootFiles`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](lib/client/api/fileroots.ts.md#interface-searchRootFiles)

**`section`** · `src/frontend/lib/factory-answers/detail-text.ts:20-22` · function · ×1 files · ×1 uses

```ts
export function section(title: string, items: readonly string[], separator = "\n\n"): string
```

**`segmentsHead`** · `src/frontend/lib/answerSegments.ts:58-72` · function · ×1 files · ×1 uses

```ts
export function segmentsHead(segments: readonly AnswerSegment[]): AnswerSegment[]
```

The first segments, up to a collapsed card's share of answer text; reasoning does not count.

**`selectThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:65-68` · function · ×1 files · ×2 uses

```ts
export function selectThreadPreview(threadId: ThreadId, hasFreshData = false): Promise<ThreadWorkspaceState>
```

Start the preview of the thread's workspace because the user opens it; `hasFreshData` restarts it on a new copy of the development data.

**`selectThreadPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-selectThreadPreview)

**`serializeCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:303-305` · function · ×1 files · ×1 uses

```ts
export function serializeCanvasDoc(doc: CanvasDocument): string
```

**`sessionForest`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-sessionForest)

**`sessionForest`** · `src/frontend/lib/client/state/sessionRows.ts:96-107` · function · ×1 files · ×1 uses

```ts
export function sessionForest(rows: readonly SessionRow[]): SessionNode[]
```

Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root.

**`setProjectArchived`** · `src/frontend/lib/client/api/projects.ts:31-33` · function · ×1 files · ×1 uses

```ts
export async function setProjectArchived(slug: string, archived: boolean): Promise<void>
```

**`setProjectArchived`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](lib/client/api/projects.ts.md#interface-setProjectArchived)

**`severityCountLabel`** · `src/frontend/lib/domain/severities.ts:21` · constant · ×1 files · ×1 uses

```ts
export const severityCountLabel
```

How many findings of a severity, e.g. "2 critical".

**`shapeTextBox`** · `src/frontend/lib/diagramDrawing.ts:253-259` · function · ×1 files · ×1 uses

```ts
export function shapeTextBox(shape: CanvasShape, look: DiagramLook, measure: (text: string) => number): Rect | null
```

The box around a shape's text, null without one.

**`shareLinkUrl`** · `src/frontend/lib/client/api/shareLinks.ts:48-50` · function · ×1 files · ×1 uses

```ts
export function shareLinkUrl(secret: string): string
```

The page opening a link. The secret rides in the fragment, which browsers never send to the page's host.

**`shareLinkUrl`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-shareLinkUrl)

**`sharedCanvasEndpoint`** · `src/frontend/lib/client/api/shareLinks.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function sharedCanvasEndpoint(secret: string): CanvasEndpoint
```

**`sharedCanvasEndpoint`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-sharedCanvasEndpoint)

**`sharedContentUrl`** · `src/frontend/lib/client/api/shareLinks.ts:39-41` · function · ×1 files · ×1 uses

```ts
export function sharedContentUrl(secret: string): string
```

**`sharedContentUrl`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/shareLinks.ts`](lib/client/api/shareLinks.ts.md#interface-sharedContentUrl)

**`shutdownKernel`** · `src/frontend/lib/client/api/jupyter.ts:16-18` · function · ×1 files · ×1 uses

```ts
export function shutdownKernel(path: string): Promise<void>
```

Shut the kernel of the notebook at `path` down, whether or not one runs.

**`shutdownKernel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/jupyter.ts`](lib/client/api/jupyter.ts.md#interface-shutdownKernel)

**`sidePoint`** · `src/frontend/lib/domain/diagramGeometry.ts:46-53` · function · ×1 files · ×1 uses

```ts
export function sidePoint(box: Rect, side: Side, share: number, gap: number): Point
```

The point on `side` of `box`, `share` of the way along it.

**`signOut`** · `src/frontend/lib/client/api/logins.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function signOut(login: string): Promise<void>
```

**`signOut`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-signOut)

**`sketchedFrame`** · `src/frontend/lib/diagramDrawing.ts:87-91` · function · ×1 files · ×1 uses

```ts
export function sketchedFrame(id: string, width: number, height: number): string[]
```

The outline of a `width` x `height` card traced twice by hand, always the same for the same `id`.

**`startFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function startFactoryPreview(id: string): Promise<FactoryPreview>
```

**`startFactoryPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](lib/client/api/factory.ts.md#interface-startFactoryPreview)

**`startFindingsCleanUp`** · `src/frontend/lib/client/api/findings.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function startFindingsCleanUp(repo: string): Promise<void>
```

**`startFindingsCleanUp`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/findings.ts`](lib/client/api/findings.ts.md#interface-startFindingsCleanUp)

**`startKernel`** · `src/frontend/lib/client/api/jupyter.ts:11-13` · function · ×1 files · ×2 uses

```ts
export function startKernel(path: string, name: string): Promise<RunningKernel>
```

Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one.

**`startKernel`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/jupyter.ts`](lib/client/api/jupyter.ts.md#interface-startKernel)

**`startRedeploy`** · `src/frontend/lib/client/api/system.ts:109-111` · function · ×1 files · ×1 uses

```ts
export async function startRedeploy(): Promise<void>
```

Start the production redeploy, the backend restarts shortly after. Host-access logins only.

**`startRedeploy`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-startRedeploy)

**`startSignIn`** · `src/frontend/lib/client/api/logins.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function startSignIn(login: string, method: LoginMethod): Promise<SignInFlow>
```

Start a sign-in, which cancels a running one of the same login. It asks nothing yet: read it again for its questions.

**`startSignIn`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/logins.ts`](lib/client/api/logins.ts.md#interface-startSignIn)

**`startupThemeScript`** · `src/frontend/lib/theme/startupTheme.ts:44-46` · function · ×1 files · ×1 uses

```ts
export function startupThemeScript(): string
```

The inline script that shows the stored theme; dark without glass where none is stored.

**`steerThreadMessage`** · `src/frontend/lib/client/api/threads.ts:238-241` · function · ×1 files · ×1 uses

```ts
export function steerThreadMessage(threadId: ThreadId, messageId: string): Promise<void>
```

Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`.

**`steerThreadMessage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-steerThreadMessage)

**`steppedRoute`** · `src/frontend/lib/domain/edgeRouting.ts:188-204` · function · ×1 files · ×1 uses

```ts
export function steppedRoute(source: Rect, target: Rect, cards: readonly Rect[]): Point[]
```

A right-angled route from the right side of `source` to the left side of `target` that steps past the cards in between.

Routes to one target share their last turn and stretch. `cards` are all of the diagram's, `source` and `target` among them.

**`stopFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function stopFactoryPreview(id: string): Promise<FactoryPreview>
```

**`stopFactoryPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](lib/client/api/factory.ts.md#interface-stopFactoryPreview)

**`stopThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:76-78` · function · ×1 files · ×1 uses

```ts
export function stopThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Stop the preview until the user or the agent opens it again.

**`stopThreadPreview`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](lib/client/api/threadWorkspace.ts.md#interface-stopThreadPreview)

**`storageKeysUnder`** · `src/frontend/lib/storage.ts:76-84` · function · ×1 files · ×1 uses

```ts
export function storageKeysUnder(prefix: string): string[]
```

The keys under `prefix` that `readStorageOrMemory` has a value for.

**`storeWorkbenchDiagram`** · `src/frontend/lib/client/api/workbench.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchDiagram(path: string, name: string, drawing: { svg: string; width: number; height: number }): Promise<StoredImage>
```

Store a diagram's drawing as PDF next to the LaTeX file at *path*, its file named after *name*.

**`storeWorkbenchDiagram`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-storeWorkbenchDiagram)

**`storeWorkbenchImage`** · `src/frontend/lib/client/api/workbench.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchImage(path: string, image: Blob): Promise<StoredImage>
```

Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder path and the line to insert.

**`storeWorkbenchImage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-storeWorkbenchImage)

**`storeWorkbenchPlot`** · `src/frontend/lib/client/api/workbench.ts:33-35` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchPlot(path: string, plot: string): Promise<StoredImage>
```

Store the saved plot *plot* as a still image next to the workbench file at *path*: a PDF for LaTeX, a PNG for Markdown.

**`storeWorkbenchPlot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/workbench.ts`](lib/client/api/workbench.ts.md#interface-storeWorkbenchPlot)

**`storeZettelkastenPlot`** · `src/frontend/lib/client/api/zettelkasten.ts:33-35` · function · ×1 files · ×1 uses

```ts
export async function storeZettelkastenPlot(plot: string): Promise<string>
```

Store the saved plot *plot* as a still image for the notes, resolving to the Markdown that shows it in any of them.

**`storeZettelkastenPlot`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-storeZettelkastenPlot)

**`stretchedRoute`** · `src/frontend/lib/domain/edgeRouting.ts:119-142` · function · ×1 files · ×1 uses

```ts
export function stretchedRoute(route: Point[], before: RouteEnds, after: RouteEnds): Point[]
```

A right-angled route after its cards moved: still attached and right-angled, but ignoring cards in the way.

**`strokeOutlinePath`** · `src/frontend/lib/drawing.ts:79-81` · function · ×1 files · ×2 uses

```ts
export function strokeOutlinePath(points: number[][], size: number, options: Parameters<typeof getStroke>[1] = STROKE_OPTIONS): string
```

SVG path of a freehand stroke's outline, "" when the stroke is too short to outline.

**`subagentReportResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](lib/client/state/threadWorkspace.ts.md#interface-subagentReportResource)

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

Defined in [`src/frontend/lib/client/api/canvases.ts`](lib/client/api/canvases.ts.md#interface-submitCanvasMutations)

**`subscribeConnectionState`** · `src/frontend/lib/client/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/connection.ts`](lib/client/streams/connection.ts.md#interface-subscribeConnectionState)

**`subscribeConnectionState`** · `src/frontend/lib/client/streams/connection.ts:101-106` · function · ×1 files · ×1 uses

```ts
export function subscribeConnectionState(listener: (state: ConnectionState) => void): () => void
```

Call `listener` whenever `connectionState()` changes. Returns the unsubscribe.

**`subscribeToCanvasMutationBatches`** · `src/frontend/lib/client/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/canvas.ts`](lib/client/streams/canvas.ts.md#interface-subscribeToCanvasMutationBatches)

**`subscribeToCanvasMutationBatches`** · `src/frontend/lib/client/streams/canvas.ts:117-146` · function · ×1 files · ×1 uses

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

**`subscribeToChanges`** · `src/frontend/lib/client/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/changes.ts`](lib/client/streams/changes.ts.md#interface-subscribeToChanges)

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

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-switchClaudeAccount)

**`takeBackThreadMessage`** · `src/frontend/lib/client/api/threads.ts:232-235` · function · ×1 files · ×1 uses

```ts
export function takeBackThreadMessage(threadId: ThreadId, messageId: string): Promise<TakenBackMessage>
```

Take a waiting message off the queue and answer its content; rejects with ApiError 409 once the agent is taking it, 404 once it is gone.

**`takeBackThreadMessage`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](lib/client/api/threads.ts.md#interface-takeBackThreadMessage)

**`taskText`** · `src/frontend/lib/factory-answers/detail-text.ts:116-130` · function · ×1 files · ×1 uses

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

**`templateSetsResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-templateSetsResource)

**`templateSetsResource`** · `src/frontend/lib/client/state/resources.ts:135` · constant · ×1 files · ×1 uses

```ts
export const templateSetsResource
```

The LaTeX template sets a new file can start from.

**`terminalSessionUrl`** · `src/frontend/lib/client/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/urls.ts`](lib/client/urls.ts.md#interface-terminalSessionUrl)

**`terminalSessionUrl`** · `src/frontend/lib/client/urls.ts:85-87` · function · ×1 files · ×1 uses

```ts
export function terminalSessionUrl(): string
```

**`themeColors`** · `src/frontend/lib/theme/customTheme.ts:220-233` · function · ×1 files · ×3 uses

```ts
export function themeColors(theme: CustomTheme, mode: ThemeName): ThemeColors
```

The colors `theme` gives one mode.

**`themeStylesheetScript`** · `src/frontend/lib/clientSetup.ts:50-52` · function · ×1 files · ×1 uses

```ts
export function themeStylesheetScript(): string
```

The inline head script that loads the backend's color scheme without blocking the page; nothing in a desktop app without a chosen server.

**`threadAgentName`** · `src/frontend/lib/domain/threads.ts:105-108` · function · ×1 files · ×1 uses

```ts
export function threadAgentName(summary: ThreadSummary): string | null
```

The agent a thread's header names: its agent's stored name, else `Coding`; null where neither is true (a role or an imported thread).

**`threadOfSession`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-threadOfSession)

**`threadOfSession`** · `src/frontend/lib/client/state/sessionRows.ts:236-240` · function · ×1 files · ×2 uses

```ts
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null>
```

The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is listed, e.g. for a factory agent's session.

**`threadSecretsResource`** · `src/frontend/lib/client/index.ts:29` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadLists.ts`](lib/client/state/threadLists.ts.md#interface-threadSecretsResource)

**`threadSecretsResource`** · `src/frontend/lib/client/state/threadLists.ts:14` · constant · ×1 files · ×1 uses

```ts
export const threadSecretsResource
```

The open secret requests by thread. Changes are announced by the thread socket's `onSecretsChanged`.

**`threadSubagentsResource`** · `src/frontend/lib/client/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadWorkspace.ts`](lib/client/state/threadWorkspace.ts.md#interface-threadSubagentsResource)

**`threadSubagentsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:85-88` · constant · ×1 files · ×1 uses

```ts
export const threadSubagentsResource
```

The subagents each thread started, by its id.

**`threadUsageResource`** · `src/frontend/lib/client/index.ts:31` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/threadUsage.ts`](lib/client/state/threadUsage.ts.md#interface-threadUsageResource)

**`threadUsageResource`** · `src/frontend/lib/client/state/threadUsage.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function threadUsageResource(threadId: string): Resource<ThreadUsage>
```

**`toCss`** · `src/frontend/lib/theme/customTheme.ts:129` · constant · ×1 files · ×13 uses

```ts
export const toCss
```

**`toSplitRows`** · `src/frontend/lib/diff.ts:73-89` · function · ×1 files · ×1 uses

```ts
export function toSplitRows(lines: PatchLine[]): SplitRow[]
```

Pairs each run of removed lines with the added run after it; context lines appear on both sides.

**`toolPayload`** · `src/frontend/lib/toolCalls.ts:12-43` · function · ×1 files · ×2 uses

```ts
export function toolPayload(call: ToolCallRecord): ToolPayload
```

**`topicTree`** · `src/frontend/lib/client/api/memory.ts:6-8` · function · ×1 files · ×1 uses

```ts
export async function topicTree(path?: string): Promise<TopicNode[]>
```

The topics below `path` with all levels under them, the whole tree without it.

**`topicTree`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/memory.ts`](lib/client/api/memory.ts.md#interface-topicTree)

**`transcribeDictation`** · `src/frontend/lib/client/api/system.ts:103-106` · function · ×1 files · ×2 uses

```ts
export async function transcribeDictation(wav: Blob): Promise<string>
```

Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence.

**`transcribeDictation`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/system.ts`](lib/client/api/system.ts.md#interface-transcribeDictation)

**`turnKeyOf`** · `src/frontend/lib/findInPage.ts:55-57` · function · ×1 files · ×3 uses

```ts
export function turnKeyOf(hit: Hit): string | undefined
```

**`untaggedAnswer`** · `src/frontend/lib/answerSegments.ts:75-77` · function · ×1 files · ×1 uses

```ts
export function untaggedAnswer(content: string): string
```

The answer with its reasoning tags as line breaks: the text the chat search counts its hits in.

**`visibleRows`** · `src/frontend/lib/repo-map/sidebar-lib.ts:36-45` · function · ×1 files · ×1 uses

```ts
export function visibleRows(root: TreeEntry, openIds: ReadonlySet<string>): TreeRow[]
```

The root, then depth-first the children of every open directory.

**`watchFiles`** · `src/frontend/lib/client/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/fileWatch.ts`](lib/client/streams/fileWatch.ts.md#interface-watchFiles)

**`watchFiles`** · `src/frontend/lib/client/streams/fileWatch.ts:139-153` · function · ×1 files · ×1 uses

```ts
export function watchFiles({ files, folders }: WatchTargets): () => void
```

Announce disk changes of files and folders to the `onFileChange` listeners until the returned function is called. A
change in a folder names the changed file. After a reconnect every watched path is announced once, a folder by its own.

**`watchPlugin`** · `src/frontend/lib/client/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/streams/pluginLive.ts`](lib/client/streams/pluginLive.ts.md#interface-watchPlugin)

**`watchPlugin`** · `src/frontend/lib/client/streams/pluginLive.ts:14-20` · function · ×1 files · ×1 uses

```ts
export function watchPlugin(slug: string, name: string, onEvent: (event: PluginEvent) => void): () => void
```

Report the plugin's events to `onEvent` until the returned function is called, after a reconnect a `changed`.

**`watchSessionRows`** · `src/frontend/lib/client/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/state/sessionRows.ts`](lib/client/state/sessionRows.ts.md#interface-watchSessionRows)

**`watchSessionRows`** · `src/frontend/lib/client/state/sessionRows.ts:208-218` · function · ×1 files · ×1 uses

```ts
export function watchSessionRows(): () => void
```

Keep the session rows live while anything watches; returns the stop.

**`withDrawing`** · `src/frontend/lib/domain/canvasDocument.ts:204-211` · function · ×1 files · ×2 uses

```ts
export function withDrawing(doc: CanvasDocument, { strokes, shapes, connections }: CanvasDrawing): CanvasDocument
```

**`withoutFileLead`** · `src/frontend/lib/workbenchLead.ts:33-35` · function · ×1 files · ×1 uses

```ts
export function withoutFileLead(text: string): string
```

`text`, a first message or a title cut from one, without its lead.

**`withoutToolHeading`** · `src/frontend/lib/domain/fileContent.ts:50-52` · function · ×1 files · ×1 uses

```ts
export function withoutToolHeading(text: string): string
```

A diagram tool's document without its heading, for a view that has no room for it.

**`workbenchLead`** · `src/frontend/lib/workbenchLead.ts:37-42` · function · ×1 files · ×1 uses

```ts
export function workbenchLead(named: string, chat: OpenedWorkbenchChat): string
```

**`worktreesKey`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-worktreesKey)

**`worktreesKey`** · `src/frontend/lib/client/state/resources.ts:126` · constant · ×1 files · ×2 uses

```ts
export const worktreesKey
```

The key of `worktreesResource`: a mount and the checkout selected for it, whose status is read too.

**`worktreesResource`** · `src/frontend/lib/client/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/state/resources.ts`](lib/client/state/resources.ts.md#interface-worktreesResource)

**`worktreesResource`** · `src/frontend/lib/client/state/resources.ts:129-132` · constant · ×1 files · ×2 uses

```ts
export const worktreesResource
```

Worktrees of each mount, by `worktreesKey`.

**`writeDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:114-116` · function · ×1 files · ×1 uses

```ts
export function writeDeviceSetting<T>(setting: DeviceSetting<T>, value: T)
```

**`zettelkastenFolders`** · `src/frontend/lib/client/api/zettelkasten.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function zettelkastenFolders(signal?: AbortSignal): Promise<string[]>
```

The names of all folders, the empty ones too.

**`zettelkastenFolders`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/zettelkasten.ts`](lib/client/api/zettelkasten.ts.md#interface-zettelkastenFolders)

**`zettelkastenNotes`** · `src/frontend/lib/client/api/zettelkasten.ts:11-13` · function · ×1 files · ×2 uses

```ts
export async function zettelkastenNotes(query: string, signal?: AbortSignal): Promise<ZettelkastenEntry[]>
```

The notes that hold every word of `query`, the last changed first; all of them for an empty one.

**`zettelkastenNotes`** · `src/frontend/lib/client/index.ts:9` · re-export · ×1 files · ×2 uses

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
