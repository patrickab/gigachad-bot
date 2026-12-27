# `src/frontend/hooks`

Reusable React hooks of the web frontend: loading, saving, following files, input handling and measuring for any screen

Screens on desktop and phone need the same behaviour in many places: dropping answers that arrive too late, saving after a pause, reacting when an agent edits an open file, closing only the innermost overlay on Escape. Each hook solves one such problem once, so the feature views and shared components do not each repeat its pitfalls. Hooks that need backend data reach it through the frontend's data layer in `lib/client`, which also holds the data that several views share.

Most hooks stand alone, and a few build on others. File following (`useFollowFiles.ts`) joins the disk watch with the backend's change feed and the changes this device announces itself, and tells the file editing hook (`useRootFileDocument.ts`) and the LaTeX build hook (`useLatexBuild.ts`) what changed. The editing hook then shows the new text unless there are unsaved edits, and runs its saves and the reads of followed changes one at a time, so an older save never lands after a newer one; a reload the editor itself asks for runs outside that order. The build hook starts a new build, or queues one follow-up while a build runs. The open questions of agents (`useOpenAsks.ts`) are one shared read for every view of them. Beyond the calling component, state lives in the page-wide stack of Escape layers, in browser storage and, for those questions, in a store of their own module.

## Boundaries

- Inside the frontend, imports only from `contexts/` and `lib/`, never from `components/`, `features/` or `app/`, which all use these hooks
- `contexts/` and `lib/settings/` import hooks from here while hooks import from `contexts/` and `lib/`, so a new import in either direction can close a cycle

## Where to change

- Change how open files and builds react when an agent, a shell or another device edits a file: `src/frontend/hooks/useFollowFiles.ts`, `src/frontend/hooks/useLatexBuild.ts`, `src/frontend/hooks/useRootFileDocument.ts`
- Fix lost, repeated or out-of-order saves in an editor: `src/frontend/hooks/useDebouncedSave.ts`, `src/frontend/hooks/useRootFileDocument.ts`
- Change how shared backend data is first loaded and how a failed load is shown or retried: `src/frontend/hooks/useResource.ts`
- Fix a view that shows the answer of an earlier request or key: `src/frontend/hooks/useDebouncedSearch.ts`, `src/frontend/hooks/useLatestRequest.ts`, `src/frontend/hooks/useLoadWhile.ts`, `src/frontend/hooks/useLoaded.ts`
- Change how menus, dialogs and overlays are dismissed: `src/frontend/hooks/useEscapeLayer.ts`, `src/frontend/hooks/useOutsidePress.ts`
- Change touch zoom, palm rejection or how an embedded canvas keeps its centre: `src/frontend/hooks/useTwoFingerGesture.ts`, `src/frontend/hooks/useViewportReframe.ts`

## Parent

- [`src/frontend/`](../frontend.md)

## Contents

| Name                                                        | Description |
| ----------------------------------------------------------- | --- |
| [`useAsyncAction.ts`](hooks/useAsyncAction.ts.md)           | React hook that runs an async action and tracks whether it is pending and why it last failed |
| [`useBusyCount.ts`](hooks/useBusyCount.ts.md)               | React hook that reports busy while at least one of several overlapping async tasks is running |
| [`useCameraGestures.ts`](hooks/useCameraGestures.ts.md)     | How a hand moves the camera of a pannable, zoomable surface: the drawing canvas and the diagrams in messages. |
| [`useConnectionState.ts`](hooks/useConnectionState.ts.md)   | React hooks that tell components how healthy the backend connection is and whether the backend is down |
| [`useDebouncedSave.ts`](hooks/useDebouncedSave.ts.md)       | React hooks that delay an action until input goes quiet, and autosave a value on that basis |
| [`useDebouncedSearch.ts`](hooks/useDebouncedSearch.ts.md)   | React hook that runs a search once typing pauses and returns only the hits of the current query |
| [`useDebouncedValue.ts`](hooks/useDebouncedValue.ts.md)     | React hook that returns a value only after it has stayed unchanged for a given delay |
| [`useDocumentChat.ts`](hooks/useDocumentChat.ts.md)         | React hook that opens and tracks the agent chat thread belonging to one file, LaTeX project or canvas |
| [`useElementSize.ts`](hooks/useElementSize.ts.md)           | React hook that measures an element's rendered size and follows its resizes without a stale frame |
| [`useEscapeLayer.ts`](hooks/useEscapeLayer.ts.md)           | React hooks that give the Escape key to the innermost open modal, form, panel or overlay only |
| [`useEventListener.ts`](hooks/useEventListener.ts.md)       | React hook that listens to a DOM event on the window, the document or an element while active |
| [`useFactoryNotices.ts`](hooks/useFactoryNotices.ts.md)     | Re-runs a view's own read when the agent factory reports a change of its topics, only while visible. |
| [`useFactoryRead.ts`](hooks/useFactoryRead.ts.md)           | React hook through which a view reads a list of the agent factory and keeps it current while visible |
| [`useFollowFiles.ts`](hooks/useFollowFiles.ts.md)           | React hook that reports changes to a set of files and folders, whoever made them, except moves of stored documents |
| [`useIsMounted.ts`](hooks/useIsMounted.ts.md)               | ? |
| [`useLatestRequest.ts`](hooks/useLatestRequest.ts.md)       | React hook that lets only the newest of several overlapping requests deliver its answer |
| [`useLatexBuild.ts`](hooks/useLatexBuild.ts.md)             | React hook that builds a LaTeX project's PDF on demand and whenever a file in its folder changes |
| [`useLoadWhile.ts`](hooks/useLoadWhile.ts.md)               | React hook that loads data each time a condition turns true and drops answers that arrive too late |
| [`useLoaded.ts`](hooks/useLoaded.ts.md)                     | React hook that loads the value belonging to a key and never shows the value of an earlier key |
| [`useModeLabel.ts`](hooks/useModeLabel.ts.md)               | React hook with which an embedded view announces its current mode label to its host |
| [`useNowMs.ts`](hooks/useNowMs.ts.md)                       | React hook that returns the current time and renews it at an interval so shown ages stay right |
| [`useOpenAsks.ts`](hooks/useOpenAsks.ts.md)                 | Shares the list of agents' open questions between views and keeps it current while one of them is visible. |
| [`useOutgoing.ts`](hooks/useOutgoing.ts.md)                 | Holds a message a document sends to its chat until the chat's thread can take it, or gives it back. |
| [`useOutsidePress.ts`](hooks/useOutsidePress.ts.md)         | React hook that calls back when the user presses outside an element, for closing menus and popovers |
| [`usePaletteKey.ts`](hooks/usePaletteKey.ts.md)             | ? |
| [`usePlainKeys.ts`](hooks/usePlainKeys.ts.md)               | Shortcuts of a single key without a modifier, one set of rules for all of them. |
| [`usePolling.ts`](hooks/usePolling.ts.md)                   | React hooks that repeat a load at an interval, pausing while the page is hidden, and tell whether the page is visible |
| [`usePreviewModels.ts`](hooks/usePreviewModels.ts.md)       | The models of a preview (contract preview-model-pin): its calls run on one cheap model until somebody picks another in… |
| [`useRequiredContext.ts`](hooks/useRequiredContext.ts.md)   | React hook that reads a context and throws a clear message when its provider is missing |
| [`useResetOnChange.ts`](hooks/useResetOnChange.ts.md)       | React hooks that reset a component's state during render when a value changes or a dialog opens |
| [`useResource.ts`](hooks/useResource.ts.md)                 | React hooks that subscribe components to shared backend data and trigger its first load |
| [`useRootFileDocument.ts`](hooks/useRootFileDocument.ts.md) | React hook that loads, edits, saves and follows one backend-served file for an editor |
| [`useSelectionAction.ts`](hooks/useSelectionAction.ts.md)   | React hook that tracks the text selected inside a container, for a floating action beside the selection |
| [`useSmoothText.ts`](hooks/useSmoothText.ts.md)             | Makes streamed text grow steadily on screen instead of jumping each time a new piece arrives. |
| [`useSpeechInput.ts`](hooks/useSpeechInput.ts.md)           | React hook for dictation: records the microphone and turns speech into text in an input field |
| [`useStore.ts`](hooks/useStore.ts.md)                       | React hook that subscribes a component to a small shared store, or to one part of its value |
| [`useStoredJson.ts`](hooks/useStoredJson.ts.md)             | React hook for a validated JSON value kept in browser storage and synced across components and tabs |
| [`useStoredString.ts`](hooks/useStoredString.ts.md)         | React hook for a string kept in browser storage and synced across components and tabs |
| [`useThemeName.ts`](hooks/useThemeName.ts.md)               | React hook that tells components whether the light or dark theme is active |
| [`useTopLayer.ts`](hooks/useTopLayer.ts.md)                 | Lifts an open menu into the browser's top layer so no floating view covers it. |
| [`useTwoFingerGesture.ts`](hooks/useTwoFingerGesture.ts.md) | React hook for two-finger pinch zoom and pan, shared by the drawing canvas, diagrams, plots and the phone's PDF view |
| [`useUndoRedoKeys.ts`](hooks/useUndoRedoKeys.ts.md)         | React hook that binds the usual undo and redo keyboard shortcuts on the window |
| [`useViewportReframe.ts`](hooks/useViewportReframe.ts.md)   | React hook that keeps a canvas view centred on the same point when its frame resizes or its host zooms |
| [`useWheelGestures.ts`](hooks/useWheelGestures.ts.md)       | The wheel of every surface that pans and zooms: diagrams and the drawing canvas. |

## Imports from

- [`src/frontend/contexts/`](contexts.md)
- [`src/frontend/lib/`](lib.md)
- [`src/frontend/lib/client/`](lib/client.md)
- [`src/frontend/lib/domain/`](lib/domain.md)
- [`src/frontend/lib/platform/`](lib/platform.md)

## Imported by

- [`src/frontend/app/_components/`](app/_components.md)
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
- [`src/frontend/features/mobile/sessions/`](features/mobile/sessions.md)
- [`src/frontend/features/mobile/thread/`](features/mobile/thread.md)
- [`src/frontend/features/mobile/workbench/`](features/mobile/workbench.md)
- [`src/frontend/features/navigation/`](features/navigation.md)
- [`src/frontend/features/notebook/`](features/notebook.md)
- [`src/frontend/features/pi/`](features/pi.md)
- [`src/frontend/features/pi/factory/`](features/pi/factory.md)
- [`src/frontend/features/pi/findings/`](features/pi/findings.md)
- [`src/frontend/features/projects/`](features/projects.md)
- [`src/frontend/features/schedules/`](features/schedules.md)
- [`src/frontend/features/settings/`](features/settings.md)
- [`src/frontend/features/sharing/`](features/sharing.md)
- [`src/frontend/features/sign-in/`](features/sign-in.md)
- [`src/frontend/features/store/`](features/store.md)
- [`src/frontend/features/threads/`](features/threads.md)
- [`src/frontend/features/workbench/`](features/workbench.md)
- [`src/frontend/features/zettelkasten/`](features/zettelkasten.md)
- [`src/frontend/lib/settings/`](lib/settings.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useEscapeLayer`](hooks/useEscapeLayer.ts.md#interface-useEscapeLayer) | function | ×37 | ×39 | Give Escape to `onEscape` while `active` and its tab is the active one: the most recently activated layer wins, and… | `src/frontend/hooks/useEscapeLayer.ts:62-64` |
| [`useEventListener`](hooks/useEventListener.ts.md#interface-useEventListener) | function | ×37 | ×71 | Listen to `type` on `window`, `document` or the element in a ref while `active`, always calling the latest `handler`. A… | `src/frontend/hooks/useEventListener.ts:8` |
| [`useLoaded`](hooks/useLoaded.ts.md#interface-useLoaded) | function | ×30 | ×32 | What `load(key)` resolved for the current `key` and `load`. `value` is undefined while it loads, after it failed and… | `src/frontend/hooks/useLoaded.ts:8-14` |
| [`useStore`](hooks/useStore.ts.md#interface-useStore) | function | ×25 | ×40 | `select(value)` of `store`, re-rendering when it changes. `select` returns a primitive or a reference the value holds,… | `src/frontend/hooks/useStore.ts:7-10` |
| [`useNowMs`](hooks/useNowMs.ts.md#interface-useNowMs) | function | ×20 | ×23 | Current time in ms, renewed every `intervalMs` while `active` (by default every minute, so rows age without a refetch). | `src/frontend/hooks/useNowMs.ts:6-14` |
| [`useAsyncAction`](hooks/useAsyncAction.ts.md#interface-useAsyncAction) | function | ×19 | ×22 | Run `action` with pending and error state; `run` resolves false when it threw, `error` is "" when none. A function… | `src/frontend/hooks/useAsyncAction.ts:7-31` |
| [`useResourceOnMount`](hooks/useResource.ts.md#interface-useResourceOnMount) | function | ×19 | ×31 | `resource`'s value, loaded on every mount even when held; `error` is that load's failure, cleared once a load succeeds,… | `src/frontend/hooks/useResource.ts:51-70` |
| [`useResource`](hooks/useResource.ts.md#interface-useResource) | function | ×18 | ×21 | `resource`'s value, undefined until loaded. Loads while `enabled` and still unloaded. | `src/frontend/hooks/useResource.ts:46-48` |
| [`usePolling`](hooks/usePolling.ts.md#interface-usePolling) | function | ×14 | ×15 | Run `load` at once and then every `intervalMs` while polling, never twice at the same time. | `src/frontend/hooks/usePolling.ts:39-67` |
| [`useResetOnChange`](hooks/useResetOnChange.ts.md#interface-useResetOnChange) | function | ×14 | ×18 | Call `reset(value)` during render whenever `value` changes, the render-time alternative to an effect. | `src/frontend/hooks/useResetOnChange.ts:6-12` |
| [`useThemeName`](hooks/useThemeName.ts.md#interface-useThemeName) | function | ×10 | ×12 | Active theme from the `&lt;html>` class, re-rendering only when it flips. | `src/frontend/hooks/useThemeName.ts:14-16` |
| [`useElementSize`](hooks/useElementSize.ts.md#interface-useElementSize) | function | ×9 | ×10 | Rounded rendered size of the element mounted in `ref`, measured before paint and tracked with a `ResizeObserver`;… | `src/frontend/hooks/useElementSize.ts:15-33` |
| [`useLoadWhile`](hooks/useLoadWhile.ts.md#interface-useLoadWhile) | function | ×8 | ×11 | Run `load` each time `active` turns true (or `load` changes while active) and hand its result to `onValue`, or its… | `src/frontend/hooks/useLoadWhile.ts:12-25` |
| [`useFactoryRead`](hooks/useFactoryRead.ts.md#interface-useFactoryRead) | function | ×7 | ×10 | The answer of a view's declared read (null reads nothing), kept current while the reader is visible: page visible, app… | `src/frontend/hooks/useFactoryRead.ts:29-46` |
| [`useRequiredContext`](hooks/useRequiredContext.ts.md#interface-useRequiredContext) | function | ×6 | ×7 | Value of `context`, throwing `message` when used outside its provider. | `src/frontend/hooks/useRequiredContext.ts:6-10` |
| [`OutgoingText`](hooks/useOutgoing.ts.md#interface-OutgoingText) | interface | ×5 | ×6 | A message a document sends in its chat's thread, once that is read (`ThreadView`). | `src/frontend/hooks/useOutgoing.ts:7-13` |
| [`useFollowFiles`](hooks/useFollowFiles.ts.md#interface-useFollowFiles) | function | ×5 | ×5 | Call `onChange` with the path of every file in `files`, or inside `folders`, that changes, whoever wrote it. | `src/frontend/hooks/useFollowFiles.ts:17-35` |
| [`usePageVisible`](hooks/usePolling.ts.md#interface-usePageVisible) | function | ×5 | ×5 | Whether the page is visible: not in a background browser tab or a minimized window. | `src/frontend/hooks/usePolling.ts:28-30` |
| [`usePaletteKey`](hooks/usePaletteKey.ts.md#interface-usePaletteKey) | function | ×5 | ×6 | Changes when a custom theme came to rest (`lib/theme/customTheme.ts`): for code that reads role colors itself and… | `src/frontend/hooks/usePaletteKey.ts:12-14` |
| [`usePlainKeys`](hooks/usePlainKeys.ts.md#interface-usePlainKeys) | function | ×5 | ×5 | Run the entry of the lower-case key pressed. An undefined entry leaves its key alone: use it where there is nothing to… | `src/frontend/hooks/usePlainKeys.ts:17-27` |
| [`usePreviewModels`](hooks/usePreviewModels.ts.md#interface-usePreviewModels) | function | ×5 | ×5 | How a model menu shows and picks models; outside a preview both are the plain selection. | `src/frontend/hooks/usePreviewModels.ts:22-38` |
| [`useResetOnOpen`](hooks/useResetOnChange.ts.md#interface-useResetOnOpen) | function | ×5 | ×5 | Call `reset()` during render each time `open` turns true. | `src/frontend/hooks/useResetOnChange.ts:15-17` |
| [`useRootFileDocument`](hooks/useRootFileDocument.ts.md#interface-useRootFileDocument) | function | ×5 | ×5 | Load, edit and save one file the backend serves, as `codec` reads its text. | `src/frontend/hooks/useRootFileDocument.ts:65-236` |
| [`FileLoadFailure`](hooks/useRootFileDocument.ts.md#interface-FileLoadFailure) | type | ×4 | ×5 |  | `src/frontend/hooks/useRootFileDocument.ts:13` |
| [`RUNNING_FALLBACK_MS`](hooks/useFactoryNotices.ts.md#interface-RUNNING_FALLBACK_MS) | constant | ×4 | ×4 | The slow repeat of views of running work: a killed runner writes nothing, so no notice tells that its work stopped. | `src/frontend/hooks/useFactoryNotices.ts:13` |
| [`useDebouncedSearch`](hooks/useDebouncedSearch.ts.md#interface-useDebouncedSearch) | function | ×4 | ×4 | Hits of `query` (used as given), asked once typing pauses `delayMs`; a blank query asks nothing. `hits` is null until… | `src/frontend/hooks/useDebouncedSearch.ts:10-24` |
| [`useDebouncedValue`](hooks/useDebouncedValue.ts.md#interface-useDebouncedValue) | function | ×4 | ×4 | `value` once it has stayed unchanged for `delayMs`. | `src/frontend/hooks/useDebouncedValue.ts:6-13` |
| [`useModeLabel`](hooks/useModeLabel.ts.md#interface-useModeLabel) | function | ×4 | ×4 | Announce `label` to the host through `onModeLabel` whenever `label` changes or `enabled` turns true. | `src/frontend/hooks/useModeLabel.ts:6-9` |
| [`useOutsidePress`](hooks/useOutsidePress.ts.md#interface-useOutsidePress) | function | ×4 | ×4 | Call `onOutside` on a document press outside `ref` while `active`; no Escape handling. | `src/frontend/hooks/useOutsidePress.ts:7-15` |
| [`useResourceFamily`](hooks/useResource.ts.md#interface-useResourceFamily) | function | ×4 | ×4 | Values of `family`'s members under `keys`, the loaded ones only, the same object while none changed. Loads while… | `src/frontend/hooks/useResource.ts:95-101` |
| [`useTwoFingerGesture`](hooks/useTwoFingerGesture.ts.md#interface-useTwoFingerGesture) | function | ×4 | ×4 | Two-finger pinch-zoom + pan, the one touch behaviour shared by every canvas. Pointer events, not TouchEvents: some… | `src/frontend/hooks/useTwoFingerGesture.ts:22-93` |
| [`TEXT_CODEC`](hooks/useRootFileDocument.ts.md#interface-TEXT_CODEC) | constant | ×3 | ×3 | Plain text documents edit the stored text itself. | `src/frontend/hooks/useRootFileDocument.ts:22` |
| [`isRefusedOverStored`](hooks/useRootFileDocument.ts.md#interface-isRefusedOverStored) | function | ×3 | ×3 | Whether a write failed because the store holds text it cannot merge with the written one. | `src/frontend/hooks/useRootFileDocument.ts:43-45` |
| [`useDocumentChat`](hooks/useDocumentChat.ts.md#interface-useDocumentChat) | function | ×3 | ×3 | The chat of `path` (`openWorkbenchChat`): the thread `binding` names, else the file's active one, else a new one. | `src/frontend/hooks/useDocumentChat.ts:87-171` |
| [`useEscapeWithin`](hooks/useEscapeLayer.ts.md#interface-useEscapeWithin) | function | ×3 | ×4 | Keep an Escape pressed inside `boxRef` from the layers beneath while `active`, and leave it to the key handlers in the… | `src/frontend/hooks/useEscapeLayer.ts:72-74` |
| [`useFactoryNotices`](hooks/useFactoryNotices.ts.md#interface-useFactoryNotices) | function | ×3 | ×3 | Run `read` once when the reader becomes visible (page visible, app tab or view in front, `isShown`), then after each… | `src/frontend/hooks/useFactoryNotices.ts:31-72` |
| [`useIsMounted`](hooks/useIsMounted.ts.md#interface-useIsMounted) | function | ×3 | ×3 | Whether the component is still there, for what an answer that comes later may touch. | `src/frontend/hooks/useIsMounted.ts:4-11` |
| [`useLatestRequest`](hooks/useLatestRequest.ts.md#interface-useLatestRequest) | function | ×3 | ×5 | Only the latest of a series of requests may act: `run(request, onResult, onFailure?)` drops the answer of a request a… | `src/frontend/hooks/useLatestRequest.ts:11-32` |
| [`useOpenAsks`](hooks/useOpenAsks.ts.md#interface-useOpenAsks) | function | ×3 | ×3 | The open asks, oldest first; call `markAnswered` once an answer was stored. | `src/frontend/hooks/useOpenAsks.ts:38-52` |
| [`useResourceState`](hooks/useResource.ts.md#interface-useResourceState) | function | ×3 | ×3 | `resource`'s value, undefined until loaded, and why its first read failed. Loads while `enabled` and still unloaded. | `src/frontend/hooks/useResource.ts:39-43` |
| [`useStoredJson`](hooks/useStoredJson.ts.md#interface-useStoredJson) | function | ×3 | ×4 | JSON value under `key` in `localStorage`, kept in sync across components and tabs. | `src/frontend/hooks/useStoredJson.ts:24-31` |
| [`useStoredString`](hooks/useStoredString.ts.md#interface-useStoredString) | function | ×3 | ×4 | The `localStorage` string under `key` (null when missing or `key` is null), kept in sync across components and tabs.… | `src/frontend/hooks/useStoredString.ts:26-32` |
| [`useViewportReframe`](hooks/useViewportReframe.ts.md#interface-useViewportReframe) | function | ×3 | ×3 | Keep the world point at the center of a top-left pinned viewport centered while its frame resizes, and magnify it with… | `src/frontend/hooks/useViewportReframe.ts:26-59` |
| [`DocumentChat`](hooks/useDocumentChat.ts.md#interface-DocumentChat) | interface | ×2 | ×3 | What `DocumentChat` and the chat's owner share about one file's chat thread. | `src/frontend/hooks/useDocumentChat.ts:37-56` |
| [`DocumentCodec`](hooks/useRootFileDocument.ts.md#interface-DocumentCodec) | interface | ×2 | ×2 | Stored text to and from the edited value. Pass a module constant, the hook's callbacks depend on it. | `src/frontend/hooks/useRootFileDocument.ts:16-19` |
| [`useCameraGestures`](hooks/useCameraGestures.ts.md#interface-useCameraGestures) | function | ×2 | ×2 |  | `src/frontend/hooks/useCameraGestures.ts:39-185` |
| [`useLatexBuild`](hooks/useLatexBuild.ts.md#interface-useLatexBuild) | function | ×2 | ×2 | Build the project's `root` `.tex` on demand, and again whenever a file in its `folder` changes. | `src/frontend/hooks/useLatexBuild.ts:47-74` |
| [`useOutgoing`](hooks/useOutgoing.ts.md#interface-useOutgoing) | function | ×2 | ×2 | `isOpen` is whether the chat shows. One closed before it could send, or that failed to open for the reason `failure`,… | `src/frontend/hooks/useOutgoing.ts:27-50` |
| [`useSelectionAction`](hooks/useSelectionAction.ts.md#interface-useSelectionAction) | function | ×2 | ×2 | The text selection inside `containerRef` as `read` interprets it, for a floating action such as `PassageActions`. | `src/frontend/hooks/useSelectionAction.ts:19-57` |
| [`useTopLayer`](hooks/useTopLayer.ts.md#interface-useTopLayer) | function | ×2 | ×2 | Keep the menu, the second child of `wrapper` after its trigger, above everything while `open`. Call it after whatever… | `src/frontend/hooks/useTopLayer.ts:11-49` |
| [`useUndoRedoKeys`](hooks/useUndoRedoKeys.ts.md#interface-useUndoRedoKeys) | function | ×2 | ×2 | Ctrl/Cmd+Z undoes, Ctrl/Cmd+Shift+Z and Ctrl/Cmd+Y redo, while `enabled` and only for presses whose target… | `src/frontend/hooks/useUndoRedoKeys.ts:10-31` |
| [`LatexBuildState`](hooks/useLatexBuild.ts.md#interface-LatexBuildState) | interface | ×1 | ×2 |  | `src/frontend/hooks/useLatexBuild.ts:20-27` |
| [`lastLineBounds`](hooks/useSelectionAction.ts.md#interface-lastLineBounds) | function | ×1 | ×2 | Bounds of the last line `range` selects, where a floating action goes. | `src/frontend/hooks/useSelectionAction.ts:7-9` |
| [`loadFailureOf`](hooks/useRootFileDocument.ts.md#interface-loadFailureOf) | function | ×1 | ×1 | Why a failed read of a file could not load it. | `src/frontend/hooks/useRootFileDocument.ts:48-54` |
| [`openChatOn`](hooks/useDocumentChat.ts.md#interface-openChatOn) | function | ×1 | ×1 | Open the chat of `path` on `threadId`. One the user or the engine no longer has falls back to the file's active thread. | `src/frontend/hooks/useDocumentChat.ts:27-34` |
| [`prefersReducedMotion`](hooks/useCameraGestures.ts.md#interface-prefersReducedMotion) | constant | ×1 | ×1 |  | `src/frontend/hooks/useCameraGestures.ts:24` |
| [`useBusyCount`](hooks/useBusyCount.ts.md#interface-useBusyCount) | function | ×1 | ×1 | Count of in-flight `track`ed tasks: `busy` while at least one runs, whether it resolves or throws. | `src/frontend/hooks/useBusyCount.ts:6-17` |
| [`useConnectionState`](hooks/useConnectionState.ts.md#interface-useConnectionState) | function | ×1 | ×1 | The aggregate state of the data layer's streams; `open` on the server and before hydration. | `src/frontend/hooks/useConnectionState.ts:11-13` |
| [`useDebouncedCall`](hooks/useDebouncedSave.ts.md#interface-useDebouncedCall) | function | ×1 | ×1 | Run the latest scheduled action once `delayMs` passed without another `schedule`, for sources that change outside React… | `src/frontend/hooks/useDebouncedSave.ts:12-37` |
| [`useDebouncedSave`](hooks/useDebouncedSave.ts.md#interface-useDebouncedSave) | function | ×1 | ×1 | Autosave `value` once it has been quiet for `delayMs`, and once more on unmount. | `src/frontend/hooks/useDebouncedSave.ts:45-62` |
| [`useIsBackendDown`](hooks/useConnectionState.ts.md#interface-useIsBackendDown) | function | ×1 | ×1 | Whether the backend itself is down, not just one stream. | `src/frontend/hooks/useConnectionState.ts:21-46` |
| [`useRefusedOutgoing`](hooks/useOutgoing.ts.md#interface-useRefusedOutgoing) | function | ×1 | ×2 | Gives `outgoing` back when the chat it waits for `hasFailed` to open. | `src/frontend/hooks/useOutgoing.ts:22-24` |
| [`useSmoothText`](hooks/useSmoothText.ts.md#interface-useSmoothText) | function | ×1 | ×1 | `text` growing steadily while it streams in, instead of jumping with every update; whole as soon as it has caught up. | `src/frontend/hooks/useSmoothText.ts:18-32` |
| [`useSpeechInput`](hooks/useSpeechInput.ts.md#interface-useSpeechInput) | function | ×1 | ×1 | Dictate into `text` through the backend's voxtype. | `src/frontend/hooks/useSpeechInput.ts:165-291` |
| [`useWheelGestures`](hooks/useWheelGestures.ts.md#interface-useWheelGestures) | function | ×1 | ×1 | Pans with a trackpad's two fingers, zooms at the pointer with its pinch, ctrl+wheel or a mouse wheel. The callbacks… | `src/frontend/hooks/useWheelGestures.ts:41-84` |
| [`writeStoredString`](hooks/useStoredString.ts.md#interface-writeStoredString) | function | ×1 | ×1 | Store `value` under `key` (null removes it) and notify every `useStoredString` reader in this tab. | `src/frontend/hooks/useStoredString.ts:19-23` |

**`useEscapeLayer`** · `src/frontend/hooks/useEscapeLayer.ts:62-64` · function · ×37 files · ×39 uses

```ts
export function useEscapeLayer(onEscape: () => void, active = true)
```

Give Escape to `onEscape` while `active` and its tab is the active one: the most recently activated layer wins, and nothing underneath sees the key.

- A modal registers when it opens, an inline form inside it registers when editing starts, so the form closes first

**`useEventListener`** · `src/frontend/hooks/useEventListener.ts:8` · function · ×37 files · ×71 uses

```ts
export function useEventListener<K extends keyof WindowEventMap>(target: "window", type: K, handler: (event: WindowEventMap[K]) => void, options?: ListenerOptions): void
```

Listen to `type` on `window`, `document` or the element in a ref while `active`, always calling the latest `handler`. A ref target subscribes to the element mounted when the effect runs.

**`useLoaded`** · `src/frontend/hooks/useLoaded.ts:8-14` · function · ×30 files · ×32 uses

```ts
export function useLoaded<K, T>(key: K | null, load: (key: K) => Promise<T>): { value: T | undefined; error: unknown }
```

What `load(key)` resolved for the current `key` and `load`. `value` is undefined while it loads, after it failed and for a null key.
 `error` is the failure of the current read, else null. A result for an earlier key or load is dropped. Pass a stable `load`.

**`useStore`** · `src/frontend/hooks/useStore.ts:7-10` · function · ×25 files · ×40 uses

```ts
export function useStore<T, S = T>(store: Pick<Store<T>, "get" | "subscribe">, select: (value: T) => S = (value) => value as unknown as S): S
```

`select(value)` of `store`, re-rendering when it changes. `select` returns a primitive or a reference the value holds, never a new object.

**`useNowMs`** · `src/frontend/hooks/useNowMs.ts:6-14` · function · ×20 files · ×23 uses

```ts
export function useNowMs(intervalMs = 60_000, active = true): number
```

Current time in ms, renewed every `intervalMs` while `active` (by default every minute, so rows age without a refetch).

**`useAsyncAction`** · `src/frontend/hooks/useAsyncAction.ts:7-31` · function · ×19 files · ×22 uses

```ts
export function useAsyncAction<A extends unknown[]>(action: (...args: A) => Promise<unknown>, fallback: string | ((...args: A) => string)): {
  run: (...args: A) => Promise<boolean>
  pending: boolean
  error: string
  setError: (message: string) => void
}
```

Run `action` with pending and error state; `run` resolves false when it threw, `error` is "" when none. A function `fallback` builds the message from the call's arguments.

**`useResourceOnMount`** · `src/frontend/hooks/useResource.ts:51-70` · function · ×19 files · ×31 uses

```ts
export function useResourceOnMount<T>(resource: Resource<T>): { value: T | undefined; error: string | null; retry: () => void }
```

`resource`'s value, loaded on every mount even when held; `error` is that load's failure, cleared once a load succeeds, `retry` loads again.

**`useResource`** · `src/frontend/hooks/useResource.ts:46-48` · function · ×18 files · ×21 uses

```ts
export function useResource<T>(label: string | null, resource: Resource<T>, enabled = true): T | undefined
```

`resource`'s value, undefined until loaded. Loads while `enabled` and still unloaded.

**`usePolling`** · `src/frontend/hooks/usePolling.ts:39-67` · function · ×14 files · ×15 uses

```ts
export function usePolling(load: (signal: AbortSignal) => Promise<unknown> | void, { intervalMs, active = true, refreshOnFocus = false, runWhileHidden = false, restartKey }: PollingOptions): void
```

Run `load` at once and then every `intervalMs` while polling, never twice at the same time.

- Each start (activation, `intervalMs` or `restartKey` change, the page showing again) begins with a run and a fresh in-flight guard
- `load` gets a signal that aborts when that polling run stops, so a late result can be dropped
- The latest `load` is always called, so it may be an inline closure

**`useResetOnChange`** · `src/frontend/hooks/useResetOnChange.ts:6-12` · function · ×14 files · ×18 uses

```ts
export function useResetOnChange<T>(value: T, reset: (value: T) => void): void
```

Call `reset(value)` during render whenever `value` changes, the render-time alternative to an effect.

**`useThemeName`** · `src/frontend/hooks/useThemeName.ts:14-16` · function · ×10 files · ×12 uses

```ts
export function useThemeName(): ThemeName
```

Active theme from the `<html>` class, re-rendering only when it flips.

**`useElementSize`** · `src/frontend/hooks/useElementSize.ts:15-33` · function · ×9 files · ×10 uses

```ts
export function useElementSize(ref: RefObject<HTMLElement | null> | HTMLElement | null, initial: Size = ZERO_SIZE): Size
```

Rounded rendered size of the element mounted in `ref`, measured before paint and tracked with a `ResizeObserver`; `initial` until the first measurement.
A resize commits synchronously (`flushSync`) inside the observer callback, which runs before paint: layouts derived from the size (the composer dock's lift) never show one frame stale, e.g. while zooming.
`ref` may also be the element itself, from a callback ref kept in state.

**`useLoadWhile`** · `src/frontend/hooks/useLoadWhile.ts:12-25` · function · ×8 files · ×11 uses

```ts
export function useLoadWhile<T>(active: boolean, load: () => Promise<T>, onValue: (value: T) => void, onError?: (cause: unknown) => void): void
```

Run `load` each time `active` turns true (or `load` changes while active) and hand its result to `onValue`, or its failure to `onError`.

- A result arriving after `active` turned false, `load` changed or the component unmounted is dropped
- Pass a stable `load` (a module function or a `useCallback` over its inputs); `onValue` and `onError` may be inline
- Without `onError` a failure is ignored

**`useFactoryRead`** · `src/frontend/hooks/useFactoryRead.ts:29-46` · function · ×7 files · ×10 uses

```ts
export function useFactoryRead<A extends FactoryReadAction>(
  declared: FactoryViewRead<A> | null,
  { isShown = true }: FactoryReadOptions = {},
): { answer: FactoryReadAnswers[A] | undefined; error: string | null; errorCode: string | null; refresh: () => Promise<void> }
```

The answer of a view's declared read (null reads nothing), kept current while the reader is visible: page visible, app
tab or view in front, `isShown`.

- A failed read keeps the last `answer` and sets `error`, with the factory's own word for it in `errorCode`; the next good one clears both
- `refresh` settles once a read begun after the call ended, and never rejects

**`useRequiredContext`** · `src/frontend/hooks/useRequiredContext.ts:6-10` · function · ×6 files · ×7 uses

```ts
export function useRequiredContext<T>(context: Context<T | null>, message: string): T
```

Value of `context`, throwing `message` when used outside its provider.

**`OutgoingText`** · `src/frontend/hooks/useOutgoing.ts:7-13` · interface · ×5 files · ×6 uses

```ts
export interface OutgoingText
```

A message a document sends in its chat's thread, once that is read (`ThreadView`).

**`useFollowFiles`** · `src/frontend/hooks/useFollowFiles.ts:17-35` · function · ×5 files · ×5 uses

```ts
export function useFollowFiles(files: readonly string[], onChange: (path: string) => void, folders: readonly string[] = []): void
```

Call `onChange` with the path of every file in `files`, or inside `folders`, that changes, whoever wrote it.

- Absolute paths are watched on disk, stored keys are not watched and hear the sync feed's change events and `announceFileChange`
- A folder reports the changed file inside it, and its own path once it is watched and once per reconnect
- A change made by this device can report too, so compare what is read with what is shown
- The latest `onChange` is always called and the arrays may be fresh each render, only their content decides what is watched

**`usePageVisible`** · `src/frontend/hooks/usePolling.ts:28-30` · function · ×5 files · ×5 uses

```ts
export function usePageVisible(): boolean
```

Whether the page is visible: not in a background browser tab or a minimized window.

**`usePaletteKey`** · `src/frontend/hooks/usePaletteKey.ts:12-14` · function · ×5 files · ×6 uses

```ts
export function usePaletteKey(): string
```

Changes when a custom theme came to rest (`lib/theme/customTheme.ts`): for code that reads role colors itself and redraws expensively.

**`usePlainKeys`** · `src/frontend/hooks/usePlainKeys.ts:17-27` · function · ×5 files · ×5 uses

```ts
export function usePlainKeys(shortcuts: Record<string, (() => void) | undefined>): void
```

Run the entry of the lower-case key pressed. An undefined entry leaves its key alone: use it where there is nothing to act on.

**`usePreviewModels`** · `src/frontend/hooks/usePreviewModels.ts:22-38` · function · ×5 files · ×5 uses

```ts
export function usePreviewModels(): PreviewModelMenu
```

How a model menu shows and picks models; outside a preview both are the plain selection.

**`useResetOnOpen`** · `src/frontend/hooks/useResetOnChange.ts:15-17` · function · ×5 files · ×5 uses

```ts
export function useResetOnOpen(open: boolean, reset: () => void): void
```

Call `reset()` during render each time `open` turns true.

**`useRootFileDocument`** · `src/frontend/hooks/useRootFileDocument.ts:65-236` · function · ×5 files · ×5 uses

```ts
export function useRootFileDocument<T>({ path, codec, write, blankWhenMissing, readBackAfterSave = false, onSaved, onFollowed }: RootFileDocumentOptions<T>)
```

Load, edit and save one file the backend serves, as `codec` reads its text.

- Saves are chained so an earlier slow write can never resolve after, and clobber, a newer one, and a followed change is read behind them, so the echo of an own write is recognised
- Follows the file (`useFollowFiles`): a change of `path` replaces the value unless it holds an unsaved edit
- The caller starts the first load, `reload()` in an effect. One that calls `setValue` is mounted once per path: an edit belongs to the file it was made in
- Any failure of the first load except a tolerated 404 leaves `value` null, so nothing can save a blank document over the stored file
- While `loadError` is set the caller must not save: `value` may be older than what the file holds now

**`FileLoadFailure`** · `src/frontend/hooks/useRootFileDocument.ts:13` · type · ×4 files · ×5 uses

```ts
export type FileLoadFailure
```

**`RUNNING_FALLBACK_MS`** · `src/frontend/hooks/useFactoryNotices.ts:13` · constant · ×4 files · ×4 uses

```ts
export const RUNNING_FALLBACK_MS
```

The slow repeat of views of running work: a killed runner writes nothing, so no notice tells that its work stopped.

**`useDebouncedSearch`** · `src/frontend/hooks/useDebouncedSearch.ts:10-24` · function · ×4 files · ×4 uses

```ts
export function useDebouncedSearch<T>(query: string, search: (query: string, signal: AbortSignal) => Promise<T[]>, delayMs = 200): { hits: T[] | null; error: string }
```

Hits of `query` (used as given), asked once typing pauses `delayMs`; a blank query asks nothing.
`hits` is null until the answer for this exact query is in, a superseded request is aborted. `search` must be stable.

**`useDebouncedValue`** · `src/frontend/hooks/useDebouncedValue.ts:6-13` · function · ×4 files · ×4 uses

```ts
export function useDebouncedValue<T>(value: T, delayMs: number): T
```

`value` once it has stayed unchanged for `delayMs`.

**`useModeLabel`** · `src/frontend/hooks/useModeLabel.ts:6-9` · function · ×4 files · ×4 uses

```ts
export function useModeLabel(label: string, enabled: boolean, onModeLabel?: (label: string) => void): void
```

Announce `label` to the host through `onModeLabel` whenever `label` changes or `enabled` turns true.

**`useOutsidePress`** · `src/frontend/hooks/useOutsidePress.ts:7-15` · function · ×4 files · ×4 uses

```ts
export function useOutsidePress(
  ref: RefObject<HTMLElement | null>,
  onOutside: () => void,
  { active = true, event = "mousedown", capture = false }: { active?: boolean; event?: "mousedown" | "pointerdown"; capture?: boolean } = {},
)
```

Call `onOutside` on a document press outside `ref` while `active`; no Escape handling.

**`useResourceFamily`** · `src/frontend/hooks/useResource.ts:95-101` · function · ×4 files · ×4 uses

```ts
export function useResourceFamily<T>(label: string | null, family: ResourceFamily<T>, keys: readonly string[], enabled = true): Readonly<Record<string, T>>
```

Values of `family`'s members under `keys`, the loaded ones only, the same object while none changed. Loads while `enabled` and one is unloaded.

**`useTwoFingerGesture`** · `src/frontend/hooks/useTwoFingerGesture.ts:22-93` · function · ×4 files · ×4 uses

```ts
export function useTwoFingerGesture<S>(ref: RefObject<HTMLElement | null>, options: TwoFingerOptions<S>)
```

Two-finger pinch-zoom + pan, the one touch behaviour shared by every canvas.
Pointer events, not TouchEvents: some Linux browsers (Firefox) never deliver
TouchEvents though touch pointer events fire fine. Observe-only, so one-finger
interaction underneath is untouched.

**`TEXT_CODEC`** · `src/frontend/hooks/useRootFileDocument.ts:22` · constant · ×3 files · ×3 uses

```ts
export const TEXT_CODEC: DocumentCodec<string>
```

Plain text documents edit the stored text itself.

**`isRefusedOverStored`** · `src/frontend/hooks/useRootFileDocument.ts:43-45` · function · ×3 files · ×3 uses

```ts
export function isRefusedOverStored(error: unknown): boolean
```

Whether a write failed because the store holds text it cannot merge with the written one.

**`useDocumentChat`** · `src/frontend/hooks/useDocumentChat.ts:87-171` · function · ×3 files · ×3 uses

```ts
export function useDocumentChat(path: string, lead: (cwd: string) => string, binding?: DocumentChatBinding, enabled = true): DocumentChat
```

The chat of `path` (`openWorkbenchChat`): the thread `binding` names, else the file's active one, else a new one.

- The backend links every thread to `path`, so every device reopens the same thread and lists the same ones
- `lead(cwd)`, given the folder the thread runs in (an attached one runs where it began), names the file to a thread without a user message (`File:`, `Project:`, `Canvas:`), and once more to a thread `path` moved to (a renamed file, `markWorkbenchChatInformed`).
  A PDF's lead also names its extracted text (`Text: <path>`, G3), a LaTeX chat's the template sets (`Templates: <path>`); while a PDF's text is extracted the chat is `pending` and polls until it is ready
- A thread the item names that the user or the engine no longer has (404) falls back to the file's active one
- Nothing opens (no thread starts) while `enabled` is false, e.g. while a workbench's chat drawer is closed. A thread already open stays

**`useEscapeWithin`** · `src/frontend/hooks/useEscapeLayer.ts:72-74` · function · ×3 files · ×4 uses

```ts
export function useEscapeWithin(boxRef: RefObject<HTMLElement | null>, active: boolean)
```

Keep an Escape pressed inside `boxRef` from the layers beneath while `active`, and leave it to the key handlers in the box.

- For a box that closes something on Escape itself, after the menus open in it had their turn
- Pressed outside the box, Escape goes to the layers beneath as if this one were not there

**`useFactoryNotices`** · `src/frontend/hooks/useFactoryNotices.ts:31-72` · function · ×3 files · ×3 uses

```ts
export function useFactoryNotices(
  read: () => Promise<unknown> | void,
  { topics, isShown = true, fallbackMs = null }: FactoryNoticesOptions,
): void
```

Run `read` once when the reader becomes visible (page visible, app tab or view in front, `isShown`), then after each notice of
its topics, never twice at the same time.

- `read` must return its promise: the next run waits for it
- Other topics cause one run, an equal list in a new array or another `fallbackMs` none
- The latest `read` is always called, so it may be an inline closure

**`useIsMounted`** · `src/frontend/hooks/useIsMounted.ts:4-11` · function · ×3 files · ×3 uses

```ts
export function useIsMounted(): RefObject<boolean>
```

Whether the component is still there, for what an answer that comes later may touch.

**`useLatestRequest`** · `src/frontend/hooks/useLatestRequest.ts:11-32` · function · ×3 files · ×5 uses

```ts
export function useLatestRequest()
```

Only the latest of a series of requests may act: `run(request, onResult, onFailure?)` drops the answer of a request a later `run` or `cancel()` overtook.

- `onResult` gets the answer, `onFailure` the failure of the latest request, neither runs for an overtaken one
- `run` resolves whether `onResult` ran. Without `onFailure` it rejects with the request's failure, overtaken or not

**`useOpenAsks`** · `src/frontend/hooks/useOpenAsks.ts:38-52` · function · ×3 files · ×3 uses

```ts
export function useOpenAsks({ isShown = true }: { isShown?: boolean } = {}): {
  asks: readonly Ask[]
  markAnswered: (askId: string) => void
}
```

The open asks, oldest first; call `markAnswered` once an answer was stored.

**`useResourceState`** · `src/frontend/hooks/useResource.ts:39-43` · function · ×3 files · ×3 uses

```ts
export function useResourceState<T>(label: string | null, resource: Resource<T>, enabled = true): { value: T | undefined; error: string | null }
```

`resource`'s value, undefined until loaded, and why its first read failed. Loads while `enabled` and still unloaded.

**`useStoredJson`** · `src/frontend/hooks/useStoredJson.ts:24-31` · function · ×3 files · ×4 uses

```ts
export function useStoredJson<T>(key: string, parse: (raw: unknown) => T): [T, (update: (latest: T) => T) => void]
```

JSON value under `key` in `localStorage`, kept in sync across components and tabs.

- `parse` validates the decoded JSON (undefined when missing or malformed) into a `T`; pass a stable function
- `update` re-reads storage first, so a write from another tab since the last render is not lost
- `T` must survive `JSON.stringify`

**`useStoredString`** · `src/frontend/hooks/useStoredString.ts:26-32` · function · ×3 files · ×4 uses

```ts
export function useStoredString(key: string | null): [string | null, (next: string | null) => void]
```

The `localStorage` string under `key` (null when missing or `key` is null), kept in sync across components and tabs. Setting null removes it.

**`useViewportReframe`** · `src/frontend/hooks/useViewportReframe.ts:26-59` · function · ×3 files · ×3 uses

```ts
export function useViewportReframe(ref: RefObject<HTMLElement | null>, { hostScale, ready, read, write }: ReframeOptions): void
```

Keep the world point at the center of a top-left pinned viewport centered while its frame resizes, and magnify it with the host's zoom.

- Both re-project from the frame size the current camera was set for, which this hook records
- Host zoom runs in a layout effect, before the `ResizeObserver` sees the frame its host already resized, so the resize is not applied twice

**`DocumentChat`** · `src/frontend/hooks/useDocumentChat.ts:37-56` · interface · ×2 files · ×3 uses

```ts
export interface DocumentChat
```

What `DocumentChat` and the chat's owner share about one file's chat thread.

**`DocumentCodec`** · `src/frontend/hooks/useRootFileDocument.ts:16-19` · interface · ×2 files · ×2 uses

```ts
export interface DocumentCodec<T>
```

Stored text to and from the edited value. Pass a module constant, the hook's callbacks depend on it.

**`useCameraGestures`** · `src/frontend/hooks/useCameraGestures.ts:39-185` · function · ×2 files · ×2 uses

```ts
export function useCameraGestures(boxRef: RefObject<HTMLElement | null>, options: CameraGestureOptions)
```

**`useLatexBuild`** · `src/frontend/hooks/useLatexBuild.ts:47-74` · function · ×2 files · ×2 uses

```ts
export function useLatexBuild(root: string | null, { folder }: { folder: string }): LatexBuildState & { trigger: () => Promise<void> }
```

Build the project's `root` `.tex` on demand, and again whenever a file in its `folder` changes.

- `trigger()` resolves when a build started after the call has finished, builds never overlap and extra triggers collapse into one follow-up
- Without a `root` nothing builds and nothing is followed
- A failed build keeps the last good PDF, an error reply is a result with `ok: false`, a failed request a `failure`
- Another `root` starts clean: the old PDF is gone and an answer of an old build is dropped
- A change of any file in the `folder` (an open buffer, a `.bib`, an image, an edit of the agent, a shell or another device) triggers a build, build output does not

**`useOutgoing`** · `src/frontend/hooks/useOutgoing.ts:27-50` · function · ×2 files · ×2 uses

```ts
export function useOutgoing({ isOpen, open, failure = null }: { isOpen: boolean; open: () => void; failure?: string | null }): Outgoing
```

`isOpen` is whether the chat shows. One closed before it could send, or that failed to open for the reason `failure`, sends nothing.

**`useSelectionAction`** · `src/frontend/hooks/useSelectionAction.ts:19-57` · function · ×2 files · ×2 uses

```ts
export function useSelectionAction<T>(
  containerRef: RefObject<HTMLElement | null>,
  read: (container: HTMLElement) => T | null,
  { live = false }: { live?: boolean } = {},
): { selected: T | null; clear: () => void }
```

The text selection inside `containerRef` as `read` interprets it, for a floating action such as `PassageActions`.

- Captured on pointer or key release inside the container
- Default: only a selection changed since the last capture counts, so a click that keeps it (a scrollbar) does not re-read, and a release `read` rejects keeps the previous value
- `live`: every selection change and every release re-reads, and a rejected read clears
- Cleared when the selection collapses, and on scroll or resize, which would strand the action

**`useTopLayer`** · `src/frontend/hooks/useTopLayer.ts:11-49` · function · ×2 files · ×2 uses

```ts
export function useTopLayer(wrapper: RefObject<HTMLElement | null>, open: boolean)
```

Keep the menu, the second child of `wrapper` after its trigger, above everything while `open`. Call it after whatever else places the menu.

**`useUndoRedoKeys`** · `src/frontend/hooks/useUndoRedoKeys.ts:10-31` · function · ×2 files · ×2 uses

```ts
export function useUndoRedoKeys(
  undo: () => void,
  redo: () => void,
  enabled: boolean,
  isOwnTarget: (target: EventTarget | null) => boolean = () => true,
)
```

Ctrl/Cmd+Z undoes, Ctrl/Cmd+Shift+Z and Ctrl/Cmd+Y redo, while `enabled` and only for presses whose target `isOwnTarget` accepts.

**`LatexBuildState`** · `src/frontend/hooks/useLatexBuild.ts:20-27` · interface · ×1 files · ×2 uses

```ts
export interface LatexBuildState
```

**`lastLineBounds`** · `src/frontend/hooks/useSelectionAction.ts:7-9` · function · ×1 files · ×2 uses

```ts
export function lastLineBounds(range: Range): DOMRect
```

Bounds of the last line `range` selects, where a floating action goes.

**`loadFailureOf`** · `src/frontend/hooks/useRootFileDocument.ts:48-54` · function · ×1 files · ×1 uses

```ts
export function loadFailureOf(error: unknown): FileLoadFailure
```

Why a failed read of a file could not load it.

**`openChatOn`** · `src/frontend/hooks/useDocumentChat.ts:27-34` · function · ×1 files · ×1 uses

```ts
export async function openChatOn(path: string, threadId: string | undefined): Promise<OpenedWorkbenchChat>
```

Open the chat of `path` on `threadId`. One the user or the engine no longer has falls back to the file's active thread.

**`prefersReducedMotion`** · `src/frontend/hooks/useCameraGestures.ts:24` · constant · ×1 files · ×1 uses

```ts
export const prefersReducedMotion
```

**`useBusyCount`** · `src/frontend/hooks/useBusyCount.ts:6-17` · function · ×1 files · ×1 uses

```ts
export function useBusyCount(): { busy: boolean; track: <T>(work: () => Promise<T>) => Promise<T> }
```

Count of in-flight `track`ed tasks: `busy` while at least one runs, whether it resolves or throws.

**`useConnectionState`** · `src/frontend/hooks/useConnectionState.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function useConnectionState(): ConnectionState
```

The aggregate state of the data layer's streams; `open` on the server and before hydration.

**`useDebouncedCall`** · `src/frontend/hooks/useDebouncedSave.ts:12-37` · function · ×1 files · ×1 uses

```ts
export function useDebouncedCall(delayMs: number, maxWaitMs?: number): { schedule: (action: () => void) => void; flush: () => void; cancel: () => void }
```

Run the latest scheduled action once `delayMs` passed without another `schedule`, for sources that change outside React state.

- With `maxWaitMs`, a source that never goes quiet still runs once that long after its first unrun `schedule`
- `flush()` runs a pending action now, `cancel()` drops it, both do nothing when none is pending
- Nothing is dropped on unmount, the owner cancels or flushes in its own cleanup (a cleanup here would run first and drop what the owner flushes)

**`useDebouncedSave`** · `src/frontend/hooks/useDebouncedSave.ts:45-62` · function · ×1 files · ×1 uses

```ts
export function useDebouncedSave<T>(value: T | null, save: (value: T, force: boolean) => void, delayMs: number): (force?: boolean) => void
```

Autosave `value` once it has been quiet for `delayMs`, and once more on unmount.

- `save(value, force)` runs with `force` false for the autosave and the unmount flush; the debounce cleanup alone would drop the last edits
- Returns `flush(force)` for explicit saves such as a shortcut

**`useIsBackendDown`** · `src/frontend/hooks/useConnectionState.ts:21-46` · function · ×1 files · ×1 uses

```ts
export function useIsBackendDown(): boolean
```

Whether the backend itself is down, not just one stream.

The aggregate state is the worst of all streams, so a single failing one only triggers the check: the backend counts
as down when it also leaves a request unanswered. Nothing is polled while every stream is up.

**`useRefusedOutgoing`** · `src/frontend/hooks/useOutgoing.ts:22-24` · function · ×1 files · ×2 uses

```ts
export function useRefusedOutgoing(outgoing: OutgoingText | null, hasFailed: boolean)
```

Gives `outgoing` back when the chat it waits for `hasFailed` to open.

**`useSmoothText`** · `src/frontend/hooks/useSmoothText.ts:18-32` · function · ×1 files · ×1 uses

```ts
export function useSmoothText(text: string): string
```

`text` growing steadily while it streams in, instead of jumping with every update; whole as soon as it has caught up.

A text first seen shows whole, so does one that changed other than by growing, and every one under reduced motion.

**`useSpeechInput`** · `src/frontend/hooks/useSpeechInput.ts:165-291` · function · ×1 files · ×1 uses

```ts
export function useSpeechInput(text: string, setText: (text: string) => void, onResult?: () => void)
```

Dictate into `text` through the backend's voxtype.

- Recording runs until toggled off, `preview` meanwhile streams the transcript
- Each pause closes a segment that is transcribed once; its text is final
- On stop the last segment is transcribed and all segments are appended to `text`, then `onResult` runs

**`useWheelGestures`** · `src/frontend/hooks/useWheelGestures.ts:41-84` · function · ×1 files · ×1 uses

```ts
export function useWheelGestures(boxRef: RefObject<HTMLElement | null>, { isEnabled = true, isZoomOnly = false, ignoreTarget, onPan, onZoom }: {
  isEnabled?: boolean
  /** Leaves a wheel without ctrl to the page around the surface, which then keeps scrolling. */
  isZoomOnly?: boolean
  /** A wheel over a target for which this returns true belongs to something nested and is left alone. */
  ignoreTarget?: (target: Element) => boolean
  onPan: (delta: Point) => void
  onZoom: (factor: number, anchor: Point) => void
})
```

Pans with a trackpad's two fingers, zooms at the pointer with its pinch, ctrl+wheel or a mouse wheel. The callbacks must be stable: a new one starts a new gesture.

**`writeStoredString`** · `src/frontend/hooks/useStoredString.ts:19-23` · function · ×1 files · ×1 uses

```ts
export function writeStoredString(key: string, value: string | null): void
```

Store `value` under `key` (null removes it) and notify every `useStoredString` reader in this tab.
