# `src/frontend/hooks`

Reusable React hooks of the web frontend: loading, saving, following files, input handling and measuring for any screen.

Screens on desktop and phone need the same behaviour in many places: dropping answers that arrive too late, saving after a pause, reacting when an agent edits an open file, closing only the innermost overlay on Escape. These hooks solve such problems once, so feature views and shared components do not each repeat the pitfalls. Backend data comes through the frontend's data layer in `lib/client`, which also holds what several views share.

Many hooks stand alone, and others build on them: repeating reads on `usePolling.ts`, and the pan and zoom of a surface (`useCameraGestures.ts`) on the wheel and two-finger hooks. Those two gesture hooks are thin: the gestures themselves, palm rejection included, are in `lib/wheelGestures.ts` and `lib/twoFingerGesture.ts`, which work without React. File following (`useFollowFiles.ts`) joins the disk watch with the backend's change feed and the changes this device announces, and tells the file editing hook (`useRootFileDocument.ts`), the read-only following hook (`useFollowedFile.ts`) and the LaTeX build hook (`useLatexBuild.ts`), among others, what changed. The editing hook shows the new text unless there are unsaved edits, and runs the saves and reads of one file one at a time, so an older save does not land after a newer one; after a failed first read it saves nothing, unless the file is missing and the caller lets it start blank. An editor that stays open through a rename of its file tells a rename from another file with `useEditorPath.ts`. The read-only hook keeps the last content it read of a file while the next read runs or when it fails. The build hook starts a build, or queues one follow-up while a build runs. State shared beyond one component includes the page-wide stack of Escape layers, the polling timers that several readers of one load share, and values kept in browser storage.

Beside the hooks, `lazyView.tsx` loads a view's code when it is first rendered and shows it as soon as the code is there; it is used instead of `next/dynamic` where React's late reveal of suspended content would delay a view.

## Boundaries

- Inside the frontend, imports reach only `contexts/` and `lib/`; `components/`, `features/` and `app/` use these hooks and are not imported by them
- `contexts/` and `lib/settings/` import hooks from here while hooks import from `contexts/` and `lib/`, so a new import in either direction can close a cycle

## Where to change

- Change how open files and builds react when an agent, a shell or another device edits a file: `src/frontend/hooks/useFollowFiles.ts`, `src/frontend/hooks/useFollowedFile.ts`, `src/frontend/hooks/useLatexBuild.ts`, `src/frontend/hooks/useRootFileDocument.ts`
- Fix lost, repeated or out-of-order saves in an editor: `src/frontend/hooks/useDebouncedSave.ts`, `src/frontend/hooks/useRootFileDocument.ts`
- Change how shared backend data is first loaded and how a failed load is shown or retried: `src/frontend/hooks/useResource.ts`
- Fix a view that shows the answer of an earlier request or key: `src/frontend/hooks/useDebouncedSearch.ts`, `src/frontend/hooks/useLatestRequest.ts`, `src/frontend/hooks/useLoadWhile.ts`, `src/frontend/hooks/useLoaded.ts`
- Change how menus, dialogs and overlays are dismissed or kept above floating views: `src/frontend/hooks/useEscapeLayer.ts`, `src/frontend/hooks/useOutsidePress.ts`, `src/frontend/hooks/useTopLayer.ts`
- Change how a view uses wheel, trackpad or touch pan and zoom, or how an embedded canvas keeps its centre: `src/frontend/hooks/useCameraGestures.ts`, `src/frontend/hooks/useTwoFingerGesture.ts`, `src/frontend/hooks/useViewportReframe.ts`, `src/frontend/hooks/useWheelGestures.ts`

## Parent

- [`src/frontend/`](../frontend.md)

## Contents

| Name                                                        | Description |
| ----------------------------------------------------------- | --- |
| [`lazyView.tsx`](hooks/lazyView.tsx.md)                     | A view whose code is loaded when it is first rendered, and which shows as soon as that code is there. |
| [`useAsyncAction.ts`](hooks/useAsyncAction.ts.md)           | React hook that runs an async action and tracks whether it is pending and why it last failed |
| [`useBusyCount.ts`](hooks/useBusyCount.ts.md)               | React hook that reports busy while at least one of several overlapping async tasks is running |
| [`useCameraGestures.ts`](hooks/useCameraGestures.ts.md)     | Turns wheel, trackpad, touch and drag input into pan and zoom of a zoomable surface, with smooth motion. |
| [`useConnectionState.ts`](hooks/useConnectionState.ts.md)   | React hooks that tell components how healthy the backend connection is and whether the backend is down |
| [`useDebouncedSave.ts`](hooks/useDebouncedSave.ts.md)       | React hooks that delay an action until input goes quiet, and autosave a value on that basis |
| [`useDebouncedSearch.ts`](hooks/useDebouncedSearch.ts.md)   | React hook that runs a search once typing pauses and returns only the hits of the current query |
| [`useDebouncedValue.ts`](hooks/useDebouncedValue.ts.md)     | React hook that returns a value only after it has stayed unchanged for a given delay |
| [`useDocumentChat.ts`](hooks/useDocumentChat.ts.md)         | React hook that opens and tracks the agent chat thread belonging to one file, LaTeX project or canvas |
| [`useEditorPath.ts`](hooks/useEditorPath.ts.md)             | Tells whether an editor's new path is its file renamed or moved on this device, which keeps the editor, or another… |
| [`useElementSize.ts`](hooks/useElementSize.ts.md)           | React hook that measures an element's rendered size and follows its resizes without a stale frame |
| [`useEscapeLayer.ts`](hooks/useEscapeLayer.ts.md)           | React hooks that give the Escape key to the innermost open modal, form, panel or overlay only |
| [`useEventListener.ts`](hooks/useEventListener.ts.md)       | React hook that listens to a DOM event on the window, the document or an element while active |
| [`useFactoryNotices.ts`](hooks/useFactoryNotices.ts.md)     | Re-runs a view's own read when the agent factory reports a change of its topics, only while visible. |
| [`useFactoryRead.ts`](hooks/useFactoryRead.ts.md)           | React hook through which a view reads a list of the agent factory and keeps it current while visible |
| [`useFileOpening.ts`](hooks/useFileOpening.ts.md)           | Finishes the timing of opening a file once a view shows its content, or cancels it when loading fails. |
| [`useFollowFiles.ts`](hooks/useFollowFiles.ts.md)           | React hook that reports changes to a set of files and folders, whoever made them, except moves of stored documents |
| [`useFollowedFile.ts`](hooks/useFollowedFile.ts.md)         | Reads a file for a read-only view and again whenever it changes, keeping the last content until the new one is read. |
| [`useIsHydrated.ts`](hooks/useIsHydrated.ts.md)             | Whether the page has taken over its prerendered HTML: only then may a component render a portal. |
| [`useIsMounted.ts`](hooks/useIsMounted.ts.md)               | Tells a late asynchronous answer whether its component is still on screen. |
| [`useLatestRequest.ts`](hooks/useLatestRequest.ts.md)       | React hook that lets only the newest of several overlapping requests deliver its answer |
| [`useLatexBuild.ts`](hooks/useLatexBuild.ts.md)             | React hook that builds a LaTeX project's PDF on demand and whenever a file in its folder changes |
| [`useLoadWhile.ts`](hooks/useLoadWhile.ts.md)               | React hook that loads data each time a condition turns true and drops answers that arrive too late |
| [`useLoaded.ts`](hooks/useLoaded.ts.md)                     | React hook that loads the value belonging to a key and never shows the value of an earlier key |
| [`useNowMs.ts`](hooks/useNowMs.ts.md)                       | React hook that returns the current time and renews it at an interval so shown ages stay right |
| [`useOutgoing.ts`](hooks/useOutgoing.ts.md)                 | Holds a message a document sends to its chat until the chat's thread can take it, or gives it back. |
| [`useOutsidePress.ts`](hooks/useOutsidePress.ts.md)         | React hook that calls back when the user presses outside an element, for closing menus and popovers |
| [`usePaletteKey.ts`](hooks/usePaletteKey.ts.md)             | Signals a change of the custom theme to code that draws with the app's colours itself. |
| [`usePlainKeys.ts`](hooks/usePlainKeys.ts.md)               | Provides single-key shortcuts without modifiers that do not fire while the user types or a dialog is open. |
| [`usePolling.ts`](hooks/usePolling.ts.md)                   | React hooks that repeat a load at an interval, pausing while the page is hidden, and tell whether the page is visible |
| [`usePreviewModels.ts`](hooks/usePreviewModels.ts.md)       | Makes model menus in a preview show the model that really runs and report the user's picks. |
| [`useRefreshed.ts`](hooks/useRefreshed.ts.md)               | Polls a backend value that nothing announces changes of and reports why a read failed. |
| [`useRequiredContext.ts`](hooks/useRequiredContext.ts.md)   | React hook that reads a context and throws a clear message when its provider is missing |
| [`useResetOnChange.ts`](hooks/useResetOnChange.ts.md)       | React hooks that reset a component's state during render when a value changes or a dialog opens |
| [`useResource.ts`](hooks/useResource.ts.md)                 | React hooks that subscribe components to shared backend data and trigger its reads |
| [`useRootFileDocument.ts`](hooks/useRootFileDocument.ts.md) | React hook that loads, edits, saves and follows one backend-served file for an editor |
| [`useSelectionAction.ts`](hooks/useSelectionAction.ts.md)   | React hooks that track the text selected inside a container, for a floating action beside the selection |
| [`useSmoothText.ts`](hooks/useSmoothText.ts.md)             | Makes streamed text grow steadily on screen instead of jumping each time a new piece arrives. |
| [`useSpeechInput.ts`](hooks/useSpeechInput.ts.md)           | React hook for dictation: records the microphone and turns speech into text in an input field |
| [`useStore.ts`](hooks/useStore.ts.md)                       | React hook that subscribes a component to a small shared store, or to one part of its value |
| [`useStoredJson.ts`](hooks/useStoredJson.ts.md)             | React hook for a validated JSON value kept in browser storage and synced across components and tabs |
| [`useStoredString.ts`](hooks/useStoredString.ts.md)         | React hook for a string kept in browser storage and synced across components and tabs |
| [`useThemeName.ts`](hooks/useThemeName.ts.md)               | React hook that tells components whether the light or dark theme is active |
| [`useTopLayer.ts`](hooks/useTopLayer.ts.md)                 | Lifts an open menu into the browser's top layer so no floating view covers it. |
| [`useTwoFingerGesture.ts`](hooks/useTwoFingerGesture.ts.md) | React hook that follows a two-finger pinch and pan of a surface, for the canvas, diagrams, plots and PDF viewer. |
| [`useUndoRedoKeys.ts`](hooks/useUndoRedoKeys.ts.md)         | React hook that binds the usual undo and redo keyboard shortcuts for a view |
| [`useViewportReframe.ts`](hooks/useViewportReframe.ts.md)   | React hook that keeps a canvas view centred on the same point when its frame resizes or its host zooms |
| [`useWheelGestures.ts`](hooks/useWheelGestures.ts.md)       | Interprets the wheel over a zoomable surface: a mouse wheel zooms, a trackpad pans. |

## Imports from

- [`src/frontend/contexts/`](contexts.md)
- [`src/frontend/lib/`](lib.md)
- [`src/frontend/lib/client/`](lib/client.md)
- [`src/frontend/lib/domain/`](lib/domain.md)
- [`src/frontend/lib/perf/`](lib/perf.md)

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
- [`src/frontend/features/mobile/sessions/`](features/mobile/sessions.md)
- [`src/frontend/features/mobile/thread/`](features/mobile/thread.md)
- [`src/frontend/features/mobile/workbench/`](features/mobile/workbench.md)
- [`src/frontend/features/navigation/`](features/navigation.md)
- [`src/frontend/features/notebook/`](features/notebook.md)
- [`src/frontend/features/pi/`](features/pi.md)
- [`src/frontend/features/pi/factory/`](features/pi/factory.md)
- [`src/frontend/features/pi/findings/`](features/pi/findings.md)
- [`src/frontend/features/pi/repo-map/`](features/pi/repo-map.md)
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
| [`useStore`](hooks/useStore.ts.md#interface-useStore) | function | ×42 | ×67 | `select` must return a primitive or a reference the value holds, never a new object. | `src/frontend/hooks/useStore.ts:8-11` |
| [`useEscapeLayer`](hooks/useEscapeLayer.ts.md#interface-useEscapeLayer) | function | ×38 | ×40 | Give Escape to `onEscape` while `active` and its tab is the active one: the most recently activated layer wins, and… | `src/frontend/hooks/useEscapeLayer.ts:56-58` |
| [`useEventListener`](hooks/useEventListener.ts.md#interface-useEventListener) | function | ×38 | ×73 | Listen to `type` on the target while `active`, always calling the latest `handler`. A ref target means the element… | `src/frontend/hooks/useEventListener.ts:9` |
| [`useAsyncAction`](hooks/useAsyncAction.ts.md#interface-useAsyncAction) | function | ×32 | ×39 | `run` resolves false when `action` threw, `error` is "" when none. A function `fallback` builds the message from the… | `src/frontend/hooks/useAsyncAction.ts:8-32` |
| [`useLoaded`](hooks/useLoaded.ts.md#interface-useLoaded) | function | ×32 | ×35 | What `load(key)` resolves to, read again when `key` or `load` changes. `load` must be stable. | `src/frontend/hooks/useLoaded.ts:25-37` |
| [`useNowMs`](hooks/useNowMs.ts.md#interface-useNowMs) | function | ×22 | ×25 | Current time in ms, renewed every `intervalMs` while `active`. | `src/frontend/hooks/useNowMs.ts:7-15` |
| [`useResourceOnMount`](hooks/useResource.ts.md#interface-useResourceOnMount) | function | ×22 | ×34 | `resource`'s value, loaded on every mount even when held; `error` is that load's failure, cleared once a load succeeds,… | `src/frontend/hooks/useResource.ts:70-91` |
| [`usePolling`](hooks/usePolling.ts.md#interface-usePolling) | function | ×13 | ×14 | Run `load` at once and then every `intervalMs`, never twice at the same time. | `src/frontend/hooks/usePolling.ts:71-108` |
| [`useQuietResource`](hooks/useResource.ts.md#interface-useQuietResource) | function | ×13 | ×17 | The value of `useQuietResourceState`. | `src/frontend/hooks/useResource.ts:65-67` |
| [`useResetOnChange`](hooks/useResetOnChange.ts.md#interface-useResetOnChange) | function | ×12 | ×16 | Call `reset(value)` during render whenever `value` changes. | `src/frontend/hooks/useResetOnChange.ts:7-13` |
| [`useThemeName`](hooks/useThemeName.ts.md#interface-useThemeName) | function | ×12 | ×15 |  | `src/frontend/hooks/useThemeName.ts:13-15` |
| [`useElementSize`](hooks/useElementSize.ts.md#interface-useElementSize) | function | ×11 | ×12 | Rounded size of an element, `initial` until it is measured; a render with the new size shows in the same frame as the… | `src/frontend/hooks/useElementSize.ts:15-35` |
| [`useLoadWhile`](hooks/useLoadWhile.ts.md#interface-useLoadWhile) | function | ×9 | ×12 | Run `load` each time `active` turns true (or `load` changes while active) and hand its result to `onValue`, or its… | `src/frontend/hooks/useLoadWhile.ts:14-28` |
| [`useResource`](hooks/useResource.ts.md#interface-useResource) | function | ×8 | ×8 | `resource`'s value, undefined until loaded, by a startup read. Loads while `enabled` and still unloaded. | `src/frontend/hooks/useResource.ts:53-55` |
| [`useFactoryRead`](hooks/useFactoryRead.ts.md#interface-useFactoryRead) | function | ×7 | ×11 | The answer of a view's declared read (null reads nothing), kept current while the page, the app tab and the view itself… | `src/frontend/hooks/useFactoryRead.ts:25-43` |
| [`usePageVisible`](hooks/usePolling.ts.md#interface-usePageVisible) | function | ×7 | ×7 | Whether the page is visible: not in a background browser tab or a minimized window. | `src/frontend/hooks/usePolling.ts:30-32` |
| [`useRequiredContext`](hooks/useRequiredContext.ts.md#interface-useRequiredContext) | function | ×7 | ×8 | Throws `message` when used outside the provider. | `src/frontend/hooks/useRequiredContext.ts:7-11` |
| [`useRootFileDocument`](hooks/useRootFileDocument.ts.md#interface-useRootFileDocument) | function | ×7 | ×7 | Load, edit and save one file the backend serves, and follow the changes others make to it. | `src/frontend/hooks/useRootFileDocument.ts:170-342` |
| [`isFileGone`](hooks/useRootFileDocument.ts.md#interface-isFileGone) | function | ×6 | ×10 | Whether a write failed because the file was deleted or moved on disk, so that saving would bring it back. | `src/frontend/hooks/useRootFileDocument.ts:45-47` |
| [`usePaletteKey`](hooks/usePaletteKey.ts.md#interface-usePaletteKey) | function | ×6 | ×7 | A key that changes with the custom theme, once its colors rest rather than on every step of a slider. | `src/frontend/hooks/usePaletteKey.ts:13-15` |
| [`FileLoadFailure`](hooks/useRootFileDocument.ts.md#interface-FileLoadFailure) | type | ×5 | ×6 |  | `src/frontend/hooks/useRootFileDocument.ts:9` |
| [`OutgoingText`](hooks/useOutgoing.ts.md#interface-OutgoingText) | interface | ×5 | ×6 |  | `src/frontend/hooks/useOutgoing.ts:12-15` |
| [`TEXT_CODEC`](hooks/useRootFileDocument.ts.md#interface-TEXT_CODEC) | constant | ×5 | ×5 |  | `src/frontend/hooks/useRootFileDocument.ts:17` |
| [`isRefusedOverStored`](hooks/useRootFileDocument.ts.md#interface-isRefusedOverStored) | function | ×5 | ×6 | Whether a write failed because the store holds text it cannot merge with the written one. | `src/frontend/hooks/useRootFileDocument.ts:55-57` |
| [`useFileOpening`](hooks/useFileOpening.ts.md#interface-useFileOpening) | function | ×5 | ×6 |  | `src/frontend/hooks/useFileOpening.ts:7-12` |
| [`useOutsidePress`](hooks/useOutsidePress.ts.md#interface-useOutsidePress) | function | ×5 | ×5 | Call `onOutside` on a press outside `ref` while `active`. | `src/frontend/hooks/useOutsidePress.ts:8-16` |
| [`usePlainKeys`](hooks/usePlainKeys.ts.md#interface-usePlainKeys) | function | ×5 | ×5 | Run the entry of the lower-case key pressed. An undefined entry leaves its key alone: use it where there is nothing to… | `src/frontend/hooks/usePlainKeys.ts:16-26` |
| [`usePreviewModels`](hooks/usePreviewModels.ts.md#interface-usePreviewModels) | function | ×5 | ×5 | Outside a preview, shows and picks models unchanged. | `src/frontend/hooks/usePreviewModels.ts:21-37` |
| [`useResetOnOpen`](hooks/useResetOnChange.ts.md#interface-useResetOnOpen) | function | ×5 | ×5 |  | `src/frontend/hooks/useResetOnChange.ts:15-17` |
| [`useStoredJson`](hooks/useStoredJson.ts.md#interface-useStoredJson) | function | ×5 | ×6 | JSON value under `key` in `localStorage`, kept in sync across components and tabs. | `src/frontend/hooks/useStoredJson.ts:24-31` |
| [`RUNNING_FALLBACK_MS`](hooks/useFactoryNotices.ts.md#interface-RUNNING_FALLBACK_MS) | constant | ×4 | ×4 | The slow repeat of views of running work: a killed runner writes nothing, so no notice tells that its work stopped. | `src/frontend/hooks/useFactoryNotices.ts:10` |
| [`lazyView`](hooks/lazyView.tsx.md#interface-lazyView) | function | ×4 | ×7 | The view that `load` fetches, rendering nothing until it arrives and on the server. | `src/frontend/hooks/lazyView.tsx:15-47` |
| [`useCameraGestures`](hooks/useCameraGestures.ts.md#interface-useCameraGestures) | function | ×4 | ×4 | Zooms glide to their target and a flicked drag coasts to a stop, both at once with reduced motion; a new gesture ends… | `src/frontend/hooks/useCameraGestures.ts:39-189` |
| [`useDebouncedSearch`](hooks/useDebouncedSearch.ts.md#interface-useDebouncedSearch) | function | ×4 | ×4 | Hits of `query` (used as given), asked once typing pauses `SEARCH_DELAY_MS`; a blank query asks nothing. `hits` is null… | `src/frontend/hooks/useDebouncedSearch.ts:13-27` |
| [`useDebouncedValue`](hooks/useDebouncedValue.ts.md#interface-useDebouncedValue) | function | ×4 | ×4 | `value` once it has stayed unchanged for `delayMs`. | `src/frontend/hooks/useDebouncedValue.ts:7-14` |
| [`useFollowFiles`](hooks/useFollowFiles.ts.md#interface-useFollowFiles) | function | ×4 | ×4 | Call `onChange` with the path of every file in `files`, or inside `folders`, that changes: absolute paths on disk or… | `src/frontend/hooks/useFollowFiles.ts:15-35` |
| [`Opening`](hooks/useOutgoing.ts.md#interface-Opening) | type | ×3 | ×6 | How bringing a chat into view went: `true` at once, else whether it came, once that is decided. | `src/frontend/hooks/useOutgoing.ts:24` |
| [`useDocumentChat`](hooks/useDocumentChat.ts.md#interface-useDocumentChat) | function | ×3 | ×3 | The chat of `path`: the thread `binding` names, else the file's active one, else a new one. | `src/frontend/hooks/useDocumentChat.ts:77-161` |
| [`useEditorPath`](hooks/useEditorPath.ts.md#interface-useEditorPath) | function | ×3 | ×3 | Follow `path` through renames. Each move counts once: another file that later takes one of its names is another file. | `src/frontend/hooks/useEditorPath.ts:25-36` |
| [`useFactoryNotices`](hooks/useFactoryNotices.ts.md#interface-useFactoryNotices) | function | ×3 | ×3 | Run `read` once when the reader becomes visible (page visible, app tab or view in front, `isShown`), then after each… | `src/frontend/hooks/useFactoryNotices.ts:28-69` |
| [`useIsHydrated`](hooks/useIsHydrated.ts.md#interface-useIsHydrated) | function | ×3 | ×3 | False while hydrating: a portal rendered then makes React discard the prerendered page and draw it anew. | `src/frontend/hooks/useIsHydrated.ts:9-11` |
| [`useIsMounted`](hooks/useIsMounted.ts.md#interface-useIsMounted) | function | ×3 | ×3 |  | `src/frontend/hooks/useIsMounted.ts:4-11` |
| [`useLatestRequest`](hooks/useLatestRequest.ts.md#interface-useLatestRequest) | function | ×3 | ×5 | `run` hands a request's answer or failure to its callbacks unless a later `run` or `cancel` overtook it. | `src/frontend/hooks/useLatestRequest.ts:11-32` |
| [`useQuietResourceState`](hooks/useResource.ts.md#interface-useQuietResourceState) | function | ×3 | ×3 | `resource`'s value, undefined until loaded, by a quiet read, and why that read failed. Loads while `enabled` and still… | `src/frontend/hooks/useResource.ts:58-62` |
| [`useResourceState`](hooks/useResource.ts.md#interface-useResourceState) | function | ×3 | ×3 | `resource`'s value, undefined until loaded, and why its startup read failed. Loads while `enabled` and still unloaded. | `src/frontend/hooks/useResource.ts:46-50` |
| [`useStoredString`](hooks/useStoredString.ts.md#interface-useStoredString) | function | ×3 | ×4 | The value is null when missing or `key` is null, and is kept in sync across components and tabs. Setting null removes… | `src/frontend/hooks/useStoredString.ts:27-33` |
| [`useTwoFingerGesture`](hooks/useTwoFingerGesture.ts.md#interface-useTwoFingerGesture) | function | ×3 | ×3 | `listenToTwoFingerGesture` while the surface is mounted and enabled. The callbacks may change during a gesture. | `src/frontend/hooks/useTwoFingerGesture.ts:6-20` |
| [`useViewportReframe`](hooks/useViewportReframe.ts.md#interface-useViewportReframe) | function | ×3 | ×3 | Rewrites the camera on a resize of the frame in `ref` and on a change of `hostScale`. | `src/frontend/hooks/useViewportReframe.ts:22-56` |
| [`DocumentChat`](hooks/useDocumentChat.ts.md#interface-DocumentChat) | interface | ×2 | ×4 |  | `src/frontend/hooks/useDocumentChat.ts:30-49` |
| [`DocumentCodec`](hooks/useRootFileDocument.ts.md#interface-DocumentCodec) | interface | ×2 | ×2 | Stored text to and from the edited value. Pass a module constant, the hook's callbacks depend on it. | `src/frontend/hooks/useRootFileDocument.ts:12-15` |
| [`loadFailureOf`](hooks/useRootFileDocument.ts.md#interface-loadFailureOf) | function | ×2 | ×2 | Why a failed read of a file could not load it. | `src/frontend/hooks/useRootFileDocument.ts:60-66` |
| [`loadRenderedDocument`](hooks/useFollowedFile.ts.md#interface-loadRenderedDocument) | function | ×2 | ×2 | The document at `path` as a read-only view renders it. | `src/frontend/hooks/useFollowedFile.ts:17-22` |
| [`useAnnouncedResource`](hooks/useResource.ts.md#interface-useAnnouncedResource) | function | ×2 | ×2 | `resource`'s value for a view that hears of changes itself and then calls `readAgain`, which settles with the read and… | `src/frontend/hooks/useResource.ts:97-112` |
| [`useBusyCount`](hooks/useBusyCount.ts.md#interface-useBusyCount) | function | ×2 | ×2 |  | `src/frontend/hooks/useBusyCount.ts:6-17` |
| [`useFollowedFile`](hooks/useFollowedFile.ts.md#interface-useFollowedFile) | function | ×2 | ×2 | What `load(path)` reads of the file, read again on each change unless `isFollowing` is off. `load` must be stable. | `src/frontend/hooks/useFollowedFile.ts:30-41` |
| [`useLatexBuild`](hooks/useLatexBuild.ts.md#interface-useLatexBuild) | function | ×2 | ×2 | Build the project's `root` `.tex` on demand, and again whenever a file in its `folder` changes, build output aside. | `src/frontend/hooks/useLatexBuild.ts:42-69` |
| [`useMenuEscapeLayer`](hooks/useEscapeLayer.ts.md#interface-useMenuEscapeLayer) | function | ×2 | ×2 | `useEscapeLayer` for a menu made of `boxes`: an Escape pressed inside one of them is left to the key handlers there. | `src/frontend/hooks/useEscapeLayer.ts:68-72` |
| [`useOutgoing`](hooks/useOutgoing.ts.md#interface-useOutgoing) | function | ×2 | ×2 | `isOpen` is whether the chat shows. One closed before it could send, that was refused its place, or that failed to open… | `src/frontend/hooks/useOutgoing.ts:32-68` |
| [`useQuietResourceFamily`](hooks/useResource.ts.md#interface-useQuietResourceFamily) | function | ×2 | ×2 | The values of `useQuietResourceFamilyState`. | `src/frontend/hooks/useResource.ts:179-181` |
| [`useRefreshed`](hooks/useRefreshed.ts.md#interface-useRefreshed) | function | ×2 | ×3 | Polls `read` while `active`. A failure keeps the earlier value of the same `key`; `error` is null once a read succeeds. | `src/frontend/hooks/useRefreshed.ts:20-31` |
| [`useUndoRedoKeys`](hooks/useUndoRedoKeys.ts.md#interface-useUndoRedoKeys) | function | ×2 | ×2 | Ctrl/Cmd+Z undoes, Ctrl/Cmd+Shift+Z and Ctrl/Cmd+Y redo. Every enabled view of a key scope hears each press: with… | `src/frontend/hooks/useUndoRedoKeys.ts:12-32` |
| [`useWheelGestures`](hooks/useWheelGestures.ts.md#interface-useWheelGestures) | function | ×2 | ×2 | `listenToWheelGestures` while the surface is mounted. The callbacks must be stable: a new one starts a new gesture. | `src/frontend/hooks/useWheelGestures.ts:6-11` |
| [`EditorPath`](hooks/useEditorPath.ts.md#interface-EditorPath) | interface | ×1 | ×1 | The file an editor shows: `generation` counts the other files opened there, a rename keeps it. Use it as the editor's… | `src/frontend/hooks/useEditorPath.ts:8-11` |
| [`LatexBuildState`](hooks/useLatexBuild.ts.md#interface-LatexBuildState) | interface | ×1 | ×2 |  | `src/frontend/hooks/useLatexBuild.ts:19-26` |
| [`RenderedDocument`](hooks/useFollowedFile.ts.md#interface-RenderedDocument) | type | ×1 | ×1 |  | `src/frontend/hooks/useFollowedFile.ts:12-14` |
| [`lastLineBounds`](hooks/useSelectionAction.ts.md#interface-lastLineBounds) | function | ×1 | ×2 | Bounds of the last line `range` selects, where a floating action goes. | `src/frontend/hooks/useSelectionAction.ts:9-11` |
| [`liftToTopLayer`](hooks/useTopLayer.ts.md#interface-liftToTopLayer) | function | ×1 | ×1 | Lift `menu` above everything at the place it has now, and keep it there relative to `anchor` while something scrolls.… | `src/frontend/hooks/useTopLayer.ts:10-44` |
| [`offeringToWriteAnew`](hooks/useRootFileDocument.ts.md#interface-offeringToWriteAnew) | function | ×1 | ×1 | The refusal `gone` for a user whose next save writes the file anew. | `src/frontend/hooks/useRootFileDocument.ts:50-52` |
| [`openChatOn`](hooks/useDocumentChat.ts.md#interface-openChatOn) | function | ×1 | ×2 | Open the chat of `path` on `threadId`. One the user or the engine no longer has falls back to the file's active thread. | `src/frontend/hooks/useDocumentChat.ts:21-28` |
| [`useConnectionState`](hooks/useConnectionState.ts.md#interface-useConnectionState) | function | ×1 | ×1 | The aggregate state of the data layer's streams; `open` on the server and before hydration. | `src/frontend/hooks/useConnectionState.ts:10-12` |
| [`useDebouncedCall`](hooks/useDebouncedSave.ts.md#interface-useDebouncedCall) | function | ×1 | ×1 | Run the latest scheduled action once `delayMs` passed without another `schedule`, at the latest `maxWaitMs` after the… | `src/frontend/hooks/useDebouncedSave.ts:12-40` |
| [`useDebouncedSave`](hooks/useDebouncedSave.ts.md#interface-useDebouncedSave) | function | ×1 | ×1 | Autosave `value` once it has been quiet for `delayMs`, and once more on unmount, null saves nothing. The returned… | `src/frontend/hooks/useDebouncedSave.ts:46-63` |
| [`useEscapeWithin`](hooks/useEscapeLayer.ts.md#interface-useEscapeWithin) | function | ×1 | ×1 | Keep an Escape pressed inside `boxRef` from the layers beneath while `active`, and leave it to the key handlers in the… | `src/frontend/hooks/useEscapeLayer.ts:63-65` |
| [`useIsBackendDown`](hooks/useConnectionState.ts.md#interface-useIsBackendDown) | function | ×1 | ×1 | Whether the backend itself is down: a stream has dropped and a request goes unanswered too. Nothing is polled while… | `src/frontend/hooks/useConnectionState.ts:15-40` |
| [`useLiveSelection`](hooks/useSelectionAction.ts.md#interface-useLiveSelection) | function | ×1 | ×1 | The selection as `read` answers it while it is being made, null as soon as `read` rejects it. | `src/frontend/hooks/useSelectionAction.ts:29-35` |
| [`useQuietResourceFamilyState`](hooks/useResource.ts.md#interface-useQuietResourceFamilyState) | function | ×1 | ×1 | Like `useResourceFamily`, loading by a quiet read. `errors` says by key why a member without a value could not be read. | `src/frontend/hooks/useResource.ts:169-176` |
| [`useRefusedOutgoing`](hooks/useOutgoing.ts.md#interface-useRefusedOutgoing) | function | ×1 | ×2 | Gives `outgoing` back when the chat it waits for `hasFailed` to open. | `src/frontend/hooks/useOutgoing.ts:27-29` |
| [`useReleasedSelection`](hooks/useSelectionAction.ts.md#interface-useReleasedSelection) | function | ×1 | ×1 | The selection once the pointer or key that made it is released. It stays when `read` rejects a later one, and goes when… | `src/frontend/hooks/useSelectionAction.ts:38-53` |
| [`useResourceFamily`](hooks/useResource.ts.md#interface-useResourceFamily) | function | ×1 | ×1 | Loaded values of `family`'s members under `keys`, the same object while none changed. Loads by a startup read while one… | `src/frontend/hooks/useResource.ts:162-166` |
| [`useSharedPolling`](hooks/usePolling.ts.md#interface-useSharedPolling) | function | ×1 | ×1 | `usePolling` with one timer for all readers of `load`, which run it every `intervalMs` together. | `src/frontend/hooks/usePolling.ts:54-61` |
| [`useSmoothText`](hooks/useSmoothText.ts.md#interface-useSmoothText) | function | ×1 | ×1 | `text`, growing steadily while it streams in. It shows at once when first seen, when very long, when it changed other… | `src/frontend/hooks/useSmoothText.ts:17-30` |
| [`useSpeechInput`](hooks/useSpeechInput.ts.md#interface-useSpeechInput) | function | ×1 | ×1 | Dictates until toggled off, then appends the transcript to `text`, or to what it answers then. Meanwhile `preview`… | `src/frontend/hooks/useSpeechInput.ts:158-281` |
| [`useTopLayer`](hooks/useTopLayer.ts.md#interface-useTopLayer) | function | ×1 | ×1 | Keep a menu its own classes place in `anchorRef` above everything while `open`. | `src/frontend/hooks/useTopLayer.ts:47-52` |
| [`writeStoredString`](hooks/useStoredString.ts.md#interface-writeStoredString) | function | ×1 | ×1 | Null removes the key. Readers in this tab see the change. | `src/frontend/hooks/useStoredString.ts:20-24` |

**`useStore`** · `src/frontend/hooks/useStore.ts:8-11` · function · ×42 files · ×67 uses

```ts
export function useStore<T, S = T>(store: Pick<Store<T>, "get" | "subscribe">, select: (value: T) => S = (value) => value as unknown as S): S
```

`select` must return a primitive or a reference the value holds, never a new object.

**`useEscapeLayer`** · `src/frontend/hooks/useEscapeLayer.ts:56-58` · function · ×38 files · ×40 uses

```ts
export function useEscapeLayer(onEscape: () => void, active = true)
```

Give Escape to `onEscape` while `active` and its tab is the active one: the most recently activated layer wins, and nothing underneath sees the key.

**`useEventListener`** · `src/frontend/hooks/useEventListener.ts:9` · function · ×38 files · ×73 uses

```ts
export function useEventListener<K extends keyof WindowEventMap>(target: "window", type: K, handler: (event: WindowEventMap[K]) => void, options?: ListenerOptions): void
```

Listen to `type` on the target while `active`, always calling the latest `handler`. A ref target means the element mounted when listening starts.

**`useAsyncAction`** · `src/frontend/hooks/useAsyncAction.ts:8-32` · function · ×32 files · ×39 uses

```ts
export function useAsyncAction<A extends unknown[]>(action: (...args: A) => Promise<unknown>, fallback: string | ((...args: A) => string)): {
  run: (...args: A) => Promise<boolean>
  pending: boolean
  error: string
  setError: (message: string) => void
}
```

`run` resolves false when `action` threw, `error` is "" when none. A function `fallback` builds the message from the call's arguments.

**`useLoaded`** · `src/frontend/hooks/useLoaded.ts:25-37` · function · ×32 files · ×35 uses

```ts
export function useLoaded<K, T>(key: K | null, load: (key: K) => Promise<T>): LoadedValue<T>
```

What `load(key)` resolves to, read again when `key` or `load` changes. `load` must be stable.

**`useNowMs`** · `src/frontend/hooks/useNowMs.ts:7-15` · function · ×22 files · ×25 uses

```ts
export function useNowMs(intervalMs = 60_000, active = true): number
```

Current time in ms, renewed every `intervalMs` while `active`.

**`useResourceOnMount`** · `src/frontend/hooks/useResource.ts:70-91` · function · ×22 files · ×34 uses

```ts
export function useResourceOnMount<T>(resource: Resource<T>): { value: T | undefined; error: string | null; retry: () => void }
```

`resource`'s value, loaded on every mount even when held; `error` is that load's failure, cleared once a load succeeds, `retry` loads again.

**`usePolling`** · `src/frontend/hooks/usePolling.ts:71-108` · function · ×13 files · ×14 uses

```ts
export function usePolling(load: (signal: AbortSignal) => Promise<unknown> | void, { intervalMs, active = true, runsOnActivation = true, refreshOnFocus = false, runWhileHidden = false, restartKey }: PollingOptions): void
```

Run `load` at once and then every `intervalMs`, never twice at the same time.

- A run that hangs for `HUNG_REQUEST_MS` no longer holds back the next one
- Each start (activation, a new `intervalMs` or `restartKey`, the page showing again) begins with a run, even beside an earlier one still under way
- `load` gets a signal that aborts when polling stops, so a late result can be dropped
- `load` may be an inline closure: the latest one is called

**`useQuietResource`** · `src/frontend/hooks/useResource.ts:65-67` · function · ×13 files · ×17 uses

```ts
export function useQuietResource<T>(resource: Resource<T>, enabled = true): T | undefined
```

The value of `useQuietResourceState`.

**`useResetOnChange`** · `src/frontend/hooks/useResetOnChange.ts:7-13` · function · ×12 files · ×16 uses

```ts
export function useResetOnChange<T>(value: T, reset: (value: T) => void): void
```

Call `reset(value)` during render whenever `value` changes.

**`useThemeName`** · `src/frontend/hooks/useThemeName.ts:13-15` · function · ×12 files · ×15 uses

```ts
export function useThemeName(): ThemeName
```

**`useElementSize`** · `src/frontend/hooks/useElementSize.ts:15-35` · function · ×11 files · ×12 uses

```ts
export function useElementSize(ref: RefObject<HTMLElement | null> | HTMLElement | null, initial: Size = ZERO_SIZE, { keepsWhileHidden = false } = {}): Size
```

Rounded size of an element, `initial` until it is measured; a render with the new size shows in the same frame as the resize.
`keepsWhileHidden`: an element taken out of layout, e.g. with its tab, keeps its last size, so neither hiding nor showing it renders.

**`useLoadWhile`** · `src/frontend/hooks/useLoadWhile.ts:14-28` · function · ×9 files · ×12 uses

```ts
export function useLoadWhile<T>(active: boolean, load: () => Promise<T>, onValue: (value: T) => void, onError?: (cause: unknown) => void): void
```

Run `load` each time `active` turns true (or `load` changes while active) and hand its result to `onValue`, or its failure to `onError`.

- A result arriving after `active` turned false, `load` changed or the component unmounted is dropped
- `load` must be stable; `onValue` and `onError` may be inline
- Without `onError` a failure is ignored

**`useResource`** · `src/frontend/hooks/useResource.ts:53-55` · function · ×8 files · ×8 uses

```ts
export function useResource<T>(label: string, resource: Resource<T>, enabled = true): T | undefined
```

`resource`'s value, undefined until loaded, by a startup read. Loads while `enabled` and still unloaded.

**`useFactoryRead`** · `src/frontend/hooks/useFactoryRead.ts:25-43` · function · ×7 files · ×11 uses

```ts
export function useFactoryRead<A extends FactoryReadAction>(
  declared: FactoryViewRead<A> | null,
  { isShown = true, isUrgent }: FactoryReadOptions<FactoryReadAnswers[A]> = {},
): { answer: FactoryReadAnswers[A] | undefined; error: string | null; errorCode: string | null; refresh: () => Promise<void> }
```

The answer of a view's declared read (null reads nothing), kept current while the page, the app tab and the view itself show.
A failed read keeps the last `answer` and sets `error`, with the factory's own word for it in `errorCode`. `refresh` never rejects.

**`usePageVisible`** · `src/frontend/hooks/usePolling.ts:30-32` · function · ×7 files · ×7 uses

```ts
export function usePageVisible(): boolean
```

Whether the page is visible: not in a background browser tab or a minimized window.

**`useRequiredContext`** · `src/frontend/hooks/useRequiredContext.ts:7-11` · function · ×7 files · ×8 uses

```ts
export function useRequiredContext<T>(context: Context<T | null>, message: string): T
```

Throws `message` when used outside the provider.

**`useRootFileDocument`** · `src/frontend/hooks/useRootFileDocument.ts:170-342` · function · ×7 files · ×7 uses

```ts
export function useRootFileDocument<T>({ path, codec, write, blankWhenMissing, followsRename = false, initialText, readBackAfterSave = false, onFollowed, onReplaced }: RootFileDocumentOptions<T>)
```

Load, edit and save one file the backend serves, and follow the changes others make to it.

- `value` is null until the file was read. An unsaved edit is never replaced by a read
- While `loadError` is set, and before the first read, every save rejects and writes nothing. `reload` and the next change of the file try again.
  Once the file was read, `saveFromNeovim` still saves, as Neovim names the base itself
- Another `path` loads that file. An unsaved edit stays with its own file and is back when its path is

**`isFileGone`** · `src/frontend/hooks/useRootFileDocument.ts:45-47` · function · ×6 files · ×10 uses

```ts
export function isFileGone(error: unknown): error is ApiError
```

Whether a write failed because the file was deleted or moved on disk, so that saving would bring it back.

**`usePaletteKey`** · `src/frontend/hooks/usePaletteKey.ts:13-15` · function · ×6 files · ×7 uses

```ts
export function usePaletteKey(): string
```

A key that changes with the custom theme, once its colors rest rather than on every step of a slider.

**`FileLoadFailure`** · `src/frontend/hooks/useRootFileDocument.ts:9` · type · ×5 files · ×6 uses

```ts
export type FileLoadFailure
```

**`OutgoingText`** · `src/frontend/hooks/useOutgoing.ts:12-15` · interface · ×5 files · ×6 uses

```ts
export interface OutgoingText
```

**`TEXT_CODEC`** · `src/frontend/hooks/useRootFileDocument.ts:17` · constant · ×5 files · ×5 uses

```ts
export const TEXT_CODEC: DocumentCodec<string>
```

**`isRefusedOverStored`** · `src/frontend/hooks/useRootFileDocument.ts:55-57` · function · ×5 files · ×6 uses

```ts
export function isRefusedOverStored(error: unknown): boolean
```

Whether a write failed because the store holds text it cannot merge with the written one.

**`useFileOpening`** · `src/frontend/hooks/useFileOpening.ts:7-12` · function · ×5 files · ×6 uses

```ts
export function useFileOpening(path: string, isShown: boolean, hasFailed: boolean): void
```

**`useOutsidePress`** · `src/frontend/hooks/useOutsidePress.ts:8-16` · function · ×5 files · ×5 uses

```ts
export function useOutsidePress(
  ref: RefObject<HTMLElement | null>,
  onOutside: () => void,
  { active = true }: { active?: boolean } = {},
)
```

Call `onOutside` on a press outside `ref` while `active`.

**`usePlainKeys`** · `src/frontend/hooks/usePlainKeys.ts:16-26` · function · ×5 files · ×5 uses

```ts
export function usePlainKeys(shortcuts: Record<string, (() => void) | undefined>): void
```

Run the entry of the lower-case key pressed. An undefined entry leaves its key alone: use it where there is nothing to act on.

**`usePreviewModels`** · `src/frontend/hooks/usePreviewModels.ts:21-37` · function · ×5 files · ×5 uses

```ts
export function usePreviewModels(): PreviewModelMenu
```

Outside a preview, shows and picks models unchanged.

**`useResetOnOpen`** · `src/frontend/hooks/useResetOnChange.ts:15-17` · function · ×5 files · ×5 uses

```ts
export function useResetOnOpen(open: boolean, reset: () => void): void
```

**`useStoredJson`** · `src/frontend/hooks/useStoredJson.ts:24-31` · function · ×5 files · ×6 uses

```ts
export function useStoredJson<T>(key: string, parse: (raw: unknown) => T): [T, (update: (latest: T) => T) => void]
```

JSON value under `key` in `localStorage`, kept in sync across components and tabs.

- `parse` turns the decoded JSON (undefined when missing or malformed) into a `T`, which must survive `JSON.stringify`; it must be stable
- `update` applies to the stored value, so a write from another tab is not lost

**`RUNNING_FALLBACK_MS`** · `src/frontend/hooks/useFactoryNotices.ts:10` · constant · ×4 files · ×4 uses

```ts
export const RUNNING_FALLBACK_MS
```

The slow repeat of views of running work: a killed runner writes nothing, so no notice tells that its work stopped.

**`lazyView`** · `src/frontend/hooks/lazyView.tsx:15-47` · function · ×4 files · ×7 uses

```tsx
export function lazyView<Props extends object>(load: () => Promise<ComponentType<Props>>)
```

The view that `load` fetches, rendering nothing until it arrives and on the server.

- Instead of `next/dynamic`, which suspends: React reveals suspended content 300 ms late even when its code is there
- `preload` loads the code ahead; what fails there is loaded again by the view
- A view that fails to load throws into the error boundary around it

**`useCameraGestures`** · `src/frontend/hooks/useCameraGestures.ts:39-189` · function · ×4 files · ×4 uses

```ts
export function useCameraGestures(boxRef: RefObject<HTMLElement | null>, options: CameraGestureOptions)
```

Zooms glide to their target and a flicked drag coasts to a stop, both at once with reduced motion; a new gesture ends either.

**`useDebouncedSearch`** · `src/frontend/hooks/useDebouncedSearch.ts:13-27` · function · ×4 files · ×4 uses

```ts
export function useDebouncedSearch<T>(query: string, search: (query: string, signal: AbortSignal) => Promise<T[]>): { hits: T[] | null; error: string }
```

Hits of `query` (used as given), asked once typing pauses `SEARCH_DELAY_MS`; a blank query asks nothing.
`hits` is null until the answer for this exact query is in, a superseded request is aborted. `search` must be stable.

**`useDebouncedValue`** · `src/frontend/hooks/useDebouncedValue.ts:7-14` · function · ×4 files · ×4 uses

```ts
export function useDebouncedValue<T>(value: T, delayMs: number): T
```

`value` once it has stayed unchanged for `delayMs`.

**`useFollowFiles`** · `src/frontend/hooks/useFollowFiles.ts:15-35` · function · ×4 files · ×4 uses

```ts
export function useFollowFiles(files: readonly string[], onChange: (path: string) => void, folders: readonly string[] = []): void
```

Call `onChange` with the path of every file in `files`, or inside `folders`, that changes: absolute paths on disk or stored keys.

- Every watched file and folder is also reported once when its watch starts and once per reconnect, changed or not
- Without files and folders it opens no connection, which a share link's visitor must not
- A change made by this device can report too, so compare what is read with what is shown

**`Opening`** · `src/frontend/hooks/useOutgoing.ts:24` · type · ×3 files · ×6 uses

```ts
export type Opening
```

How bringing a chat into view went: `true` at once, else whether it came, once that is decided.

**`useDocumentChat`** · `src/frontend/hooks/useDocumentChat.ts:77-161` · function · ×3 files · ×3 uses

```ts
export function useDocumentChat(path: string, lead: (cwd: string) => string, binding?: DocumentChatBinding, enabled = true): DocumentChat
```

The chat of `path`: the thread `binding` names, else the file's active one, else a new one.

- `lead(cwd)`, given the folder the thread runs in, names the file to a thread without a user message, and once more after the file moved
- Nothing opens (no thread starts) while `enabled` is false; a thread already open stays

**`useEditorPath`** · `src/frontend/hooks/useEditorPath.ts:25-36` · function · ×3 files · ×3 uses

```ts
export function useEditorPath(path: string): EditorPath
```

Follow `path` through renames. Each move counts once: another file that later takes one of its names is another file.

**`useFactoryNotices`** · `src/frontend/hooks/useFactoryNotices.ts:28-69` · function · ×3 files · ×3 uses

```ts
export function useFactoryNotices(
  read: () => Promise<unknown> | void,
  { topics, isShown = true, fallbackMs = null }: FactoryNoticesOptions,
): void
```

Run `read` once when the reader becomes visible (page visible, app tab or view in front, `isShown`), then after each notice of
its topics or reopened connection, never twice at the same time.

- `read` must return its promise, which the next run waits for, and handle its own failure
- Changed topics cause one run
- `read` may be an inline closure: the latest one is called

**`useIsHydrated`** · `src/frontend/hooks/useIsHydrated.ts:9-11` · function · ×3 files · ×3 uses

```ts
export function useIsHydrated(): boolean
```

False while hydrating: a portal rendered then makes React discard the prerendered page and draw it anew.

**`useIsMounted`** · `src/frontend/hooks/useIsMounted.ts:4-11` · function · ×3 files · ×3 uses

```ts
export function useIsMounted(): RefObject<boolean>
```

**`useLatestRequest`** · `src/frontend/hooks/useLatestRequest.ts:11-32` · function · ×3 files · ×5 uses

```ts
export function useLatestRequest()
```

`run` hands a request's answer or failure to its callbacks unless a later `run` or `cancel` overtook it.

`run` resolves whether `onResult` ran. Without `onFailure` it rejects with the request's failure, overtaken or not.

**`useQuietResourceState`** · `src/frontend/hooks/useResource.ts:58-62` · function · ×3 files · ×3 uses

```ts
export function useQuietResourceState<T>(resource: Resource<T>, enabled = true): { value: T | undefined; error: string | null }
```

`resource`'s value, undefined until loaded, by a quiet read, and why that read failed. Loads while `enabled` and still unloaded.

**`useResourceState`** · `src/frontend/hooks/useResource.ts:46-50` · function · ×3 files · ×3 uses

```ts
export function useResourceState<T>(label: string, resource: Resource<T>, enabled = true): { value: T | undefined; error: string | null }
```

`resource`'s value, undefined until loaded, and why its startup read failed. Loads while `enabled` and still unloaded.

**`useStoredString`** · `src/frontend/hooks/useStoredString.ts:27-33` · function · ×3 files · ×4 uses

```ts
export function useStoredString(key: string | null): [string | null, (next: string | null) => void]
```

The value is null when missing or `key` is null, and is kept in sync across components and tabs. Setting null removes it.

**`useTwoFingerGesture`** · `src/frontend/hooks/useTwoFingerGesture.ts:6-20` · function · ×3 files · ×3 uses

```ts
export function useTwoFingerGesture<S>(ref: RefObject<HTMLElement | null>, options: TwoFingerGesture<S> & { enabled?: boolean })
```

`listenToTwoFingerGesture` while the surface is mounted and enabled. The callbacks may change during a gesture.

**`useViewportReframe`** · `src/frontend/hooks/useViewportReframe.ts:22-56` · function · ×3 files · ×3 uses

```ts
export function useViewportReframe(ref: RefObject<HTMLElement | null>, { hostScale, ready, read, write }: ReframeOptions): void
```

Rewrites the camera on a resize of the frame in `ref` and on a change of `hostScale`.

**`DocumentChat`** · `src/frontend/hooks/useDocumentChat.ts:30-49` · interface · ×2 files · ×4 uses

```ts
export interface DocumentChat
```

**`DocumentCodec`** · `src/frontend/hooks/useRootFileDocument.ts:12-15` · interface · ×2 files · ×2 uses

```ts
export interface DocumentCodec<T>
```

Stored text to and from the edited value. Pass a module constant, the hook's callbacks depend on it.

**`loadFailureOf`** · `src/frontend/hooks/useRootFileDocument.ts:60-66` · function · ×2 files · ×2 uses

```ts
export function loadFailureOf(error: unknown): FileLoadFailure
```

Why a failed read of a file could not load it.

**`loadRenderedDocument`** · `src/frontend/hooks/useFollowedFile.ts:17-22` · function · ×2 files · ×2 uses

```ts
export async function loadRenderedDocument(path: string): Promise<RenderedDocument>
```

The document at `path` as a read-only view renders it.

**`useAnnouncedResource`** · `src/frontend/hooks/useResource.ts:97-112` · function · ×2 files · ×2 uses

```ts
export function useAnnouncedResource<T>(resource: Resource<T>): { value: T | undefined; error: string | null; readAgain: () => Promise<void> }
```

`resource`'s value for a view that hears of changes itself and then calls `readAgain`, which settles with the read and never
rejects. Loads nothing on its own. `error` says why the last read failed; the value read before stays.

**`useBusyCount`** · `src/frontend/hooks/useBusyCount.ts:6-17` · function · ×2 files · ×2 uses

```ts
export function useBusyCount(): { busy: boolean; track: <T>(work: () => Promise<T>) => Promise<T> }
```

**`useFollowedFile`** · `src/frontend/hooks/useFollowedFile.ts:30-41` · function · ×2 files · ×2 uses

```ts
export function useFollowedFile<T>(path: string, load: (path: string) => Promise<T>, { isFollowing = true } = {}): { latest: T | null; error: unknown }
```

What `load(path)` reads of the file, read again on each change unless `isFollowing` is off. `load` must be stable.

- `latest` is the last value read of `path`, it also stays when a later read fails
- `error` is why the current read failed, else null

**`useLatexBuild`** · `src/frontend/hooks/useLatexBuild.ts:42-69` · function · ×2 files · ×2 uses

```ts
export function useLatexBuild(root: string | null, { folder }: { folder: string }): LatexBuildState & { trigger: () => Promise<void> }
```

Build the project's `root` `.tex` on demand, and again whenever a file in its `folder` changes, build output aside.

- `trigger()` resolves when a build started after the call has finished; extra triggers collapse into one follow-up
- Without a `root` nothing builds; another `root` starts without the old PDF
- A failed build keeps the last good PDF: an error reply is a result with `ok: false`, a failed request a `failure`

**`useMenuEscapeLayer`** · `src/frontend/hooks/useEscapeLayer.ts:68-72` · function · ×2 files · ×2 uses

```ts
export function useMenuEscapeLayer(boxes: RefObject<HTMLElement | null>[], onEscape: () => void, active: boolean)
```

`useEscapeLayer` for a menu made of `boxes`: an Escape pressed inside one of them is left to the key handlers there.

**`useOutgoing`** · `src/frontend/hooks/useOutgoing.ts:32-68` · function · ×2 files · ×2 uses

```ts
export function useOutgoing({ isOpen, open, failure = null }: { isOpen: boolean; open: () => Opening; failure?: string | null }): Outgoing
```

`isOpen` is whether the chat shows. One closed before it could send, that was refused its place, or that failed to open for the reason `failure`, sends nothing.

**`useQuietResourceFamily`** · `src/frontend/hooks/useResource.ts:179-181` · function · ×2 files · ×2 uses

```ts
export function useQuietResourceFamily<T>(family: ResourceFamily<T>, keys: readonly string[], enabled = true): Readonly<Record<string, T>>
```

The values of `useQuietResourceFamilyState`.

**`useRefreshed`** · `src/frontend/hooks/useRefreshed.ts:20-31` · function · ×2 files · ×3 uses

```ts
export function useRefreshed<T>(key: string, read: (signal: AbortSignal) => Promise<T>, { intervalMs, active, version = 0, refreshOnFocus, fallback }: RefreshedOptions): { value: T | undefined; error: string | null }
```

Polls `read` while `active`. A failure keeps the earlier value of the same `key`; `error` is null once a read succeeds.

**`useUndoRedoKeys`** · `src/frontend/hooks/useUndoRedoKeys.ts:12-32` · function · ×2 files · ×2 uses

```ts
export function useUndoRedoKeys(
  undo: () => void,
  redo: () => void,
  enabled: boolean,
  isOwnTarget: (target: EventTarget | null) => boolean = () => true,
)
```

Ctrl/Cmd+Z undoes, Ctrl/Cmd+Shift+Z and Ctrl/Cmd+Y redo.
Every enabled view of a key scope hears each press: with several at once `isOwnTarget` must accept it in only one.

**`useWheelGestures`** · `src/frontend/hooks/useWheelGestures.ts:6-11` · function · ×2 files · ×2 uses

```ts
export function useWheelGestures(boxRef: RefObject<HTMLElement | SVGSVGElement | null>, { isEnabled = true, isZoomOnly, ignoreTarget, onPan, onZoom }: WheelGestures & { isEnabled?: boolean })
```

`listenToWheelGestures` while the surface is mounted. The callbacks must be stable: a new one starts a new gesture.

**`EditorPath`** · `src/frontend/hooks/useEditorPath.ts:8-11` · interface · ×1 files · ×1 uses

```ts
export interface EditorPath
```

The file an editor shows: `generation` counts the other files opened there, a rename keeps it. Use it as the editor's key.

**`LatexBuildState`** · `src/frontend/hooks/useLatexBuild.ts:19-26` · interface · ×1 files · ×2 uses

```ts
export interface LatexBuildState
```

**`RenderedDocument`** · `src/frontend/hooks/useFollowedFile.ts:12-14` · type · ×1 files · ×1 uses

```ts
export type RenderedDocument
```

**`lastLineBounds`** · `src/frontend/hooks/useSelectionAction.ts:9-11` · function · ×1 files · ×2 uses

```ts
export function lastLineBounds(range: Range): DOMRect
```

Bounds of the last line `range` selects, where a floating action goes.

**`liftToTopLayer`** · `src/frontend/hooks/useTopLayer.ts:10-44` · function · ×1 files · ×1 uses

```ts
export function liftToTopLayer(anchor: HTMLElement, menu: HTMLElement): (() => void) | undefined
```

Lift `menu` above everything at the place it has now, and keep it there relative to `anchor` while something scrolls.
Returns the undo, nothing for a menu left alone: one not placed absolutely in `anchor`, one under CSS zoom, a browser without popovers.

**`offeringToWriteAnew`** · `src/frontend/hooks/useRootFileDocument.ts:50-52` · function · ×1 files · ×1 uses

```ts
export function offeringToWriteAnew(gone: ApiError): ApiError
```

The refusal `gone` for a user whose next save writes the file anew.

**`openChatOn`** · `src/frontend/hooks/useDocumentChat.ts:21-28` · function · ×1 files · ×2 uses

```ts
export async function openChatOn(path: string, threadId: string | undefined): Promise<OpenedWorkbenchChat>
```

Open the chat of `path` on `threadId`. One the user or the engine no longer has falls back to the file's active thread.

**`useConnectionState`** · `src/frontend/hooks/useConnectionState.ts:10-12` · function · ×1 files · ×1 uses

```ts
export function useConnectionState(): ConnectionState
```

The aggregate state of the data layer's streams; `open` on the server and before hydration.

**`useDebouncedCall`** · `src/frontend/hooks/useDebouncedSave.ts:12-40` · function · ×1 files · ×1 uses

```ts
export function useDebouncedCall(delayMs: number, maxWaitMs?: number): { schedule: (action: () => void) => void; flush: () => void; cancel: () => void; isPending: () => boolean }
```

Run the latest scheduled action once `delayMs` passed without another `schedule`, at the latest `maxWaitMs` after the first one waiting.

- `flush()` runs a pending action now, `cancel()` drops it, `isPending()` tells whether one waits
- A pending action still runs after unmount, unless the owner cancels or flushes it in its own cleanup

**`useDebouncedSave`** · `src/frontend/hooks/useDebouncedSave.ts:46-63` · function · ×1 files · ×1 uses

```ts
export function useDebouncedSave<T>(value: T | null, save: (value: T, force: boolean) => void, delayMs: number): (force?: boolean) => void
```

Autosave `value` once it has been quiet for `delayMs`, and once more on unmount, null saves nothing.
The returned `flush(force)` saves at once and hands `force` to `save`, which gets false from every autosave.

**`useEscapeWithin`** · `src/frontend/hooks/useEscapeLayer.ts:63-65` · function · ×1 files · ×1 uses

```ts
export function useEscapeWithin(boxRef: RefObject<HTMLElement | null>, active: boolean)
```

Keep an Escape pressed inside `boxRef` from the layers beneath while `active`, and leave it to the key handlers in the box.

**`useIsBackendDown`** · `src/frontend/hooks/useConnectionState.ts:15-40` · function · ×1 files · ×1 uses

```ts
export function useIsBackendDown(): boolean
```

Whether the backend itself is down: a stream has dropped and a request goes unanswered too. Nothing is polled while every stream is up.

**`useLiveSelection`** · `src/frontend/hooks/useSelectionAction.ts:29-35` · function · ×1 files · ×1 uses

```ts
export function useLiveSelection<T>(containerRef: RefObject<HTMLElement | null>, read: (container: HTMLElement) => T | null): SelectionAction<T>
```

The selection as `read` answers it while it is being made, null as soon as `read` rejects it.

**`useQuietResourceFamilyState`** · `src/frontend/hooks/useResource.ts:169-176` · function · ×1 files · ×1 uses

```ts
export function useQuietResourceFamilyState<T>(
  family: ResourceFamily<T>, keys: readonly string[], enabled = true,
): { values: Readonly<Record<string, T>>; errors: Readonly<Record<string, string>> }
```

Like `useResourceFamily`, loading by a quiet read. `errors` says by key why a member without a value could not be read.

**`useRefusedOutgoing`** · `src/frontend/hooks/useOutgoing.ts:27-29` · function · ×1 files · ×2 uses

```ts
export function useRefusedOutgoing(outgoing: OutgoingText | null, hasFailed: boolean)
```

Gives `outgoing` back when the chat it waits for `hasFailed` to open.

**`useReleasedSelection`** · `src/frontend/hooks/useSelectionAction.ts:38-53` · function · ×1 files · ×1 uses

```ts
export function useReleasedSelection<T>(containerRef: RefObject<HTMLElement | null>, read: (container: HTMLElement) => T | null): SelectionAction<T>
```

The selection once the pointer or key that made it is released. It stays when `read` rejects a later one, and goes when it collapses.

**`useResourceFamily`** · `src/frontend/hooks/useResource.ts:162-166` · function · ×1 files · ×1 uses

```ts
export function useResourceFamily<T>(label: string, family: ResourceFamily<T>, keys: readonly string[]): Readonly<Record<string, T>>
```

Loaded values of `family`'s members under `keys`, the same object while none changed. Loads by a startup read while one is unloaded.

**`useSharedPolling`** · `src/frontend/hooks/usePolling.ts:54-61` · function · ×1 files · ×1 uses

```ts
export function useSharedPolling(load: () => void, intervalMs: number): void
```

`usePolling` with one timer for all readers of `load`, which run it every `intervalMs` together.

- Each reader also runs it when it mounts and when the page shows again
- `load` is the same function for all of them and shares a run under way itself

**`useSmoothText`** · `src/frontend/hooks/useSmoothText.ts:17-30` · function · ×1 files · ×1 uses

```ts
export function useSmoothText(text: string): string
```

`text`, growing steadily while it streams in.
It shows at once when first seen, when very long, when it changed other than by growing, and under reduced motion.

**`useSpeechInput`** · `src/frontend/hooks/useSpeechInput.ts:158-281` · function · ×1 files · ×1 uses

```ts
export function useSpeechInput(text: string | (() => string), setText: (text: string) => void)
```

Dictates until toggled off, then appends the transcript to `text`, or to what it answers then. Meanwhile `preview` streams it and `text` stays editable.

**`useTopLayer`** · `src/frontend/hooks/useTopLayer.ts:47-52` · function · ×1 files · ×1 uses

```ts
export function useTopLayer(anchorRef: RefObject<HTMLElement | null>, menuRef: RefObject<HTMLElement | null>, open: boolean)
```

Keep a menu its own classes place in `anchorRef` above everything while `open`.

**`writeStoredString`** · `src/frontend/hooks/useStoredString.ts:20-24` · function · ×1 files · ×1 uses

```ts
export function writeStoredString(key: string, value: string | null): void
```

Null removes the key. Readers in this tab see the change.
