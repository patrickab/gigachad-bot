# `src/frontend/lib/perf/index.ts`

Entry to the web app's performance recording: views mark here when an interaction starts and what is on screen.

Records what the user waits for in the page. The app starts recording once per page load, which wires up press listening, request timing, smoothness recording, sending and the `app_load` interaction.

Consumes:
- The data layer's API base address, to tell which requests count
- The sibling modules of interactions, presses, request timings, smoothness, sending and view state

Provides:
- Starting the page's recording; a repeated call and the prerender change nothing
- Marking interactions, the surface in front and whether an answer streams

Facts:
- Recording is off until started: surfaces shown before that are never noted, and records and request headers made before it are not produced

## Directory

- [`src/frontend/lib/perf/`](../perf.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../client/index.ts.md)
- [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md)
- [`src/frontend/lib/perf/presses.ts`](presses.ts.md)
- [`src/frontend/lib/perf/recording.ts`](recording.ts.md)
- [`src/frontend/lib/perf/requestTimings.ts`](requestTimings.ts.md)
- [`src/frontend/lib/perf/sending.ts`](sending.ts.md)
- [`src/frontend/lib/perf/smoothness.ts`](smoothness.ts.md)
- [`src/frontend/lib/perf/view.ts`](view.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/app/_components/useTabRecording.ts`](../../app/_components/useTabRecording.ts.md)
- [`src/frontend/app/page.tsx`](../../app/page.tsx.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/conversation/useConversationRecording.ts`](../../features/conversation/useConversationRecording.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](../../features/editor/NeovimEditor.tsx.md)
- [`src/frontend/features/editor/RawFileView.tsx`](../../features/editor/RawFileView.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../../features/editor/diff/DiffSurface.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/factory/FactorySurface.tsx`](../../features/factory/FactorySurface.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/latex/LatexWorkbench.tsx`](../../features/latex/LatexWorkbench.tsx.md)
- [`src/frontend/features/mobile/MobileClient.tsx`](../../features/mobile/MobileClient.tsx.md)
- [`src/frontend/features/mobile/MobileComposer.tsx`](../../features/mobile/MobileComposer.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../../features/mobile/MobileScreen.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](../../features/mobile/canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../../features/mobile/chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/drafts.ts`](../../features/mobile/drafts.ts.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../../features/mobile/factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/files/FileReader.tsx`](../../features/mobile/files/FileReader.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](../../features/mobile/review/DiffView.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../../features/mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../../features/mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../../features/mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../../features/mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../../features/mobile/ui.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](../../features/mobile/workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/itemKinds.ts`](../../features/navigation/itemKinds.ts.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](../../features/pi/factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../../features/pi/useThreadWorkspace.tsx.md)
- [`src/frontend/hooks/useFileOpening.ts`](../../hooks/useFileOpening.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cancelInteraction`](interactions.ts.md#interface-cancelInteraction) | re-export | ×33 | ×58 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:12` |
| [`interactionPainted`](interactions.ts.md#interface-interactionPainted) | re-export | ×23 | ×40 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:12` |
| [`startInteraction`](interactions.ts.md#interface-startInteraction) | re-export | ×20 | ×28 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:12` |
| [`showSurface`](view.ts.md#interface-showSurface) | re-export | ×6 | ×6 | from src/frontend/lib/perf/view.ts | `src/frontend/lib/perf/index.ts:14` |
| [`InteractionName`](interactions.ts.md#interface-InteractionName) | re-export | ×4 | ×4 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:13` |
| [`Surface`](view.ts.md#interface-Surface) | re-export | ×3 | ×3 | from src/frontend/lib/perf/view.ts | `src/frontend/lib/perf/index.ts:15` |
| [`setStreaming`](#interface-setStreaming) | function | ×3 | ×6 | Note whether an answer streams in the view in front. | `src/frontend/lib/perf/index.ts:29-32` |
| [`handOutTrace`](interactions.ts.md#interface-handOutTrace) | re-export | ×2 | ×2 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:12` |
| [`startPageRecording`](#interface-startPageRecording) | function | ×2 | ×2 | Turn recording on for this page load and start `app_load`; a repeated call and the prerender change nothing. | `src/frontend/lib/perf/index.ts:18-26` |
| [`PickerKind`](interactions.ts.md#interface-PickerKind) | re-export | ×1 | ×3 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:13` |
| [`SearchKind`](interactions.ts.md#interface-SearchKind) | re-export | ×1 | ×1 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:13` |
| [`endInteraction`](interactions.ts.md#interface-endInteraction) | re-export | ×1 | ×1 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:12` |
| [`Step`](interactions.ts.md#interface-Step) | re-export | ×0 | ×0 | from src/frontend/lib/perf/interactions.ts | `src/frontend/lib/perf/index.ts:13` |

<a id="interface-cancelInteraction"></a>

**`cancelInteraction`** · `src/frontend/lib/perf/index.ts:12` · re-export · ×33 files · ×58 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md#interface-cancelInteraction)

<a id="interface-interactionPainted"></a>

**`interactionPainted`** · `src/frontend/lib/perf/index.ts:12` · re-export · ×23 files · ×40 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md#interface-interactionPainted)

<a id="interface-startInteraction"></a>

**`startInteraction`** · `src/frontend/lib/perf/index.ts:12` · re-export · ×20 files · ×28 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md#interface-startInteraction)

<a id="interface-showSurface"></a>

**`showSurface`** · `src/frontend/lib/perf/index.ts:14` · re-export · ×6 files · ×6 uses

Defined in [`src/frontend/lib/perf/view.ts`](view.ts.md#interface-showSurface)

<a id="interface-InteractionName"></a>

**`InteractionName`** · `src/frontend/lib/perf/index.ts:13` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md#interface-InteractionName)

<a id="interface-Surface"></a>

**`Surface`** · `src/frontend/lib/perf/index.ts:15` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/perf/view.ts`](view.ts.md#interface-Surface)

<a id="interface-setStreaming"></a>

**`setStreaming`** · `src/frontend/lib/perf/index.ts:29-32` · function · ×3 files · ×6 uses

```ts
export function setStreaming(isStreaming: boolean): void
```

Note whether an answer streams in the view in front.

<a id="interface-handOutTrace"></a>

**`handOutTrace`** · `src/frontend/lib/perf/index.ts:12` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md#interface-handOutTrace)

<a id="interface-startPageRecording"></a>

**`startPageRecording`** · `src/frontend/lib/perf/index.ts:18-26` · function · ×2 files · ×2 uses

```ts
export function startPageRecording(): void
```

Turn recording on for this page load and start `app_load`; a repeated call and the prerender change nothing.

<a id="interface-PickerKind"></a>

**`PickerKind`** · `src/frontend/lib/perf/index.ts:13` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md#interface-PickerKind)

<a id="interface-SearchKind"></a>

**`SearchKind`** · `src/frontend/lib/perf/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md#interface-SearchKind)

<a id="interface-endInteraction"></a>

**`endInteraction`** · `src/frontend/lib/perf/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md#interface-endInteraction)

<a id="interface-Step"></a>

**`Step`** · `src/frontend/lib/perf/index.ts:13` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md#interface-Step)
