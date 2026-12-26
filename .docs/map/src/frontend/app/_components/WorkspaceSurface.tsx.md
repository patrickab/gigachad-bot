# `src/frontend/app/_components/WorkspaceSurface.tsx`

Picks what a tab shows (chat, agent, canvas, document, workbench, factory or plugin) and the top bar to match.

Each kind of item needs its own controls in the top bar and its own rules for running under the bar and the sidebars. This is the one place that pairs an item kind with its view, its bar and its side chat.

Consumes:
- The tab's shown item and settings from the tab context
- The chat, already rendered, from the tab's content
- The platform's features, which say whether LaTeX and notebooks can be hosted
- The user's host access, which decides whether a canvas has a chat, and between a Pi chat and the PDF's local assistant
- The table of item kinds, for the input that marks a tab as worked in
- The layout of the main area, the tab's root and the tab stack (`data-tab-stack`) around it, to run a canvas under the sidebars

Provides:
- Named places in the top bar into which the views render their own controls
- The public share link control of a canvas stored in the app, under the canvas's document key
- The measured fit of the conversation bar to its controls and the chat column
- The floating window of a factory agent, opened from anywhere in the surface
- Tab activity marks for keystrokes on a canvas and edits in documents and workbenches
- A canvas that fills the tab's whole width behind the sidebar and the file panel, also while they move

Invariants:
- Every item kind has a case that returns its bar and body
- The item's kind alone picks the surface: `canvas` the document editor, `scratch` the unsaved canvas, `architecture` the architecture window
- A renamed workbench file keeps the `sessionKey` it was opened with, because that key keeps its editor mounted
- The surface's `left` and `right` are written outside React, only while it runs under the sidebars: a style prop on it must not set them
- The share button is keyed by the canvas, so a link created for one canvas is not shown for the next

State:
- Which side chats are open, the bar's fit, the open agent window and the architecture's connection style, in component state

Facts:
- A canvas with an absolute path is a file of a mounted folder: it gets no share button, nor do the scratch canvas and an architecture, because share links point only to stored documents and assets
- The sidebar insets are not custom properties: an inherited one restyles every element of the surface on each frame of a sidebar drag
- The insets are written once in a layout effect before any resize event, because the canvas places its camera by the width it finds on mount
- When the bar's controls cover the chat column even with their names collapsed, it becomes a card and the conversation starts below it; otherwise the conversation runs under the bar
- A LaTeX item opens as a plain document where the platform hosts no LaTeX workbench, and a notebook likewise without Jupyter
- A notebook is a document item yet opens in the notebook workbench, without the prepare step LaTeX and Markdown items go through
- A canvas screenshot opens the canvas chat and lands in its draft; the scratch canvas has no chat
- Closing a canvas's editor makes the tab show the scratch canvas; saving the scratch canvas makes it show the saved canvas
- The architecture view shares the canvas's bar but starts below it and does not run under the sidebars
- The chat and the harness choice share one model dropdown, so switching the harness inside it keeps it open

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/FloatViewButton.tsx`](FloatViewButton.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/PanelToggleButton.tsx`](../../components/ui/PanelToggleButton.tsx.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/components/ui/top-bar/TopBar.tsx`](../../components/ui/top-bar/TopBar.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarFit.tsx`](../../components/ui/top-bar/TopBarFit.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/ContextUsage.tsx`](../../features/chat/ContextUsage.tsx.md)
- [`src/frontend/features/chat/chatStore.ts`](../../features/chat/chatStore.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/LazyDocumentEditor.ts`](../../features/editor/LazyDocumentEditor.ts.md)
- [`src/frontend/features/editor/architecture/LazyArchitectureWindow.ts`](../../features/editor/architecture/LazyArchitectureWindow.ts.md)
- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](../../features/editor/canvas/LazyCanvas.ts.md)
- [`src/frontend/features/editor/diff/LazyDiffViewer.ts`](../../features/editor/diff/LazyDiffViewer.ts.md)
- [`src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts`](../../features/editor/pdf/LazyAnnotatedPdfViewer.ts.md)
- [`src/frontend/features/editor/pdf/LazyPdfAssistant.ts`](../../features/editor/pdf/LazyPdfAssistant.ts.md)
- [`src/frontend/features/editor/snapViews.tsx`](../../features/editor/snapViews.tsx.md)
- [`src/frontend/features/factory/LazyFactory.ts`](../../features/factory/LazyFactory.ts.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](../../features/factory/panel/agentWindow.ts.md)
- [`src/frontend/features/latex/LazyLatexWorkbench.ts`](../../features/latex/LazyLatexWorkbench.ts.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/navigation/itemKinds.ts`](../../features/navigation/itemKinds.ts.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/plugins/LazyPlugin.ts`](../../features/plugins/LazyPlugin.ts.md)
- [`src/frontend/features/plugins/snapPluginView.tsx`](../../features/plugins/snapPluginView.tsx.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../../features/settings/ModelDropdown.tsx.md)
- [`src/frontend/features/settings/ReasoningSelector.tsx`](../../features/settings/ReasoningSelector.tsx.md)
- [`src/frontend/features/settings/ThemeToggle.tsx`](../../features/settings/ThemeToggle.tsx.md)
- [`src/frontend/features/sharing/ShareButton.tsx`](../../features/sharing/ShareButton.tsx.md)
- [`src/frontend/features/workbench/LazyWorkbench.ts`](../../features/workbench/LazyWorkbench.ts.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](../../features/workbench/snapWorkbenchView.tsx.md)
- [`src/frontend/features/workbench/usePreparedWorkbench.ts`](../../features/workbench/usePreparedWorkbench.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](TabContent.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelProps`](#interface-ModelProps) | type | ×1 | ×1 | Model picker props shared by the chat, document and Pi top bars. | `src/frontend/app/_components/WorkspaceSurface.tsx:63` |
| [`WorkspaceSurface`](#interface-WorkspaceSurface) | function | ×1 | ×1 | The top bar and the surface of the tab's current mode. | `src/frontend/app/_components/WorkspaceSurface.tsx:186-485` |
| [`useSidebarInsets`](#interface-useSidebarInsets) | function | ×0 | ×0 | Extend the surface over the tab's whole width while it runs under the sidebars, the cards float over it: left to the… | `src/frontend/app/_components/WorkspaceSurface.tsx:159-183` |

<a id="interface-ModelProps"></a>

**`ModelProps`** · `src/frontend/app/_components/WorkspaceSurface.tsx:63` · type · ×1 files · ×1 uses

```tsx
export type ModelProps
```

Model picker props shared by the chat, document and Pi top bars.

<a id="interface-WorkspaceSurface"></a>

**`WorkspaceSurface`** · `src/frontend/app/_components/WorkspaceSurface.tsx:186-485` · function · ×1 files · ×1 uses

```tsx
export function WorkspaceSurface({ modelProps, reasoningLevels, reasoningEffort, chat, chatBody, launcher, launchHarness }: WorkspaceSurfaceProps)
```

The top bar and the surface of the tab's current mode.

<a id="interface-useSidebarInsets"></a>

**`useSidebarInsets`** · `src/frontend/app/_components/WorkspaceSurface.tsx:159-183` · function · ×0 files · ×0 uses

```tsx
export function useSidebarInsets(surfaceRef: RefObject<HTMLElement | null>, runsUnderSidebars: boolean)
```

Extend the surface over the tab's whole width while it runs under the sidebars, the cards float over it:
left to the app's edge (past the sidebar, left of the tab stack), right to the tab's edge (past the file panel).
Written as the surface's own `left` and `right`: an inherited custom property would restyle every element in it on each drag frame.
