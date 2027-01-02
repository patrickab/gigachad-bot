# `src/frontend/app/_components/WorkspaceSurface.tsx`

Picks what a tab shows (chat, agent, document, workbench, factory, view, plugin) and the top bar to match.

Each kind of item needs its own controls in the top bar and its own rules for running under the bar and the sidebars. This is the one place that pairs an item kind with its view, its bar and its side chat.

Consumes:
- The tab's shown item and settings from the tab context
- The chat, already rendered, from the tab's content
- The user's host access
- The table of item kinds and the registry of view kinds
- The layout of the main area, tab root and tab stack, to run a canvas under the sidebars
- The save of open document editors, before an item is closed or a followed link replaces it

Provides:
- Named places in the top bar into which the views render their controls
- The share link control of a canvas stored in the app
- The measured fit of the conversation bar
- The floating window of a factory agent
- Tab activity marks for keystrokes on a canvas and edits in documents and workbenches
- A `view` item drawn by its registered kind, with a button to float it
- The close buttons of documents, workbenches, notebooks, diffs, views and plugins close only once the shown path's open editors have saved, and only if the tab still shows that path
- A link followed in a document or the Markdown workbench replaces the item only once the shown file is saved and the tab still shows it
- Escape on a workbench, notebook or project diff in the active tab closes it only once its text is saved
- Editors in the surface count as shown inside the item's saved id (`savedItemId`: the path, for a session an id of the tab's own), without an item inside the tab's id

Invariants:
- Every item kind has a case that returns its bar and body
- The surface's `left` and `right` are written only by `useSidebarInsets`, outside React; a `style` prop setting them would fight it

State:
- Which side chats are open, the bar's fit, the architecture's connection style and the canvas capture on its way to the canvas chat

Facts:
- The `document` and `changelog` kinds share one case; `diff` has its own
- A close an editor asks for itself (`onClose`) and leaving a canvas are not gated on a save here
- The canvas's document editor is not keyed by path here: `DocumentEditor` keys its editors of files itself, so that a rename keeps them
- The tex folder a LaTeX workbench reports is stored in the tab's item
- A launcher that turns into its new thread, a legacy session into its thread and a stored document into a file are no openings by the user: their performance record is dropped, in the tab in front only
- Whether the tab is in front is read when that happens, not taken from `isActive`: what the agent's tab is handed would change with it, and a switch of tabs would render that tab
- A canvas on disk and an architecture get no share button
- When the bar's controls cover the chat column even collapsed, it becomes a card
- The 'Open workbench' button of a Markdown file shows only while its own window or panel shows the document, not once that is closed (put away)

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/CanvasLedge.tsx`](CanvasLedge.tsx.md)
- [`src/frontend/app/_components/FloatViewButton.tsx`](FloatViewButton.tsx.md)
- [`src/frontend/components/ui/CenterCard.tsx`](../../components/ui/CenterCard.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/PanelToggleButton.tsx`](../../components/ui/PanelToggleButton.tsx.md)
- [`src/frontend/components/ui/UnfoldingTools.tsx`](../../components/ui/UnfoldingTools.tsx.md)
- [`src/frontend/components/ui/center.ts`](../../components/ui/center.ts.md)
- [`src/frontend/components/ui/snap-view/TabView.tsx`](../../components/ui/snap-view/TabView.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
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
- [`src/frontend/features/editor/openDocuments.ts`](../../features/editor/openDocuments.ts.md)
- [`src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts`](../../features/editor/pdf/LazyAnnotatedPdfViewer.ts.md)
- [`src/frontend/features/editor/pdf/LazyPdfAssistant.ts`](../../features/editor/pdf/LazyPdfAssistant.ts.md)
- [`src/frontend/features/editor/snapViews.tsx`](../../features/editor/snapViews.tsx.md)
- [`src/frontend/features/factory/LazyFactory.ts`](../../features/factory/LazyFactory.ts.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](../../features/factory/panel/agentWindow.ts.md)
- [`src/frontend/features/factory/snapAgentView.tsx`](../../features/factory/snapAgentView.tsx.md)
- [`src/frontend/features/latex/LazyLatexWorkbench.ts`](../../features/latex/LazyLatexWorkbench.ts.md)
- [`src/frontend/features/navigation/SidebarToggleButton.tsx`](../../features/navigation/SidebarToggleButton.tsx.md)
- [`src/frontend/features/navigation/itemKinds.ts`](../../features/navigation/itemKinds.ts.md)
- [`src/frontend/features/navigation/tabs.ts`](../../features/navigation/tabs.ts.md)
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
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](TabContent.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelProps`](#interface-ModelProps) | type | ×1 | ×1 |  | `src/frontend/app/_components/WorkspaceSurface.tsx:67` |
| [`WorkspaceSurface`](#interface-WorkspaceSurface) | function | ×1 | ×1 |  | `src/frontend/app/_components/WorkspaceSurface.tsx:170-511` |
| [`useSidebarInsets`](#interface-useSidebarInsets) | function | ×0 | ×0 | Extend the surface under the sidebar cards, over the whole width of the app and tab, by setting its `left` and `right`… | `src/frontend/app/_components/WorkspaceSurface.tsx:141-168` |

<a id="interface-ModelProps"></a>

**`ModelProps`** · `src/frontend/app/_components/WorkspaceSurface.tsx:67` · type · ×1 files · ×1 uses

```tsx
export type ModelProps
```

<a id="interface-WorkspaceSurface"></a>

**`WorkspaceSurface`** · `src/frontend/app/_components/WorkspaceSurface.tsx:170-511` · function · ×1 files · ×1 uses

```tsx
export function WorkspaceSurface({ modelProps, reasoningLevels, reasoningEffort, chat, chatBody, launcher, launchHarness }: WorkspaceSurfaceProps)
```

<a id="interface-useSidebarInsets"></a>

**`useSidebarInsets`** · `src/frontend/app/_components/WorkspaceSurface.tsx:141-168` · function · ×0 files · ×0 uses

```tsx
export function useSidebarInsets(surfaceRef: RefObject<HTMLElement | null>, runsUnderSidebars: boolean)
```

Extend the surface under the sidebar cards, over the whole width of the app and tab, by setting its `left` and `right` styles.
