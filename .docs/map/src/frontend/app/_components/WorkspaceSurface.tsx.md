# `src/frontend/app/_components/WorkspaceSurface.tsx`

Picks what a tab shows (chat, agent, canvas, document, workbench, factory or plugin) and the top bar to match.

Each kind of item needs its own controls in the top bar and its own rules for running under the bar and the sidebars. This is the one place that pairs an item kind with its view, its bar and its side chat.

Consumes:
- The tab's shown item and settings from the tab context
- The chat, already rendered, from the tab's content
- The platform's features (LaTeX, notebooks) and the user's host access
- The table of item kinds
- The layout of the main area, tab root and tab stack, to run a canvas under the sidebars

Provides:
- Named places in the top bar into which the views render their controls
- The share link control of a canvas stored in the app
- The measured fit of the conversation bar
- The floating window of a factory agent
- Tab activity marks for keystrokes on a canvas and edits in documents and workbenches
- A canvas that fills the tab's whole width behind the sidebar and file panel

Invariants:
- Every item kind has a case that returns its bar and body
- A renamed workbench file keeps its `sessionKey`, which keeps its editor mounted
- The surface's `left` and `right` are written outside React while it runs under the sidebars
- The share button is keyed by the canvas

State:
- Which side chats are open, the bar's fit, the open agent window and the architecture's connection style

Facts:
- A launcher that turns into its new thread, a legacy session into its thread and a stored document into its file on disk are no openings by the user: the performance record the tab manager starts for them is dropped, in the tab in front only
- A canvas with an absolute path and an architecture get no share button
- The sidebar insets are not custom properties: an inherited one would restyle every element on each drag frame
- The insets are written once in a layout effect before the canvas places its camera
- When the bar's controls cover the chat column even collapsed, it becomes a card
- LaTeX items open as plain documents where the platform hosts no LaTeX workbench, notebooks likewise without Jupyter
- A closed (put away) document view takes its top bar actions along
- The chat and harness choice share one model dropdown

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/FloatViewButton.tsx`](FloatViewButton.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/PanelToggleButton.tsx`](../../components/ui/PanelToggleButton.tsx.md)
- [`src/frontend/components/ui/snap-view/TabView.tsx`](../../components/ui/snap-view/TabView.tsx.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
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
- [`src/frontend/features/factory/snapAgentView.tsx`](../../features/factory/snapAgentView.tsx.md)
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
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](TabContent.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelProps`](#interface-ModelProps) | type | ×1 | ×1 | Model picker props shared by the chat, document and Pi top bars. | `src/frontend/app/_components/WorkspaceSurface.tsx:68` |
| [`WorkspaceSurface`](#interface-WorkspaceSurface) | function | ×1 | ×1 | The top bar and the surface of the tab's current mode. | `src/frontend/app/_components/WorkspaceSurface.tsx:196-515` |
| [`useSidebarInsets`](#interface-useSidebarInsets) | function | ×0 | ×0 | Extend the surface over the tab's whole width while it runs under the sidebars, the cards float over it: left to the… | `src/frontend/app/_components/WorkspaceSurface.tsx:169-193` |

<a id="interface-ModelProps"></a>

**`ModelProps`** · `src/frontend/app/_components/WorkspaceSurface.tsx:68` · type · ×1 files · ×1 uses

```tsx
export type ModelProps
```

Model picker props shared by the chat, document and Pi top bars.

<a id="interface-WorkspaceSurface"></a>

**`WorkspaceSurface`** · `src/frontend/app/_components/WorkspaceSurface.tsx:196-515` · function · ×1 files · ×1 uses

```tsx
export function WorkspaceSurface({ modelProps, reasoningLevels, reasoningEffort, chat, chatBody, launcher, launchHarness }: WorkspaceSurfaceProps)
```

The top bar and the surface of the tab's current mode.

<a id="interface-useSidebarInsets"></a>

**`useSidebarInsets`** · `src/frontend/app/_components/WorkspaceSurface.tsx:169-193` · function · ×0 files · ×0 uses

```tsx
export function useSidebarInsets(surfaceRef: RefObject<HTMLElement | null>, runsUnderSidebars: boolean)
```

Extend the surface over the tab's whole width while it runs under the sidebars, the cards float over it:
left to the app's edge (past the sidebar, left of the tab stack), right to the tab's edge (past the file panel).
Written as the surface's own `left` and `right`: an inherited custom property would restyle every element in it on each drag frame.
