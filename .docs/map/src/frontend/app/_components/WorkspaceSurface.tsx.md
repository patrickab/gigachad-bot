# `src/frontend/app/_components/WorkspaceSurface.tsx`

The workspace's top bar and the surface of the tab's current mode (chat, Pi, canvas, document, workbench, factory,…

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/PanelToggleButton.tsx`](../../components/ui/PanelToggleButton.tsx.md)
- [`src/frontend/components/ui/TopBarFit.tsx`](../../components/ui/TopBarFit.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/ContextUsage.tsx`](../../features/chat/ContextUsage.tsx.md)
- [`src/frontend/features/chat/chatStore.ts`](../../features/chat/chatStore.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/LazyDocumentEditor.ts`](../../features/editor/LazyDocumentEditor.ts.md)
- [`src/frontend/features/editor/architecture/LazyArchitectureWindow.ts`](../../features/editor/architecture/LazyArchitectureWindow.ts.md)
- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](../../features/editor/canvas/LazyCanvas.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasView.ts`](../../features/editor/canvas/useCanvasView.ts.md)
- [`src/frontend/features/editor/diff/LazyDiffViewer.ts`](../../features/editor/diff/LazyDiffViewer.ts.md)
- [`src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts`](../../features/editor/pdf/LazyAnnotatedPdfViewer.ts.md)
- [`src/frontend/features/editor/pdf/LazyPdfAssistant.ts`](../../features/editor/pdf/LazyPdfAssistant.ts.md)
- [`src/frontend/features/factory/LazyFactory.ts`](../../features/factory/LazyFactory.ts.md)
- [`src/frontend/features/latex/LazyLatexWorkbench.ts`](../../features/latex/LazyLatexWorkbench.ts.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/navigation/TopBar.tsx`](../../features/navigation/TopBar.tsx.md)
- [`src/frontend/features/navigation/TopBarSlots.tsx`](../../features/navigation/TopBarSlots.tsx.md)
- [`src/frontend/features/navigation/itemKinds.ts`](../../features/navigation/itemKinds.ts.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/agentWindow.ts`](../../features/pi/agentWindow.ts.md)
- [`src/frontend/features/plugins/LazyPlugin.ts`](../../features/plugins/LazyPlugin.ts.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../../features/settings/ModelDropdown.tsx.md)
- [`src/frontend/features/settings/ReasoningSelector.tsx`](../../features/settings/ReasoningSelector.tsx.md)
- [`src/frontend/features/settings/ThemeToggle.tsx`](../../features/settings/ThemeToggle.tsx.md)
- [`src/frontend/features/workbench/LazyWorkbench.ts`](../../features/workbench/LazyWorkbench.ts.md)
- [`src/frontend/features/workbench/usePreparedWorkbench.ts`](../../features/workbench/usePreparedWorkbench.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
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
| [`ModelProps`](#interface-ModelProps) | type | ×1 | ×1 | Model picker props shared by the chat, document and Pi top bars. | `src/frontend/app/_components/WorkspaceSurface.tsx:51` |
| [`WorkspaceSurface`](#interface-WorkspaceSurface) | function | ×1 | ×1 | The top bar and the surface of the tab's current mode. | `src/frontend/app/_components/WorkspaceSurface.tsx:149-396` |

<a id="interface-ModelProps"></a>

**`ModelProps`** · `src/frontend/app/_components/WorkspaceSurface.tsx:51` · type · ×1 files · ×1 uses

```tsx
export type ModelProps
```

Model picker props shared by the chat, document and Pi top bars.

<a id="interface-WorkspaceSurface"></a>

**`WorkspaceSurface`** · `src/frontend/app/_components/WorkspaceSurface.tsx:149-396` · function · ×1 files · ×1 uses

```tsx
export function WorkspaceSurface({ canvas, modelProps, reasoningLevels, reasoningEffort, chat, chatColumn, chatBody, launch, onLaunched, launchHarness }: WorkspaceSurfaceProps)
```

The top bar and the surface of the tab's current mode.
