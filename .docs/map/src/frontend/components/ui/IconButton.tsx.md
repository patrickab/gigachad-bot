# `src/frontend/components/ui/IconButton.tsx`

The app's small square icon-only button with hover, focus and disabled looks.

Provides:
- A required accessible name, since the button shows no text
- Caller classes are merged over the default look

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/FloatViewButton.tsx`](../../app/_components/FloatViewButton.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/components/content/passages/PassageCards.tsx`](../content/passages/PassageCards.tsx.md)
- [`src/frontend/components/diagram/DiagramDetails.tsx`](../diagram/DiagramDetails.tsx.md)
- [`src/frontend/components/diagram/DiagramSurface.tsx`](../diagram/DiagramSurface.tsx.md)
- [`src/frontend/components/ui/FindBar.tsx`](FindBar.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](FloatingWindow.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](PillTabs.tsx.md)
- [`src/frontend/components/ui/PopoverSelector.tsx`](PopoverSelector.tsx.md)
- [`src/frontend/components/ui/SidebarTakeover.tsx`](SidebarTakeover.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](snap-view/SidebarView.tsx.md)
- [`src/frontend/features/editor/EditorSidebar.tsx`](../../features/editor/EditorSidebar.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/MarkdownEditor.tsx`](../../features/editor/MarkdownEditor.tsx.md)
- [`src/frontend/features/editor/OCRPanel.tsx`](../../features/editor/OCRPanel.tsx.md)
- [`src/frontend/features/editor/ReplacedTexts.tsx`](../../features/editor/ReplacedTexts.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](../../features/editor/architecture/ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/editor/canvas/canvasFailures.tsx`](../../features/editor/canvas/canvasFailures.tsx.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](../../features/editor/diff/diffTree.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/latex/DownloadPdfButton.tsx`](../../features/latex/DownloadPdfButton.tsx.md)
- [`src/frontend/features/latex/present/PresentButton.tsx`](../../features/latex/present/PresentButton.tsx.md)
- [`src/frontend/features/memory/MemoryLibrary.tsx`](../../features/memory/MemoryLibrary.tsx.md)
- [`src/frontend/features/navigation/FileMountPicker.tsx`](../../features/navigation/FileMountPicker.tsx.md)
- [`src/frontend/features/navigation/UsageDashboard.tsx`](../../features/navigation/UsageDashboard.tsx.md)
- [`src/frontend/features/notebook/NotebookToolbar.tsx`](../../features/notebook/NotebookToolbar.tsx.md)
- [`src/frontend/features/pi/BtwPanel.tsx`](../../features/pi/BtwPanel.tsx.md)
- [`src/frontend/features/pi/PiSearchBar.tsx`](../../features/pi/PiSearchBar.tsx.md)
- [`src/frontend/features/pi/ThreadPreviewPanel.tsx`](../../features/pi/ThreadPreviewPanel.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](../../features/pi/factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factoryView.tsx`](../../features/pi/factoryView.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../../features/pi/findings/FindingsOverview.tsx.md)
- [`src/frontend/features/pi/session-page/NewsCard.tsx`](../../features/pi/session-page/NewsCard.tsx.md)
- [`src/frontend/features/pi/session-page/Orchestrators.tsx`](../../features/pi/session-page/Orchestrators.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../../features/pi/session-page/SessionLog.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../../features/pi/useThreadPreview.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../../features/pi/useThreadWorkspace.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/settings/MachinesWindow.tsx`](../../features/settings/MachinesWindow.tsx.md)
- [`src/frontend/features/settings/NetworkMap.tsx`](../../features/settings/NetworkMap.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](../../features/settings/PromptEditor.tsx.md)
- [`src/frontend/features/sharing/ShareButton.tsx`](../../features/sharing/ShareButton.tsx.md)
- [`src/frontend/features/store/StoreDetail.tsx`](../../features/store/StoreDetail.tsx.md)
- [`src/frontend/features/threads/DecisionCard.tsx`](../../features/threads/DecisionCard.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../../features/workbench/WorkbenchFrame.tsx.md)
- [`src/frontend/features/zettelkasten/Note.tsx`](../../features/zettelkasten/Note.tsx.md)
- [`src/frontend/features/zettelkasten/Zettelkasten.tsx`](../../features/zettelkasten/Zettelkasten.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`IconButton`](#interface-IconButton) | function | ×51 | ×102 |  | `src/frontend/components/ui/IconButton.tsx:19-30` |

<a id="interface-IconButton"></a>

**`IconButton`** · `src/frontend/components/ui/IconButton.tsx:19-30` · function · ×51 files · ×102 uses

```tsx
export function IconButton({ icon: Icon, label, onClick, onPointerDown, disabled, danger, className }: IconButtonProps)
```
