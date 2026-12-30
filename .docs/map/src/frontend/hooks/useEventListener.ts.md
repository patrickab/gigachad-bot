# `src/frontend/hooks/useEventListener.ts`

React hook that listens to a DOM event on the window, the document or an element while active

Provides:
- The latest handler is always called, so an inline closure causes no re-subscription

Facts:
- A ref target is resolved when the effect runs: an element that mounts or is replaced later is not listened to until another option changes

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](../app/_components/useTabChat.ts.md)
- [`src/frontend/components/content/PdfViewer.tsx`](../components/content/PdfViewer.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../components/content/PlotElement.tsx.md)
- [`src/frontend/components/content/passages/Passages.tsx`](../components/content/passages/Passages.tsx.md)
- [`src/frontend/components/content/pdf/PdfZoomControls.tsx`](../components/content/pdf/PdfZoomControls.tsx.md)
- [`src/frontend/components/content/pdf/usePdfZoom.ts`](../components/content/pdf/usePdfZoom.ts.md)
- [`src/frontend/components/diagram/DiagramSurface.tsx`](../components/diagram/DiagramSurface.tsx.md)
- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/FindBar.tsx`](../components/ui/FindBar.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../components/ui/PillPopover.tsx.md)
- [`src/frontend/components/ui/SelectionCard.tsx`](../components/ui/SelectionCard.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/snap-view/ModeKeys.tsx`](../components/ui/snap-view/ModeKeys.tsx.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../features/conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/editor/OCRPanel.tsx`](../features/editor/OCRPanel.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/useNodeClipboard.ts`](../features/editor/architecture/useNodeClipboard.ts.md)
- [`src/frontend/features/editor/architecture/useRemoveFromViewOffer.ts`](../features/editor/architecture/useRemoveFromViewOffer.ts.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](../features/editor/canvas/attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts`](../features/editor/canvas/attachments/useCanvasInsert.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`](../features/editor/canvas/selection/useCanvasDrag.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasPointer.ts`](../features/editor/canvas/useCanvasPointer.ts.md)
- [`src/frontend/features/editor/terminalSlot.ts`](../features/editor/terminalSlot.ts.md)
- [`src/frontend/features/latex/present/PresentationWindow.tsx`](../features/latex/present/PresentationWindow.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../features/navigation/TabPicker.tsx.md)
- [`src/frontend/features/notebook/NotebookEditor.tsx`](../features/notebook/NotebookEditor.tsx.md)
- [`src/frontend/features/pi/BrowserPanel.tsx`](../features/pi/BrowserPanel.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/factoryView.tsx`](../features/pi/factoryView.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](../features/pi/searchFocus.ts.md)
- [`src/frontend/features/pi/session-page/SessionBriefing.tsx`](../features/pi/session-page/SessionBriefing.tsx.md)
- [`src/frontend/features/settings/ThemeSection.tsx`](../features/settings/ThemeSection.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../features/workbench/MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../features/workbench/WorkbenchFrame.tsx.md)
- [`src/frontend/hooks/useCameraGestures.ts`](useCameraGestures.ts.md)
- [`src/frontend/hooks/useOutsidePress.ts`](useOutsidePress.ts.md)
- [`src/frontend/hooks/usePlainKeys.ts`](usePlainKeys.ts.md)
- [`src/frontend/hooks/useSelectionAction.ts`](useSelectionAction.ts.md)
- [`src/frontend/hooks/useUndoRedoKeys.ts`](useUndoRedoKeys.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useEventListener`](#interface-useEventListener) | function | ×46 | ×86 | Listen to `type` on the target while `active`, always calling the latest `handler`. A ref target means the element… | `src/frontend/hooks/useEventListener.ts:9` |

<a id="interface-useEventListener"></a>

**`useEventListener`** · `src/frontend/hooks/useEventListener.ts:9` · function · ×46 files · ×86 uses

```ts
export function useEventListener<K extends keyof WindowEventMap>(target: "window", type: K, handler: (event: WindowEventMap[K]) => void, options?: ListenerOptions): void
```

Listen to `type` on the target while `active`, always calling the latest `handler`. A ref target means the element mounted when listening starts.
