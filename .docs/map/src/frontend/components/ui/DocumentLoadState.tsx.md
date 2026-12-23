# `src/frontend/components/ui/DocumentLoadState.tsx`

?

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/app/m/canvas/page.tsx`](../../app/m/canvas/page.tsx.md)
- [`src/frontend/app/share/page.tsx`](../../app/share/page.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](../../features/editor/canvas/CanvasDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/latex/LatexWorkbench.tsx`](../../features/latex/LatexWorkbench.tsx.md)
- [`src/frontend/features/latex/present/PresentationWindow.tsx`](../../features/latex/present/PresentationWindow.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](../../features/mobile/canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](../../features/mobile/files/ArchitectureFileView.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentChatSheet.tsx`](../../features/mobile/workbench/DocumentChatSheet.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../../features/mobile/workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](../../features/mobile/workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/notebook/NotebookDocument.tsx`](../../features/notebook/NotebookDocument.tsx.md)
- [`src/frontend/features/notebook/NotebookEditor.tsx`](../../features/notebook/NotebookEditor.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/plugins/PluginTab.tsx`](../../features/plugins/PluginTab.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LoadingPlaceholder`](#interface-LoadingPlaceholder) | function | ×20 | ×22 | Placeholder while a document loads. | `src/frontend/components/ui/DocumentLoadState.tsx:22-26` |
| [`LoadFailure`](#interface-LoadFailure) | function | ×9 | ×10 | Load error with a Retry button. | `src/frontend/components/ui/DocumentLoadState.tsx:7-19` |

<a id="interface-LoadingPlaceholder"></a>

**`LoadingPlaceholder`** · `src/frontend/components/ui/DocumentLoadState.tsx:22-26` · function · ×20 files · ×22 uses

```tsx
export function LoadingPlaceholder({ size = "panel" }: { size?: LoadStateSize })
```

Placeholder while a document loads.

<a id="interface-LoadFailure"></a>

**`LoadFailure`** · `src/frontend/components/ui/DocumentLoadState.tsx:7-19` · function · ×9 files · ×10 uses

```tsx
export function LoadFailure({ message, onRetry, size = "panel" }: { message: ReactNode; onRetry: () => void; size?: LoadStateSize })
```

Load error with a Retry button.
