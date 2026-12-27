# `src/frontend/components/ui/DocumentLoadState.tsx`

The loading placeholder and the load error with Retry that document views show.

Provides:
- Two sizes of both states: padded for a document view, full-height and tiny for an embedded frame
- The error is announced as an alert; retrying is left to the owner
- The mark `data-loading-placeholder`, by which the app shell tells that a tab's content is still missing

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/app/m/canvas/page.tsx`](../../app/m/canvas/page.tsx.md)
- [`src/frontend/app/share/page.tsx`](../../app/share/page.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/factory/ChangelogView.tsx`](../../features/factory/ChangelogView.tsx.md)
- [`src/frontend/features/latex/LatexWorkbench.tsx`](../../features/latex/LatexWorkbench.tsx.md)
- [`src/frontend/features/latex/present/PresentationWindow.tsx`](../../features/latex/present/PresentationWindow.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](../../features/mobile/canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../../features/mobile/factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](../../features/mobile/factory/WaveScreen.tsx.md)
- [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](../../features/mobile/files/ArchitectureFileView.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/files/FileReader.tsx`](../../features/mobile/files/FileReader.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/mobile/files/SourceEditor.tsx`](../../features/mobile/files/SourceEditor.tsx.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](../../features/mobile/review/DiffView.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentChatSheet.tsx`](../../features/mobile/workbench/DocumentChatSheet.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../../features/mobile/workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](../../features/mobile/workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/notebook/NotebookDocument.tsx`](../../features/notebook/NotebookDocument.tsx.md)
- [`src/frontend/features/notebook/NotebookEditor.tsx`](../../features/notebook/NotebookEditor.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/findings/Finding.tsx`](../../features/pi/findings/Finding.tsx.md)
- [`src/frontend/features/pi/findings/FindingSections.tsx`](../../features/pi/findings/FindingSections.tsx.md)
- [`src/frontend/features/pi/useThreadFindings.tsx`](../../features/pi/useThreadFindings.tsx.md)
- [`src/frontend/features/plugins/PluginTab.tsx`](../../features/plugins/PluginTab.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LoadingPlaceholder`](#interface-LoadingPlaceholder) | function | ×30 | ×38 | Placeholder while a document loads; its data attribute tells the app shell's performance record that content is still… | `src/frontend/components/ui/DocumentLoadState.tsx:23-27` |
| [`LoadFailure`](#interface-LoadFailure) | function | ×11 | ×13 | Load error with a Retry button. | `src/frontend/components/ui/DocumentLoadState.tsx:8-20` |

<a id="interface-LoadingPlaceholder"></a>

**`LoadingPlaceholder`** · `src/frontend/components/ui/DocumentLoadState.tsx:23-27` · function · ×30 files · ×38 uses

```tsx
export function LoadingPlaceholder({ size = "panel" }: { size?: LoadStateSize })
```

Placeholder while a document loads; its data attribute tells the app shell's performance record that content is still missing.

<a id="interface-LoadFailure"></a>

**`LoadFailure`** · `src/frontend/components/ui/DocumentLoadState.tsx:8-20` · function · ×11 files · ×13 uses

```tsx
export function LoadFailure({ message, onRetry, size = "panel" }: { message: ReactNode; onRetry: () => void; size?: LoadStateSize })
```

Load error with a Retry button.
