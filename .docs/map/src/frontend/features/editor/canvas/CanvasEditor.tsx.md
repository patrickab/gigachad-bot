# `src/frontend/features/editor/canvas/CanvasEditor.tsx`

The infinite pan/zoom canvas of ink, frames, attachments and text notes, plain or bound to a collaboration.

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasContextMenu.tsx`](CanvasContextMenu.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasTextNote.tsx`](CanvasTextNote.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx`](attachments/CanvasFrameView.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts`](attachments/useCanvasAttachments.ts.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts`](attachments/useCanvasInsert.ts.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts`](attachments/useCanvasScreenshot.ts.md)
- [`src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx`](camera/CanvasDotGrid.tsx.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](camera/useCanvasCamera.ts.md)
- [`src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx`](ink/CanvasStrokeLayer.tsx.md)
- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](ink/canvasInk.ts.md)
- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](ink/useInkSurface.ts.md)
- [`src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx`](selection/CanvasSelectionOverlay.tsx.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`](selection/useCanvasDrag.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](selection/useCanvasSelection.ts.md)
- [`src/frontend/features/editor/canvas/selection/useRubberBand.ts`](selection/useRubberBand.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasHistory.ts`](useCanvasHistory.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasPointer.ts`](useCanvasPointer.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasTextNotes.ts`](useCanvasTextNotes.ts.md)
- [`src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`](useCollaborativeCanvas.ts.md)
- [`src/frontend/features/navigation/TopBarSlots.tsx`](../../navigation/TopBarSlots.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useUndoRedoKeys.ts`](../../../hooks/useUndoRedoKeys.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](CanvasDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasWorkspace.tsx`](CanvasWorkspace.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/SharedCanvas.tsx`](SharedCanvas.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasEditor`](#interface-CanvasEditor) | function | ×3 | ×3 | Infinite pan/zoom canvas of ink, frames, attachments and text notes. Camera state is local, every document edit goes… | `src/frontend/features/editor/canvas/CanvasEditor.tsx:55-245` |
| [`CollaborativeCanvasEditor`](#interface-CollaborativeCanvasEditor) | function | ×1 | ×1 | A canvas from its collaboration: a file-backed window or a shared canvas, another view onto the same collaboration… | `src/frontend/features/editor/canvas/CanvasEditor.tsx:279-288` |
| [`CanvasEditorProps`](#interface-CanvasEditorProps) | interface | ×0 | ×0 |  | `src/frontend/features/editor/canvas/CanvasEditor.tsx:38-52` |

<a id="interface-CanvasEditor"></a>

**`CanvasEditor`** · `src/frontend/features/editor/canvas/CanvasEditor.tsx:55-245` · function · ×3 files · ×3 uses

```tsx
export function CanvasEditor({ doc, onChange, slug, docPath, depth = 0, hostScale = 1 }: CanvasEditorProps)
```

Infinite pan/zoom canvas of ink, frames, attachments and text notes. Camera state is local, every document edit goes through `onChange`.

<a id="interface-CollaborativeCanvasEditor"></a>

**`CollaborativeCanvasEditor`** · `src/frontend/features/editor/canvas/CanvasEditor.tsx:279-288` · function · ×1 files · ×1 uses

```tsx
export function CollaborativeCanvasEditor({ endpoint, ...props }: { endpoint: CanvasEndpoint } & Omit<CanvasEditorProps, "doc" | "onChange">)
```

A canvas from its collaboration: a file-backed window or a shared canvas, another view onto the same collaboration owner.

<a id="interface-CanvasEditorProps"></a>

**`CanvasEditorProps`** · `src/frontend/features/editor/canvas/CanvasEditor.tsx:38-52` · interface · ×0 files · ×0 uses

```tsx
export interface CanvasEditorProps
```
