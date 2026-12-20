# `src/frontend/features/editor/canvas/CanvasToolbar.tsx`

The desktop canvas toolbar: ink tools with their colours and widths, the pointer tool, view and undo/redo controls.

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](ink/canvasInk.ts.md)
- [`src/frontend/features/navigation/TopBarSlots.tsx`](../../navigation/TopBarSlots.tsx.md)
- [`src/frontend/hooks/useOutsidePress.ts`](../../../hooks/useOutsidePress.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../lib/drawing.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](../architecture/ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureViewPicker.tsx`](../architecture/ArchitectureViewPicker.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](../architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](ink/useInkSurface.ts.md)
- [`src/frontend/features/editor/canvas/selection/useRubberBand.ts`](selection/useRubberBand.ts.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../pdf/AnnotatedPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SEPARATOR`](#interface-SEPARATOR) | constant | ×3 | ×4 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:16` |
| [`ToolButton`](#interface-ToolButton) | unknown | ×2 | ×5 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx` |
| [`toolButton`](#interface-toolButton) | unknown | ×2 | ×2 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx` |
| [`useInkSettings`](#interface-useInkSettings) | unknown | ×2 | ×2 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx` |
| [`CanvasTool`](#interface-CanvasTool) | type | ×1 | ×3 | The pointer tool: `draw` is the default; select (lasso) and screenshot are modal and exclusive. | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:13` |
| [`CanvasToolbar`](#interface-CanvasToolbar) | unknown | ×1 | ×1 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx` |
| [`InkSettings`](#interface-InkSettings) | unknown | ×1 | ×1 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx` |
| [`InkTools`](#interface-InkTools) | unknown | ×1 | ×1 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx` |
| [`UndoRedoButtons`](#interface-UndoRedoButtons) | unknown | ×1 | ×1 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx` |

<a id="interface-SEPARATOR"></a>

**`SEPARATOR`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:16` · constant · ×3 files · ×4 uses

```tsx
export const SEPARATOR
```

<a id="interface-ToolButton"></a>

**`ToolButton`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx` · unknown · ×2 files · ×5 uses

<a id="interface-toolButton"></a>

**`toolButton`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx` · unknown · ×2 files · ×2 uses

<a id="interface-useInkSettings"></a>

**`useInkSettings`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx` · unknown · ×2 files · ×2 uses

<a id="interface-CanvasTool"></a>

**`CanvasTool`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:13` · type · ×1 files · ×3 uses

```tsx
export type CanvasTool
```

The pointer tool: `draw` is the default; select (lasso) and screenshot are modal and exclusive.

<a id="interface-CanvasToolbar"></a>

**`CanvasToolbar`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx` · unknown · ×1 files · ×1 uses

<a id="interface-InkSettings"></a>

**`InkSettings`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx` · unknown · ×1 files · ×1 uses

<a id="interface-InkTools"></a>

**`InkTools`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx` · unknown · ×1 files · ×1 uses

<a id="interface-UndoRedoButtons"></a>

**`UndoRedoButtons`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx` · unknown · ×1 files · ×1 uses
