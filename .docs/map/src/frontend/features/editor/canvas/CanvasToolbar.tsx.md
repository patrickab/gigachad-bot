# `src/frontend/features/editor/canvas/CanvasToolbar.tsx`

The canvas toolbar and its reusable parts: ink tools with colour and width, select, capture, undo and redo.

Besides the bar itself it holds the ink settings, the chosen tool, colour and width that decide what a new stroke looks like. The ink tools, buttons and settings are separate parts, so another drawing surface can use them without the canvas bar.

Consumes:
- The top bar's drawing and view slots, when the surrounding tab offers both

Provides:
- The ink settings that new strokes on the canvas and on PDFs are drawn with
- The pointer tool type: drawing by default, lasso selection and screenshot as exclusive modes

Invariants:
- Pen and highlighter keep their own colour while the size setting applies to both

State:
- Ink tool, size and colours live in component state per editor and reset when it unmounts
- Recently used colours live in the colour popover

Facts:
- The bar moves into the app's top bar only when both slots exist, otherwise it shows inline above the canvas
- The colour popover ignores outside presses while the browser's native colour picker is open, otherwise it would close mid-pick
- New text notes take the pen colour, even while the highlighter is selected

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
| [`ToolButton`](#interface-ToolButton) | function | ×2 | ×5 | Icon-only toolbar button. `active` styles it as the selected tool, `toggle` also reports that as aria-pressed. | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:156-167` |
| [`toolButton`](#interface-toolButton) | constant | ×2 | ×2 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:153` |
| [`useInkSettings`](#interface-useInkSettings) | function | ×2 | ×2 | Ink tool state: pen and highlighter keep their own colour, the size applies to both. | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:103-118` |
| [`CanvasTool`](#interface-CanvasTool) | type | ×1 | ×3 | The pointer tool: `draw` is the default; select (lasso) and screenshot are modal and exclusive. | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:13` |
| [`CanvasToolbar`](#interface-CanvasToolbar) | function | ×1 | ×1 | Drawing tools on the left, view and history controls on the right; in the tab's top bar when it has drawing and view… | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:186-224` |
| [`InkSettings`](#interface-InkSettings) | interface | ×1 | ×1 | Pen and highlighter settings behind `InkTools`. `color` and `width` are what a new stroke gets. | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:89-100` |
| [`InkTools`](#interface-InkTools) | function | ×1 | ×1 | Pen, highlighter and eraser, stroke width and the selected tool's colour. | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:121-136` |
| [`UndoRedoButtons`](#interface-UndoRedoButtons) | function | ×1 | ×1 | Undo and Redo, with `separator` between them. | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:170-183` |

<a id="interface-SEPARATOR"></a>

**`SEPARATOR`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:16` · constant · ×3 files · ×4 uses

```tsx
export const SEPARATOR
```

<a id="interface-ToolButton"></a>

**`ToolButton`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:156-167` · function · ×2 files · ×5 uses

```tsx
export function ToolButton({ icon: Icon, label, active = false, toggle = false, ...props }: {
  icon: LucideIcon
  label: string
  active?: boolean
  toggle?: boolean
} & Omit<ButtonHTMLAttributes<HTMLButtonElement>, "aria-label" | "aria-pressed" | "className" | "children">)
```

Icon-only toolbar button. `active` styles it as the selected tool, `toggle` also reports that as aria-pressed.

<a id="interface-toolButton"></a>

**`toolButton`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:153` · constant · ×2 files · ×2 uses

```tsx
export const toolButton
```

<a id="interface-useInkSettings"></a>

**`useInkSettings`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:103-118` · function · ×2 files · ×2 uses

```tsx
export function useInkSettings(): InkSettings
```

Ink tool state: pen and highlighter keep their own colour, the size applies to both.

<a id="interface-CanvasTool"></a>

**`CanvasTool`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:13` · type · ×1 files · ×3 uses

```tsx
export type CanvasTool
```

The pointer tool: `draw` is the default; select (lasso) and screenshot are modal and exclusive.

<a id="interface-CanvasToolbar"></a>

**`CanvasToolbar`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:186-224` · function · ×1 files · ×1 uses

```tsx
export function CanvasToolbar({
  addMenu, ink, tool, onToggleTool, isErasing, selectedCount,
  onUndo, onRedo, canUndo, canRedo, zoomPercent,
}: CanvasToolbarProps)
```

Drawing tools on the left, view and history controls on the right; in the tab's top bar when it has drawing and view slots.

<a id="interface-InkSettings"></a>

**`InkSettings`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:89-100` · interface · ×1 files · ×1 uses

```tsx
export interface InkSettings
```

Pen and highlighter settings behind `InkTools`. `color` and `width` are what a new stroke gets.

<a id="interface-InkTools"></a>

**`InkTools`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:121-136` · function · ×1 files · ×1 uses

```tsx
export function InkTools({ ink }: { ink: InkSettings })
```

Pen, highlighter and eraser, stroke width and the selected tool's colour.

<a id="interface-UndoRedoButtons"></a>

**`UndoRedoButtons`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:170-183` · function · ×1 files · ×1 uses

```tsx
export function UndoRedoButtons({ onUndo, onRedo, canUndo, canRedo, separator }: {
  onUndo: () => void
  onRedo: () => void
  canUndo: boolean
  canRedo: boolean
  separator?: ReactNode
})
```

Undo and Redo, with `separator` between them.
