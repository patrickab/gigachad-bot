# `src/frontend/components/ui/ToolbarButtons.tsx`

Parts of an icon toolbar: separator, tool button and undo and redo buttons.

Provides:
- A shared look for toolbar buttons with a selected state

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/UnfoldingTools.tsx`](UnfoldingTools.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](../../features/editor/architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolMenu.tsx`](../../features/editor/canvas/CanvasToolMenu.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../../features/editor/canvas/CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/camera/CanvasMinimap.tsx`](../../features/editor/canvas/camera/CanvasMinimap.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramControls.tsx`](../../features/editor/canvas/diagram/DiagramControls.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/ShapeTools.tsx`](../../features/editor/canvas/diagram/ShapeTools.tsx.md)
- [`src/frontend/features/editor/canvas/ink/InkTools.tsx`](../../features/editor/canvas/ink/InkTools.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../../features/editor/pdf/AnnotatedPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolButton`](#interface-ToolButton) | function | ×6 | ×14 | Icon-only button. `active` draws it as the selected tool, `toggle` also reports that to a screen reader. | `src/frontend/components/ui/ToolbarButtons.tsx:13-24` |
| [`SEPARATOR`](#interface-SEPARATOR) | constant | ×5 | ×8 |  | `src/frontend/components/ui/ToolbarButtons.tsx:8` |
| [`UndoRedoButtons`](#interface-UndoRedoButtons) | function | ×2 | ×2 |  | `src/frontend/components/ui/ToolbarButtons.tsx:26-38` |
| [`toolButton`](#interface-toolButton) | constant | ×2 | ×2 |  | `src/frontend/components/ui/ToolbarButtons.tsx:10` |

<a id="interface-ToolButton"></a>

**`ToolButton`** · `src/frontend/components/ui/ToolbarButtons.tsx:13-24` · function · ×6 files · ×14 uses

```tsx
export function ToolButton({ icon: Icon, label, active = false, toggle = false, ...props }: {
  icon: LucideIcon
  label: string
  active?: boolean
  toggle?: boolean
} & Omit<ButtonHTMLAttributes<HTMLButtonElement>, "aria-label" | "aria-pressed" | "className" | "children">)
```

Icon-only button. `active` draws it as the selected tool, `toggle` also reports that to a screen reader.

<a id="interface-SEPARATOR"></a>

**`SEPARATOR`** · `src/frontend/components/ui/ToolbarButtons.tsx:8` · constant · ×5 files · ×8 uses

```tsx
export const SEPARATOR
```

<a id="interface-UndoRedoButtons"></a>

**`UndoRedoButtons`** · `src/frontend/components/ui/ToolbarButtons.tsx:26-38` · function · ×2 files · ×2 uses

```tsx
export function UndoRedoButtons({ onUndo, onRedo, canUndo, canRedo }: {
  onUndo: () => void
  onRedo: () => void
  canUndo: boolean
  canRedo: boolean
})
```

<a id="interface-toolButton"></a>

**`toolButton`** · `src/frontend/components/ui/ToolbarButtons.tsx:10` · constant · ×2 files · ×2 uses

```tsx
export const toolButton
```
