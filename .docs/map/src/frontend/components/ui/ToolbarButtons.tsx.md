# `src/frontend/components/ui/ToolbarButtons.tsx`

Generic icon toolbar parts: separator, tool button, undo and redo.

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](../../features/editor/architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../../features/editor/canvas/CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/ink/InkTools.tsx`](../../features/editor/canvas/ink/InkTools.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../../features/editor/pdf/AnnotatedPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SEPARATOR`](#interface-SEPARATOR) | constant | ×4 | ×9 |  | `src/frontend/components/ui/ToolbarButtons.tsx:8` |
| [`ToolButton`](#interface-ToolButton) | function | ×2 | ×5 | Icon-only toolbar button. `active` styles it as the selected tool, `toggle` also reports that as aria-pressed. | `src/frontend/components/ui/ToolbarButtons.tsx:13-24` |
| [`UndoRedoButtons`](#interface-UndoRedoButtons) | function | ×2 | ×2 | Undo and Redo, with `separator` between them. | `src/frontend/components/ui/ToolbarButtons.tsx:27-40` |
| [`toolButton`](#interface-toolButton) | constant | ×1 | ×2 |  | `src/frontend/components/ui/ToolbarButtons.tsx:10` |

<a id="interface-SEPARATOR"></a>

**`SEPARATOR`** · `src/frontend/components/ui/ToolbarButtons.tsx:8` · constant · ×4 files · ×9 uses

```tsx
export const SEPARATOR
```

<a id="interface-ToolButton"></a>

**`ToolButton`** · `src/frontend/components/ui/ToolbarButtons.tsx:13-24` · function · ×2 files · ×5 uses

```tsx
export function ToolButton({ icon: Icon, label, active = false, toggle = false, ...props }: {
  icon: LucideIcon
  label: string
  active?: boolean
  toggle?: boolean
} & Omit<ButtonHTMLAttributes<HTMLButtonElement>, "aria-label" | "aria-pressed" | "className" | "children">)
```

Icon-only toolbar button. `active` styles it as the selected tool, `toggle` also reports that as aria-pressed.

<a id="interface-UndoRedoButtons"></a>

**`UndoRedoButtons`** · `src/frontend/components/ui/ToolbarButtons.tsx:27-40` · function · ×2 files · ×2 uses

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

<a id="interface-toolButton"></a>

**`toolButton`** · `src/frontend/components/ui/ToolbarButtons.tsx:10` · constant · ×1 files · ×2 uses

```tsx
export const toolButton
```
