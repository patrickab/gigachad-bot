# `src/frontend/components/ui/ActionMenu.tsx`

A menu of plain actions at its trigger: it stays inside the window, opens with its first row focused and moves between…

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/MenuPopover.tsx`](MenuPopover.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/content/pdf/PdfZoomControls.tsx`](../content/pdf/PdfZoomControls.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](file-tree/FileTree.tsx.md)
- [`src/frontend/features/conversation/composer/ComposerControls.tsx`](../../features/conversation/composer/ComposerControls.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](../../features/editor/architecture/ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureViewPicker.tsx`](../../features/editor/architecture/ArchitectureViewPicker.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolMenu.tsx`](../../features/editor/canvas/CanvasToolMenu.tsx.md)
- [`src/frontend/features/zettelkasten/MoveMenu.tsx`](../../features/zettelkasten/MoveMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ActionMenu`](#interface-ActionMenu) | function | ×7 | ×14 | A trigger button and its menu of `ActionMenuItem`s, closed by an outside press or Escape. | `src/frontend/components/ui/ActionMenu.tsx:50-59` |
| [`ActionMenuItem`](#interface-ActionMenuItem) | function | ×7 | ×20 | One row of an `ActionMenu`. Given `checked`, it is one choice of several. | `src/frontend/components/ui/ActionMenu.tsx:62-71` |

<a id="interface-ActionMenu"></a>

**`ActionMenu`** · `src/frontend/components/ui/ActionMenu.tsx:50-59` · function · ×7 files · ×14 uses

```tsx
export function ActionMenu({ trigger, children, ...panel }: PanelProps & {
  trigger: (open: boolean, toggle: () => void) => ReactNode
  children: (close: () => void) => ReactNode
})
```

A trigger button and its menu of `ActionMenuItem`s, closed by an outside press or Escape.

<a id="interface-ActionMenuItem"></a>

**`ActionMenuItem`** · `src/frontend/components/ui/ActionMenu.tsx:62-71` · function · ×7 files · ×20 uses

```tsx
export function ActionMenuItem({ checked, className, children, ...props }: Omit<ButtonHTMLAttributes<HTMLButtonElement>, "type"> & { checked?: boolean })
```

One row of an `ActionMenu`. Given `checked`, it is one choice of several.
