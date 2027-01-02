# `src/frontend/features/editor/architecture/ArchitectureMenu.tsx`

The text button that the architecture editor's controls around the diagram are made of.

Gives the diagram's tools, the menu triggers, the window's bar and the remove question one look.

Provides:
- A button that always carries a label; `iconOnly` keeps it for assistive technology alone
- `raised` borders a button that stands alone
- A button with `aria-expanded` or `aria-pressed` true looks pressed without a further prop
- The button grows to 44 px on a coarse pointer

Facts:
- Despite the file's name it holds no menu: the editor's menus are the shared action menu under `components/ui`

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureViewPicker.tsx`](ArchitectureViewPicker.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/architecture/RemoveReferenceDialog.tsx`](RemoveReferenceDialog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureButton`](#interface-ArchitectureButton) | function | ×4 | ×10 | A button with a visible label; `iconOnly` keeps the label for assistive tech alone. | `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:9-24` |

<a id="interface-ArchitectureButton"></a>

**`ArchitectureButton`** · `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:9-24` · function · ×4 files · ×10 uses

```tsx
export function ArchitectureButton({ icon: Icon, label, iconOnly = false, raised = false, className, ...props }: Omit<ButtonHTMLAttributes<HTMLButtonElement>, "type" | "children"> & {
  icon?: LucideIcon
  label: string
  iconOnly?: boolean
  /** Bordered, for a button that stands alone. */
  raised?: boolean
})
```

A button with a visible label; `iconOnly` keeps the label for assistive tech alone.
