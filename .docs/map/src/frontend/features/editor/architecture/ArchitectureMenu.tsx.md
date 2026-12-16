# `src/frontend/features/editor/architecture/ArchitectureMenu.tsx`

?

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/components/ui/MenuPopover.tsx`](../../../components/ui/MenuPopover.tsx.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureViewPicker.tsx`](ArchitectureViewPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureMenu`](#interface-ArchitectureMenu) | function | ×2 | ×4 | A trigger button and the popover menu under it, closed by an outside press or Escape. | `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:12-26` |

<a id="interface-ArchitectureMenu"></a>

**`ArchitectureMenu`** · `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:12-26` · function · ×2 files · ×4 uses

```tsx
export function ArchitectureMenu({ label, trigger, align, menuStyle, className, children }: {
  label: string
  trigger: (open: boolean, toggle: () => void) => ReactNode
  /** Which edge of the trigger the menu lines up with. */
  align: "left" | "right"
  menuStyle?: CSSProperties
  className?: string
  children: (close: () => void) => ReactNode
})
```

A trigger button and the popover menu under it, closed by an outside press or Escape.
