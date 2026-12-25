# `src/frontend/features/editor/architecture/ArchitectureMenu.tsx`

The architecture editor's own controls: its popover menu, the row its menus are made of, and its text button.

Gives the diagram's tools, the connection style menu, the "Add to view" picker, the window's bar and the remove question one look.

Consumes:
- The shared menu popover for opening state, closing on an outside press or Escape, and opening upward where there is no room below

Provides:
- Menu contents receive a `close` callback and must call it themselves after a choice
- A menu item with `checked` set is a radio choice with a tick, without it a plain item
- Menu items and buttons grow to 44 px on a coarse pointer

Facts:
- The menu sets its own `left` before paint to stay inside whatever clips it; `align` only holds where there is room
- The menu's layout width is measured, not its rect: the entrance animation scales the rect
- A button with `aria-expanded` or `aria-pressed` true looks pressed without a further prop

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/components/ui/MenuPopover.tsx`](../../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureViewPicker.tsx`](ArchitectureViewPicker.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/architecture/RemoveReferenceDialog.tsx`](RemoveReferenceDialog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureButton`](#interface-ArchitectureButton) | function | ×4 | ×10 | A button with a visible label; `iconOnly` keeps the label for assistive tech alone. Stays filled while pressed… | `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:78-93` |
| [`ArchitectureMenu`](#interface-ArchitectureMenu) | function | ×2 | ×4 | A trigger button and the popover menu under it, closed by an outside press or Escape. | `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:50-63` |
| [`ArchitectureMenuItem`](#interface-ArchitectureMenuItem) | function | ×2 | ×8 | One row of an `ArchitectureMenu`. With `checked` it is one choice of several, ticked while it is the current one. | `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:66-75` |

<a id="interface-ArchitectureButton"></a>

**`ArchitectureButton`** · `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:78-93` · function · ×4 files · ×10 uses

```tsx
export function ArchitectureButton({ icon: Icon, label, iconOnly = false, raised = false, className, ...props }: Omit<ButtonProps, "children"> & {
  icon?: LucideIcon
  label: string
  iconOnly?: boolean
  /** Bordered, for a button that stands alone; quiet otherwise. */
  raised?: boolean
})
```

A button with a visible label; `iconOnly` keeps the label for assistive tech alone. Stays filled while pressed (`aria-pressed`) or expanded.

<a id="interface-ArchitectureMenu"></a>

**`ArchitectureMenu`** · `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:50-63` · function · ×2 files · ×4 uses

```tsx
export function ArchitectureMenu({ label, trigger, align, className, children }: {
  label: string
  trigger: (open: boolean, toggle: () => void) => ReactNode
  /** Which edge of the trigger the menu lines up with, where there is room. */
  align: "left" | "right"
  className?: string
  children: (close: () => void) => ReactNode
})
```

A trigger button and the popover menu under it, closed by an outside press or Escape.

<a id="interface-ArchitectureMenuItem"></a>

**`ArchitectureMenuItem`** · `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:66-75` · function · ×2 files · ×8 uses

```tsx
export function ArchitectureMenuItem({ checked, className, children, ...props }: ButtonProps & { checked?: boolean })
```

One row of an `ArchitectureMenu`. With `checked` it is one choice of several, ticked while it is the current one.
