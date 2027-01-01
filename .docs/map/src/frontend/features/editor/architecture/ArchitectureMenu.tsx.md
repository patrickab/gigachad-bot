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
- The menu sets its own `left` before paint to stay inside the browser window, not inside ancestors that clip it; `align` only holds where there is room
- The menu is positioned against its `offsetParent`, because the popover wrapper around it has no box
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
- [`src/frontend/features/editor/canvas/CanvasToolMenu.tsx`](../canvas/CanvasToolMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureButton`](#interface-ArchitectureButton) | function | ×4 | ×10 | A button with a visible label; `iconOnly` keeps the label for assistive tech alone. | `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:61-76` |
| [`ArchitectureMenu`](#interface-ArchitectureMenu) | function | ×3 | ×6 | A trigger button and the popover menu under it, closed by an outside press or Escape. | `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:34-46` |
| [`ArchitectureMenuItem`](#interface-ArchitectureMenuItem) | function | ×3 | ×12 | One row of an `ArchitectureMenu`. Given `checked`, it is one choice of several. | `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:49-58` |

<a id="interface-ArchitectureButton"></a>

**`ArchitectureButton`** · `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:61-76` · function · ×4 files · ×10 uses

```tsx
export function ArchitectureButton({ icon: Icon, label, iconOnly = false, raised = false, className, ...props }: Omit<ButtonProps, "children"> & {
  icon?: LucideIcon
  label: string
  iconOnly?: boolean
  /** Bordered, for a button that stands alone. */
  raised?: boolean
})
```

A button with a visible label; `iconOnly` keeps the label for assistive tech alone.

<a id="interface-ArchitectureMenu"></a>

**`ArchitectureMenu`** · `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:34-46` · function · ×3 files · ×6 uses

```tsx
export function ArchitectureMenu({ label, trigger, align, children }: {
  label: string
  trigger: (open: boolean, toggle: () => void) => ReactNode
  /** Which edge of the trigger the menu lines up with, where there is room. */
  align: "left" | "right"
  children: (close: () => void) => ReactNode
})
```

A trigger button and the popover menu under it, closed by an outside press or Escape.

<a id="interface-ArchitectureMenuItem"></a>

**`ArchitectureMenuItem`** · `src/frontend/features/editor/architecture/ArchitectureMenu.tsx:49-58` · function · ×3 files · ×12 uses

```tsx
export function ArchitectureMenuItem({ checked, className, children, ...props }: ButtonProps & { checked?: boolean })
```

One row of an `ArchitectureMenu`. Given `checked`, it is one choice of several.
