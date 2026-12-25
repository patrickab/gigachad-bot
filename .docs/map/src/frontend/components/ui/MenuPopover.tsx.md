# `src/frontend/components/ui/MenuPopover.tsx`

A button with a dropdown menu that closes on an outside press or Escape and flips upward when space is short.

Consumes:
- The global popover entrance animation, which it steers through CSS properties when a menu flips

Provides:
- Open state on its own, for menus that bring their own markup
- A short fade on close, during which the menu content is still told it is open
- Escape pressed inside an open menu's box closes it, puts the focus back on the trigger and reaches nothing around the menu; the pill popover shares that key handling

Invariants:
- The trigger must render exactly one element and the menu must be the one after it: placement and fading address the wrapper's second child
- Only absolutely positioned menus below the trigger are flipped

State:
- Open and fading-out flags, local to each menu

Facts:
- The key handler sits on the wrapper, not in the capture phase, so an input inside the menu that takes Escape for itself comes first
- With the focus outside the menu's box a document listener closes it, and a part around the focused element may take the same Escape too
- Room is measured within every scrolling or clipping ancestor, not only the viewport
- A timer, not the animation's end, unmounts the menu, so it also closes where nothing animates
- Flip placement uses layout offsets because the entrance animation already shifts the visible box

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useOutsidePress.ts`](../../hooks/useOutsidePress.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/content/pdf/PdfZoomControls.tsx`](../content/pdf/PdfZoomControls.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](PillPopover.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](file-tree/FileTree.tsx.md)
- [`src/frontend/features/chat/composer/ComposerControls.tsx`](../../features/chat/composer/ComposerControls.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureMenu.tsx`](../../features/editor/architecture/ArchitectureMenu.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/latex/LatexBuildStatus.tsx`](../../features/latex/LatexBuildStatus.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/sharing/ShareButton.tsx`](../../features/sharing/ShareButton.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../../features/workbench/DocumentChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MenuPopover`](#interface-MenuPopover) | function | ×7 | ×16 | A trigger and its popover menu inside one `relative` wrapper, closed by an outside press or Escape, which puts the… | `src/frontend/components/ui/MenuPopover.tsx:97-142` |
| [`useMenuPopover`](#interface-useMenuPopover) | function | ×2 | ×2 | Open state of a trigger plus popover menu, closed by a mousedown outside `ref` and, with `escape`, by Escape on the… | `src/frontend/components/ui/MenuPopover.tsx:34-44` |
| [`closeMenuOnEscape`](#interface-closeMenuOnEscape) | function | ×1 | ×1 | Handles a key pressed inside an open menu's box: Escape runs `close` and reaches nothing around the menu. | `src/frontend/components/ui/MenuPopover.tsx:18-23` |

<a id="interface-MenuPopover"></a>

**`MenuPopover`** · `src/frontend/components/ui/MenuPopover.tsx:97-142` · function · ×7 files · ×16 uses

```tsx
export function MenuPopover({ trigger, children, className }: {
  trigger: (open: boolean, toggle: () => void) => ReactNode
  children: (open: boolean, close: () => void) => ReactNode
  className?: string
})
```

A trigger and its popover menu inside one `relative` wrapper, closed by an outside press or Escape, which puts the focus back on the trigger.

- `trigger` renders the button, `children` the menu; both get the open state, so the menu decides how it appears (conditionally, or inside `AnimatePresence`)
- The menu, the element after the trigger, fades and rises from the trigger on mount (`motion-popover` in globals.css): up from a `bottom-full` menu, down otherwise
- On close the menu stays mounted for a short fade and sink back towards the trigger (`children` still gets `true` meanwhile), instantly under reduced motion
- A downward menu without room below in its scroll container or the viewport opens upward instead

<a id="interface-useMenuPopover"></a>

**`useMenuPopover`** · `src/frontend/components/ui/MenuPopover.tsx:34-44` · function · ×2 files · ×2 uses

```tsx
export function useMenuPopover({ escape = true }: { escape?: boolean } = {}): MenuPopoverState
```

Open state of a trigger plus popover menu, closed by a mousedown outside `ref` and, with `escape`, by Escape on the document.

<a id="interface-closeMenuOnEscape"></a>

**`closeMenuOnEscape`** · `src/frontend/components/ui/MenuPopover.tsx:18-23` · function · ×1 files · ×1 uses

```tsx
export function closeMenuOnEscape(event: KeyboardEvent, close: () => void)
```

Handles a key pressed inside an open menu's box: Escape runs `close` and reaches nothing around the menu.
