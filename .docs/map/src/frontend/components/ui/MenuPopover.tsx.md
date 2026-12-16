# `src/frontend/components/ui/MenuPopover.tsx`

?

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useOutsidePress.ts`](../../hooks/useOutsidePress.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/content/pdf/PdfZoomControls.tsx`](../content/pdf/PdfZoomControls.tsx.md)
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
| [`MenuPopover`](#interface-MenuPopover) | function | ×7 | ×16 | A trigger and its popover menu inside one `relative` wrapper, closed by an outside press or Escape. | `src/frontend/components/ui/MenuPopover.tsx:84-125` |
| [`useMenuPopover`](#interface-useMenuPopover) | function | ×2 | ×2 | Open state of a trigger plus popover menu, closed by a mousedown outside `ref` and, with `escape`, by Escape on the… | `src/frontend/components/ui/MenuPopover.tsx:21-31` |

<a id="interface-MenuPopover"></a>

**`MenuPopover`** · `src/frontend/components/ui/MenuPopover.tsx:84-125` · function · ×7 files · ×16 uses

```tsx
export function MenuPopover({ trigger, children, className }: {
  trigger: (open: boolean, toggle: () => void) => ReactNode
  children: (open: boolean, close: () => void) => ReactNode
  className?: string
})
```

A trigger and its popover menu inside one `relative` wrapper, closed by an outside press or Escape.

- `trigger` renders the button, `children` the menu; both get the open state, so the menu decides how it appears (conditionally, or inside `AnimatePresence`)
- The menu, the element after the trigger, fades and rises from the trigger on mount (`motion-popover` in globals.css): up from a `bottom-full` menu, down otherwise
- On close the menu stays mounted for a short fade and sink back towards the trigger (`children` still gets `true` meanwhile), instantly under reduced motion
- A downward menu without room below in its scroll container or the viewport opens upward instead

<a id="interface-useMenuPopover"></a>

**`useMenuPopover`** · `src/frontend/components/ui/MenuPopover.tsx:21-31` · function · ×2 files · ×2 uses

```tsx
export function useMenuPopover({ escape = true }: { escape?: boolean } = {}): MenuPopoverState
```

Open state of a trigger plus popover menu, closed by a mousedown outside `ref` and, with `escape`, by Escape on the document.
