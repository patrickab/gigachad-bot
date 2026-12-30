# `src/frontend/components/ui/MenuPopover.tsx`

A button with a dropdown menu that closes on an outside press or Escape and flips upward when space is short.

Consumes:
- The global popover entrance animation, which it steers through CSS properties when a menu flips
- The app's stack of Escape layers, so that an open menu closes before a dialog around it
- The top-layer hook, which lifts the open menu above floating views

Provides:
- Open state on its own for menus with their own markup; `escape: false` leaves Escape alone
- A short fade on close, during which the menu content is still told it is open
- Escape closes only the open menu; pressed inside the menu's box, the key handlers there have it first

Invariants:
- The menu must be a single element, the first in its slot (`data-menu-popover`): flipping, fading, the top layer and the entrance animation in `app/globals.css` address it there
- The top layer is applied after the flip, as it keeps the place the menu has by then
- The layer taking Escape is registered before the one leaving keys in the box to its handlers, so the latter lies on top
- The flip runs before the lift into the top layer, which keeps the place it finds; they are undone in reverse order

State:
- Open and fading-out flags, local to each menu

Facts:
- Only absolutely positioned menus below the trigger are flipped
- A timer, not the animation's end, unmounts the menu, so it also closes where nothing animates
- Flip placement uses layout offsets because the entrance animation already shifts the visible box

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useOutsidePress.ts`](../../hooks/useOutsidePress.ts.md)
- [`src/frontend/hooks/useTopLayer.ts`](../../hooks/useTopLayer.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/content/VisualActions.tsx`](../content/VisualActions.tsx.md)
- [`src/frontend/components/content/pdf/PdfZoomControls.tsx`](../content/pdf/PdfZoomControls.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](PillPopover.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](file-tree/FileTree.tsx.md)
- [`src/frontend/features/chat/ToolsMenu.tsx`](../../features/chat/ToolsMenu.tsx.md)
- [`src/frontend/features/conversation/composer/ComposerControls.tsx`](../../features/conversation/composer/ComposerControls.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureMenu.tsx`](../../features/editor/architecture/ArchitectureMenu.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/latex/LatexBuildStatus.tsx`](../../features/latex/LatexBuildStatus.tsx.md)
- [`src/frontend/features/navigation/ClaudeAccounts.tsx`](../../features/navigation/ClaudeAccounts.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/sharing/ShareButton.tsx`](../../features/sharing/ShareButton.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../../features/workbench/DocumentChat.tsx.md)
- [`src/frontend/features/zettelkasten/MoveMenu.tsx`](../../features/zettelkasten/MoveMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MenuPopover`](#interface-MenuPopover) | function | ×10 | ×20 | A trigger and its popover menu, closed by an outside press or Escape, which puts the focus back on the trigger. | `src/frontend/components/ui/MenuPopover.tsx:104-149` |
| [`useMenuPopover`](#interface-useMenuPopover) | function | ×4 | ×4 | Open state of a trigger and its menu, closed by a press outside `ref` and, with `escape`, by Escape. | `src/frontend/components/ui/MenuPopover.tsx:30-38` |
| [`closeMenuOnEscape`](#interface-closeMenuOnEscape) | function | ×1 | ×1 | Handles a key pressed inside an open menu's box: Escape runs `close` and reaches nothing around the menu. | `src/frontend/components/ui/MenuPopover.tsx:14-19` |

<a id="interface-MenuPopover"></a>

**`MenuPopover`** · `src/frontend/components/ui/MenuPopover.tsx:104-149` · function · ×10 files · ×20 uses

```tsx
export function MenuPopover({ trigger, children, className }: {
  trigger: (open: boolean, toggle: () => void) => ReactNode
  children: (open: boolean, close: () => void) => ReactNode
  className?: string
})
```

A trigger and its popover menu, closed by an outside press or Escape, which puts the focus back on the trigger.

- `children` renders the menu as one element placed `absolute` next to the trigger; it still gets `true` while the closed menu fades out
- A downward menu without room below in its scroll container or the viewport opens upward instead

<a id="interface-useMenuPopover"></a>

**`useMenuPopover`** · `src/frontend/components/ui/MenuPopover.tsx:30-38` · function · ×4 files · ×4 uses

```tsx
export function useMenuPopover({ escape = true }: { escape?: boolean } = {}): MenuPopoverState
```

Open state of a trigger and its menu, closed by a press outside `ref` and, with `escape`, by Escape.

<a id="interface-closeMenuOnEscape"></a>

**`closeMenuOnEscape`** · `src/frontend/components/ui/MenuPopover.tsx:14-19` · function · ×1 files · ×1 uses

```tsx
export function closeMenuOnEscape(event: KeyboardEvent, close: () => void)
```

Handles a key pressed inside an open menu's box: Escape runs `close` and reaches nothing around the menu.
