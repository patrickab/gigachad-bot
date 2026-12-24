# `src/frontend/hooks/useOutsidePress.ts`

React hook that calls back when the user presses outside an element, for closing menus and popovers

Provides:
- A callback for each document press outside the referenced element while active

Facts:
- Escape is not handled here; an overlay needs the Escape layer hook for that
- Content rendered through a portal elsewhere in the page counts as outside

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useEventListener.ts`](useEventListener.ts.md)

## Imported by

- [`src/frontend/components/ui/CommandPicker.tsx`](../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../components/ui/MenuPopover.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../components/ui/StyledSelect.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../features/editor/canvas/CanvasToolbar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useOutsidePress`](#interface-useOutsidePress) | function | ×4 | ×4 | Call `onOutside` on a document press outside `ref` while `active`; no Escape handling. | `src/frontend/hooks/useOutsidePress.ts:7-15` |

<a id="interface-useOutsidePress"></a>

**`useOutsidePress`** · `src/frontend/hooks/useOutsidePress.ts:7-15` · function · ×4 files · ×4 uses

```ts
export function useOutsidePress(
  ref: RefObject<HTMLElement | null>,
  onOutside: () => void,
  { active = true, event = "mousedown", capture = false }: { active?: boolean; event?: "mousedown" | "pointerdown"; capture?: boolean } = {},
)
```

Call `onOutside` on a document press outside `ref` while `active`; no Escape handling.
