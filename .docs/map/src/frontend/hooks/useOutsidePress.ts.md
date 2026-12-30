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
- [`src/frontend/features/editor/canvas/ink/InkTools.tsx`](../features/editor/canvas/ink/InkTools.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../features/navigation/ProviderUsage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useOutsidePress`](#interface-useOutsidePress) | function | ×5 | ×5 | Call `onOutside` on a press outside `ref` while `active`. | `src/frontend/hooks/useOutsidePress.ts:8-16` |

<a id="interface-useOutsidePress"></a>

**`useOutsidePress`** · `src/frontend/hooks/useOutsidePress.ts:8-16` · function · ×5 files · ×5 uses

```ts
export function useOutsidePress(
  ref: RefObject<HTMLElement | null>,
  onOutside: () => void,
  { active = true }: { active?: boolean } = {},
)
```

Call `onOutside` on a press outside `ref` while `active`.
