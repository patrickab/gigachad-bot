# `src/frontend/hooks/useFrameOverSlot.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/learn/LearnProvider.tsx`](../features/learn/LearnProvider.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFrameOverSlot`](#interface-useFrameOverSlot) | function | ×1 | ×1 | Lay the fixed `frame` over `slot` and keep it there. The frame never moves in the DOM, moving an iframe reloads it. | `src/frontend/hooks/useFrameOverSlot.ts:69-81` |

<a id="interface-useFrameOverSlot"></a>

**`useFrameOverSlot`** · `src/frontend/hooks/useFrameOverSlot.ts:69-81` · function · ×1 files · ×1 uses

```ts
export function useFrameOverSlot(frame: HTMLIFrameElement | null, slot: HTMLElement | null)
```

Lay the fixed `frame` over `slot` and keep it there. The frame never moves in the DOM, moving an iframe reloads it.

- Writes the frame's style directly, so it follows a resizing slot in the same paint (a render would trail it)
- Without a slot it parks as a zero box at the viewport origin: Chrome throttles an off-screen
  cross-origin frame, then the frame app never hydrates and never reports ready
- A slot of a peeked tab is scaled down: the frame keeps the slot's layout size, scales onto it and follows it every
  animation frame, back to plain following once the tab is picked
