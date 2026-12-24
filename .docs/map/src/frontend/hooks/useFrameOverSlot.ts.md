# `src/frontend/hooks/useFrameOverSlot.ts`

React hook that keeps a fixed iframe laid exactly over a placeholder element as that element moves; unused

Moving an iframe in the page reloads it, so the frame stays where it is and is positioned over a slot instead. It also follows a slot whose tab the tab picker shows scaled down in its preview card.

Consumes:
- The tab picker's marker for a peeked tab and the stacking order variable defined in the global stylesheet

Provides:
- The frame follows its slot in the same paint, because styles are written directly instead of through a render
- While its tab is peeked the frame keeps its layout size and is scaled onto the slot every animation frame

Invariants:
- The frame must never be moved in the DOM, since that reloads it

Facts:
- Nothing in the frontend uses this hook; the `iframe[data-peek]` rule and `--z-picker-frame` in the global stylesheet exist only for it
- Without a slot the frame parks as a zero box at the viewport origin, not off-screen: Chrome throttles an off-screen cross-origin frame and its app then never reports ready
- Outside a peek the frame is placed anew only when the slot, page body or window resizes or a transition ends; a slot that moves in any other way leaves the frame behind
- A peek that starts after the frame was placed is not picked up until the frame or slot changes
- Pointer events belong to React; during a peek a data attribute turns them off through CSS

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFrameOverSlot`](#interface-useFrameOverSlot) | function | ×0 | ×0 | Lay the fixed `frame` over `slot` and keep it there. The frame never moves in the DOM, moving an iframe reloads it. | `src/frontend/hooks/useFrameOverSlot.ts:69-81` |

<a id="interface-useFrameOverSlot"></a>

**`useFrameOverSlot`** · `src/frontend/hooks/useFrameOverSlot.ts:69-81` · function · ×0 files · ×0 uses

```ts
export function useFrameOverSlot(frame: HTMLIFrameElement | null, slot: HTMLElement | null)
```

Lay the fixed `frame` over `slot` and keep it there. The frame never moves in the DOM, moving an iframe reloads it.

- Writes the frame's style directly, so it follows a resizing slot in the same paint (a render would trail it)
- Without a slot it parks as a zero box at the viewport origin: Chrome throttles an off-screen
  cross-origin frame, then the frame app never hydrates and never reports ready
- A slot of a peeked tab is scaled down: the frame keeps the slot's layout size, scales onto it and follows it every
  animation frame, back to plain following once the tab is picked
