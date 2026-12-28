# `src/frontend/hooks/useTopLayer.ts`

Lifts an open menu into the browser's top layer so no floating view covers it.

Consumes:
- The popover API of the browser

Provides:
- The menu stays in the DOM while drawn fixed at the place its classes gave it, following scroll and resize

Invariants:
- The caller names the anchor and the menu: the menu must be placed absolutely in that anchor to be lifted
- It must run after whatever else places the menu

Facts:
- A menu under CSS zoom, one not absolutely placed in the wrapper and browsers without popovers are left alone

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/components/ui/MenuPopover.tsx`](../components/ui/MenuPopover.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../components/ui/PillPopover.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`liftToTopLayer`](#interface-liftToTopLayer) | function | ×1 | ×1 | Lift `menu` above everything at the place it has now, and keep it there relative to `anchor` while something scrolls.… | `src/frontend/hooks/useTopLayer.ts:10-44` |
| [`useTopLayer`](#interface-useTopLayer) | function | ×1 | ×1 | Keep a menu its own classes place in `anchorRef` above everything while `open`. | `src/frontend/hooks/useTopLayer.ts:47-52` |

<a id="interface-liftToTopLayer"></a>

**`liftToTopLayer`** · `src/frontend/hooks/useTopLayer.ts:10-44` · function · ×1 files · ×1 uses

```ts
export function liftToTopLayer(anchor: HTMLElement, menu: HTMLElement): (() => void) | undefined
```

Lift `menu` above everything at the place it has now, and keep it there relative to `anchor` while something scrolls.
Returns the undo, nothing for a menu left alone: one not placed absolutely in `anchor`, one under CSS zoom, a browser without popovers.

<a id="interface-useTopLayer"></a>

**`useTopLayer`** · `src/frontend/hooks/useTopLayer.ts:47-52` · function · ×1 files · ×1 uses

```ts
export function useTopLayer(anchorRef: RefObject<HTMLElement | null>, menuRef: RefObject<HTMLElement | null>, open: boolean)
```

Keep a menu its own classes place in `anchorRef` above everything while `open`.
