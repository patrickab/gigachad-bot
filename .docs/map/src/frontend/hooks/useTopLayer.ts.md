# `src/frontend/hooks/useTopLayer.ts`

Lifts an open menu into the browser's top layer, so that no floating view (components/ui/snap-view) covers it, whatever…

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/components/ui/MenuPopover.tsx`](../components/ui/MenuPopover.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../components/ui/PillPopover.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTopLayer`](#interface-useTopLayer) | function | ×2 | ×2 | Keep the menu, the second child of `wrapper` after its trigger, above everything while `open`. Call it after whatever… | `src/frontend/hooks/useTopLayer.ts:11-49` |

<a id="interface-useTopLayer"></a>

**`useTopLayer`** · `src/frontend/hooks/useTopLayer.ts:11-49` · function · ×2 files · ×2 uses

```ts
export function useTopLayer(wrapper: RefObject<HTMLElement | null>, open: boolean)
```

Keep the menu, the second child of `wrapper` after its trigger, above everything while `open`. Call it after whatever else places the menu.
