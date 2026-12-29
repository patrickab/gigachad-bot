# `src/frontend/hooks/useIsHydrated.ts`

Whether the page has taken over its prerendered HTML: only then may a component render a portal.

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/components/ui/Dialog.tsx`](../components/ui/Dialog.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../components/ui/PillPopover.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../features/mobile/ui.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useIsHydrated`](#interface-useIsHydrated) | function | ×3 | ×3 | False while hydrating: a portal rendered then makes React discard the prerendered page and draw it anew. | `src/frontend/hooks/useIsHydrated.ts:9-11` |

<a id="interface-useIsHydrated"></a>

**`useIsHydrated`** · `src/frontend/hooks/useIsHydrated.ts:9-11` · function · ×3 files · ×3 uses

```ts
export function useIsHydrated(): boolean
```

False while hydrating: a portal rendered then makes React discard the prerendered page and draw it anew.
