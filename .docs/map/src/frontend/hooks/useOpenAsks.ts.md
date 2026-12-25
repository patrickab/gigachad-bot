# `src/frontend/hooks/useOpenAsks.ts`

The open decision asks (contract decision-asks-api), one shared read for every view of them: the factory panel's inbox…

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../lib/domain/decisions.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/FactorySidebar.tsx`](../features/factory-panel/FactorySidebar.tsx.md)
- [`src/frontend/features/mobile/sessions/OpenAsks.tsx`](../features/mobile/sessions/OpenAsks.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useOpenAsks`](#interface-useOpenAsks) | function | ×2 | ×2 | The open asks, oldest first; call `markAnswered` once an answer was stored. | `src/frontend/hooks/useOpenAsks.ts:61-71` |

<a id="interface-useOpenAsks"></a>

**`useOpenAsks`** · `src/frontend/hooks/useOpenAsks.ts:61-71` · function · ×2 files · ×2 uses

```ts
export function useOpenAsks({ isShown = true }: { isShown?: boolean } = {}): {
  asks: readonly Ask[]
  markAnswered: (askId: string) => void
}
```

The open asks, oldest first; call `markAnswered` once an answer was stored.
