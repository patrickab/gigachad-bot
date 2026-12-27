# `src/frontend/hooks/useOpenAsks.ts`

Shares the list of agents' open questions between views and keeps it current while one of them is visible.

Consumes:
- The backend's list of open decision asks
- The thread socket's `asks_changed` frame and each open of that socket (contract decision-push)

Provides:
- The open asks, oldest first, and a way to hide an answered one at once

Invariants:
- An answered ask stays filtered from every later answer
- The list is never read on a timer

State:
- The shared list and the answered ids, in module memory

Facts:
- A view is visible while the page, the app tab and `isShown` are; it reads on becoming visible and holds the thread socket only meanwhile
- Each view observes the socket itself: the shared resource turns the calls of one change into one request
- A read invalidates before it loads, so it never settles for a request begun before the change
- A failed read keeps the asks shown and is not retried by a timer

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../lib/domain/decisions.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](../features/factory/panel/FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/mobile/sessions/OpenAsks.tsx`](../features/mobile/sessions/OpenAsks.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useOpenAsks`](#interface-useOpenAsks) | function | ×3 | ×3 | The open asks, oldest first; call `markAnswered` once an answer was stored. | `src/frontend/hooks/useOpenAsks.ts:38-52` |

<a id="interface-useOpenAsks"></a>

**`useOpenAsks`** · `src/frontend/hooks/useOpenAsks.ts:38-52` · function · ×3 files · ×3 uses

```ts
export function useOpenAsks({ isShown = true }: { isShown?: boolean } = {}): {
  asks: readonly Ask[]
  markAnswered: (askId: string) => void
}
```

The open asks, oldest first; call `markAnswered` once an answer was stored.
