# `src/frontend/hooks/useOpenAsks.ts`

Shares the list of agents' open questions between views and polls it while one of them is visible.

Consumes:
- The backend's list of open decision asks

Provides:
- The open asks, oldest first, and a way to hide an answered one at once

Invariants:
- One visible reader polls at a time
- An answered ask stays filtered from every later answer

State:
- The shared list, the answered ids and the visible readers, in module memory

Facts:
- Polls every 10 seconds and on window focus, only while the page, the app tab and the view are visible
- A failed read keeps the asks shown

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../lib/domain/decisions.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../features/factory/panel/FactorySidebar.tsx.md)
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
