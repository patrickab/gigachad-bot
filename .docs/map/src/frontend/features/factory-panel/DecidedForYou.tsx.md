# `src/frontend/features/factory-panel/DecidedForYou.tsx`

The factory sidebar's "Decided for you" list: decisions taken on the owner's behalf (contract decision-asks-api, `GET…

## Directory

- [`src/frontend/features/factory-panel/`](../factory-panel.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory-panel/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../../lib/domain/decisions.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecidedForYouList`](#interface-DecidedForYouList) | function | ×1 | ×1 | The entries one line each, the read error above them. | `src/frontend/features/factory-panel/DecidedForYou.tsx:56-75` |
| [`useDecidedForYou`](#interface-useDecidedForYou) | function | ×1 | ×1 | The decided entries of the session `origin` (recorded ones only when null), read every `DECIDED_POLL_MS` while shown. | `src/frontend/features/factory-panel/DecidedForYou.tsx:29-53` |

<a id="interface-DecidedForYouList"></a>

**`DecidedForYouList`** · `src/frontend/features/factory-panel/DecidedForYou.tsx:56-75` · function · ×1 files · ×1 uses

```tsx
export function DecidedForYouList({ entries, readError, onOverruled }: {
  entries: readonly DecidedEntry[]
  readError: string | null
  /** Called once an overrule was stored. */
  onOverruled: () => void
})
```

The entries one line each, the read error above them.

<a id="interface-useDecidedForYou"></a>

**`useDecidedForYou`** · `src/frontend/features/factory-panel/DecidedForYou.tsx:29-53` · function · ×1 files · ×1 uses

```tsx
export function useDecidedForYou(origin: string | null, isShown: boolean): {
  entries: readonly DecidedEntry[]
  readError: string | null
  refresh: () => void
}
```

The decided entries of the session `origin` (recorded ones only when null), read every `DECIDED_POLL_MS` while shown.
