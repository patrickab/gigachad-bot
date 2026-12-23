# `src/frontend/features/pi/DecidedForYou.tsx`

The factory sidebar's "Decided for you" list: decisions taken on the owner's behalf (contract decision-asks-api, `GET…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/pi/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../../lib/domain/decisions.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecidedForYouList`](#interface-DecidedForYouList) | function | ×1 | ×1 | The entries one line each, the read error above them. | `src/frontend/features/pi/DecidedForYou.tsx:60-79` |
| [`useDecidedForYou`](#interface-useDecidedForYou) | function | ×1 | ×1 | The decided entries of the session `origin` (recorded ones only when null), read at mount and every `DECIDED_POLL_MS`. | `src/frontend/features/pi/DecidedForYou.tsx:25-57` |

<a id="interface-DecidedForYouList"></a>

**`DecidedForYouList`** · `src/frontend/features/pi/DecidedForYou.tsx:60-79` · function · ×1 files · ×1 uses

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

**`useDecidedForYou`** · `src/frontend/features/pi/DecidedForYou.tsx:25-57` · function · ×1 files · ×1 uses

```tsx
export function useDecidedForYou(origin: string | null): {
  entries: readonly DecidedEntry[]
  readError: string | null
  refresh: () => void
}
```

The decided entries of the session `origin` (recorded ones only when null), read at mount and every `DECIDED_POLL_MS`.
