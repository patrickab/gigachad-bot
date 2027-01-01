# `src/frontend/features/factory/panel/DecidedForYou.tsx`

List of decisions agents took on the owner's behalf, each of which the owner can overrule once with a correction

It makes choices settled without the owner visible, with who decided and the rejected alternative. An overrule is stored through the backend, and the row then shows whether the correction reached the decider.

Consumes:
- The list of decisions taken in a session and the overrule call, which needs the entry's id and its session
- Factory notices of the topic `decisions` and the thread socket's decided-changed event

Provides:
- A hook for the entries of a session and the list that draws them; the caller owns the section around it

Invariants:
- Automatic reads happen only while shown, with the app tab in front and the page visible, and never on a timer
- A failed read keeps the last entries and reports its error beside them
- A read overtaken by a newer one is ignored
- An entry that already has an overrule offers no further one

State:
- Entries and read error live in the hook and stay while nothing is read

Facts:
- Announcements of both sources go through one paced runner; the re-read after an overrule calls the read directly
- A first opening of the thread socket that arrives while the initial read is under way causes no second read, so a change between the two is seen at the next announcement
- A stored correction is not necessarily delivered: `pending` means the session is no thread of this app and nothing sends it later

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](BrainstormRecords.tsx.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../../../lib/domain/decisions.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecidedForYouList`](#interface-DecidedForYouList) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/DecidedForYou.tsx:72-91` |
| [`useDecidedForYou`](#interface-useDecidedForYou) | function | ×1 | ×1 | The decisions taken in the session `origin`. | `src/frontend/features/factory/panel/DecidedForYou.tsx:26-70` |

<a id="interface-DecidedForYouList"></a>

**`DecidedForYouList`** · `src/frontend/features/factory/panel/DecidedForYou.tsx:72-91` · function · ×1 files · ×1 uses

```tsx
export function DecidedForYouList({ entries, readError, onOverruled }: {
  entries: readonly DecidedEntry[]
  readError: string | null
  /** Called once an overrule was stored. */
  onOverruled: () => void
})
```

<a id="interface-useDecidedForYou"></a>

**`useDecidedForYou`** · `src/frontend/features/factory/panel/DecidedForYou.tsx:26-70` · function · ×1 files · ×1 uses

```tsx
export function useDecidedForYou(origin: string, isShown: boolean): {
  entries: readonly DecidedEntry[]
  readError: string | null
  refresh: () => void
}
```

The decisions taken in the session `origin`.

- Read when shown and, while shown, on each announced change and each opening of a socket that announces them, never on a timer
- A failed read keeps the last entries and sets `readError`
