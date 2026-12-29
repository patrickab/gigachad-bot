# `src/frontend/features/factory/panel/DecidedForYou.tsx`

List of decisions agents took on the owner's behalf, each of which the owner can overrule once with a correction.

Factory agents settle some choices without asking. This list in the factory panel makes them visible with who decided and the rejected alternative, and sends the owner's correction to the backend, which stores it and passes it on to the task, wave or agent thread that decided.

Consumes:
- `GET /api/decisions/decided`: every recorded decision, whichever session took it, plus the factory's decisions of this session, newest first as the backend orders it
- The overrule endpoint, which needs the entry's id and its decider
- Factory notices of the topic `decisions` and the thread socket's `decided_changed`: the entries come from the factory's log and the database, so both announce changes
- The caller's `isShown` flag, the app tab's activity and the page's visibility, which gate the reading and the thread socket hold

Provides:
- A hook for the entries, read on each announced change, and the list that draws them; the panel owns the collapsible section around it

Invariants:
- Automatic reads happen only while `isShown`, the app tab is in front and the page is visible, and never on a timer, as each read starts a factory process; an overrule re-reads through `refresh`
- Announced reads share one pacing: never two at a time and a rest apart; the re-read after an overrule bypasses it
- A failed read keeps the last entries and reports its error beside them
- A read overtaken by a newer one, also after the session changed, is ignored
- An entry that already has an overrule offers no further one

State:
- Entries and read error live in the hook and stay while nothing is read

Facts:
- The list reads at once on becoming shown or on a session change, and again on each open of the thread socket, except a first open that arrives while that first read is still under way on a socket that was not open when it started
- A change made between that read's data and the socket's first open is seen only at the next announcement
- It does not use `useFactoryNotices`, which would pace only the factory notices and let `decided_changed` reads overlap them
- A stored correction is not necessarily delivered: the row shows sent, pending, or failed with the reason; pending means the deciding session is no thread of the app, and nothing sends it later
- Without a session only recorded decisions are read

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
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
| [`useDecidedForYou`](#interface-useDecidedForYou) | function | ×1 | ×1 | The decisions taken in the session `origin`, only the recorded ones when null. | `src/frontend/features/factory/panel/DecidedForYou.tsx:26-70` |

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
export function useDecidedForYou(origin: string | null, isShown: boolean): {
  entries: readonly DecidedEntry[]
  readError: string | null
  refresh: () => void
}
```

The decisions taken in the session `origin`, only the recorded ones when null.

- Read when shown and, while shown, on each announced change and each opening of a socket that announces them, never on a timer
- A failed read keeps the last entries and sets `readError`
