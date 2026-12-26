# `src/frontend/features/factory/panel/DecidedForYou.tsx`

List of decisions agents took on the owner's behalf, each of which the owner can overrule once with a correction.

Factory agents settle some choices without asking. This list in the factory panel makes them visible with who decided and the rejected alternative, and sends the owner's correction to the backend, which stores it and passes it on to the task, wave or agent thread that decided.

Consumes:
- `GET /api/decisions/decided`: every recorded decision, whichever session took it, plus the factory's decisions of this session, newest first as the backend orders it
- The overrule endpoint, which needs the entry's id and its decider
- The caller's `isShown` flag and the app tab's activity, which gate the polling

Provides:
- A polling hook for the entries and the list that draws them; the panel owns the collapsible section around it

Invariants:
- Polled reads happen only while `isShown`, the app tab is in front and the page is visible, as each read starts a factory process; an overrule re-reads through `refresh`
- A failed read keeps the last entries and reports its error beside them
- A read overtaken by a newer one, also after the session changed, is ignored
- An entry that already has an overrule offers no further one

State:
- Entries and read error live in the hook and stay while nothing is read; polled every 30 seconds while shown, and at once on becoming shown or on a session change

Facts:
- A stored correction is not necessarily delivered: the row shows sent, pending, or failed with the reason; pending means the deciding session is no thread of the app, and nothing sends it later
- Without a session only recorded decisions are read

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../../../lib/domain/decisions.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecidedForYouList`](#interface-DecidedForYouList) | function | ×1 | ×1 | The entries one line each, the read error above them. | `src/frontend/features/factory/panel/DecidedForYou.tsx:56-75` |
| [`useDecidedForYou`](#interface-useDecidedForYou) | function | ×1 | ×1 | The decided entries of the session `origin` (recorded ones only when null), read every `DECIDED_POLL_MS` while shown. | `src/frontend/features/factory/panel/DecidedForYou.tsx:29-53` |

<a id="interface-DecidedForYouList"></a>

**`DecidedForYouList`** · `src/frontend/features/factory/panel/DecidedForYou.tsx:56-75` · function · ×1 files · ×1 uses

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

**`useDecidedForYou`** · `src/frontend/features/factory/panel/DecidedForYou.tsx:29-53` · function · ×1 files · ×1 uses

```tsx
export function useDecidedForYou(origin: string | null, isShown: boolean): {
  entries: readonly DecidedEntry[]
  readError: string | null
  refresh: () => void
}
```

The decided entries of the session `origin` (recorded ones only when null), read every `DECIDED_POLL_MS` while shown.
