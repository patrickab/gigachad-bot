# `src/frontend/features/pi/useBrainstorm.ts`

Loads a factory session's brainstorm, keeps it current and sends the owner's additions, edits and deletions.

A brainstorm is the factory's shared record of a plan's questions, decisions and similar items. The Factory panel shows it live and lets the owner change it; this hook reads it from the agent factory again whenever the backend announces a change.

Consumes:
- The factory calls `brainstorm.get` and `brainstorm.call`
- The backend's factory change notices, which cover brainstorm logs as well as wave and task states
- The factory answer parser: an answer it rejects counts as a failed read

Provides:
- The last good brainstorm, kept when a later read fails, with the reason in `readError`
- Add and edit that settle after a re-read and reject with the call's own error
- Delete that hides the item at once and shows it again only when the call fails

Invariants:
- One read runs at a time; all reads asked for meanwhile share one follow-up. Overlapping reads piled up on the factory, and keeping only the newest answer meant none ever showed
- A change must run as the session `origin`: the factory refuses one without it
- An edit sends the sequence number of the item it was based on

State:
- Answer, read error and purged ids live in the component, each tagged with repository and store, so another brainstorm never shows them

Facts:
- Purged ids stay hidden from every later answer, because a read started before the purge still carries the item
- Purged ids are kept per brainstorm because two repositories number their items alike
- A purged item's graph node stays in the data: a card or line needs both the node and the log item

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../lib/domain/factoryAnswers.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/pi/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrainstormData`](#interface-BrainstormData) | interface | ×2 | ×2 |  | `src/frontend/features/pi/useBrainstorm.ts:15-26` |
| [`useBrainstorm`](#interface-useBrainstorm) | function | ×1 | ×1 | The brainstorm of `brainstormRef`; null until the first answer and for a null ref. | `src/frontend/features/pi/useBrainstorm.ts:39-137` |

<a id="interface-BrainstormData"></a>

**`BrainstormData`** · `src/frontend/features/pi/useBrainstorm.ts:15-26` · interface · ×2 files · ×2 uses

```ts
export interface BrainstormData
```

<a id="interface-useBrainstorm"></a>

**`useBrainstorm`** · `src/frontend/features/pi/useBrainstorm.ts:39-137` · function · ×1 files · ×1 uses

```ts
export function useBrainstorm(brainstormRef: BrainstormRef | null, origin: string | null): BrainstormData
```

The brainstorm of `brainstormRef`; null until the first answer and for a null ref.

- Read on mount, on a factory change notice (brainstorm logs, and wave and task states the graph carries), on a reopened notice socket
- One read at a time: a read asked for while one runs waits for it, and every read asked for meanwhile shares that one follow-up
- A failed read, or one the parser rejects, keeps the last answer, sets `readError` and is reported with `console.error`
- Every add, edit and purge runs as the session `origin`: the core refuses one without it
- Every add and edit re-reads after it settles, then rejects with the call's error if it failed
- A purged item is hidden before the call and stays hidden from every later answer: a read started before the purge still carries it.
  Only a failed purge shows it again; purge settles with the call, its re-read runs behind it
