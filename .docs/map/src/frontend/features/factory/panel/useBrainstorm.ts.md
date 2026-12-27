# `src/frontend/features/factory/panel/useBrainstorm.ts`

Loads a factory session's brainstorm, keeps it current and sends the owner's additions, edits and deletions.

A brainstorm is the factory's shared record of a plan's questions, decisions and similar items. The Factory panel shows it live and lets the owner change it; this hook reads it through the read all views share, only while the caller says it is shown.

Consumes:
- The shared factory read of `brainstorm.get` by repository, which parses, paces and reads only while visible, and loads left-out texts by itself
- The factory call `brainstorm.call`

Provides:
- The last good brainstorm, kept while hidden and when a later read fails, with the reason in `readError`
- The load of what hangs under an ended plan, for all views of the repository at once; its failure rejects and leaves `readError` alone
- Add and edit that settle after a read begun after the call, and reject with the call's own error
- Delete that hides the item at once and shows it again only when the call fails

Invariants:
- A change must run as the session `origin`: the factory refuses one without it
- An edit sends the sequence number of the item it was based on
- Purged ids live as long as the shared answer: kept per component, a remounted panel would show a purged item again from the held answer

State:
- Purged ids of every repository in one module-level store, for the life of the page; the answer lives in the shared read

Facts:
- After an edit of a long text its item is in `unloadedTextIds` until the new text is loaded
- Purged ids stay hidden from every later answer and loaded plan part, because a read started before the purge still carries the item
- Purged ids are kept per repository because two repositories number their items alike
- A purged item's node stays in `graph`, since a card or line needs both the node and the log item; from `work` a purged plan goes at once with its waves, tasks and the links to it, since the plan graph draws from `work` alone

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/hooks/useFactoryRead.ts`](../../../hooks/useFactoryRead.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/store.ts`](../../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/UnloadedPlan.tsx`](UnloadedPlan.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrainstormData`](#interface-BrainstormData) | interface | ×3 | ×3 |  | `src/frontend/features/factory/panel/useBrainstorm.ts:19-39` |
| [`useBrainstorm`](#interface-useBrainstorm) | function | ×2 | ×2 | The brainstorm of `brainstormRef`; null until the first answer and for a null ref. | `src/frontend/features/factory/panel/useBrainstorm.ts:59-109` |

<a id="interface-BrainstormData"></a>

**`BrainstormData`** · `src/frontend/features/factory/panel/useBrainstorm.ts:19-39` · interface · ×3 files · ×3 uses

```ts
export interface BrainstormData
```

<a id="interface-useBrainstorm"></a>

**`useBrainstorm`** · `src/frontend/features/factory/panel/useBrainstorm.ts:59-109` · function · ×2 files · ×2 uses

```ts
export function useBrainstorm(brainstormRef: BrainstormRef | null, origin: string | null, isShown = true): BrainstormData
```

The brainstorm of `brainstormRef`; null until the first answer and for a null ref.

- Kept current only while `isShown`, the app tab is in front and the page is visible; else the last answer stays
- The factory's own changes show within the declared read's rest, an edit made here at once
- A failed read keeps the last answer and sets `readError`
- Every add, edit and purge runs as the session `origin`: the core refuses one without it
- Every add and edit re-reads after it settles, then rejects with the call's error if it failed
- A purged item is hidden before the call and stays hidden from every later answer: a read started before the purge still carries it.
  Only a failed purge shows it again; purge settles with the call, its re-read runs behind it
