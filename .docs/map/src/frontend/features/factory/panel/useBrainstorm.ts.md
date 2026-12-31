# `src/frontend/features/factory/panel/useBrainstorm.ts`

Loads a repository's brainstorm, keeps it current and sends the owner's additions, edits and deletions.

A brainstorm is the factory's shared record of a repository's ideas, questions, decisions, plans and specifications. The factory overview and its pages show it live and let the owner change it; this hook reads it through the read all views share, only while the caller says it is shown.

Consumes:
- The shared factory read of `brainstorm.get` by repository
- The factory calls `brainstorm.call` and `plans.stop`

Provides:
- The last good brainstorm, kept while hidden and when a later read fails, with the reason in `readError`
- The load of what hangs under an ended plan, for all views of the repository at once; its failure rejects and leaves `readError` alone
- Add and edit that settle after a read begun after the call, and reject with the call's own error
- Delete that hides the item at once and shows it again only when the call fails
- Stopping a plan that is being built

Invariants:
- A change must run as the session `origin`: without one the brainstorm is read-only
- An edit sends the sequence number of the item it was based on
- Purged ids live as long as the shared answer: kept per component, a remounted panel would show a purged item again from the held answer

State:
- Purged ids of every repository in one module-level store, for the life of the page; the answer lives in the shared read

Facts:
- Purged ids stay hidden from every later answer and loaded plan part, because a read started before the purge still carries the item
- Purged ids are kept per repository because two repositories number their items alike
- A purged item's node stays in `graph`; from `work` a purged plan goes at once with its waves, tasks and the links to it, since the plan graph draws from `work` alone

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
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/UnloadedPlan.tsx`](UnloadedPlan.tsx.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](usePlanPages.ts.md)
- [`src/frontend/features/pi/session-page/Orchestrators.tsx`](../../pi/session-page/Orchestrators.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](../../pi/session-page/SessionOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrainstormData`](#interface-BrainstormData) | interface | ×5 | ×5 |  | `src/frontend/features/factory/panel/useBrainstorm.ts:14-32` |
| [`useBrainstorm`](#interface-useBrainstorm) | function | ×3 | ×3 | The brainstorm of `brainstormRef`, kept current while it shows; hidden, or after a failed read, the last answer stays. | `src/frontend/features/factory/panel/useBrainstorm.ts:48-107` |

<a id="interface-BrainstormData"></a>

**`BrainstormData`** · `src/frontend/features/factory/panel/useBrainstorm.ts:14-32` · interface · ×5 files · ×5 uses

```ts
export interface BrainstormData
```

<a id="interface-useBrainstorm"></a>

**`useBrainstorm`** · `src/frontend/features/factory/panel/useBrainstorm.ts:48-107` · function · ×3 files · ×3 uses

```ts
export function useBrainstorm(brainstormRef: BrainstormRef | null, origin: string | null, isShown = true): BrainstormData
```

The brainstorm of `brainstormRef`, kept current while it shows; hidden, or after a failed read, the last answer stays.

- Changes run as the session `origin`; the factory refuses one without it
- An add or edit settles once the brainstorm was read again, a purge with its call; each rejects as its call did
