# `src/frontend/features/factory-panel/useBrainstorm.ts`

The brainstorm of a factory session and the owner's edits: add (e.g. the answer field's decision), edit and purge.…

## Directory

- [`src/frontend/features/factory-panel/`](../factory-panel.md)

## Imports

- [`src/frontend/hooks/useFactoryRead.ts`](../../hooks/useFactoryRead.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory-panel/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/factory-panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrainstormData`](#interface-BrainstormData) | interface | ×2 | ×2 |  | `src/frontend/features/factory-panel/useBrainstorm.ts:18-29` |
| [`useBrainstorm`](#interface-useBrainstorm) | function | ×1 | ×1 | The brainstorm of `brainstormRef`; null until the first answer and for a null ref. | `src/frontend/features/factory-panel/useBrainstorm.ts:49-92` |

<a id="interface-BrainstormData"></a>

**`BrainstormData`** · `src/frontend/features/factory-panel/useBrainstorm.ts:18-29` · interface · ×2 files · ×2 uses

```ts
export interface BrainstormData
```

<a id="interface-useBrainstorm"></a>

**`useBrainstorm`** · `src/frontend/features/factory-panel/useBrainstorm.ts:49-92` · function · ×1 files · ×1 uses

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
