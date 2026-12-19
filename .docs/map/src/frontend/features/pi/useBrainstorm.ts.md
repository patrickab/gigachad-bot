# `src/frontend/features/pi/useBrainstorm.ts`

The brainstorm of a factory session and the owner's edits: add (e.g. the answer field's decision), edit and purge.…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/piSocket.ts`](piSocket.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../lib/domain/factoryAnswers.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/pi/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrainstormData`](#interface-BrainstormData) | interface | ×2 | ×2 |  | `src/frontend/features/pi/useBrainstorm.ts:15-26` |
| [`useBrainstorm`](#interface-useBrainstorm) | function | ×1 | ×1 | The brainstorm of `brainstormRef`; null until the first answer and for a null ref. | `src/frontend/features/pi/useBrainstorm.ts:36-117` |

<a id="interface-BrainstormData"></a>

**`BrainstormData`** · `src/frontend/features/pi/useBrainstorm.ts:15-26` · interface · ×2 files · ×2 uses

```ts
export interface BrainstormData
```

<a id="interface-useBrainstorm"></a>

**`useBrainstorm`** · `src/frontend/features/pi/useBrainstorm.ts:36-117` · function · ×1 files · ×1 uses

```ts
export function useBrainstorm(brainstormRef: BrainstormRef | null): BrainstormData
```

The brainstorm of `brainstormRef`; null until the first answer and for a null ref.

- Read on mount, on a notice of the brainstorm store or the factory (the graph carries wave and task states), on a reopened socket
- One read at a time: a read asked for while one runs waits for it, and every read asked for meanwhile shares that one follow-up
- A failed read, or one the parser rejects, keeps the last answer, sets `readError` and is reported with `console.error`
- Every add, edit and purge re-reads after it settles, then rejects with the call's error if it failed
