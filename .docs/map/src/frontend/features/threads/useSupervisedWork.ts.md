# `src/frontend/features/threads/useSupervisedWork.ts`

Tells the session inbox which supervising sessions have factory waves building, reviewing or merging.

Consumes:
- The shared factory read of all waves' short rows

Provides:
- A lookup from a session row to its factory work under way

Facts:
- One `waves.list` read covers all sessions, and none is made while no listed session started a wave

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/hooks/useFactoryRead.ts`](../../hooks/useFactoryRead.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/pi/SessionInbox.tsx`](../pi/SessionInbox.tsx.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](WorkspaceSteps.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSupervisedWork`](#interface-useSupervisedWork) | function | ×2 | ×2 | Finds the factory work under way of a session, undefined without any; kept current while the page is visible and `rows`… | `src/frontend/features/threads/useSupervisedWork.ts:42-48` |
| [`heldSupervisedWork`](#interface-heldSupervisedWork) | function | ×1 | ×1 | Finds the factory work of a session in the last answer read; reads nothing itself. | `src/frontend/features/threads/useSupervisedWork.ts:37-39` |

<a id="interface-useSupervisedWork"></a>

**`useSupervisedWork`** · `src/frontend/features/threads/useSupervisedWork.ts:42-48` · function · ×2 files · ×2 uses

```ts
export function useSupervisedWork(rows: readonly SessionRow[]): (row: SessionRow) => FactoryWork | undefined
```

Finds the factory work under way of a session, undefined without any; kept current while the page is visible and `rows` holds a session that started a wave.

<a id="interface-heldSupervisedWork"></a>

**`heldSupervisedWork`** · `src/frontend/features/threads/useSupervisedWork.ts:37-39` · function · ×1 files · ×1 uses

```ts
export function heldSupervisedWork(): (row: SessionRow) => FactoryWork | undefined
```

Finds the factory work of a session in the last answer read; reads nothing itself.
