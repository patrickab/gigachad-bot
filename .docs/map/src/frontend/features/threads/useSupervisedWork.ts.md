# `src/frontend/features/threads/useSupervisedWork.ts`

Tells the session inbox which supervising sessions have factory waves building, reviewing or merging.

Consumes:
- The shared factory read of all waves' short rows

Provides:
- A lookup from a session row to its factory work under way

Facts:
- One `waves.list` read covers all sessions, and none is made while no listed session started a wave
- A failed read keeps the last answer, so the dots show what was true last

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/hooks/useFactoryRead.ts`](../../hooks/useFactoryRead.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/pi/SessionInbox.tsx`](../pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/inboxGroups.ts`](../pi/inboxGroups.ts.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](WorkspaceSteps.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSupervisedWork`](#interface-useSupervisedWork) | function | ×2 | ×2 | Finds a session's factory work under way, undefined without any; kept current while the page is visible. | `src/frontend/features/threads/useSupervisedWork.ts:40-47` |
| [`heldSupervisedWork`](#interface-heldSupervisedWork) | function | ×1 | ×1 | Finds a session's factory work in the last answer read; reads nothing itself. | `src/frontend/features/threads/useSupervisedWork.ts:35-37` |

<a id="interface-useSupervisedWork"></a>

**`useSupervisedWork`** · `src/frontend/features/threads/useSupervisedWork.ts:40-47` · function · ×2 files · ×2 uses

```ts
export function useSupervisedWork(rows: readonly SessionRow[]): (row: SessionRow) => FactoryWork | undefined
```

Finds a session's factory work under way, undefined without any; kept current while the page is visible.

<a id="interface-heldSupervisedWork"></a>

**`heldSupervisedWork`** · `src/frontend/features/threads/useSupervisedWork.ts:35-37` · function · ×1 files · ×1 uses

```ts
export function heldSupervisedWork(): (row: SessionRow) => FactoryWork | undefined
```

Finds a session's factory work in the last answer read; reads nothing itself.
