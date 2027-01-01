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

- [`src/frontend/features/pi/PiSessionPicker.tsx`](../pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/sessionNews.ts`](../pi/sessionNews.ts.md)
- [`src/frontend/features/threads/sessionStandings.ts`](sessionStandings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSupervisedWorkReads`](#interface-useSupervisedWorkReads) | function | ×2 | ×2 | Keeps the factory work of `rows` current for the `held` functions, while the page is visible. | `src/frontend/features/threads/useSupervisedWork.ts:56-60` |
| [`heldSupervisedWork`](#interface-heldSupervisedWork) | function | ×1 | ×1 | Finds a session's factory work in the last answer read; reads nothing itself. | `src/frontend/features/threads/useSupervisedWork.ts:37-39` |
| [`readSupervisedWork`](#interface-readSupervisedWork) | function | ×1 | ×1 | The factory work of `thread`, read anew; none when the read fails. | `src/frontend/features/threads/useSupervisedWork.ts:42-46` |
| [`useHeldSupervisedWork`](#interface-useHeldSupervisedWork) | function | ×1 | ×1 | `heldSupervisedWork`, following every answer another view reads. | `src/frontend/features/threads/useSupervisedWork.ts:49-53` |

<a id="interface-useSupervisedWorkReads"></a>

**`useSupervisedWorkReads`** · `src/frontend/features/threads/useSupervisedWork.ts:56-60` · function · ×2 files · ×2 uses

```ts
export function useSupervisedWorkReads(rows: readonly SessionRow[]): void
```

Keeps the factory work of `rows` current for the `held` functions, while the page is visible.

<a id="interface-heldSupervisedWork"></a>

**`heldSupervisedWork`** · `src/frontend/features/threads/useSupervisedWork.ts:37-39` · function · ×1 files · ×1 uses

```ts
export function heldSupervisedWork(): (row: Pick<SessionRow, "thread">) => FactoryWork | undefined
```

Finds a session's factory work in the last answer read; reads nothing itself.

<a id="interface-readSupervisedWork"></a>

**`readSupervisedWork`** · `src/frontend/features/threads/useSupervisedWork.ts:42-46` · function · ×1 files · ×1 uses

```ts
export async function readSupervisedWork(thread: ThreadSummary): Promise<FactoryWork | undefined>
```

The factory work of `thread`, read anew; none when the read fails.

<a id="interface-useHeldSupervisedWork"></a>

**`useHeldSupervisedWork`** · `src/frontend/features/threads/useSupervisedWork.ts:49-53` · function · ×1 files · ×1 uses

```ts
export function useHeldSupervisedWork(): (row: Pick<SessionRow, "thread">) => FactoryWork | undefined
```

`heldSupervisedWork`, following every answer another view reads.
