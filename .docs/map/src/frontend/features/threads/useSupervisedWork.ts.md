# `src/frontend/features/threads/useSupervisedWork.ts`

What the factory does right now for the sessions that started waves, for the inbox's dots.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/hooks/useFactoryRead.ts`](../../hooks/useFactoryRead.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/pi/SessionInbox.tsx`](../pi/SessionInbox.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSupervisedWork`](#interface-useSupervisedWork) | function | ×1 | ×1 | Finds the factory work under way of a session, undefined without any; kept current while the page is visible and `rows`… | `src/frontend/features/threads/useSupervisedWork.ts:30-39` |

<a id="interface-useSupervisedWork"></a>

**`useSupervisedWork`** · `src/frontend/features/threads/useSupervisedWork.ts:30-39` · function · ×1 files · ×1 uses

```ts
export function useSupervisedWork(rows: readonly SessionRow[]): (row: SessionRow) => FactoryWork | undefined
```

Finds the factory work under way of a session, undefined without any; kept current while the page is visible and `rows` holds a session that started a wave.
