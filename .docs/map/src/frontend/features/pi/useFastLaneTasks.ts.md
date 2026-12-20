# `src/frontend/features/pi/useFastLaneTasks.ts`

The fast-lane cards of a repo for the Plans tab: the core's `tasks.list` as the parsed tasks, provides…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/factoryChanges.ts`](../../lib/backend/factoryChanges.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../lib/domain/factoryAnswers.ts.md)

## Imported by

- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFastLaneTasks`](#interface-useFastLaneTasks) | function | ×1 | ×1 | The tasks of `repo` as of the last read, none until the first answer. | `src/frontend/features/pi/useFastLaneTasks.ts:16-41` |
| [`ReadTasks`](#interface-ReadTasks) | interface | ×0 | ×0 | The tasks of a repo and when they were read (ms), the clock the 7-day window counts from. | `src/frontend/features/pi/useFastLaneTasks.ts:11` |

<a id="interface-useFastLaneTasks"></a>

**`useFastLaneTasks`** · `src/frontend/features/pi/useFastLaneTasks.ts:16-41` · function · ×1 files · ×1 uses

```ts
export function useFastLaneTasks(repo: string): ReadTasks
```

The tasks of `repo` as of the last read, none until the first answer.

<a id="interface-ReadTasks"></a>

**`ReadTasks`** · `src/frontend/features/pi/useFastLaneTasks.ts:11` · interface · ×0 files · ×0 uses

```ts
export interface ReadTasks
```

The tasks of a repo and when they were read (ms), the clock the 7-day window counts from.
