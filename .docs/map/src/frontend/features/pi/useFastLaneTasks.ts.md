# `src/frontend/features/pi/useFastLaneTasks.ts`

Loads a repository's fast-lane factory tasks for the Plans tab and keeps them current.

The Plans tab shows these tasks as cards beside the plans. The hook asks the agent factory for the list and reads it again whenever the backend announces a factory change.

Consumes:
- The factory call `tasks.list` for one repository, checked by the factory answer parser
- The backend's factory change notices

Provides:
- The tasks with the time they were read, the clock from which the tab counts its 7-day window
- An empty list until the first answer for the repository

State:
- The last answer, tagged with its repository, so a switch never shows the other repository's tasks

Facts:
- A failed or rejected read keeps the last tasks and is reported only in the console, never to the user
- Reads are not ordered against each other: the answer that arrives last is shown

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../lib/domain/factoryAnswers.ts.md)

## Imported by

- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFastLaneTasks`](#interface-useFastLaneTasks) | function | ×1 | ×1 | The tasks of `repo` as of the last read, none until the first answer. | `src/frontend/features/pi/useFastLaneTasks.ts:15-40` |
| [`ReadTasks`](#interface-ReadTasks) | interface | ×0 | ×0 | The tasks of a repo and when they were read (ms), the clock the 7-day window counts from. | `src/frontend/features/pi/useFastLaneTasks.ts:10` |

<a id="interface-useFastLaneTasks"></a>

**`useFastLaneTasks`** · `src/frontend/features/pi/useFastLaneTasks.ts:15-40` · function · ×1 files · ×1 uses

```ts
export function useFastLaneTasks(repo: string): ReadTasks
```

The tasks of `repo` as of the last read, none until the first answer.

<a id="interface-ReadTasks"></a>

**`ReadTasks`** · `src/frontend/features/pi/useFastLaneTasks.ts:10` · interface · ×0 files · ×0 uses

```ts
export interface ReadTasks
```

The tasks of a repo and when they were read (ms), the clock the 7-day window counts from.
