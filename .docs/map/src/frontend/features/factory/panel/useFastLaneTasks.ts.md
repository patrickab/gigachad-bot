# `src/frontend/features/factory/panel/useFastLaneTasks.ts`

Gives the Plans tab a repository's fast-lane factory tasks and the time they were read.

The Plans tab shows these tasks as cards beside the plans. The list is the shared read that the task board of the same repository uses too.

Consumes:
- The shared factory read of `tasks.list` as rows
- Whether the caller is shown: a hidden one causes no read

Provides:
- The tasks with the time they were read, the clock from which the tab counts its 7-day window
- An empty list until the first answer for the repository, the last answer while hidden

Facts:
- The read's error is not handed on: a failed read keeps the last tasks and shows nothing to the user
- The default task list suffices: its 7 days for finished tasks outside waves are the tab's own window

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/hooks/useFactoryRead.ts`](../../../hooks/useFactoryRead.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFastLaneTasks`](#interface-useFastLaneTasks) | function | ×1 | ×1 | The tasks of `repo` in the default window of `tasks.list`, which holds all `fastLaneSections` shows, as of the last… | `src/frontend/features/factory/panel/useFastLaneTasks.ts:13-17` |
| [`ReadTasks`](#interface-ReadTasks) | interface | ×0 | ×0 | The tasks of a repo and when they were read (ms), the clock the 7-day window counts from. | `src/frontend/features/factory/panel/useFastLaneTasks.ts:8` |

<a id="interface-useFastLaneTasks"></a>

**`useFastLaneTasks`** · `src/frontend/features/factory/panel/useFastLaneTasks.ts:13-17` · function · ×1 files · ×1 uses

```ts
export function useFastLaneTasks(repo: string, isShown = true): ReadTasks
```

The tasks of `repo` in the default window of `tasks.list`, which holds all `fastLaneSections` shows, as of the last read, none until the first answer; read only while `isShown`.

<a id="interface-ReadTasks"></a>

**`ReadTasks`** · `src/frontend/features/factory/panel/useFastLaneTasks.ts:8` · interface · ×0 files · ×0 uses

```ts
export interface ReadTasks
```

The tasks of a repo and when they were read (ms), the clock the 7-day window counts from.
