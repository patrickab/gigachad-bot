# `src/frontend/features/factory-panel/useFastLaneTasks.ts`

The fast-lane cards of a repo for the Plans tab: the shared `tasks.list` with the time it was read, provides…

## Directory

- [`src/frontend/features/factory-panel/`](../factory-panel.md)

## Imports

- [`src/frontend/hooks/useFactoryRead.ts`](../../hooks/useFactoryRead.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFastLaneTasks`](#interface-useFastLaneTasks) | function | ×1 | ×1 | The tasks of `repo` in the default window of `tasks.list`, which holds all `fastLaneSections` shows, as of the last… | `src/frontend/features/factory-panel/useFastLaneTasks.ts:13-17` |
| [`ReadTasks`](#interface-ReadTasks) | interface | ×0 | ×0 | The tasks of a repo and when they were read (ms), the clock the 7-day window counts from. | `src/frontend/features/factory-panel/useFastLaneTasks.ts:8` |

<a id="interface-useFastLaneTasks"></a>

**`useFastLaneTasks`** · `src/frontend/features/factory-panel/useFastLaneTasks.ts:13-17` · function · ×1 files · ×1 uses

```ts
export function useFastLaneTasks(repo: string, isShown = true): ReadTasks
```

The tasks of `repo` in the default window of `tasks.list`, which holds all `fastLaneSections` shows, as of the last read, none until the first answer; read only while `isShown`.

<a id="interface-ReadTasks"></a>

**`ReadTasks`** · `src/frontend/features/factory-panel/useFastLaneTasks.ts:8` · interface · ×0 files · ×0 uses

```ts
export interface ReadTasks
```

The tasks of a repo and when they were read (ms), the clock the 7-day window counts from.
