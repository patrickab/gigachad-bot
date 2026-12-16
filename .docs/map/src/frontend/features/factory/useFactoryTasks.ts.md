# `src/frontend/features/factory/useFactoryTasks.ts`

Task and wave lists of the factory repos, shared by the board and the task view, and the starts still on their way.…

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/features/pi/piSocket.ts`](../pi/piSocket.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../lib/domain/factoryAnswers.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](AgentWindow.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](FactoryBoard.tsx.md)
- [`src/frontend/features/factory/FactorySurface.tsx`](FactorySurface.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](NewTaskDialog.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFactoryTasks`](#interface-useFactoryTasks) | function | ×3 | ×3 | Tasks of the repo at path `repo`, newest first, every task the core holds for it (started here or from the CLI), and… | `src/frontend/features/factory/useFactoryTasks.ts:116-127` |
| [`useFactoryTask`](#interface-useFactoryTask) | function | ×2 | ×3 | The task `id` as the last read of its repo's list has it, undefined until a `useFactoryTasks` read it. | `src/frontend/features/factory/useFactoryTasks.ts:138-140` |
| [`FactoryLaunch`](#interface-FactoryLaunch) | interface | ×1 | ×2 | A start the user sent whose task is not in the list yet: on its way, or refused with `error`. | `src/frontend/features/factory/useFactoryTasks.ts:169-174` |
| [`dismissLaunch`](#interface-dismissLaunch) | function | ×1 | ×1 |  | `src/frontend/features/factory/useFactoryTasks.ts:219-221` |
| [`launchTask`](#interface-launchTask) | function | ×1 | ×1 | Start a task without waiting for it: the start shows as a launch until the task is in its repo's list, or stays with… | `src/frontend/features/factory/useFactoryTasks.ts:203-208` |
| [`retryLaunch`](#interface-retryLaunch) | function | ×1 | ×1 | Send the refused launch `id` of `repo` again. | `src/frontend/features/factory/useFactoryTasks.ts:211-217` |
| [`useFactoryLaunches`](#interface-useFactoryLaunches) | function | ×1 | ×1 | The launches of the repo at path `repo`, oldest first. | `src/frontend/features/factory/useFactoryTasks.ts:224-226` |
| [`useTaskRepo`](#interface-useTaskRepo) | function | ×1 | ×1 | The repo of task `id` as the core's `tasks.get` answers it, or the core's refusal; both null while asked. | `src/frontend/features/factory/useFactoryTasks.ts:153-166` |

<a id="interface-useFactoryTasks"></a>

**`useFactoryTasks`** · `src/frontend/features/factory/useFactoryTasks.ts:116-127` · function · ×3 files · ×3 uses

```ts
export function useFactoryTasks(repo: string): { tasks: FactoryTask[]; waves: FactoryWave[]; error: string | null; refresh: () => Promise<void> }
```

Tasks of the repo at path `repo`, newest first, every task the core holds for it (started here or from the CLI), and
its waves. A factory without waves (`waves.list` unknown) has none.

- Read on mount, and again on pi-host's `sessions_changed` notice of a factory path and on a reopened socket. No
  polling
- `refresh` reads again, for a change this page made itself
- A failed read, or a `waves.list` answer the parser rejects, keeps the last tasks and waves and sets `error`, the next successful one clears it

<a id="interface-useFactoryTask"></a>

**`useFactoryTask`** · `src/frontend/features/factory/useFactoryTasks.ts:138-140` · function · ×2 files · ×3 uses

```ts
export function useFactoryTask(id: string): FactoryTask | undefined
```

The task `id` as the last read of its repo's list has it, undefined until a `useFactoryTasks` read it.

<a id="interface-FactoryLaunch"></a>

**`FactoryLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:169-174` · interface · ×1 files · ×2 uses

```ts
export interface FactoryLaunch
```

A start the user sent whose task is not in the list yet: on its way, or refused with `error`.

<a id="interface-dismissLaunch"></a>

**`dismissLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:219-221` · function · ×1 files · ×1 uses

```ts
export function dismissLaunch(repo: string, id: string)
```

<a id="interface-launchTask"></a>

**`launchTask`** · `src/frontend/features/factory/useFactoryTasks.ts:203-208` · function · ×1 files · ×1 uses

```ts
export function launchTask(body: FactoryTaskStart): Promise<void>
```

Start a task without waiting for it: the start shows as a launch until the task is in its repo's list, or stays
with the core's refusal until it is retried or dismissed.

<a id="interface-retryLaunch"></a>

**`retryLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:211-217` · function · ×1 files · ×1 uses

```ts
export function retryLaunch(repo: string, id: string): Promise<void>
```

Send the refused launch `id` of `repo` again.

<a id="interface-useFactoryLaunches"></a>

**`useFactoryLaunches`** · `src/frontend/features/factory/useFactoryTasks.ts:224-226` · function · ×1 files · ×1 uses

```ts
export function useFactoryLaunches(repo: string): FactoryLaunch[]
```

The launches of the repo at path `repo`, oldest first.

<a id="interface-useTaskRepo"></a>

**`useTaskRepo`** · `src/frontend/features/factory/useFactoryTasks.ts:153-166` · function · ×1 files · ×1 uses

```ts
export function useTaskRepo(id: string): { repo: string | null; error: string | null }
```

The repo of task `id` as the core's `tasks.get` answers it, or the core's refusal; both null while asked.

- For an opener that cannot know the task's repo: a brainstorm's work list names a task of another repo than its own
