# `src/frontend/features/factory/useFactoryTasks.ts`

Live lists of the factory's tasks and waves per repository, and of task starts still on their way

The board, the task screen and the agent window read tasks from here, so they show the same answers. The lists come from the frontend's shared factory reads. Starts are kept here as launches, so a task appears the moment the user sends it, and a refusal stays visible until it is retried or dismissed.

Consumes:
- The shared factory reads of `tasks.list` and `waves.list`, which pace and check the answers
- Factory commands `tasks.get` and `tasks.start`
- The default `waves.list` leaves out only waves that ended over a day ago, and none of their tasks runs

Provides:
- A refresh of both lists that settles once reads begun after the request ended; a failed one leaves the older data
- The repository of a task whose opener does not know it
- What a task's coder said last, read again whenever the owner's revision of the task changes
- No running task without its listed wave, unless the last wave read failed

Invariants:
- Looking up a task by id finds it only after some view has read a list that holds it
- The launch of an accepted start is removed only after a new read of the task list ended, so its card does not blink out before the task's appears, unless that read failed

State:
- Launches live in the module, keyed by repository path, and outlive the screens; a page reload loses them

Facts:
- A listed task lacks the coder's last message: only `tasks.get` answers it
- Both lists stay empty until both were read; afterwards each updates on its own, and one can fail and keep its last value while the other moves on
- A task that is not running may name an unlisted wave for good: hiding every such task would drop finished work from the board
- Looking up a task by id also finds a running task held back from the list
- A factory without `waves.list` shows as a failed read, not as a repository without waves

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/hooks/useFactoryRead.ts`](../../hooks/useFactoryRead.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](AgentWindow.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](FactoryBoard.tsx.md)
- [`src/frontend/features/factory/FactorySurface.tsx`](FactorySurface.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](NewTaskDialog.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../mobile/factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](../mobile/factory/WaveScreen.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../mobile/new/NewSession.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFactoryTasks`](#interface-useFactoryTasks) | function | ×6 | ×6 | Tasks of the repo at path `repo`, newest first, every task the core holds for it (started here or from the CLI), and… | `src/frontend/features/factory/useFactoryTasks.ts:33-46` |
| [`useFactoryTask`](#interface-useFactoryTask) | function | ×3 | ×4 | The task `id` as the last read of its repo's list has it, undefined until a view read that list. | `src/frontend/features/factory/useFactoryTasks.ts:53-55` |
| [`FactoryLaunch`](#interface-FactoryLaunch) | interface | ×1 | ×2 | A start the user sent whose task is not in the list yet: on its way, or refused with `error`. | `src/frontend/features/factory/useFactoryTasks.ts:84-89` |
| [`dismissLaunch`](#interface-dismissLaunch) | function | ×1 | ×1 |  | `src/frontend/features/factory/useFactoryTasks.ts:145-147` |
| [`launchTask`](#interface-launchTask) | function | ×1 | ×1 | Start a task without waiting for it: the start shows as a launch until the task is in its repo's list, or stays with… | `src/frontend/features/factory/useFactoryTasks.ts:129-134` |
| [`retryLaunch`](#interface-retryLaunch) | function | ×1 | ×1 | Send the refused launch `id` of `repo` again. | `src/frontend/features/factory/useFactoryTasks.ts:137-143` |
| [`startTask`](#interface-startTask) | function | ×1 | ×1 | Start a task and wait for the core to accept it; rejects with its refusal. The list holds the task afterwards, if it… | `src/frontend/features/factory/useFactoryTasks.ts:108-111` |
| [`useFactoryLaunches`](#interface-useFactoryLaunches) | function | ×1 | ×1 | The launches of the repo at path `repo`, oldest first. | `src/frontend/features/factory/useFactoryTasks.ts:150-152` |
| [`useTaskRepo`](#interface-useTaskRepo) | function | ×1 | ×1 | The repo of task `id` as the core's `tasks.get` answers it, or the core's refusal; both null while asked. | `src/frontend/features/factory/useFactoryTasks.ts:68-81` |

<a id="interface-useFactoryTasks"></a>

**`useFactoryTasks`** · `src/frontend/features/factory/useFactoryTasks.ts:33-46` · function · ×6 files · ×6 uses

```ts
export function useFactoryTasks(repo: string): { tasks: FactoryTask[]; waves: FactoryWave[]; error: string | null; isRead: boolean; refresh: () => Promise<void> }
```

Tasks of the repo at path `repo`, newest first, every task the core holds for it (started here or from the CLI), and
its waves.

- Kept current by `useFactoryRead`, for every view of the repo together and only while one is visible
- Both lists stay empty until both were read (`isRead`), so no task of a wave shows outside it meanwhile
- A running task whose wave is not listed yet is left out until the wave list has it, or failed to be read
- `refresh` reads both again, for a change this page made itself
- A failed read keeps the last tasks and waves and sets `error`, the next successful one clears it

<a id="interface-useFactoryTask"></a>

**`useFactoryTask`** · `src/frontend/features/factory/useFactoryTasks.ts:53-55` · function · ×3 files · ×4 uses

```ts
export function useFactoryTask(id: string): FactoryTask | undefined
```

The task `id` as the last read of its repo's list has it, undefined until a view read that list.

<a id="interface-FactoryLaunch"></a>

**`FactoryLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:84-89` · interface · ×1 files · ×2 uses

```ts
export interface FactoryLaunch
```

A start the user sent whose task is not in the list yet: on its way, or refused with `error`.

<a id="interface-dismissLaunch"></a>

**`dismissLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:145-147` · function · ×1 files · ×1 uses

```ts
export function dismissLaunch(repo: string, id: string)
```

<a id="interface-launchTask"></a>

**`launchTask`** · `src/frontend/features/factory/useFactoryTasks.ts:129-134` · function · ×1 files · ×1 uses

```ts
export function launchTask(body: FactoryTaskStart): Promise<void>
```

Start a task without waiting for it: the start shows as a launch until the task is in its repo's list, or stays
with the core's refusal until it is retried or dismissed.

<a id="interface-retryLaunch"></a>

**`retryLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:137-143` · function · ×1 files · ×1 uses

```ts
export function retryLaunch(repo: string, id: string): Promise<void>
```

Send the refused launch `id` of `repo` again.

<a id="interface-startTask"></a>

**`startTask`** · `src/frontend/features/factory/useFactoryTasks.ts:108-111` · function · ×1 files · ×1 uses

```ts
export async function startTask(body: FactoryTaskStart): Promise<void>
```

Start a task and wait for the core to accept it; rejects with its refusal. The list holds the task afterwards, if it can be read.

<a id="interface-useFactoryLaunches"></a>

**`useFactoryLaunches`** · `src/frontend/features/factory/useFactoryTasks.ts:150-152` · function · ×1 files · ×1 uses

```ts
export function useFactoryLaunches(repo: string): FactoryLaunch[]
```

The launches of the repo at path `repo`, oldest first.

<a id="interface-useTaskRepo"></a>

**`useTaskRepo`** · `src/frontend/features/factory/useFactoryTasks.ts:68-81` · function · ×1 files · ×1 uses

```ts
export function useTaskRepo(id: string): { repo: string | null; error: string | null }
```

The repo of task `id` as the core's `tasks.get` answers it, or the core's refusal; both null while asked.

- For an opener that cannot know the task's repo: a brainstorm's work list names a task of another repo than its own
