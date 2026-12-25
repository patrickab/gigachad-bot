# `src/frontend/features/factory/useFactoryTasks.ts`

Live lists of the factory's tasks and waves per repository, and of task starts still on their way

The board, the task screen and the agent window read tasks from here, so they show the same answers. The lists come from the frontend's shared factory reads. Starts are kept here as launches, so a task appears the moment the user sends it, and a refusal stays visible until it is retried or dismissed.

Consumes:
- The shared factory reads of `tasks.list` and `waves.list`, which pace and check the answers; of the latter only the part `waves`
- Factory commands `tasks.get` and `tasks.start`
- The default `waves.list` leaves out only waves that ended over a day ago, and none of their tasks runs

Provides:
- A refresh of both lists that settles once reads begun after the request ended; a failed one leaves the older data
- The repository of a task whose opener does not know it
- What a task's coder said last, read again whenever the owner's revision of the task changes
- No running task without its listed wave, unless the last wave read failed
- The older finished tasks the default list lacks, read only once a view wants them

Invariants:
- Looking up a task by id answers nothing before some view has read a list; a task no held list has is then asked with `tasks.get`, once per mount and not kept current
- The launch of an accepted start is removed only after a new read of the task list ended, so its card does not blink out before the task's appears, unless that read failed

State:
- Launches live in the module, keyed by repository path, and outlive the screens; a page reload loses them

Facts:
- A listed task lacks the coder's last message: only `tasks.get` answers it
- Both lists stay empty until both were read; afterwards each updates on its own, and one can fail and keep its last value while the other moves on
- A task that is not running may name an unlisted wave for good: hiding every such task would drop finished work from the board
- Looking up a task by id also finds a running task held back from the list
- A factory without `waves.list`, or one that does not know its `parts`, shows as a failed read, not as a repository without waves
- The default task list leaves out older finished tasks; reading with `all` costs the host a view of every task the repository ever had

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/features/factory/states.ts`](states.ts.md)
- [`src/frontend/hooks/useFactoryRead.ts`](../../hooks/useFactoryRead.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)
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
| [`useFactoryTasks`](#interface-useFactoryTasks) | function | ×6 | ×6 | Tasks of the repo at path `repo`, newest first (started here or from the CLI), and its waves. | `src/frontend/features/factory/useFactoryTasks.ts:40-54` |
| [`useFactoryTask`](#interface-useFactoryTask) | function | ×3 | ×4 | The task `id` as the last read list has it, undefined until a view read one. | `src/frontend/features/factory/useFactoryTasks.ts:77-95` |
| [`useTaskLastMessage`](#interface-useTaskLastMessage) | function | ×3 | ×3 | What the coder of task `id` said last, as the core's `tasks.get` answers it; null until read or while it has said… | `src/frontend/features/factory/useFactoryTasks.ts:130-148` |
| [`FactoryLaunch`](#interface-FactoryLaunch) | interface | ×1 | ×2 | A start the user sent whose task is not in the list yet: on its way, or refused with `error`. | `src/frontend/features/factory/useFactoryTasks.ts:151-156` |
| [`dismissLaunch`](#interface-dismissLaunch) | function | ×1 | ×1 |  | `src/frontend/features/factory/useFactoryTasks.ts:212-214` |
| [`launchTask`](#interface-launchTask) | function | ×1 | ×1 | Start a task without waiting for it: the start shows as a launch until the task is in its repo's list, or stays with… | `src/frontend/features/factory/useFactoryTasks.ts:196-201` |
| [`retryLaunch`](#interface-retryLaunch) | function | ×1 | ×1 | Send the refused launch `id` of `repo` again. | `src/frontend/features/factory/useFactoryTasks.ts:204-210` |
| [`startTask`](#interface-startTask) | function | ×1 | ×1 | Start a task and wait for the core to accept it; rejects with its refusal. The list holds the task afterwards, if it… | `src/frontend/features/factory/useFactoryTasks.ts:175-178` |
| [`useFactoryLaunches`](#interface-useFactoryLaunches) | function | ×1 | ×1 | The launches of the repo at path `repo`, oldest first. | `src/frontend/features/factory/useFactoryTasks.ts:217-219` |
| [`useOlderTasks`](#interface-useOlderTasks) | function | ×1 | ×1 | The finished tasks of `repo` that `current` (its default list) lacks, read only while `isWanted`; `isLoading` until the… | `src/frontend/features/factory/useFactoryTasks.ts:57-66` |
| [`useTaskRepo`](#interface-useTaskRepo) | function | ×1 | ×1 | The repo of task `id` as the core's `tasks.get` answers it, or the core's refusal; both null while asked. | `src/frontend/features/factory/useFactoryTasks.ts:108-121` |

<a id="interface-useFactoryTasks"></a>

**`useFactoryTasks`** · `src/frontend/features/factory/useFactoryTasks.ts:40-54` · function · ×6 files · ×6 uses

```ts
export function useFactoryTasks(repo: string, { all = false }: { all?: boolean } = {}): { tasks: FactoryTask[]; waves: FactoryWave[]; error: string | null; isRead: boolean; refresh: () => Promise<void> }
```

Tasks of the repo at path `repo`, newest first (started here or from the CLI), and its waves.

- The unfinished and the recently finished tasks (the default window of `tasks.list`); with `all` its whole history
- Kept current by `useFactoryRead`, for every view of the repo together and only while one is visible
- Both lists stay empty until both were read (`isRead`), so no task of a wave shows outside it meanwhile
- A running task whose wave is not listed yet is left out until the wave list has it, or failed to be read
- `refresh` reads both again, for a change this page made itself
- A failed read keeps the last tasks and waves and sets `error`, the next successful one clears it

<a id="interface-useFactoryTask"></a>

**`useFactoryTask`** · `src/frontend/features/factory/useFactoryTasks.ts:77-95` · function · ×3 files · ×4 uses

```ts
export function useFactoryTask(id: string): FactoryTask | undefined
```

The task `id` as the last read list has it, undefined until a view read one.

- An older finished task is in no default list: once a list was read without it, the core's `tasks.get` answers it

<a id="interface-useTaskLastMessage"></a>

**`useTaskLastMessage`** · `src/frontend/features/factory/useFactoryTasks.ts:130-148` · function · ×3 files · ×3 uses

```ts
export function useTaskLastMessage(id: string, revision: string): { lastMessage: string | null; error: string }
```

What the coder of task `id` said last, as the core's `tasks.get` answers it; null until read or while it has said nothing.

- Read on mount and again whenever `revision` changes (the owner passes a value that moves with the task)
- `id` is fixed per mount: key the owner by task
- A failed read keeps the message and sets `error`, the next successful one clears it

<a id="interface-FactoryLaunch"></a>

**`FactoryLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:151-156` · interface · ×1 files · ×2 uses

```ts
export interface FactoryLaunch
```

A start the user sent whose task is not in the list yet: on its way, or refused with `error`.

<a id="interface-dismissLaunch"></a>

**`dismissLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:212-214` · function · ×1 files · ×1 uses

```ts
export function dismissLaunch(repo: string, id: string)
```

<a id="interface-launchTask"></a>

**`launchTask`** · `src/frontend/features/factory/useFactoryTasks.ts:196-201` · function · ×1 files · ×1 uses

```ts
export function launchTask(body: FactoryTaskStart): Promise<void>
```

Start a task without waiting for it: the start shows as a launch until the task is in its repo's list, or stays
with the core's refusal until it is retried or dismissed.

<a id="interface-retryLaunch"></a>

**`retryLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:204-210` · function · ×1 files · ×1 uses

```ts
export function retryLaunch(repo: string, id: string): Promise<void>
```

Send the refused launch `id` of `repo` again.

<a id="interface-startTask"></a>

**`startTask`** · `src/frontend/features/factory/useFactoryTasks.ts:175-178` · function · ×1 files · ×1 uses

```ts
export async function startTask(body: FactoryTaskStart): Promise<void>
```

Start a task and wait for the core to accept it; rejects with its refusal. The list holds the task afterwards, if it can be read.

<a id="interface-useFactoryLaunches"></a>

**`useFactoryLaunches`** · `src/frontend/features/factory/useFactoryTasks.ts:217-219` · function · ×1 files · ×1 uses

```ts
export function useFactoryLaunches(repo: string): FactoryLaunch[]
```

The launches of the repo at path `repo`, oldest first.

<a id="interface-useOlderTasks"></a>

**`useOlderTasks`** · `src/frontend/features/factory/useFactoryTasks.ts:57-66` · function · ×1 files · ×1 uses

```ts
export function useOlderTasks(repo: string, current: FactoryTask[], isWanted: boolean): { olderTasks: FactoryTask[]; isLoading: boolean; error: string | null; refresh: () => Promise<void> }
```

The finished tasks of `repo` that `current` (its default list) lacks, read only while `isWanted`; `isLoading` until the first answer.

<a id="interface-useTaskRepo"></a>

**`useTaskRepo`** · `src/frontend/features/factory/useFactoryTasks.ts:108-121` · function · ×1 files · ×1 uses

```ts
export function useTaskRepo(id: string): { repo: string | null; error: string | null }
```

The repo of task `id` as the core's `tasks.get` answers it, or the core's refusal; both null while asked.

- For an opener that cannot know the task's repo: a brainstorm's work list names a task of another repo than its own
