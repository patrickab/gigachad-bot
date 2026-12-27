# `src/frontend/features/factory/useFactoryTasks.ts`

Live lists of the factory's tasks and waves, the details of an opened one, and task starts still on their way

The board, the task screen, the agent window and the phone read tasks and waves from here, so they show the same answers. The lists hold rows, only the fields a list shows; the rest of a task or wave, its detail, is read when it is opened. Starts are kept here as launches, so a task appears the moment the user sends it, and a refusal stays visible until it is retried or dismissed.

Consumes:
- The shared factory reads of `tasks.list` with `rows` and of the part `waveRows` of `waves.list`, which pace and check the answers
- Factory commands `tasks.get`, `waves.get` and `tasks.start`
- The default `waves.list` leaves out only waves that ended over a day ago, and none of their tasks runs

Provides:
- A refresh of both lists that settles once reads begun after the request ended; a failed one leaves the older data
- An opened task: its row at once when a held list has it, and its detail (branch, session, last message) from one `tasks.get` per revision of the row
- An opened wave's detail from one `waves.get` per revision of its row
- A failed detail read is repeated after a delay while the view stays mounted
- No running task without its listed wave, unless the last wave read failed
- The older finished tasks the default list lacks, read only once a view wants them

Invariants:
- The caller of `useOpenedTask` keeps the repository's list read: the row comes from the held lists, and without one the detail is read once per mount and not kept current
- The launch of an accepted start is removed only after a new read of the task list ended, so its card does not blink out before the task's appears, unless that read failed

State:
- Launches live in the module, keyed by repository path, and outlive the screens; a page reload loses them

Facts:
- A row that arrives during or after the first detail read and shows the same revision causes no second read
- A failed detail read keeps the last detail beside the error; the timed retry exists because a finished row never moves and each try starts a factory process
- A first read that fails before the row is known is repeated at once when the row arrives
- The wave rows of an older factory lack `createdAt`: the whole waves are then read beside them and turned into rows
- Both lists stay empty until both were read; afterwards each updates on its own, and one can fail and keep its last value while the other moves on
- A task that is not running may name an unlisted wave for good: hiding every such task would drop finished work from the board
- An opened task is found also when it is a running one held back from the list
- A factory without `waves.list`, or one that does not know its `parts`, shows as a failed read, not as a repository without waves
- The default task list leaves out older finished tasks; reading with `all` costs the host a view of every task the repository ever had

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/features/factory/states.ts`](states.ts.md)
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
- [`src/frontend/features/factory/WaveTree.tsx`](WaveTree.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../mobile/factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](../mobile/factory/WaveScreen.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../mobile/new/NewSession.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFactoryTasks`](#interface-useFactoryTasks) | function | ×6 | ×6 | Tasks of the repo at path `repo`, newest first (started here or from the CLI), and its waves, as rows; null reads… | `src/frontend/features/factory/useFactoryTasks.ts:57-70` |
| [`useOpenedTask`](#interface-useOpenedTask) | function | ×3 | ×4 | The opened task `id`: `task` is its row in the last read list at once, `detail` the rest (branch, session, last… | `src/frontend/features/factory/useFactoryTasks.ts:167-171` |
| [`useOlderTasks`](#interface-useOlderTasks) | function | ×2 | ×2 | The finished tasks of `repo` that `current` (its default list) lacks, read only while `isWanted`; `isLoading` until the… | `src/frontend/features/factory/useFactoryTasks.ts:73-82` |
| [`useWaveDetail`](#interface-useWaveDetail) | function | ×2 | ×2 | What the row `wave` of the opened wave `id` lacks (reviews, gates, merge, goal, branch, tasks); the row is undefined… | `src/frontend/features/factory/useFactoryTasks.ts:174-176` |
| [`FactoryLaunch`](#interface-FactoryLaunch) | interface | ×1 | ×2 | A start the user sent whose task is not in the list yet: on its way, or refused with `error`. | `src/frontend/features/factory/useFactoryTasks.ts:179-184` |
| [`dismissLaunch`](#interface-dismissLaunch) | function | ×1 | ×1 |  | `src/frontend/features/factory/useFactoryTasks.ts:240-242` |
| [`launchTask`](#interface-launchTask) | function | ×1 | ×1 | Start a task without waiting for it: the start shows as a launch until the task is in its repo's list, or stays with… | `src/frontend/features/factory/useFactoryTasks.ts:224-229` |
| [`retryLaunch`](#interface-retryLaunch) | function | ×1 | ×1 | Send the refused launch `id` of `repo` again. | `src/frontend/features/factory/useFactoryTasks.ts:232-238` |
| [`startTask`](#interface-startTask) | function | ×1 | ×1 | Start a task and wait for the core to accept it; rejects with its refusal. The list holds the task afterwards, if it… | `src/frontend/features/factory/useFactoryTasks.ts:203-206` |
| [`useFactoryLaunches`](#interface-useFactoryLaunches) | function | ×1 | ×1 | The launches of the repo at path `repo`, oldest first. | `src/frontend/features/factory/useFactoryTasks.ts:245-247` |
| [`useOpenedDetail`](#interface-useOpenedDetail) | function | ×1 | ×1 | What a row lacks, of the task or wave `id` (null reads nothing): read on mount and again whenever the row's `revision`… | `src/frontend/features/factory/useFactoryTasks.ts:114-144` |
| [`RETRY_FAILED_DETAIL_MS`](#interface-RETRY_FAILED_DETAIL_MS) | constant | ×0 | ×0 | How long a failed detail read waits to be tried again; each try starts a factory process on the host. | `src/frontend/features/factory/useFactoryTasks.ts:95` |

<a id="interface-useFactoryTasks"></a>

**`useFactoryTasks`** · `src/frontend/features/factory/useFactoryTasks.ts:57-70` · function · ×6 files · ×6 uses

```ts
export function useFactoryTasks(repo: string | null): { tasks: FactoryTask[]; waves: FactoryBoardWave[]; error: string | null; isRead: boolean; refresh: () => Promise<void> }
```

Tasks of the repo at path `repo`, newest first (started here or from the CLI), and its waves, as rows; null reads nothing.

- The unfinished and the recently finished tasks (the default window of `tasks.list`), older ones through `useOlderTasks`
- Kept current by `useFactoryRead`, for every view of the repo together and only while one is visible
- Both lists stay empty until both were read (`isRead`), so no task of a wave shows outside it meanwhile
- A running task whose wave is not listed yet is left out until the wave list has it, or failed to be read
- `refresh` reads both again, for a change this page made itself
- A failed read keeps the last tasks and waves and sets `error`, the next successful one clears it

<a id="interface-useOpenedTask"></a>

**`useOpenedTask`** · `src/frontend/features/factory/useFactoryTasks.ts:167-171` · function · ×3 files · ×4 uses

```ts
export function useOpenedTask(id: string): { task: FactoryTask | undefined; detail: FactoryTaskDetail | undefined; error: string | null }
```

The opened task `id`: `task` is its row in the last read list at once, `detail` the rest (branch, session, last message)
once `tasks.get` answered; `error` is why that failed.

- The caller keeps the list read (`useFactoryTasks`). A task no list holds, e.g. an older finished one, is its detail

<a id="interface-useOlderTasks"></a>

**`useOlderTasks`** · `src/frontend/features/factory/useFactoryTasks.ts:73-82` · function · ×2 files · ×2 uses

```ts
export function useOlderTasks(repo: string, current: FactoryTask[], isWanted: boolean): { olderTasks: FactoryTask[]; isLoading: boolean; error: string | null; refresh: () => Promise<void> }
```

The finished tasks of `repo` that `current` (its default list) lacks, read only while `isWanted`; `isLoading` until the first answer.

<a id="interface-useWaveDetail"></a>

**`useWaveDetail`** · `src/frontend/features/factory/useFactoryTasks.ts:174-176` · function · ×2 files · ×2 uses

```ts
export function useWaveDetail(id: string, wave: FactoryBoardWave | undefined): { detail: FactoryWaveDetail | undefined; error: string | null }
```

What the row `wave` of the opened wave `id` lacks (reviews, gates, merge, goal, branch, tasks); the row is undefined until listed.

<a id="interface-FactoryLaunch"></a>

**`FactoryLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:179-184` · interface · ×1 files · ×2 uses

```ts
export interface FactoryLaunch
```

A start the user sent whose task is not in the list yet: on its way, or refused with `error`.

<a id="interface-dismissLaunch"></a>

**`dismissLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:240-242` · function · ×1 files · ×1 uses

```ts
export function dismissLaunch(repo: string, id: string)
```

<a id="interface-launchTask"></a>

**`launchTask`** · `src/frontend/features/factory/useFactoryTasks.ts:224-229` · function · ×1 files · ×1 uses

```ts
export function launchTask(body: FactoryTaskStart): Promise<void>
```

Start a task without waiting for it: the start shows as a launch until the task is in its repo's list, or stays
with the core's refusal until it is retried or dismissed.

<a id="interface-retryLaunch"></a>

**`retryLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:232-238` · function · ×1 files · ×1 uses

```ts
export function retryLaunch(repo: string, id: string): Promise<void>
```

Send the refused launch `id` of `repo` again.

<a id="interface-startTask"></a>

**`startTask`** · `src/frontend/features/factory/useFactoryTasks.ts:203-206` · function · ×1 files · ×1 uses

```ts
export async function startTask(body: FactoryTaskStart): Promise<void>
```

Start a task and wait for the core to accept it; rejects with its refusal. The list holds the task afterwards, if it can be read.

<a id="interface-useFactoryLaunches"></a>

**`useFactoryLaunches`** · `src/frontend/features/factory/useFactoryTasks.ts:245-247` · function · ×1 files · ×1 uses

```ts
export function useFactoryLaunches(repo: string): FactoryLaunch[]
```

The launches of the repo at path `repo`, oldest first.

<a id="interface-useOpenedDetail"></a>

**`useOpenedDetail`** · `src/frontend/features/factory/useFactoryTasks.ts:114-144` · function · ×1 files · ×1 uses

```ts
export function useOpenedDetail<T>(id: string | null, revision: string | null, source: DetailSource<T>): { detail: T | undefined; error: string | null }
```

What a row lacks, of the task or wave `id` (null reads nothing): read on mount and again whenever the row's `revision` moved.

- One read per revision: a row that arrives during or after the first read (`revision` null until then) and shows what that
  read answered causes none
- A failed read keeps the last `detail` and sets `error`, the next good one clears it
- A failed read is tried again after `RETRY_FAILED_DETAIL_MS` while mounted

<a id="interface-RETRY_FAILED_DETAIL_MS"></a>

**`RETRY_FAILED_DETAIL_MS`** · `src/frontend/features/factory/useFactoryTasks.ts:95` · constant · ×0 files · ×0 uses

```ts
export const RETRY_FAILED_DETAIL_MS
```

How long a failed detail read waits to be tried again; each try starts a factory process on the host.
