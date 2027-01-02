# `src/frontend/features/factory/useFactoryTasks.ts`

Live lists of the factory's tasks and waves, the details of an opened one, and task starts still on their way

The board, the task screen, the agent window and the phone read tasks and waves from here, so they show the same answers. The lists hold rows, only the fields a list shows; the rest of a task or wave, its detail, is read when it is opened. Starts are kept here as launches, so a task appears the moment the user sends it, and a refusal stays visible until it is retried or dismissed.

Consumes:
- The shared factory reads of `tasks.list` with `rows` and of the part `waveRows` of `waves.list`, which pace and check the answers
- Factory commands `tasks.get` and `waves.get` through the checking factory read, so a rejected shape is a failed detail read
- Factory command `tasks.start`
- The default `waves.list` leaves out only waves that ended over a day ago, and none of their tasks runs

Provides:
- A refresh of both lists that settles once reads begun after the request ended; a failed one leaves the older data
- An opened task: its row at once when a held list has it, and its detail (branch, session, last message) from one `tasks.get` per revision of the row
- An opened wave's detail from one `waves.get` per revision of its row
- A failed detail read is repeated after a delay while the view stays mounted
- No running task without its listed wave, unless the last wave read failed
- The older finished tasks the default list lacks, read only once a view wants them
- A launch's `onAccepted` callback runs once the factory accepted its start, also after a retry; a refused start does not run it

Invariants:
- The caller of `useOpenedTask` keeps the repository's list read: the row comes from the held lists, and without one the detail is read once per mount and not kept current
- The launch of an accepted start is removed only after a new read of the task list ended, so its card does not blink out before the task's appears, unless that read failed

State:
- Launches live in the module, keyed by repository path, and outlive the screens; a page reload loses them

Facts:
- A row that arrives during or after the first detail read and shows the same revision causes no second read
- A failed detail read keeps the last detail beside the error; the timed retry exists because a finished row never moves and each try starts a factory process
- A first read that fails before the row is known is repeated at once when the row arrives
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
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentPage.tsx`](AgentPage.tsx.md)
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
| [`useFactoryTasks`](#interface-useFactoryTasks) | function | ×6 | ×6 | The unfinished and recently finished tasks of the repo at path `repo`, newest first, and its waves; null reads nothing. | `src/frontend/features/factory/useFactoryTasks.ts:32-46` |
| [`useOpenedTask`](#interface-useOpenedTask) | function | ×3 | ×4 | The opened task `id`: `task` is its row in a list already read, at once, `detail` the whole task once read. A task no… | `src/frontend/features/factory/useFactoryTasks.ts:136-140` |
| [`useOlderTasks`](#interface-useOlderTasks) | function | ×2 | ×2 | The finished tasks of `repo` that `current` lacks, read only while `isWanted`: the factory then looks at every task… | `src/frontend/features/factory/useFactoryTasks.ts:49-58` |
| [`useWaveDetail`](#interface-useWaveDetail) | function | ×2 | ×2 | The whole wave `id`; `wave` is its row, undefined until listed. | `src/frontend/features/factory/useFactoryTasks.ts:143-145` |
| [`FactoryLaunch`](#interface-FactoryLaunch) | interface | ×1 | ×2 | A start the user sent whose task is not in the list yet: on its way, or refused with `error`. | `src/frontend/features/factory/useFactoryTasks.ts:148-154` |
| [`dismissLaunch`](#interface-dismissLaunch) | function | ×1 | ×1 |  | `src/frontend/features/factory/useFactoryTasks.ts:205-207` |
| [`launchTask`](#interface-launchTask) | function | ×1 | ×1 | Starts a task that shows as a launch until it is in its repo's list; a refused one stays until it is retried or… | `src/frontend/features/factory/useFactoryTasks.ts:190-195` |
| [`retryLaunch`](#interface-retryLaunch) | function | ×1 | ×1 |  | `src/frontend/features/factory/useFactoryTasks.ts:197-203` |
| [`startTask`](#interface-startTask) | function | ×1 | ×1 | Resolves once the factory accepted the task and its repo's list was read again; rejects with the refusal. | `src/frontend/features/factory/useFactoryTasks.ts:167-170` |
| [`useFactoryLaunches`](#interface-useFactoryLaunches) | function | ×1 | ×1 | Oldest first. | `src/frontend/features/factory/useFactoryTasks.ts:210-212` |
| [`useOpenedDetail`](#interface-useOpenedDetail) | function | ×1 | ×1 | What a list's row lacks of the task or wave `id` (null reads nothing), read again whenever the row's `revision` differs… | `src/frontend/features/factory/useFactoryTasks.ts:85-115` |
| [`RETRY_FAILED_DETAIL_MS`](#interface-RETRY_FAILED_DETAIL_MS) | constant | ×0 | ×0 | Each try starts a factory process on the host. | `src/frontend/features/factory/useFactoryTasks.ts:70` |

<a id="interface-useFactoryTasks"></a>

**`useFactoryTasks`** · `src/frontend/features/factory/useFactoryTasks.ts:32-46` · function · ×6 files · ×6 uses

```ts
export function useFactoryTasks(repo: string | null): { tasks: FactoryTask[]; waves: FactoryWaveRow[]; error: string | null; isRead: boolean; refresh: () => Promise<void> }
```

The unfinished and recently finished tasks of the repo at path `repo`, newest first, and its waves; null reads nothing.

- Both lists stay empty until both were read, and a running task is left out while the wave it names is not listed yet
- Kept current while a view of the repo is visible; `refresh` reads again after a change this page made
- A failed read keeps the last tasks and waves

<a id="interface-useOpenedTask"></a>

**`useOpenedTask`** · `src/frontend/features/factory/useFactoryTasks.ts:136-140` · function · ×3 files · ×4 uses

```ts
export function useOpenedTask(id: string): { task: FactoryTask | undefined; detail: FactoryTaskDetail | undefined; error: string | null }
```

The opened task `id`: `task` is its row in a list already read, at once, `detail` the whole task once read. A task no list
holds is its detail. `task` stays current only while the caller keeps its list read (`useFactoryTasks`).

<a id="interface-useOlderTasks"></a>

**`useOlderTasks`** · `src/frontend/features/factory/useFactoryTasks.ts:49-58` · function · ×2 files · ×2 uses

```ts
export function useOlderTasks(repo: string, current: FactoryTask[], isWanted: boolean): { olderTasks: FactoryTask[]; isLoading: boolean; error: string | null; refresh: () => Promise<void> }
```

The finished tasks of `repo` that `current` lacks, read only while `isWanted`: the factory then looks at every task there ever was.

<a id="interface-useWaveDetail"></a>

**`useWaveDetail`** · `src/frontend/features/factory/useFactoryTasks.ts:143-145` · function · ×2 files · ×2 uses

```ts
export function useWaveDetail(id: string, wave: FactoryWaveRow | undefined): { detail: FactoryWaveDetail | undefined; error: string | null }
```

The whole wave `id`; `wave` is its row, undefined until listed.

<a id="interface-FactoryLaunch"></a>

**`FactoryLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:148-154` · interface · ×1 files · ×2 uses

```ts
export interface FactoryLaunch
```

A start the user sent whose task is not in the list yet: on its way, or refused with `error`.

<a id="interface-dismissLaunch"></a>

**`dismissLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:205-207` · function · ×1 files · ×1 uses

```ts
export function dismissLaunch(repo: string, id: string)
```

<a id="interface-launchTask"></a>

**`launchTask`** · `src/frontend/features/factory/useFactoryTasks.ts:190-195` · function · ×1 files · ×1 uses

```ts
export function launchTask(body: FactoryTaskStart, onAccepted?: () => void): Promise<void>
```

Starts a task that shows as a launch until it is in its repo's list; a refused one stays until it is retried or dismissed.
`onAccepted` runs once the factory accepted it, also on a retry.

<a id="interface-retryLaunch"></a>

**`retryLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:197-203` · function · ×1 files · ×1 uses

```ts
export function retryLaunch(repo: string, id: string): Promise<void>
```

<a id="interface-startTask"></a>

**`startTask`** · `src/frontend/features/factory/useFactoryTasks.ts:167-170` · function · ×1 files · ×1 uses

```ts
export async function startTask(body: FactoryTaskStart): Promise<void>
```

Resolves once the factory accepted the task and its repo's list was read again; rejects with the refusal.

<a id="interface-useFactoryLaunches"></a>

**`useFactoryLaunches`** · `src/frontend/features/factory/useFactoryTasks.ts:210-212` · function · ×1 files · ×1 uses

```ts
export function useFactoryLaunches(repo: string): FactoryLaunch[]
```

Oldest first.

<a id="interface-useOpenedDetail"></a>

**`useOpenedDetail`** · `src/frontend/features/factory/useFactoryTasks.ts:85-115` · function · ×1 files · ×1 uses

```ts
export function useOpenedDetail<T>(id: string | null, revision: string | null, source: DetailSource<T>): { detail: T | undefined; error: string | null }
```

What a list's row lacks of the task or wave `id` (null reads nothing), read again whenever the row's `revision` differs from
the one last read; null while no row is known. A failed read keeps the last `detail` and is repeated.

<a id="interface-RETRY_FAILED_DETAIL_MS"></a>

**`RETRY_FAILED_DETAIL_MS`** · `src/frontend/features/factory/useFactoryTasks.ts:70` · constant · ×0 files · ×0 uses

```ts
export const RETRY_FAILED_DETAIL_MS
```

Each try starts a factory process on the host.
