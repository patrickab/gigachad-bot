# `src/frontend/features/factory/useFactoryTasks.ts`

Live shared lists of the factory's tasks and waves per repository, and of task starts still on their way

The single source the board, the task screen and the agent window read tasks from, so they always show the same. The backend's change notices trigger the reads instead of polling. Starts are kept here as launches, so a task appears the moment the user sends it, and a refusal stays visible until it is retried or dismissed.

Consumes:
- Factory commands `tasks.list`, `waves.list`, `tasks.get` and `tasks.start`
- The backend's factory change notices, observed only while a mounted screen watches a repository
- The shared answer parser, which checks the whole `waves.list` answer though only the waves are used

Provides:
- A refresh that never settles on data older than the request: an ask during a read waits for one more read
- The repository of a task whose opener does not know it

Invariants:
- Looking up a task by id finds it only after some screen has read its repository's list
- A launch is removed only after the list was read again, so its card does not blink out before the task's appears

State:
- Lists and launches live in the module, keyed by repository path, and outlive the screens that use them; a page reload loses them

Facts:
- Every read starts two factory processes on the host, and a change notice names neither repository nor task: a change anywhere in the factory reads every watched repository
- A mounted screen counts as watching also while its tab is in the background or the page is hidden
- An answer equal to the last one still replaces the lists, so every subscriber renders again
- Tasks and waves are read together: when either fails, both keep their last values and the error is set
- The doc comment says a factory without `waves.list` has no waves, but the code reports that as a failed read

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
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
| [`useFactoryTasks`](#interface-useFactoryTasks) | function | ×3 | ×3 | Tasks of the repo at path `repo`, newest first, every task the core holds for it (started here or from the CLI), and… | `src/frontend/features/factory/useFactoryTasks.ts:105-116` |
| [`useFactoryTask`](#interface-useFactoryTask) | function | ×2 | ×3 | The task `id` as the last read of its repo's list has it, undefined until a `useFactoryTasks` read it. | `src/frontend/features/factory/useFactoryTasks.ts:127-129` |
| [`FactoryLaunch`](#interface-FactoryLaunch) | interface | ×1 | ×2 | A start the user sent whose task is not in the list yet: on its way, or refused with `error`. | `src/frontend/features/factory/useFactoryTasks.ts:158-163` |
| [`dismissLaunch`](#interface-dismissLaunch) | function | ×1 | ×1 |  | `src/frontend/features/factory/useFactoryTasks.ts:208-210` |
| [`launchTask`](#interface-launchTask) | function | ×1 | ×1 | Start a task without waiting for it: the start shows as a launch until the task is in its repo's list, or stays with… | `src/frontend/features/factory/useFactoryTasks.ts:192-197` |
| [`retryLaunch`](#interface-retryLaunch) | function | ×1 | ×1 | Send the refused launch `id` of `repo` again. | `src/frontend/features/factory/useFactoryTasks.ts:200-206` |
| [`useFactoryLaunches`](#interface-useFactoryLaunches) | function | ×1 | ×1 | The launches of the repo at path `repo`, oldest first. | `src/frontend/features/factory/useFactoryTasks.ts:213-215` |
| [`useTaskRepo`](#interface-useTaskRepo) | function | ×1 | ×1 | The repo of task `id` as the core's `tasks.get` answers it, or the core's refusal; both null while asked. | `src/frontend/features/factory/useFactoryTasks.ts:142-155` |

<a id="interface-useFactoryTasks"></a>

**`useFactoryTasks`** · `src/frontend/features/factory/useFactoryTasks.ts:105-116` · function · ×3 files · ×3 uses

```ts
export function useFactoryTasks(repo: string): { tasks: FactoryTask[]; waves: FactoryWave[]; error: string | null; refresh: () => Promise<void> }
```

Tasks of the repo at path `repo`, newest first, every task the core holds for it (started here or from the CLI), and
its waves. A factory without waves (`waves.list` unknown) has none.

- Read on mount, and again on a factory change notice (a task's record, lock or session file changed) and on a
  reopened notice socket. No polling
- `refresh` reads again, for a change this page made itself
- A failed read, or a `waves.list` answer the parser rejects, keeps the last tasks and waves and sets `error`, the next successful one clears it

<a id="interface-useFactoryTask"></a>

**`useFactoryTask`** · `src/frontend/features/factory/useFactoryTasks.ts:127-129` · function · ×2 files · ×3 uses

```ts
export function useFactoryTask(id: string): FactoryTask | undefined
```

The task `id` as the last read of its repo's list has it, undefined until a `useFactoryTasks` read it.

<a id="interface-FactoryLaunch"></a>

**`FactoryLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:158-163` · interface · ×1 files · ×2 uses

```ts
export interface FactoryLaunch
```

A start the user sent whose task is not in the list yet: on its way, or refused with `error`.

<a id="interface-dismissLaunch"></a>

**`dismissLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:208-210` · function · ×1 files · ×1 uses

```ts
export function dismissLaunch(repo: string, id: string)
```

<a id="interface-launchTask"></a>

**`launchTask`** · `src/frontend/features/factory/useFactoryTasks.ts:192-197` · function · ×1 files · ×1 uses

```ts
export function launchTask(body: FactoryTaskStart): Promise<void>
```

Start a task without waiting for it: the start shows as a launch until the task is in its repo's list, or stays
with the core's refusal until it is retried or dismissed.

<a id="interface-retryLaunch"></a>

**`retryLaunch`** · `src/frontend/features/factory/useFactoryTasks.ts:200-206` · function · ×1 files · ×1 uses

```ts
export function retryLaunch(repo: string, id: string): Promise<void>
```

Send the refused launch `id` of `repo` again.

<a id="interface-useFactoryLaunches"></a>

**`useFactoryLaunches`** · `src/frontend/features/factory/useFactoryTasks.ts:213-215` · function · ×1 files · ×1 uses

```ts
export function useFactoryLaunches(repo: string): FactoryLaunch[]
```

The launches of the repo at path `repo`, oldest first.

<a id="interface-useTaskRepo"></a>

**`useTaskRepo`** · `src/frontend/features/factory/useFactoryTasks.ts:142-155` · function · ×1 files · ×1 uses

```ts
export function useTaskRepo(id: string): { repo: string | null; error: string | null }
```

The repo of task `id` as the core's `tasks.get` answers it, or the core's refusal; both null while asked.

- For an opener that cannot know the task's repo: a brainstorm's work list names a task of another repo than its own
