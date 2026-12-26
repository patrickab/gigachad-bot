# `packages/agent-factory/src/wave/wave-wait.ts`

Lets a supervisor wait until chosen tasks, waves, gate proofs or workspaces are finished or need attention.

It is the supervisor's signal that background work ended: tasks.wait calls it with a set of ids, one wave or a tag, and it looks twice a second until everything rests, something needs attention or the time is up.

Consumes:
- The rest and attention rules of the task, wave and gate proof views
- A reader of workspace views handed in by the caller, because this area may not import the workspace area

Provides:
- The current views of everything watched, the ids needing attention, and whether the wait timed out
- A wait on a tag also covers tasks and waves that appear under it later

Invariants:
- Ids are resolved once at the start, so a prefix that turns ambiguous later does not end the wait
- A watched wave's task counts only once the wave names it as started: a fast coder may rest before the wave's view shows its id

Facts:
- A wait on a tag reads a wave of another tag only once, which relies on a wave's tag never changing
- A wait on a tag keeps reading the recent waves, so one declared and ended between two polls is still answered
- A cancelled task of a watched wave needs no attention, since the wave goes on without it
- A queued wave that can still start keeps the wait going, unless it counts as interrupted because no runner is left to poke it
- A workspace only holds the wait while it is landing or reviewing; it never counts as needing attention
- An id no task has is tried as a gate proof's before it is reported as not found
- An aborted wait throws, while a timeout answers normally

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WatchedWorkspaces`](#interface-WatchedWorkspaces) | type | ×1 | ×1 | The workspaces (exact ids) a `tasks.wait` watches, and the reader of their current view. | `packages/agent-factory/src/wave/wave-wait.ts:28` |
| [`isWorkspaceRunning`](#interface-isWorkspaceRunning) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-wait.ts:36` |
| [`waitForTasks`](#interface-waitForTasks) | function | ×1 | ×1 | Polls the watched tasks and waves until all rest, one needs attention, the deadline passes or nothing is watched. A… | `packages/agent-factory/src/wave/wave-wait.ts:42-74` |
| [`watchedIds`](#interface-watchedIds) | function | ×1 | ×1 | The tasks and gate proofs `ids` name (an id no task has may be a proof's). | `packages/agent-factory/src/wave/wave-wait.ts:77-89` |
| [`watchedNothing`](#interface-watchedNothing) | constant | ×1 | ×1 | What a wait of workspaces alone watches. | `packages/agent-factory/src/wave/wave-wait.ts:34` |
| [`watchedTag`](#interface-watchedTag) | function | ×1 | ×1 | The tasks and waves under `tag`. | `packages/agent-factory/src/wave/wave-wait.ts:102-114` |
| [`watchedWave`](#interface-watchedWave) | function | ×1 | ×1 | The wave `waveId` and its started tasks. | `packages/agent-factory/src/wave/wave-wait.ts:92-99` |
| [`WaitAnswer`](#interface-WaitAnswer) | type | ×0 | ×0 | `proofs` and `workspaces` only when the wait watches them: the answer of every other wait is as before. | `packages/agent-factory/src/wave/wave-wait.ts:31` |

<a id="interface-WatchedWorkspaces"></a>

**`WatchedWorkspaces`** · `packages/agent-factory/src/wave/wave-wait.ts:28` · type · ×1 files · ×1 uses

```ts
export type WatchedWorkspaces
```

The workspaces (exact ids) a `tasks.wait` watches, and the reader of their current view.

<a id="interface-isWorkspaceRunning"></a>

**`isWorkspaceRunning`** · `packages/agent-factory/src/wave/wave-wait.ts:36` · constant · ×1 files · ×1 uses

```ts
export const isWorkspaceRunning
```

<a id="interface-waitForTasks"></a>

**`waitForTasks`** · `packages/agent-factory/src/wave/wave-wait.ts:42-74` · function · ×1 files · ×1 uses

```ts
export async function waitForTasks(watched: Watched, timeoutMs: number, signal: AbortSignal | undefined, workspaces?: WatchedWorkspaces): Promise<WaitAnswer>
```

Polls the watched tasks and waves until all rest, one needs attention, the deadline passes or nothing is watched.
A cancelled task of a watched wave needs no attention: it left the wave, which goes on without it.

<a id="interface-watchedIds"></a>

**`watchedIds`** · `packages/agent-factory/src/wave/wave-wait.ts:77-89` · function · ×1 files · ×1 uses

```ts
export async function watchedIds(ids: readonly string[]): Promise<Watched>
```

The tasks and gate proofs `ids` name (an id no task has may be a proof's).

<a id="interface-watchedNothing"></a>

**`watchedNothing`** · `packages/agent-factory/src/wave/wave-wait.ts:34` · constant · ×1 files · ×1 uses

```ts
export const watchedNothing: Watched
```

What a wait of workspaces alone watches.

<a id="interface-watchedTag"></a>

**`watchedTag`** · `packages/agent-factory/src/wave/wave-wait.ts:102-114` · function · ×1 files · ×1 uses

```ts
export function watchedTag(tag: string): Watched
```

The tasks and waves under `tag`.

<a id="interface-watchedWave"></a>

**`watchedWave`** · `packages/agent-factory/src/wave/wave-wait.ts:92-99` · function · ×1 files · ×1 uses

```ts
export function watchedWave(waveId: string): Watched
```

The wave `waveId` and its started tasks.

<a id="interface-WaitAnswer"></a>

**`WaitAnswer`** · `packages/agent-factory/src/wave/wave-wait.ts:31` · type · ×0 files · ×0 uses

```ts
export type WaitAnswer
```

`proofs` and `workspaces` only when the wait watches them: the answer of every other wait is as before.
