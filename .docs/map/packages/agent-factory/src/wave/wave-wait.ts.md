# `packages/agent-factory/src/wave/wave-wait.ts`

Lets a supervisor wait until chosen tasks, waves, gate proofs or workspaces are finished or need attention.

It is the supervisor's signal that background work ended: tasks.wait calls it with a set of ids, one wave or a tag. It reads everything watched once, then again only after a file of a watched subject changed, until everything rests, something needs attention or the time is up.

Consumes:
- The rest and attention rules of the task, wave and gate proof views
- The files in the factory home's folders of tasks, waves and proofs whose change tells of news: record, change marker and runner lock, named by the subject's id
- A reader of workspace views and the folder of their records, handed in by the caller, because this area may not import the workspace area

Provides:
- The current views of everything watched, the ids needing attention, and whether the wait timed out
- A wait on a tag also covers tasks and waves that appear under it later
- A wait whose subjects do not change reads only at its start, every 30 s and at its deadline

Invariants:
- Ids are resolved once at the start, so a prefix that turns ambiguous later does not end the wait
- A watched wave's task counts only once the wave names it as started: a fast coder may rest before the wave's view shows its id
- The folders are watched before the first read, and changes heard during a read start another one, so none is lost
- Only names of a subject's id with a known suffix count: a read may create other files or folders there, which must not start the next read

State:
- In memory for one wait: the ids heard since the last read began, and for a tag the ids found not to belong to it

Facts:
- A killed runner changes no file: only the 30 s fallback finds it
- A gate proof's runner lock is `<id>.runner.lock`, unlike the `<id>.lock` of tasks and waves
- The 200 ms between a heard change and its read also cover a wave runner that releases its lock and takes it again at once for a late poke
- A wait on a tag starts no read for a change of a task or wave that existed at an earlier read without belonging to it; one that joins the tag's recent waves again is found by the fallback
- A folder that cannot be watched is logged and left to the fallback
- A wait on a tag reads a wave of another tag only once, which relies on a wave's tag never changing
- A cancelled task of a watched wave needs no attention, since the wave goes on without it
- A queued wave that can still start keeps the wait going, unless it counts as interrupted because no runner is left to poke it
- A workspace only holds the wait while it is landing or reviewing; it never counts as needing attention
- An id no task has is tried as a gate proof's before it is reported as not found
- An aborted wait throws at once, also during a read, while a timeout answers normally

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
| [`WatchedWorkspaces`](#interface-WatchedWorkspaces) | type | ×1 | ×1 | The workspaces (exact ids) a `tasks.wait` watches, the reader of their current view and the folder of their records… | `packages/agent-factory/src/wave/wave-wait.ts:57` |
| [`isWorkspaceRunning`](#interface-isWorkspaceRunning) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-wait.ts:65` |
| [`waitForTasks`](#interface-waitForTasks) | function | ×1 | ×1 | Waits until all watched tasks and waves rest, one needs attention, the deadline passes or nothing is watched.… | `packages/agent-factory/src/wave/wave-wait.ts:71-93` |
| [`watchedIds`](#interface-watchedIds) | function | ×1 | ×1 | The tasks and gate proofs `ids` name (an id no task has may be a proof's). | `packages/agent-factory/src/wave/wave-wait.ts:207-219` |
| [`watchedNothing`](#interface-watchedNothing) | constant | ×1 | ×1 | What a wait of workspaces alone watches. | `packages/agent-factory/src/wave/wave-wait.ts:63` |
| [`watchedTag`](#interface-watchedTag) | function | ×1 | ×1 | The tasks and waves under `tag`. | `packages/agent-factory/src/wave/wave-wait.ts:233-246` |
| [`watchedWave`](#interface-watchedWave) | function | ×1 | ×1 | The wave `waveId` and its started tasks. | `packages/agent-factory/src/wave/wave-wait.ts:222-230` |
| [`WaitAnswer`](#interface-WaitAnswer) | type | ×0 | ×0 | `proofs` and `workspaces` only when the wait watches them: the answer of every other wait is as before. | `packages/agent-factory/src/wave/wave-wait.ts:60` |

<a id="interface-WatchedWorkspaces"></a>

**`WatchedWorkspaces`** · `packages/agent-factory/src/wave/wave-wait.ts:57` · type · ×1 files · ×1 uses

```ts
export type WatchedWorkspaces
```

The workspaces (exact ids) a `tasks.wait` watches, the reader of their current view and the folder of their records `<id>.json`.

<a id="interface-isWorkspaceRunning"></a>

**`isWorkspaceRunning`** · `packages/agent-factory/src/wave/wave-wait.ts:65` · constant · ×1 files · ×1 uses

```ts
export const isWorkspaceRunning
```

<a id="interface-waitForTasks"></a>

**`waitForTasks`** · `packages/agent-factory/src/wave/wave-wait.ts:71-93` · function · ×1 files · ×1 uses

```ts
export async function waitForTasks(watched: Watched, timeoutMs: number, signal: AbortSignal | undefined, workspaces?: WatchedWorkspaces, fallbackMs = FALLBACK_MS): Promise<WaitAnswer>
```

Waits until all watched tasks and waves rest, one needs attention, the deadline passes or nothing is watched.
`fallbackMs`: only tests set it.

<a id="interface-watchedIds"></a>

**`watchedIds`** · `packages/agent-factory/src/wave/wave-wait.ts:207-219` · function · ×1 files · ×1 uses

```ts
export async function watchedIds(ids: readonly string[]): Promise<Watched>
```

The tasks and gate proofs `ids` name (an id no task has may be a proof's).

<a id="interface-watchedNothing"></a>

**`watchedNothing`** · `packages/agent-factory/src/wave/wave-wait.ts:63` · constant · ×1 files · ×1 uses

```ts
export const watchedNothing: Watched
```

What a wait of workspaces alone watches.

<a id="interface-watchedTag"></a>

**`watchedTag`** · `packages/agent-factory/src/wave/wave-wait.ts:233-246` · function · ×1 files · ×1 uses

```ts
export function watchedTag(tag: string): Watched
```

The tasks and waves under `tag`.

<a id="interface-watchedWave"></a>

**`watchedWave`** · `packages/agent-factory/src/wave/wave-wait.ts:222-230` · function · ×1 files · ×1 uses

```ts
export function watchedWave(waveId: string): Watched
```

The wave `waveId` and its started tasks.

<a id="interface-WaitAnswer"></a>

**`WaitAnswer`** · `packages/agent-factory/src/wave/wave-wait.ts:60` · type · ×0 files · ×0 uses

```ts
export type WaitAnswer
```

`proofs` and `workspaces` only when the wait watches them: the answer of every other wait is as before.
