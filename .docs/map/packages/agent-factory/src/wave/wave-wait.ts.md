# `packages/agent-factory/src/wave/wave-wait.ts`

`tasks.wait`, the supervisor's completion signal: `waitForTasks` polls the watched tasks, waves and gate proofs until…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](gates-prove.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WatchedWorkspaces`](#interface-WatchedWorkspaces) | type | ×1 | ×1 | The workspaces (exact ids) a `tasks.wait` watches, and the reader of their current view. | `packages/agent-factory/src/wave/wave-wait.ts:27` |
| [`waitForTasks`](#interface-waitForTasks) | function | ×1 | ×1 | Polls the watched tasks and waves until all rest, one needs attention, the deadline passes or nothing is watched. A… | `packages/agent-factory/src/wave/wave-wait.ts:41-74` |
| [`watchedIds`](#interface-watchedIds) | function | ×1 | ×1 | The tasks and gate proofs `ids` name (an id no task has may be a proof's). | `packages/agent-factory/src/wave/wave-wait.ts:77-89` |
| [`watchedNothing`](#interface-watchedNothing) | constant | ×1 | ×1 | What a wait of workspaces alone watches. | `packages/agent-factory/src/wave/wave-wait.ts:33` |
| [`watchedTag`](#interface-watchedTag) | function | ×1 | ×1 | The tasks and waves under `tag`. | `packages/agent-factory/src/wave/wave-wait.ts:97-99` |
| [`watchedWave`](#interface-watchedWave) | function | ×1 | ×1 | The wave `waveId` and its tasks. | `packages/agent-factory/src/wave/wave-wait.ts:92-94` |
| [`WaitAnswer`](#interface-WaitAnswer) | type | ×0 | ×0 | `proofs` and `workspaces` only when the wait watches them: the answer of every other wait is as before. | `packages/agent-factory/src/wave/wave-wait.ts:30` |

<a id="interface-WatchedWorkspaces"></a>

**`WatchedWorkspaces`** · `packages/agent-factory/src/wave/wave-wait.ts:27` · type · ×1 files · ×1 uses

```ts
export type WatchedWorkspaces
```

The workspaces (exact ids) a `tasks.wait` watches, and the reader of their current view.

<a id="interface-waitForTasks"></a>

**`waitForTasks`** · `packages/agent-factory/src/wave/wave-wait.ts:41-74` · function · ×1 files · ×1 uses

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

**`watchedNothing`** · `packages/agent-factory/src/wave/wave-wait.ts:33` · constant · ×1 files · ×1 uses

```ts
export const watchedNothing: Watched
```

What a wait of workspaces alone watches.

<a id="interface-watchedTag"></a>

**`watchedTag`** · `packages/agent-factory/src/wave/wave-wait.ts:97-99` · function · ×1 files · ×1 uses

```ts
export function watchedTag(tag: string): Watched
```

The tasks and waves under `tag`.

<a id="interface-watchedWave"></a>

**`watchedWave`** · `packages/agent-factory/src/wave/wave-wait.ts:92-94` · function · ×1 files · ×1 uses

```ts
export function watchedWave(waveId: string): Watched
```

The wave `waveId` and its tasks.

<a id="interface-WaitAnswer"></a>

**`WaitAnswer`** · `packages/agent-factory/src/wave/wave-wait.ts:30` · type · ×0 files · ×0 uses

```ts
export type WaitAnswer
```

`proofs` and `workspaces` only when the wait watches them: the answer of every other wait is as before.
