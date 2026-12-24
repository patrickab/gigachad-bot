# `packages/agent-factory/src/wave/wave-update.ts`

A declared wave adjusted: `updateTask` (`tasks.update`) and `updateWave` (`waves.update`), a coder's handover…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/models.ts`](../base/models.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handOver`](#interface-handOver) | function | ×2 | ×2 | A coder's handover (`factory_note`) from its task `fromTaskId` to the task `key` of the same wave: appended to its… | `packages/agent-factory/src/wave/wave-update.ts:256-281` |
| [`updateWave`](#interface-updateWave) | function | ×2 | ×2 | `waves.update`: title, request, goal and `after` checked and appended under the log lock as one `update` event. | `packages/agent-factory/src/wave/wave-update.ts:194-237` |
| [`launchSpec`](#interface-launchSpec) | function | ×1 | ×1 | The runner is about to launch the pending task `key`: records a `launch` event and resolves with its spec as folded… | `packages/agent-factory/src/wave/wave-update.ts:34-45` |
| [`updateTask`](#interface-updateTask) | function | ×1 | ×1 | `tasks.update`: a pending task's change appended as one `update` event, a started task's body sent to its coder and… | `packages/agent-factory/src/wave/wave-update.ts:72-133` |
| [`TaskUpdate`](#interface-TaskUpdate) | type | ×0 | ×0 | A task's change: the task by `id` or by `wave` and `key`, the fields that replace its own whole. | `packages/agent-factory/src/wave/wave-update.ts:60` |
| [`TaskUpdated`](#interface-TaskUpdated) | interface | ×0 | ×0 | What `tasks.update` answers: `told` when a coder was sent the change, `request` the task's markdown after a body change. | `packages/agent-factory/src/wave/wave-update.ts:63-69` |
| [`WaveUpdate`](#interface-WaveUpdate) | interface | ×0 | ×0 | A wave's change: `after` names waves by tag or id, `specifications` replaces the ids it serves. | `packages/agent-factory/src/wave/wave-update.ts:184-191` |

<a id="interface-handOver"></a>

**`handOver`** · `packages/agent-factory/src/wave/wave-update.ts:256-281` · function · ×2 files · ×2 uses

```ts
export async function handOver(waveId: string, fromTaskId: string, key: string, text: string): Promise<string>
```

A coder's handover (`factory_note`) from its task `fromTaskId` to the task `key` of the same wave: appended to its
`change` (a structured task) or `request` (a text task) while pending, sent as a message while it lives, told to the supervisor (a `note` event) once it ended.

<a id="interface-updateWave"></a>

**`updateWave`** · `packages/agent-factory/src/wave/wave-update.ts:194-237` · function · ×2 files · ×2 uses

```ts
export async function updateWave(update: WaveUpdate, env: RunnerEnv | undefined, planSteps: Pick<WavePlanSteps, "requireSpecifications">): Promise<{ wave: WaveView; changed: boolean }>
```

`waves.update`: title, request, goal and `after` checked and appended under the log lock as one `update` event.

<a id="interface-launchSpec"></a>

**`launchSpec`** · `packages/agent-factory/src/wave/wave-update.ts:34-45` · function · ×1 files · ×1 uses

```ts
export async function launchSpec(id: string, key: string, after: readonly string[]): Promise<FoldedTask | null>
```

The runner is about to launch the pending task `key`: records a `launch` event and resolves with its spec as folded
under the log lock (the latest update in), null when it is no longer pending, the wave no longer builds or its `after`
is no longer the one (`after`) the scheduler found done.

<a id="interface-updateTask"></a>

**`updateTask`** · `packages/agent-factory/src/wave/wave-update.ts:72-133` · function · ×1 files · ×1 uses

```ts
export async function updateTask(update: TaskUpdate, env?: RunnerEnv): Promise<TaskUpdated>
```

`tasks.update`: a pending task's change appended as one `update` event, a started task's body sent to its coder and stored.

<a id="interface-TaskUpdate"></a>

**`TaskUpdate`** · `packages/agent-factory/src/wave/wave-update.ts:60` · type · ×0 files · ×0 uses

```ts
export type TaskUpdate
```

A task's change: the task by `id` or by `wave` and `key`, the fields that replace its own whole.

<a id="interface-TaskUpdated"></a>

**`TaskUpdated`** · `packages/agent-factory/src/wave/wave-update.ts:63-69` · interface · ×0 files · ×0 uses

```ts
export interface TaskUpdated
```

What `tasks.update` answers: `told` when a coder was sent the change, `request` the task's markdown after a body change.

<a id="interface-WaveUpdate"></a>

**`WaveUpdate`** · `packages/agent-factory/src/wave/wave-update.ts:184-191` · interface · ×0 files · ×0 uses

```ts
export interface WaveUpdate
```

A wave's change: `after` names waves by tag or id, `specifications` replaces the ids it serves.
