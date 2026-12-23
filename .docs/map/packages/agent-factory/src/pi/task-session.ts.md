# `packages/agent-factory/src/pi/task-session.ts`

A factory task's own session (`pi/index.ts` chooses it): the pipeline of the task, run inside its Pi session, its tools…

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/decision-ask.ts`](../base/decision-ask.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/pi/feedback-tool.ts`](feedback-tool.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](map-tools.ts.md)
- [`packages/agent-factory/src/pi/scout-tool.ts`](scout-tool.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](../task/output-limits.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](../task/tool-outbox.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](../task/worktree-sync.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ASK_PARAMS`](#interface-ASK_PARAMS) | constant | ×1 | ×2 | The coder's `factory_ask_supervisor` parameters, shared with its thread tool (`agent-tools.ts`). | `packages/agent-factory/src/pi/task-session.ts:106-109` |
| [`NOTE_PARAMS`](#interface-NOTE_PARAMS) | constant | ×1 | ×2 | The coder's `factory_note` parameters, shared with its thread tool (`agent-tools.ts`). | `packages/agent-factory/src/pi/task-session.ts:112-117` |
| [`createTaskSession`](#interface-createTaskSession) | function | ×1 | ×1 | The task session of `pi`; `onTask` is told each time `/factory start` leaves the session holding a task. | `packages/agent-factory/src/pi/task-session.ts:205-484` |
| [`retitleSessionTask`](#interface-retitleSessionTask) | function | ×1 | ×1 | Sets the title of the task in the Pi session `sessionId`: its record and, for a wave's task, the wave's `update` event. | `packages/agent-factory/src/pi/task-session.ts:148-161` |
| [`sessionWave`](#interface-sessionWave) | function | ×1 | ×1 | The wave of the task in the Pi session `sessionId` (null: none) and why the task's merge must not land now… | `packages/agent-factory/src/pi/task-session.ts:128-145` |
| [`TaskSession`](#interface-TaskSession) | interface | ×0 | ×0 | The task session's part of the extension: `pi/index.ts` runs its hooks while the session is a task's. | `packages/agent-factory/src/pi/task-session.ts:185-202` |

<a id="interface-ASK_PARAMS"></a>

**`ASK_PARAMS`** · `packages/agent-factory/src/pi/task-session.ts:106-109` · constant · ×1 files · ×2 uses

```ts
export const ASK_PARAMS
```

The coder's `factory_ask_supervisor` parameters, shared with its thread tool (`agent-tools.ts`).

<a id="interface-NOTE_PARAMS"></a>

**`NOTE_PARAMS`** · `packages/agent-factory/src/pi/task-session.ts:112-117` · constant · ×1 files · ×2 uses

```ts
export const NOTE_PARAMS
```

The coder's `factory_note` parameters, shared with its thread tool (`agent-tools.ts`).

<a id="interface-createTaskSession"></a>

**`createTaskSession`** · `packages/agent-factory/src/pi/task-session.ts:205-484` · function · ×1 files · ×1 uses

```ts
export function createTaskSession(pi: ExtensionAPI, onTask: () => void): TaskSession
```

The task session of `pi`; `onTask` is told each time `/factory start` leaves the session holding a task.

<a id="interface-retitleSessionTask"></a>

**`retitleSessionTask`** · `packages/agent-factory/src/pi/task-session.ts:148-161` · function · ×1 files · ×1 uses

```ts
export async function retitleSessionTask(sessionId: string, title: string): Promise<void>
```

Sets the title of the task in the Pi session `sessionId`: its record and, for a wave's task, the wave's `update` event.

<a id="interface-sessionWave"></a>

**`sessionWave`** · `packages/agent-factory/src/pi/task-session.ts:128-145` · function · ×1 files · ×1 uses

```ts
export async function sessionWave(sessionId: string): Promise<{ id: string; mergeRefusal: string | null; testFiles: string[]; key: string | null; plan: string | null } | null>
```

The wave of the task in the Pi session `sessionId` (null: none) and why the task's merge must not land now
(`mergeRefusal`, null when it may; invariant 2): a task of a wave whose review began (`reviewBegan`) would bring commits onto the wave's branch that
its gates and reviewer never saw, or that are lost once it merged. The plugin asks right before a task merges, so
no path (an action, a `/factory` command typed into the session, a resume) gets past it. A task outside a wave
merges as before. `testFiles`: the test files the wave's task names now, read at every call so a `tasks.update`
holds for the next round. `key` (null when the wave lists no such task) and `plan` name the task's gate runs and merge
in the run facts.

<a id="interface-TaskSession"></a>

**`TaskSession`** · `packages/agent-factory/src/pi/task-session.ts:185-202` · interface · ×0 files · ×0 uses

```ts
export interface TaskSession
```

The task session's part of the extension: `pi/index.ts` runs its hooks while the session is a task's.
