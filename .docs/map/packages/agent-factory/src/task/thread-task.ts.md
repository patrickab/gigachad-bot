# `packages/agent-factory/src/task/thread-task.ts`

Runs a task's coder or documenter as an engine thread with run hooks steering the task flow.

Engine methods used: runRole (createSession with hooks, send with outputSchema absent), attachHooks (resume), send (delivery send or steer), interrupt, and transcript reads through thread-transcript. Hooks relied on: beforeTool (reads ToolCallRequest.writes), onUsage, onRunEnd with continue decisions.

Consumes:
- Engine (from agentEngine via runner.ts)
- runRole/loadRole, RunHooks
- recordingToolServer, threadHarness, threadPlaces
- routeMessage of ops.ts: what a message to the task does by its state

Provides:
- runThreadTask(input, command)
- LEAVES_REST

Invariants:
- One thread per task session, recorded in thread.json via recordSessionThread; a later runner re-attaches hooks, not_found starts a new thread
- Task log (session file) has one writer: this process
- A message's route by task state comes from routeMessage only; this host only turns refusals into OpResult errors and delivers the text

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/prompts.ts`](../agents/prompts.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/session-move.ts`](../base/session-move.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](output-limits.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](tool-outbox.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](worktree-sync.ts.md)

## Imported by

- [`packages/agent-factory/src/task/runner.ts`](runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LEAVES_REST`](#interface-LEAVES_REST) | constant | ×1 | ×1 | The commands that start from a resting state and must leave it before the runner may end. | `packages/agent-factory/src/task/thread-task.ts:75` |
| [`runThreadTask`](#interface-runThreadTask) | function | ×1 | ×1 | Runs `command` (a `/factory` verb or a message for the coder) on the task's thread until the task rests after it left… | `packages/agent-factory/src/task/thread-task.ts:112-144` |
| [`ThreadTaskInput`](#interface-ThreadTaskInput) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/thread-task.ts:82-106` |

<a id="interface-LEAVES_REST"></a>

**`LEAVES_REST`** · `packages/agent-factory/src/task/thread-task.ts:75` · constant · ×1 files · ×1 uses

```ts
export const LEAVES_REST
```

The commands that start from a resting state and must leave it before the runner may end.

<a id="interface-runThreadTask"></a>

**`runThreadTask`** · `packages/agent-factory/src/task/thread-task.ts:112-144` · function · ×1 files · ×1 uses

```ts
export async function runThreadTask(input: ThreadTaskInput, command: string): Promise<number>
```

Runs `command` (a `/factory` verb or a message for the coder) on the task's thread until the task rests after it
left its rest, sending the inbox's lines meanwhile; resolves with the runner's exit code.

<a id="interface-ThreadTaskInput"></a>

**`ThreadTaskInput`** · `packages/agent-factory/src/task/thread-task.ts:82-106` · interface · ×0 files · ×0 uses

```ts
export interface ThreadTaskInput
```
