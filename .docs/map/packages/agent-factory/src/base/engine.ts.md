# `packages/agent-factory/src/base/engine.ts`

Connects a factory process to the machine's Pi engine, the service that runs agent threads.

Every agent the factory runs is a thread of this engine, which is the one the gigachad app serves; the factory creates these threads hidden, so lists of the owner's sessions leave them out. Agents, transcripts, workspace lands and the tool server all connect through here.

Consumes:
- The `engine` key of the machine's agent configuration, `<factory home>/agents.yaml`
- harness-bridge's Pi connection, which with the key starts the engine service when none runs

Provides:
- One connection per process, or null when the engine cannot be reached; connecting does not throw
- For views: the same connection, or null at once for 30 seconds after a failed connect unless a later connect succeeded
- Without the `engine` key: the service that runs at harness-bridge's default place, or null when none answers within 5 seconds
- The engine for an agent, throwing with the connect's reason when it cannot be reached
- Ends the process's connection, leaving the service and its threads

Invariants:
- Without the `engine` key no service is started or replaced, at the connect or at a later reconnect
- A process that runs once must close the connection before it can exit

State:
- The connection and the time of the last failed connect are kept in module variables for the life of the process

Facts:
- harness-bridge's Pi library is imported at the first connect, not with this module, because most commands of the CLI read without an engine: keep its static import type-only
- An open connection keeps the process alive: a one-shot command that read a thread would answer and never exit
- A connect that failed is not kept: the next call that is not a view's tries again and logs the failure again
- A view reuses a failure because a hanging start costs seconds and some views read session after session
- A successful connect and closing the engine both forget the failed connect
- The configuration is read at each connect, so a failed one picks up a changed file
- A connection whose service ended is opened again by harness-bridge at the next call
- Without a configured `agentDir` the connect takes the folder holding the factory home, links followed: a harness-bridge session's runners inherit a private `PI_CODING_AGENT_DIR` where no service of the user's lies

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/home.ts`](home.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/quality-baseline.ts`](../../scripts/quality-baseline.ts.md)
- [`packages/agent-factory/src/agent-call.ts`](../agent-call.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/run-kinds.ts`](../plan/run-kinds.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/task/upstream-runner.ts`](../task/upstream-runner.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](../workspace/target-moved-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`closeEngine`](#interface-closeEngine) | function | ×7 | ×8 | Ends this process's connection, if it made one; the engine service and its threads stay. | `packages/agent-factory/src/base/engine.ts:74-79` |
| [`agentEngine`](#interface-agentEngine) | function | ×5 | ×7 | The engine an agent runs on. | `packages/agent-factory/src/base/engine.ts:39-49` |
| [`connectEngine`](#interface-connectEngine) | function | ×5 | ×5 | The engine of this process; null when it cannot be reached. | `packages/agent-factory/src/base/engine.ts:52-65` |
| [`viewEngine`](#interface-viewEngine) | function | ×2 | ×2 | The engine for a view, which neither logs nor waits on a start that failed moments ago. | `packages/agent-factory/src/base/engine.ts:68-71` |

<a id="interface-closeEngine"></a>

**`closeEngine`** · `packages/agent-factory/src/base/engine.ts:74-79` · function · ×7 files · ×8 uses

```ts
export async function closeEngine(): Promise<void>
```

Ends this process's connection, if it made one; the engine service and its threads stay.

<a id="interface-agentEngine"></a>

**`agentEngine`** · `packages/agent-factory/src/base/engine.ts:39-49` · function · ×5 files · ×7 uses

```ts
export async function agentEngine(log: (line: string) => void): Promise<Engine>
```

The engine an agent runs on.

<a id="interface-connectEngine"></a>

**`connectEngine`** · `packages/agent-factory/src/base/engine.ts:52-65` · function · ×5 files · ×5 uses

```ts
export function connectEngine(log: (line: string) => void): Promise<Engine | null>
```

The engine of this process; null when it cannot be reached.

<a id="interface-viewEngine"></a>

**`viewEngine`** · `packages/agent-factory/src/base/engine.ts:68-71` · function · ×2 files · ×2 uses

```ts
export function viewEngine(): Promise<Engine | null>
```

The engine for a view, which neither logs nor waits on a start that failed moments ago.
