# `packages/agent-factory/src/base/engine.ts`

Connects a factory process to the machine's Pi engine, the service that runs agent threads.

Every agent the factory runs is a thread of this engine, which is the one the gigachad app serves; the factory creates these threads hidden, so lists of the owner's sessions leave them out. Agents, transcripts, workspace lands and the tool server all connect through here.

Consumes:
- The `engine` key of the machine's agent configuration, `<factory home>/agents.yaml`
- harness-bridge's Pi connection, which with the key starts the engine service when none runs

Provides:
- One connection per process, or null when the engine cannot be reached; an unreachable engine does not throw, a faulty agent configuration does
- For views: the open or pending connection; else, without the `engine` key, null at once while no service serves, and with it null for 30 seconds after a failed connect
- Without the `engine` key an agent's connect takes the service at harness-bridge's default place, or null when none answers within 5 seconds
- The engine for an agent, throwing with the connect's reason when it cannot be reached
- Closing ends the process's connection after waiting for a view's connect under way, and leaves the service and its threads

Invariants:
- Without the `engine` key no service is started or replaced, at the connect or at a later reconnect
- A view's probe for a running service uses a connection of its own that it closes: a connect that does not wait never becomes the process's
- A process that runs once must close the connection before it can exit

State:
- The connection, the view connect under way and the time of the last failed connect are kept in module variables for the life of the process

Facts:
- harness-bridge's Pi library is imported at the first connect, not with this module, because most commands of the CLI read without an engine: keep its static import type-only
- An open connection keeps the process alive: a one-shot command that read a thread would answer and never exit
- A connect that failed is not kept: a later call tries again and logs the failure again, except a view's within 30 seconds when the `engine` key is set
- Views do not wait because a hanging start costs seconds and some views read session after session
- Code that must reach a service that is just starting connects with `connectEngine`, since `viewEngine` answers null for it
- A successful connect and closing the engine both forget the failed connect
- The configuration is read at each connect, so a failed one picks up a changed file
- `FACTORY_ENGINE_WAIT_MS` (for tests) replaces the 5 seconds and is read at each connect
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
| [`closeEngine`](#interface-closeEngine) | function | ×7 | ×8 | Ends this process's connection, if it made one; the engine service and its threads stay. | `packages/agent-factory/src/base/engine.ts:94-101` |
| [`connectEngine`](#interface-connectEngine) | function | ×6 | ×6 | The engine of this process; null when it cannot be reached. | `packages/agent-factory/src/base/engine.ts:55-68` |
| [`agentEngine`](#interface-agentEngine) | function | ×5 | ×7 | The engine an agent runs on. | `packages/agent-factory/src/base/engine.ts:42-52` |
| [`viewEngine`](#interface-viewEngine) | function | ×1 | ×1 | The engine for a view, which neither logs, waits for a service nor retries a configured one that just failed. | `packages/agent-factory/src/base/engine.ts:71-75` |

<a id="interface-closeEngine"></a>

**`closeEngine`** · `packages/agent-factory/src/base/engine.ts:94-101` · function · ×7 files · ×8 uses

```ts
export async function closeEngine(): Promise<void>
```

Ends this process's connection, if it made one; the engine service and its threads stay.

<a id="interface-connectEngine"></a>

**`connectEngine`** · `packages/agent-factory/src/base/engine.ts:55-68` · function · ×6 files · ×6 uses

```ts
export function connectEngine(log: (line: string) => void): Promise<Engine | null>
```

The engine of this process; null when it cannot be reached.

<a id="interface-agentEngine"></a>

**`agentEngine`** · `packages/agent-factory/src/base/engine.ts:42-52` · function · ×5 files · ×7 uses

```ts
export async function agentEngine(log: (line: string) => void): Promise<Engine>
```

The engine an agent runs on.

<a id="interface-viewEngine"></a>

**`viewEngine`** · `packages/agent-factory/src/base/engine.ts:71-75` · function · ×1 files · ×1 uses

```ts
export async function viewEngine(): Promise<Engine | null>
```

The engine for a view, which neither logs, waits for a service nor retries a configured one that just failed.
