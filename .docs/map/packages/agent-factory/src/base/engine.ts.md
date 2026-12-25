# `packages/agent-factory/src/base/engine.ts`

Connects a factory process to the machine's Pi engine, the service that runs agent threads.

Threads on this engine are the ones the gigachad app can list. The tool server, supervisor threads and transcripts use the engine whenever it is configured; ordinary agents use it only when the machine opts in, and otherwise run on Pi in pi-slot hosts.

Consumes:
- The `engine` key of the machine's agent configuration, `<factory home>/agents.yaml`
- harness-bridge's Pi connection, which starts the engine service when none runs

Provides:
- One connection per process, or null when the engine is unconfigured or unreachable; it does not throw for an unreachable engine
- A separate answer for agents, null unless `engine.agents` is true

State:
- The connection and what was already logged are kept in module variables for the life of the process

Facts:
- A failed connection is cached as null: the process does not try again
- A missing configuration is not cached: it is read again on the next call
- The state dir must stay harness-bridge's default for gigachad to list the threads

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/settings.ts`](settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`agentEngine`](#interface-agentEngine) | function | ×6 | ×8 | The engine agents run on as threads: null unless `engine.agents` is true and the engine is reached. | `packages/agent-factory/src/base/engine.ts:24-31` |
| [`connectEngine`](#interface-connectEngine) | function | ×4 | ×4 | The engine of this process; null when it is not configured or cannot be reached. | `packages/agent-factory/src/base/engine.ts:40-50` |

<a id="interface-agentEngine"></a>

**`agentEngine`** · `packages/agent-factory/src/base/engine.ts:24-31` · function · ×6 files · ×8 uses

```ts
export async function agentEngine(log: (line: string) => void): Promise<Engine | null>
```

The engine agents run on as threads: null unless `engine.agents` is true and the engine is reached.

<a id="interface-connectEngine"></a>

**`connectEngine`** · `packages/agent-factory/src/base/engine.ts:40-50` · function · ×4 files · ×4 uses

```ts
export function connectEngine(log: (line: string) => void): Promise<Engine | null>
```

The engine of this process; null when it is not configured or cannot be reached.
