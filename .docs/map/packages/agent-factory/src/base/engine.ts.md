# `packages/agent-factory/src/base/engine.ts`

Connects a factory process to the machine's Pi engine, the service that runs agent threads.

Threads on this engine are the ones the gigachad app can list. Transcripts and workspace lands use the engine when it is configured, and the tool server also without configuration, as long as the engine's service already runs; ordinary agents use it only when the machine opts in, and otherwise run on Pi in pi-slot hosts.

Consumes:
- The `engine` key of the machine's agent configuration, `<factory home>/agents.yaml`
- harness-bridge's Pi connection, which with the key starts the engine service when none runs

Provides:
- One connection per process of a configured engine, or null when it is unconfigured or unreachable; it does not throw for an unreachable engine
- For the tool server without the key: the service that runs at harness-bridge's default place, or null when none answers within 5 seconds
- A separate answer for agents, null unless `engine.agents` is true

Invariants:
- Without the `engine` key no service is started or replaced, at the connect or at a later reconnect

State:
- The configured connection and what was already logged are kept in module variables for the life of the process

Facts:
- A failed configured connection is cached as null: the process does not try again
- A missing configuration is not cached: it is read again on the next call
- The state dir must stay harness-bridge's default for gigachad to list the threads
- A connection whose service ended is opened again by harness-bridge at the next call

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
| [`agentEngine`](#interface-agentEngine) | function | ×6 | ×8 | The engine agents run on as threads: null unless `engine.agents` is true and the engine is reached. | `packages/agent-factory/src/base/engine.ts:28-35` |
| [`connectEngine`](#interface-connectEngine) | function | ×3 | ×3 | The engine of this process; null when it is not configured or cannot be reached. | `packages/agent-factory/src/base/engine.ts:44-54` |
| [`toolServerEngine`](#interface-toolServerEngine) | function | ×1 | ×1 | The configured engine, else the Pi service already running at its default place; null when it cannot be reached. | `packages/agent-factory/src/base/engine.ts:57-60` |

<a id="interface-agentEngine"></a>

**`agentEngine`** · `packages/agent-factory/src/base/engine.ts:28-35` · function · ×6 files · ×8 uses

```ts
export async function agentEngine(log: (line: string) => void): Promise<Engine | null>
```

The engine agents run on as threads: null unless `engine.agents` is true and the engine is reached.

<a id="interface-connectEngine"></a>

**`connectEngine`** · `packages/agent-factory/src/base/engine.ts:44-54` · function · ×3 files · ×3 uses

```ts
export function connectEngine(log: (line: string) => void): Promise<Engine | null>
```

The engine of this process; null when it is not configured or cannot be reached.

<a id="interface-toolServerEngine"></a>

**`toolServerEngine`** · `packages/agent-factory/src/base/engine.ts:57-60` · function · ×1 files · ×1 uses

```ts
export function toolServerEngine(log: (line: string) => void): Promise<Engine | null>
```

The configured engine, else the Pi service already running at its default place; null when it cannot be reached.
