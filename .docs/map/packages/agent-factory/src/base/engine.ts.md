# `packages/agent-factory/src/base/engine.ts`

Connects a factory process to the machine's Pi engine, the service that runs agent threads.

Threads on this engine are the ones the gigachad app can list. Transcripts and workspace lands use the engine when it is configured, and the tool server also without configuration, as long as the engine's service already runs; an agent uses it when its way is `thread`, and otherwise runs on Pi in pi-slot hosts.

Consumes:
- The `engine` key of the machine's agent configuration, `<factory home>/agents.yaml`
- harness-bridge's Pi connection, which with the key starts the engine service when none runs

Provides:
- One connection per process of a configured engine, or null when it is unconfigured or unreachable; connecting does not throw for an unreachable engine
- For views: the same connection, or null at once for 30 seconds after a failed connect unless a later connect succeeded
- For the tool server without the key: the service that runs at harness-bridge's default place, or null when none answers within 5 seconds
- The configured way for a new wave or an agent outside a wave: `thread` only with `engine.agents: true`
- The engine for an agent of way `thread`, throwing when it cannot be reached; null for way `pi`
- Ends the process's configured connection, leaving the service and its threads

Invariants:
- Without the `engine` key no service is started or replaced, at the connect or at a later reconnect
- A `thread` agent does not fall back to Pi
- A process that runs once must close the configured connection before it can exit

State:
- The configured connection, the time of the last failed connect and what was already logged are kept in module variables for the life of the process

Facts:
- An open connection keeps the process alive: a one-shot command that read a thread would answer and never exit
- A connect that failed is not kept: the next call that is not a view's tries again and logs the failure again
- A view reuses a failure because a hanging start costs seconds and some views read session after session
- A successful connect and closing the engine both forget the failed connect
- A missing configuration is not cached: it is read again on the next call
- A `thread` agent connects also with `engine.agents` false, as long as the `engine` key is there
- The state dir must stay harness-bridge's default for gigachad to list the threads
- A connection whose service ended is opened again by harness-bridge at the next call

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/agent-call.ts`](../agent-call.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](../task/commit-writer.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/upstream-runner.ts`](../task/upstream-runner.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](../workspace/target-moved-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`closeEngine`](#interface-closeEngine) | function | ×4 | ×4 | Ends this process's connection, if it made one; the engine service and its threads stay. | `packages/agent-factory/src/base/engine.ts:82-87` |
| [`AgentWay`](../answers.ts.md#interface-AgentWay) | re-export | ×3 | ×7 | from packages/agent-factory/src/answers.ts | `packages/agent-factory/src/base/engine.ts:25` |
| [`agentEngine`](#interface-agentEngine) | function | ×3 | ×4 | The engine an agent runs on; null: it runs on Pi. | `packages/agent-factory/src/base/engine.ts:43-52` |
| [`configuredWay`](#interface-configuredWay) | function | ×2 | ×2 | The way of a new wave or of an agent outside a wave: `thread` only with `engine.agents: true` (agents.yaml), else `pi`. | `packages/agent-factory/src/base/engine.ts:38-40` |
| [`connectEngine`](#interface-connectEngine) | function | ×2 | ×2 | The engine of this process; null when it is not configured or cannot be reached. | `packages/agent-factory/src/base/engine.ts:55-73` |
| [`toolServerEngine`](#interface-toolServerEngine) | function | ×1 | ×1 | The configured engine, else the Pi service already running at its default place; null when it cannot be reached. | `packages/agent-factory/src/base/engine.ts:90-93` |
| [`viewEngine`](#interface-viewEngine) | function | ×1 | ×1 | The engine for a view, which neither logs nor waits on a start that failed moments ago. | `packages/agent-factory/src/base/engine.ts:76-79` |

<a id="interface-closeEngine"></a>

**`closeEngine`** · `packages/agent-factory/src/base/engine.ts:82-87` · function · ×4 files · ×4 uses

```ts
export async function closeEngine(): Promise<void>
```

Ends this process's connection, if it made one; the engine service and its threads stay.

<a id="interface-AgentWay"></a>

**`AgentWay`** · `packages/agent-factory/src/base/engine.ts:25` · re-export · ×3 files · ×7 uses

Defined in [`packages/agent-factory/src/answers.ts`](../answers.ts.md#interface-AgentWay)

<a id="interface-agentEngine"></a>

**`agentEngine`** · `packages/agent-factory/src/base/engine.ts:43-52` · function · ×3 files · ×4 uses

```ts
export async function agentEngine(way: AgentWay, log: (line: string) => void): Promise<Engine | null>
```

The engine an agent runs on; null: it runs on Pi.

<a id="interface-configuredWay"></a>

**`configuredWay`** · `packages/agent-factory/src/base/engine.ts:38-40` · function · ×2 files · ×2 uses

```ts
export function configuredWay(): AgentWay
```

The way of a new wave or of an agent outside a wave: `thread` only with `engine.agents: true` (agents.yaml), else `pi`.

<a id="interface-connectEngine"></a>

**`connectEngine`** · `packages/agent-factory/src/base/engine.ts:55-73` · function · ×2 files · ×2 uses

```ts
export function connectEngine(log: (line: string) => void): Promise<Engine | null>
```

The engine of this process; null when it is not configured or cannot be reached.

<a id="interface-toolServerEngine"></a>

**`toolServerEngine`** · `packages/agent-factory/src/base/engine.ts:90-93` · function · ×1 files · ×1 uses

```ts
export function toolServerEngine(log: (line: string) => void): Promise<Engine | null>
```

The configured engine, else the Pi service already running at its default place; null when it cannot be reached.

<a id="interface-viewEngine"></a>

**`viewEngine`** · `packages/agent-factory/src/base/engine.ts:76-79` · function · ×1 files · ×1 uses

```ts
export function viewEngine(): Promise<Engine | null>
```

The engine for a view, which neither logs nor waits on a start that failed moments ago.
