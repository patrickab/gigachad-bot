# `packages/agent-factory/src/agents/message-host.ts`

Holds the machine's one store of messages between agents and answers all requests about them.

It opens harness-bridge's message pools over one store file and joins the factory's kinds of pools (repository, plan, wave and so on) into the single owner the pools ask who is in them. The tool server process or a test opens it.

Consumes:
- harness-bridge's message pools and the agent engine
- The kinds of pools given by the opener; a pool belongs to the kind its name starts with

Provides:
- The message tool `intercom` for both tool servers
- An answer for each request of the message client, every failure as a `FactoryError`
- A hint for each stored message to a post, after its kind's first `onStored` call ended, also when that call failed

Invariants:
- `data.author` is stripped from what an agent sends through the tool, so a stored author was set by the factory
- A kind that rejects, or a pool of no given kind, makes the call reject: nothing is sent back or shown as empty

State:
- The message store file under the given state folder, locked while open: a second host on it rejects until close

Facts:
- The arrival hint is not repeated after a restart and may be repeated when a kind's failed call is repeated
- Among requests only the pool tool call would store twice if repeated

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/messages.ts`](messages.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](session-figures.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-test-kit.ts`](../actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/agents/message-client.ts`](message-client.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](tool-server-runner.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/notify/supervisor-inbox.ts`](../notify/supervisor-inbox.ts.md)
- [`packages/agent-factory/src/plan/planner-runner.ts`](../plan/planner-runner.ts.md)
- [`packages/agent-factory/src/stats/message-rows.ts`](../stats/message-rows.ts.md)
- [`packages/agent-factory/src/task/coder-inbox.ts`](../task/coder-inbox.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PendingMessage`](#interface-PendingMessage) | type | ×8 | ×27 | An undelivered message with what its agent reads. `isLateReturn`: it starts no turn. | `packages/agent-factory/src/agents/message-host.ts:33` |
| [`openMessageHost`](#interface-openMessageHost) | function | ×3 | ×3 |  | `packages/agent-factory/src/agents/message-host.ts:48-114` |
| [`MessageHost`](#interface-MessageHost) | type | ×2 | ×4 |  | `packages/agent-factory/src/agents/message-host.ts:38-46` |
| [`MessageRequest`](#interface-MessageRequest) | type | ×2 | ×2 | What `message-client.ts` asks of the host. `callPoolTool` is the only one whose repetition could store twice. | `packages/agent-factory/src/agents/message-host.ts:22-30` |
| [`MessageTrace`](#interface-MessageTrace) | type | ×2 | ×3 | A stored message without what it says. | `packages/agent-factory/src/agents/message-host.ts:36` |

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `packages/agent-factory/src/agents/message-host.ts:33` · type · ×8 files · ×27 uses

```ts
export type PendingMessage
```

An undelivered message with what its agent reads. `isLateReturn`: it starts no turn.

<a id="interface-openMessageHost"></a>

**`openMessageHost`** · `packages/agent-factory/src/agents/message-host.ts:48-114` · function · ×3 files · ×3 uses

```ts
export async function openMessageHost(options: {
  kinds: readonly PoolKind[];
  engine: Engine;
  stateDir: string;
  /**
   * Called for each stored message to a post, once its kind's first `onStored` call ended. A hint: not repeated after a
   * restart, and called again when the kind's failed call is repeated.
   */
  arrived?: (message: PoolMessage) => void;
}): Promise<MessageHost>
```

<a id="interface-MessageHost"></a>

**`MessageHost`** · `packages/agent-factory/src/agents/message-host.ts:38-46` · type · ×2 files · ×4 uses

```ts
export type MessageHost
```

<a id="interface-MessageRequest"></a>

**`MessageRequest`** · `packages/agent-factory/src/agents/message-host.ts:22-30` · type · ×2 files · ×2 uses

```ts
export type MessageRequest
```

What `message-client.ts` asks of the host. `callPoolTool` is the only one whose repetition could store twice.

<a id="interface-MessageTrace"></a>

**`MessageTrace`** · `packages/agent-factory/src/agents/message-host.ts:36` · type · ×2 files · ×3 uses

```ts
export type MessageTrace
```

A stored message without what it says.
