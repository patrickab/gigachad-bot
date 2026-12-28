# `packages/agent-factory/src/agents/message-host.ts`

The one holder of the machine's pool messages (contracts factory-pools and pools-build): harness-bridge's message pools…

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/messages.ts`](messages.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/tool-sizes.ts`](../../scripts/tool-sizes.ts.md)
- [`packages/agent-factory/src/actions/actions-test-kit.ts`](../actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/agents/message-client.ts`](message-client.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](tool-server-runner.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/notify/supervisor-inbox.ts`](../notify/supervisor-inbox.ts.md)
- [`packages/agent-factory/src/pi/pool-tool.ts`](../pi/pool-tool.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/planner-runner.ts`](../plan/planner-runner.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/task/coder-inbox.ts`](../task/coder-inbox.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)
- [`packages/agent-factory/src/wave/older-coders.ts`](../wave/older-coders.ts.md)
- [`packages/agent-factory/src/wave/older-messages.ts`](../wave/older-messages.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PendingMessage`](#interface-PendingMessage) | type | ×10 | ×38 | An undelivered message with what its agent reads. | `packages/agent-factory/src/agents/message-host.ts:34` |
| [`MESSAGE_TOOL_NAME`](#interface-MESSAGE_TOOL_NAME) | constant | ×6 | ×10 | The pool tool's name, for every role. | `packages/agent-factory/src/agents/message-host.ts:21` |
| [`openMessageHost`](#interface-openMessageHost) | function | ×3 | ×3 |  | `packages/agent-factory/src/agents/message-host.ts:44-105` |
| [`MessageHost`](#interface-MessageHost) | type | ×2 | ×4 |  | `packages/agent-factory/src/agents/message-host.ts:36-42` |
| [`MessageRequest`](#interface-MessageRequest) | type | ×2 | ×2 | What `message-client.ts` asks of the host. `callPoolTool` is the only one whose repetition could store twice. | `packages/agent-factory/src/agents/message-host.ts:24-31` |

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `packages/agent-factory/src/agents/message-host.ts:34` · type · ×10 files · ×38 uses

```ts
export type PendingMessage
```

An undelivered message with what its agent reads.

<a id="interface-MESSAGE_TOOL_NAME"></a>

**`MESSAGE_TOOL_NAME`** · `packages/agent-factory/src/agents/message-host.ts:21` · constant · ×6 files · ×10 uses

```ts
export const MESSAGE_TOOL_NAME
```

The pool tool's name, for every role.

<a id="interface-openMessageHost"></a>

**`openMessageHost`** · `packages/agent-factory/src/agents/message-host.ts:44-105` · function · ×3 files · ×3 uses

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

**`MessageHost`** · `packages/agent-factory/src/agents/message-host.ts:36-42` · type · ×2 files · ×4 uses

```ts
export type MessageHost
```

<a id="interface-MessageRequest"></a>

**`MessageRequest`** · `packages/agent-factory/src/agents/message-host.ts:24-31` · type · ×2 files · ×2 uses

```ts
export type MessageRequest
```

What `message-client.ts` asks of the host. `callPoolTool` is the only one whose repetition could store twice.
