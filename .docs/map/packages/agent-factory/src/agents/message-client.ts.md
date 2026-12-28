# `packages/agent-factory/src/agents/message-client.ts`

How every process of the factory reads and writes pool messages (contract factory-pools, "The client"): each call is a…

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/message-host.ts`](message-host.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](messages.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-test-kit.ts`](../actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](tool-server-runner.ts.md)
- [`packages/agent-factory/src/notify/older-plan-messages.ts`](../notify/older-plan-messages.ts.md)
- [`packages/agent-factory/src/notify/planner-report.ts`](../notify/planner-report.ts.md)
- [`packages/agent-factory/src/notify/supervisor-inbox.ts`](../notify/supervisor-inbox.ts.md)
- [`packages/agent-factory/src/pi/pool-tool.ts`](../pi/pool-tool.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/planner-runner.ts`](../plan/planner-runner.ts.md)
- [`packages/agent-factory/src/stats/figures-export.ts`](../stats/figures-export.ts.md)
- [`packages/agent-factory/src/task/coder-inbox.ts`](../task/coder-inbox.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](../task/tool-outbox.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)
- [`packages/agent-factory/src/wave/older-coders.ts`](../wave/older-coders.ts.md)
- [`packages/agent-factory/src/wave/older-messages.ts`](../wave/older-messages.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-message.ts`](../wave/wave-message.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](../wave/wave-questions.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](../wave/wave-task-start.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pendingMessages`](#interface-pendingMessages) | function | ×8 | ×9 | Undelivered messages of `post`, oldest first, each with what its agent reads. | `packages/agent-factory/src/agents/message-client.ts:32-34` |
| [`confirmMessages`](#interface-confirmMessages) | function | ×6 | ×8 | Records messages of `post` as delivered; idempotent. | `packages/agent-factory/src/agents/message-client.ts:37-39` |
| [`postMessage`](#interface-postMessage) | function | ×6 | ×8 |  | `packages/agent-factory/src/agents/message-client.ts:41-44` |
| [`say`](#interface-say) | function | ×4 | ×6 | What a person or a supervisor says to `to` through a factory action. It answers the open question of `to` to `from`:… | `packages/agent-factory/src/agents/message-client.ts:88-100` |
| [`callPoolTool`](#interface-callPoolTool) | function | ×3 | ×3 | A call of the pool tool by an agent whose process has no tool server grant; `signal` ends the wait for the answer. | `packages/agent-factory/src/agents/message-client.ts:76-78` |
| [`openQuestions`](#interface-openQuestions) | function | ×3 | ×3 | Questions to `to` that have no answer and did not go back, oldest first, delivered or not. | `packages/agent-factory/src/agents/message-client.ts:47-49` |
| [`pendingPosts`](#interface-pendingPosts) | function | ×2 | ×2 | Every post with undelivered messages. One whose messages all go back when fetched is listed too. Every look asks this,… | `packages/agent-factory/src/agents/message-client.ts:55-58` |
| [`pointClientAt`](#interface-pointClientAt) | function | ×2 | ×5 | The client of this process talks to `host` instead of the tool server; null: the tool server again. For tests. | `packages/agent-factory/src/agents/message-client.ts:27-29` |
| [`standingChanged`](#interface-standingChanged) | function | ×2 | ×2 | Someone ended, or who is in charge changed. A hint for speed: correctness never depends on it. | `packages/agent-factory/src/agents/message-client.ts:71-73` |
| [`PoolQuestion`](#interface-PoolQuestion) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/message-client.ts:19` |
| [`messageHistory`](#interface-messageHistory) | function | ×1 | ×1 | Every message still stored, oldest first; like `pendingPosts` it starts no tool server without a store. | `packages/agent-factory/src/agents/message-client.ts:61-64` |

<a id="interface-pendingMessages"></a>

**`pendingMessages`** · `packages/agent-factory/src/agents/message-client.ts:32-34` · function · ×8 files · ×9 uses

```ts
export function pendingMessages(post: PostAddress): Promise<PendingMessage[]>
```

Undelivered messages of `post`, oldest first, each with what its agent reads.

<a id="interface-confirmMessages"></a>

**`confirmMessages`** · `packages/agent-factory/src/agents/message-client.ts:37-39` · function · ×6 files · ×8 uses

```ts
export async function confirmMessages(post: PostAddress, ids: MessageId[]): Promise<void>
```

Records messages of `post` as delivered; idempotent.

<a id="interface-postMessage"></a>

**`postMessage`** · `packages/agent-factory/src/agents/message-client.ts:41-44` · function · ×6 files · ×8 uses

```ts
export function postMessage(message: NewPoolMessage): Promise<PoolMessage>
```

<a id="interface-say"></a>

**`say`** · `packages/agent-factory/src/agents/message-client.ts:88-100` · function · ×4 files · ×6 uses

```ts
export async function say(message: { pool: string; from: PostAddress; to: PostAddress; text: string; author?: "owner" | "supervisor"; question?: MessageId | null; id?: MessageId }): Promise<{ stored: PoolMessage; answered: PoolQuestion | null }>
```

What a person or a supervisor says to `to` through a factory action. It answers the open question of `to` to `from`:
the one `question` names, else the newest, in that question's pool; without one it is a plain message in `pool`.
- `question` null: a plain message although a question is open, as it answers one the pools do not know
- `author` absent: the holder of `from` speaks itself
- `id`: a derived id, for a takeover that may be repeated. A repeated call stores nothing and answers the stored
  message, `answered` null then: a stored answer names its question

<a id="interface-callPoolTool"></a>

**`callPoolTool`** · `packages/agent-factory/src/agents/message-client.ts:76-78` · function · ×3 files · ×3 uses

```ts
export function callPoolTool(session: string, input: unknown, signal?: AbortSignal): Promise<{ text: string; isError: boolean }>
```

A call of the pool tool by an agent whose process has no tool server grant; `signal` ends the wait for the answer.

<a id="interface-openQuestions"></a>

**`openQuestions`** · `packages/agent-factory/src/agents/message-client.ts:47-49` · function · ×3 files · ×3 uses

```ts
export function openQuestions(to: Address): Promise<PoolQuestion[]>
```

Questions to `to` that have no answer and did not go back, oldest first, delivered or not.

<a id="interface-pendingPosts"></a>

**`pendingPosts`** · `packages/agent-factory/src/agents/message-client.ts:55-58` · function · ×2 files · ×2 uses

```ts
export async function pendingPosts(): Promise<PostAddress[]>
```

Every post with undelivered messages. One whose messages all go back when fetched is listed too. Every look asks
this, so it starts no tool server on a machine that never stored a message.

<a id="interface-pointClientAt"></a>

**`pointClientAt`** · `packages/agent-factory/src/agents/message-client.ts:27-29` · function · ×2 files · ×5 uses

```ts
export function pointClientAt(host: Pick<MessageHost, "answer"> | null): void
```

The client of this process talks to `host` instead of the tool server; null: the tool server again. For tests.

<a id="interface-standingChanged"></a>

**`standingChanged`** · `packages/agent-factory/src/agents/message-client.ts:71-73` · function · ×2 files · ×2 uses

```ts
export async function standingChanged(address: Address): Promise<void>
```

Someone ended, or who is in charge changed. A hint for speed: correctness never depends on it.

<a id="interface-PoolQuestion"></a>

**`PoolQuestion`** · `packages/agent-factory/src/agents/message-client.ts:19` · type · ×1 files · ×1 uses

```ts
export type PoolQuestion
```

<a id="interface-messageHistory"></a>

**`messageHistory`** · `packages/agent-factory/src/agents/message-client.ts:61-64` · function · ×1 files · ×1 uses

```ts
export async function messageHistory(): Promise<MessageTrace[]>
```

Every message still stored, oldest first; like `pendingPosts` it starts no tool server without a store.
