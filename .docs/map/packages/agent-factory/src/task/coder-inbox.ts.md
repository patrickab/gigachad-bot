# `packages/agent-factory/src/task/coder-inbox.ts`

Fetches a coder's messages from its pool, gives them to the coder and tells which of its questions pauses the task.

A coder exchanges messages with its partner, the wave's orchestrator or a supervisor, through a message pool. The process that runs the coder uses this module to collect them, so that no message is lost or given twice when that process dies in between. The host passes in how it records, delivers and reads back the coder's conversation.

Consumes:
- The coder's seat in the pools and the client of the machine's one message store
- A host that resumes or opens a run, appends log entries, delivers texts and reads back the coder's user messages
- The rule of `coder-messages.ts` on which message starts a task at rest

Provides:
- Every waiting message once and oldest first, to a running task or to one at rest that a message takes up
- The coder's oldest open question to its partner without a default, or none
- The takeover of messages, questions and notes in the form of older releases
- A distinct error for pools that cannot be reached, never an empty answer
- The recorded waiting time of a wave's coder once its question is answered

Invariants:
- A message is confirmed only once the coder's conversation holds its id; its log entry alone does not count as delivered
- The log entry is written before the message is delivered
- A message that has its log entry does not take up a task at rest

State:
- In memory: the ids given by this process, which are not given again by it
- Lasting: the message ids in the task's `factory-message` entries, and the undelivered messages in the pools

Facts:
- When the opening of a run fails, the fresh messages get their log entry without a delivery: otherwise the same opening would be repeated for ever. They go with the next run
- The conversation is read only when a waiting message has its log entry already
- A message that the owner or the supervisor wrote through the partner's address gets a line above it that says so
- A removed wave has no pool: nothing is fetched and older messages are dropped
- A lone task's waiting time is not recorded, as such spans are figures of a wave

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/message-host.ts`](../agents/message-host.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/coder-messages.ts`](coder-messages.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](tool-outbox.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CoderHost`](#interface-CoderHost) | interface | ×2 | ×2 | What the inbox needs of the process that runs the coder. | `packages/agent-factory/src/task/coder-inbox.ts:46-60` |
| [`openCoderInbox`](#interface-openCoderInbox) | function | ×2 | ×2 | `unsent`: texts of earlier messages the host has taken back from its engine and sends again itself. | `packages/agent-factory/src/task/coder-inbox.ts:77-151` |
| [`recordAnswerWait`](#interface-recordAnswerWait) | function | ×2 | ×2 | Records how long a wave's task waited for the answer that ends its pause now; spans are a wave's figures, a lone task… | `packages/agent-factory/src/task/coder-inbox.ts:162-165` |
| [`CoderInbox`](#interface-CoderInbox) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/coder-inbox.ts:62-74` |
| [`PoolsUnreachableError`](#interface-PoolsUnreachableError) | class | ×1 | ×1 |  | `packages/agent-factory/src/task/coder-inbox.ts:29-33` |

<a id="interface-CoderHost"></a>

**`CoderHost`** · `packages/agent-factory/src/task/coder-inbox.ts:46-60` · interface · ×2 files · ×2 uses

```ts
export interface CoderHost
```

What the inbox needs of the process that runs the coder.

<a id="interface-openCoderInbox"></a>

**`openCoderInbox`** · `packages/agent-factory/src/task/coder-inbox.ts:77-151` · function · ×2 files · ×2 uses

```ts
export function openCoderInbox(host: CoderHost, unsent: readonly string[] = []): CoderInbox
```

`unsent`: texts of earlier messages the host has taken back from its engine and sends again itself.

<a id="interface-recordAnswerWait"></a>

**`recordAnswerWait`** · `packages/agent-factory/src/task/coder-inbox.ts:162-165` · function · ×2 files · ×2 uses

```ts
export async function recordAnswerWait(task: Pick<TaskRecord, "id" | "wave" | "role">, askedAt: string): Promise<void>
```

Records how long a wave's task waited for the answer that ends its pause now; spans are a wave's figures, a lone task has none.

<a id="interface-CoderInbox"></a>

**`CoderInbox`** · `packages/agent-factory/src/task/coder-inbox.ts:62-74` · interface · ×1 files · ×1 uses

```ts
export interface CoderInbox
```

<a id="interface-PoolsUnreachableError"></a>

**`PoolsUnreachableError`** · `packages/agent-factory/src/task/coder-inbox.ts:29-33` · class · ×1 files · ×1 uses

```ts
export class PoolsUnreachableError extends FactoryError
```
