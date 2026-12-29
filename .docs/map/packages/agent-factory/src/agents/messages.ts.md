# `packages/agent-factory/src/agents/messages.ts`

Defines the names of the factory's message pools and addresses, and reads the factory's data of a pool message.

A pool is a group of agents that can message each other, and a post is an addressee in the factory. This module is pure and is the one place that builds and parses both.

Consumes:
- The rules of a structured ask
- harness-bridge's message pool types

Provides:
- Building and parsing of pool names and post addresses; unknown forms parse as null
- The valid `ask` and `author` of a message's data
- A message id derived from parts, so a repeated post is stored once
- The `factory` tool call by which a session answers an orchestrator's or coder's question to its supervisor

Invariants:
- Repository paths and an architect's plan store are URI-encoded in names; other ids go in unchanged
- A supervisor's post names a session or a private pool: orchestrator, coder or architect

Facts:
- An invalid structured ask is left out without an error: the message reads as plain text and its sender is not told

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/decision-ask.ts`](../base/decision-ask.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-test-kit.ts`](../actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)
- [`packages/agent-factory/src/agents/message-client.ts`](message-client.ts.md)
- [`packages/agent-factory/src/agents/message-host.ts`](message-host.ts.md)
- [`packages/agent-factory/src/notify/planner-report.ts`](../notify/planner-report.ts.md)
- [`packages/agent-factory/src/notify/supervisor-inbox.ts`](../notify/supervisor-inbox.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/coder-kind.ts`](../plan/coder-kind.ts.md)
- [`packages/agent-factory/src/plan/message-kinds.ts`](../plan/message-kinds.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](../plan/plan-supervisors.ts.md)
- [`packages/agent-factory/src/plan/planner-runner.ts`](../plan/planner-runner.ts.md)
- [`packages/agent-factory/src/plan/run-kinds.ts`](../plan/run-kinds.ts.md)
- [`packages/agent-factory/src/stats/message-rows.ts`](../stats/message-rows.ts.md)
- [`packages/agent-factory/src/task/coder-inbox.ts`](../task/coder-inbox.ts.md)
- [`packages/agent-factory/src/task/coder-messages.ts`](../task/coder-messages.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/coder-seat.ts`](../wave/coder-seat.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-message.ts`](../wave/wave-message.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](../wave/wave-questions.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`postAddress`](#interface-postAddress) | function | ×12 | ×27 |  | `packages/agent-factory/src/agents/messages.ts:67-78` |
| [`parsePool`](#interface-parsePool) | function | ×7 | ×18 | null for a name of no known form. | `packages/agent-factory/src/agents/messages.ts:81-108` |
| [`parsePost`](#interface-parsePost) | function | ×7 | ×14 | null for an address of no known form. | `packages/agent-factory/src/agents/messages.ts:111-131` |
| [`poolName`](#interface-poolName) | function | ×7 | ×12 |  | `packages/agent-factory/src/agents/messages.ts:50-65` |
| [`messageData`](#interface-messageData) | function | ×6 | ×6 | The valid parts of a message's `data`; an invalid `ask` or `author` is left out, never an error. | `packages/agent-factory/src/agents/messages.ts:153-160` |
| [`PoolKind`](#interface-PoolKind) | interface | ×4 | ×10 | Who is in the pools whose names start with `&lt;name>/`. | `packages/agent-factory/src/agents/messages.ts:17-19` |
| [`FactoryMessageData`](#interface-FactoryMessageData) | type | ×2 | ×2 | What the factory puts into `data` of a pool message. | `packages/agent-factory/src/agents/messages.ts:21` |
| [`PoolRef`](#interface-PoolRef) | type | ×2 | ×3 |  | `packages/agent-factory/src/agents/messages.ts:23-30` |
| [`PostRef`](#interface-PostRef) | type | ×2 | ×3 | `pool` of a supervisor: the name of the private pool (`orchestrator/...`, `coder/...` or `architect/...`) it supervises. | `packages/agent-factory/src/agents/messages.ts:32-38` |
| [`answeringCall`](#interface-answeringCall) | function | ×1 | ×1 | The call of the `factory` tool by which any session answers `question` to a supervisor; undefined where only the… | `packages/agent-factory/src/agents/messages.ts:176-183` |
| [`derivedMessageId`](#interface-derivedMessageId) | function | ×1 | ×1 | The same id for the same `parts`, in the form of a UUID as the pools demand: a repeated post under it is stored once. | `packages/agent-factory/src/agents/messages.ts:44-48` |
| [`PoolKindName`](#interface-PoolKindName) | type | ×0 | ×0 |  | `packages/agent-factory/src/agents/messages.ts:15` |

<a id="interface-postAddress"></a>

**`postAddress`** · `packages/agent-factory/src/agents/messages.ts:67-78` · function · ×12 files · ×27 uses

```ts
export function postAddress(post: PostRef): PostAddress
```

<a id="interface-parsePool"></a>

**`parsePool`** · `packages/agent-factory/src/agents/messages.ts:81-108` · function · ×7 files · ×18 uses

```ts
export function parsePool(name: string): PoolRef | null
```

null for a name of no known form.

<a id="interface-parsePost"></a>

**`parsePost`** · `packages/agent-factory/src/agents/messages.ts:111-131` · function · ×7 files · ×14 uses

```ts
export function parsePost(address: string): PostRef | null
```

null for an address of no known form.

<a id="interface-poolName"></a>

**`poolName`** · `packages/agent-factory/src/agents/messages.ts:50-65` · function · ×7 files · ×12 uses

```ts
export function poolName(pool: PoolRef): string
```

<a id="interface-messageData"></a>

**`messageData`** · `packages/agent-factory/src/agents/messages.ts:153-160` · function · ×6 files · ×6 uses

```ts
export function messageData(message: Pick<PoolMessage, "data">): FactoryMessageData
```

The valid parts of a message's `data`; an invalid `ask` or `author` is left out, never an error.

<a id="interface-PoolKind"></a>

**`PoolKind`** · `packages/agent-factory/src/agents/messages.ts:17-19` · interface · ×4 files · ×10 uses

```ts
export interface PoolKind extends PoolOwner
```

Who is in the pools whose names start with `<name>/`.

<a id="interface-FactoryMessageData"></a>

**`FactoryMessageData`** · `packages/agent-factory/src/agents/messages.ts:21` · type · ×2 files · ×2 uses

```ts
export type FactoryMessageData
```

What the factory puts into `data` of a pool message.

<a id="interface-PoolRef"></a>

**`PoolRef`** · `packages/agent-factory/src/agents/messages.ts:23-30` · type · ×2 files · ×3 uses

```ts
export type PoolRef
```

<a id="interface-PostRef"></a>

**`PostRef`** · `packages/agent-factory/src/agents/messages.ts:32-38` · type · ×2 files · ×3 uses

```ts
export type PostRef
```

`pool` of a supervisor: the name of the private pool (`orchestrator/...`, `coder/...` or `architect/...`) it supervises.

<a id="interface-answeringCall"></a>

**`answeringCall`** · `packages/agent-factory/src/agents/messages.ts:176-183` · function · ×1 files · ×1 uses

```ts
export function answeringCall(question: PoolMessage): string | undefined
```

The call of the `factory` tool by which any session answers `question` to a supervisor; undefined where only the message tool can.

<a id="interface-derivedMessageId"></a>

**`derivedMessageId`** · `packages/agent-factory/src/agents/messages.ts:44-48` · function · ×1 files · ×1 uses

```ts
export function derivedMessageId(...parts: string[]): MessageId
```

The same id for the same `parts`, in the form of a UUID as the pools demand: a repeated post under it is stored once.

<a id="interface-PoolKindName"></a>

**`PoolKindName`** · `packages/agent-factory/src/agents/messages.ts:15` · type · ×0 files · ×0 uses

```ts
export type PoolKindName
```
