# `packages/agent-factory/src/agents/messages.ts`

Defines the names of the factory's message pools and addresses, and reads the factory's data of a pool message.

Consumes:
- The rules of a structured ask

Provides:
- Building and parsing of pool and post names
- The valid `ask` and `author` of a message's data, and whether a message wakes an orchestrator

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
- [`packages/agent-factory/src/notify/older-plan-messages.ts`](../notify/older-plan-messages.ts.md)
- [`packages/agent-factory/src/notify/planner-report.ts`](../notify/planner-report.ts.md)
- [`packages/agent-factory/src/notify/supervisor-inbox.ts`](../notify/supervisor-inbox.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/coder-kind.ts`](../plan/coder-kind.ts.md)
- [`packages/agent-factory/src/plan/message-kinds.ts`](../plan/message-kinds.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](../plan/plan-supervisors.ts.md)
- [`packages/agent-factory/src/plan/planner-runner.ts`](../plan/planner-runner.ts.md)
- [`packages/agent-factory/src/task/coder-inbox.ts`](../task/coder-inbox.ts.md)
- [`packages/agent-factory/src/task/coder-messages.ts`](../task/coder-messages.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](../task/tool-outbox.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/coder-seat.ts`](../wave/coder-seat.ts.md)
- [`packages/agent-factory/src/wave/older-coders.ts`](../wave/older-coders.ts.md)
- [`packages/agent-factory/src/wave/older-messages.ts`](../wave/older-messages.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-message.ts`](../wave/wave-message.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](../wave/wave-questions.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](../wave/wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`postAddress`](#interface-postAddress) | function | ×13 | ×30 |  | `packages/agent-factory/src/agents/messages.ts:61-72` |
| [`messageData`](#interface-messageData) | function | ×8 | ×8 | The valid parts of a message's `data`; an invalid `ask` or `author` is left out, never an error. | `packages/agent-factory/src/agents/messages.ts:141-148` |
| [`poolName`](#interface-poolName) | function | ×8 | ×13 |  | `packages/agent-factory/src/agents/messages.ts:48-59` |
| [`parsePost`](#interface-parsePost) | function | ×7 | ×12 | null for an address of no known form. | `packages/agent-factory/src/agents/messages.ts:99-119` |
| [`derivedMessageId`](#interface-derivedMessageId) | function | ×5 | ×6 | The same id for the same `parts`, in the form of a UUID as the pools demand: a repeated post under it is stored once. | `packages/agent-factory/src/agents/messages.ts:42-46` |
| [`parsePool`](#interface-parsePool) | function | ×5 | ×13 | null for a name of no known form. | `packages/agent-factory/src/agents/messages.ts:75-96` |
| [`PoolKind`](#interface-PoolKind) | interface | ×3 | ×8 | Who is in the pools whose names start with `&lt;name>/`. | `packages/agent-factory/src/agents/messages.ts:17-19` |
| [`FactoryMessageData`](#interface-FactoryMessageData) | type | ×2 | ×2 | What the factory puts into `data` of a pool message. | `packages/agent-factory/src/agents/messages.ts:21` |
| [`PostRef`](#interface-PostRef) | type | ×2 | ×3 | `pool` of a supervisor: the name of the private pool (`orchestrator/...` or `coder/...`) it supervises. | `packages/agent-factory/src/agents/messages.ts:30-36` |
| [`isWaking`](#interface-isWaking) | function | ×2 | ×2 | Whether a message to an orchestrator wakes it: question, answer, the return of a question, or `author: "owner"`. | `packages/agent-factory/src/agents/messages.ts:164-168` |
| [`PoolRef`](#interface-PoolRef) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/messages.ts:23-28` |
| [`PoolKindName`](#interface-PoolKindName) | type | ×0 | ×0 |  | `packages/agent-factory/src/agents/messages.ts:15` |

<a id="interface-postAddress"></a>

**`postAddress`** · `packages/agent-factory/src/agents/messages.ts:61-72` · function · ×13 files · ×30 uses

```ts
export function postAddress(post: PostRef): PostAddress
```

<a id="interface-messageData"></a>

**`messageData`** · `packages/agent-factory/src/agents/messages.ts:141-148` · function · ×8 files · ×8 uses

```ts
export function messageData(message: Pick<PoolMessage, "data">): FactoryMessageData
```

The valid parts of a message's `data`; an invalid `ask` or `author` is left out, never an error.

<a id="interface-poolName"></a>

**`poolName`** · `packages/agent-factory/src/agents/messages.ts:48-59` · function · ×8 files · ×13 uses

```ts
export function poolName(pool: PoolRef): string
```

<a id="interface-parsePost"></a>

**`parsePost`** · `packages/agent-factory/src/agents/messages.ts:99-119` · function · ×7 files · ×12 uses

```ts
export function parsePost(address: string): PostRef | null
```

null for an address of no known form.

<a id="interface-derivedMessageId"></a>

**`derivedMessageId`** · `packages/agent-factory/src/agents/messages.ts:42-46` · function · ×5 files · ×6 uses

```ts
export function derivedMessageId(...parts: string[]): MessageId
```

The same id for the same `parts`, in the form of a UUID as the pools demand: a repeated post under it is stored once.

<a id="interface-parsePool"></a>

**`parsePool`** · `packages/agent-factory/src/agents/messages.ts:75-96` · function · ×5 files · ×13 uses

```ts
export function parsePool(name: string): PoolRef | null
```

null for a name of no known form.

<a id="interface-PoolKind"></a>

**`PoolKind`** · `packages/agent-factory/src/agents/messages.ts:17-19` · interface · ×3 files · ×8 uses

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

<a id="interface-PostRef"></a>

**`PostRef`** · `packages/agent-factory/src/agents/messages.ts:30-36` · type · ×2 files · ×3 uses

```ts
export type PostRef
```

`pool` of a supervisor: the name of the private pool (`orchestrator/...` or `coder/...`) it supervises.

<a id="interface-isWaking"></a>

**`isWaking`** · `packages/agent-factory/src/agents/messages.ts:164-168` · function · ×2 files · ×2 uses

```ts
export function isWaking(message: PoolMessage, isOwnQuestion: (original: MessageId) => boolean): boolean
```

Whether a message to an orchestrator wakes it: question, answer, the return of a question, or `author: "owner"`.

<a id="interface-PoolRef"></a>

**`PoolRef`** · `packages/agent-factory/src/agents/messages.ts:23-28` · type · ×1 files · ×1 uses

```ts
export type PoolRef
```

<a id="interface-PoolKindName"></a>

**`PoolKindName`** · `packages/agent-factory/src/agents/messages.ts:15` · type · ×0 files · ×0 uses

```ts
export type PoolKindName
```
