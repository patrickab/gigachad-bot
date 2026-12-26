# `packages/agent-factory/src/notify/plan-messages.ts`

Durable messages to the supervisor of a plan and to a repository's planner (contract plan-messages): what is stored,…

## Directory

- [`packages/agent-factory/src/notify/`](../notify.md)

## Imports

- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/notified.ts`](notified.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-messages.ts`](../actions/actions-messages.ts.md)
- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](notify.ts.md)
- [`packages/agent-factory/src/notify/planner-report.ts`](planner-report.ts.md)
- [`packages/agent-factory/src/plan/planner-runner.ts`](../plan/planner-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DuePlanMessage`](#interface-DuePlanMessage) | type | ×2 | ×3 | An undelivered message to a plan with what its delivery needs. | `packages/agent-factory/src/notify/plan-messages.ts:42-52` |
| [`PlanMessage`](#interface-PlanMessage) | type | ×2 | ×5 |  | `packages/agent-factory/src/notify/plan-messages.ts:31-39` |
| [`duePlanMessages`](#interface-duePlanMessages) | function | ×2 | ×2 | The messages to plans of every repository whose key is not in `delivered`, oldest first. A repository that cannot be… | `packages/agent-factory/src/notify/plan-messages.ts:224-233` |
| [`messagesDir`](#interface-messagesDir) | function | ×2 | ×3 |  | `packages/agent-factory/src/notify/plan-messages.ts:63-65` |
| [`newestLivePlanId`](#interface-newestLivePlanId) | function | ×2 | ×2 | The last of `planIds` that is live; null when none is. Judges no plan for an empty list. | `packages/agent-factory/src/notify/plan-messages.ts:124-128` |
| [`sendPlanMessage`](#interface-sendPlanMessage) | function | ×2 | ×2 | Stores a message of the brainstorm of the primary checkout `repo`; after an error nothing is stored. | `packages/agent-factory/src/notify/plan-messages.ts:164-175` |
| [`MessageSenderParty`](#interface-MessageSenderParty) | type | ×1 | ×2 | Who can send. | `packages/agent-factory/src/notify/plan-messages.ts:27-30` |
| [`planMessageKey`](#interface-planMessageKey) | function | ×1 | ×1 | The notice key of a message, the one key of its delivery. | `packages/agent-factory/src/notify/plan-messages.ts:70-72` |
| [`plannerInbox`](#interface-plannerInbox) | function | ×1 | ×1 | The planner's messages not delivered yet, oldest first. Changes nothing. | `packages/agent-factory/src/notify/plan-messages.ts:236-239` |
| [`readPlanMessages`](#interface-readPlanMessages) | function | ×1 | ×1 | Every message of the repository, oldest first. | `packages/agent-factory/src/notify/plan-messages.ts:85-88` |
| [`resolveRecipient`](#interface-resolveRecipient) | function | ×1 | ×1 | The recipient `to` names in the repository's brainstorm: `planner`, a plan record's id or the name of a live plan. | `packages/agent-factory/src/notify/plan-messages.ts:141-153` |
| [`supervisedPlanIds`](#interface-supervisedPlanIds) | function | ×1 | ×2 | The ids of the plans `session` supervises, in the order they were added. | `packages/agent-factory/src/notify/plan-messages.ts:118-121` |
| [`takePlannerMessages`](#interface-takePlannerMessages) | function | ×1 | ×1 | Marks the planner's messages `ids` as delivered; ids delivered already are skipped. | `packages/agent-factory/src/notify/plan-messages.ts:242-246` |
| [`MessageRecipient`](#interface-MessageRecipient) | type | ×0 | ×0 | Who can be addressed; `plan`: a plan record's id. | `packages/agent-factory/src/notify/plan-messages.ts:25` |

<a id="interface-DuePlanMessage"></a>

**`DuePlanMessage`** · `packages/agent-factory/src/notify/plan-messages.ts:42-52` · type · ×2 files · ×3 uses

```ts
export type DuePlanMessage
```

An undelivered message to a plan with what its delivery needs.

<a id="interface-PlanMessage"></a>

**`PlanMessage`** · `packages/agent-factory/src/notify/plan-messages.ts:31-39` · type · ×2 files · ×5 uses

```ts
export type PlanMessage
```

<a id="interface-duePlanMessages"></a>

**`duePlanMessages`** · `packages/agent-factory/src/notify/plan-messages.ts:224-233` · function · ×2 files · ×2 uses

```ts
export async function duePlanMessages(delivered: ReadonlyMap<string, Sending>, onError: (error: unknown) => void): Promise<DuePlanMessage[]>
```

The messages to plans of every repository whose key is not in `delivered`, oldest first. A repository that cannot be
read goes to `onError` and its messages stay due; an `onError` that throws fails the call.

<a id="interface-messagesDir"></a>

**`messagesDir`** · `packages/agent-factory/src/notify/plan-messages.ts:63-65` · function · ×2 files · ×3 uses

```ts
export function messagesDir(): string
```

<a id="interface-newestLivePlanId"></a>

**`newestLivePlanId`** · `packages/agent-factory/src/notify/plan-messages.ts:124-128` · function · ×2 files · ×2 uses

```ts
export async function newestLivePlanId(brainstorm: Brainstorm, planIds: readonly string[]): Promise<string | null>
```

The last of `planIds` that is live; null when none is. Judges no plan for an empty list.

<a id="interface-sendPlanMessage"></a>

**`sendPlanMessage`** · `packages/agent-factory/src/notify/plan-messages.ts:164-175` · function · ×2 files · ×2 uses

```ts
export async function sendPlanMessage(message: { repo: string; from: MessageSenderParty; to: MessageRecipient; text: string }): Promise<{ id: string }>
```

Stores a message of the brainstorm of the primary checkout `repo`; after an error nothing is stored.

<a id="interface-MessageSenderParty"></a>

**`MessageSenderParty`** · `packages/agent-factory/src/notify/plan-messages.ts:27-30` · type · ×1 files · ×2 uses

```ts
export type MessageSenderParty
```

Who can send.

<a id="interface-planMessageKey"></a>

**`planMessageKey`** · `packages/agent-factory/src/notify/plan-messages.ts:70-72` · function · ×1 files · ×1 uses

```ts
export function planMessageKey(id: string): string
```

The notice key of a message, the one key of its delivery.

<a id="interface-plannerInbox"></a>

**`plannerInbox`** · `packages/agent-factory/src/notify/plan-messages.ts:236-239` · function · ×1 files · ×1 uses

```ts
export async function plannerInbox(repo: string): Promise<PlanMessage[]>
```

The planner's messages not delivered yet, oldest first. Changes nothing.

<a id="interface-readPlanMessages"></a>

**`readPlanMessages`** · `packages/agent-factory/src/notify/plan-messages.ts:85-88` · function · ×1 files · ×1 uses

```ts
export async function readPlanMessages(repo: string): Promise<PlanMessage[]>
```

Every message of the repository, oldest first.

<a id="interface-resolveRecipient"></a>

**`resolveRecipient`** · `packages/agent-factory/src/notify/plan-messages.ts:141-153` · function · ×1 files · ×1 uses

```ts
export async function resolveRecipient(repo: string, to: string): Promise<MessageRecipient>
```

The recipient `to` names in the repository's brainstorm: `planner`, a plan record's id or the name of a live plan.

<a id="interface-supervisedPlanIds"></a>

**`supervisedPlanIds`** · `packages/agent-factory/src/notify/plan-messages.ts:118-121` · function · ×1 files · ×2 uses

```ts
export async function supervisedPlanIds(brainstorm: Brainstorm, session: string): Promise<string[]>
```

The ids of the plans `session` supervises, in the order they were added.

<a id="interface-takePlannerMessages"></a>

**`takePlannerMessages`** · `packages/agent-factory/src/notify/plan-messages.ts:242-246` · function · ×1 files · ×1 uses

```ts
export async function takePlannerMessages(repo: string, ids: readonly string[]): Promise<void>
```

Marks the planner's messages `ids` as delivered; ids delivered already are skipped.

<a id="interface-MessageRecipient"></a>

**`MessageRecipient`** · `packages/agent-factory/src/notify/plan-messages.ts:25` · type · ×0 files · ×0 uses

```ts
export type MessageRecipient
```

Who can be addressed; `plan`: a plan record's id.
