# `packages/agent-factory/src/wave/coder-delivery.ts`

Puts what is said to a coder into its message pool and gets the coder's task to take it up.

Messages from the owner, a supervisor or the orchestrator to a coder (an agent working one task) are stored in the pools, not handed to its process. The task actions and the tool server come here to store one, signal the live runner or start a runner for a task at rest, and hand the text to a runner of an older release, which fetches nothing.

Consumes:
- The message pools through their client: posting, open questions, waiting messages
- The task lock, the live runners and whether a user's Pi holds the task
- The task's session state: the question its coder waits on and the messages already handled
- The rule whether a message takes up a task at rest (`task/coder-messages.ts`)

Provides:
- Saying a text to the coder of a started task, as the answer to its open question if it has one
- A plain pool message to the orchestrator when the owner or a supervisor speaks to a coder of its wave
- Delivery of what waits at a coder's address, safe to call repeatedly
- The return of undelivered messages for a coder that ended, best effort

Facts:
- `task/thread-task.ts` is imported only when a resting task is started for a message: it is large, and every read of the tasks reaches this file, so keep it out of the static imports
- A task without a record gets nothing here: asking the pools for its waiting messages is what makes them return those of a dropped or deleted task
- When another process holds the task lock, sayToTask polls every 50 ms up to the runner start wait and then returns without error: the message stays in the pool for the tool server's look
- The handover to an older runner runs after the call returns in deliverToCoderPost; a per-process set keeps a second one from starting
- A message already in the task's handled list starts no further run

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/message-host.ts`](../agents/message-host.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/coder-messages.ts`](../task/coder-messages.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/coder-seat.ts`](coder-seat.ts.md)
- [`packages/agent-factory/src/wave/older-coders.ts`](older-coders.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Speaker`](#interface-Speaker) | type | ×1 | ×3 | Who says something to a coder through a factory action. | `packages/agent-factory/src/wave/coder-delivery.ts:37` |
| [`deliverToCoderPost`](#interface-deliverToCoderPost) | function | ×1 | ×2 | Has the task of the coder at `address` take what waits there. A task without a record gets it at its start. A handover… | `packages/agent-factory/src/wave/coder-delivery.ts:98-112` |
| [`returnMessagesOfEnded`](#interface-returnMessagesOfEnded) | function | ×1 | ×2 | Sends back at once what still waits for a coder that ended. Best effort: the tool server's look does it as well. | `packages/agent-factory/src/wave/coder-delivery.ts:178-185` |
| [`sayToCoder`](#interface-sayToCoder) | function | ×1 | ×1 | Stores `text` in the coder's pool from its partner's address and tells an orchestrator that did not write it itself.… | `packages/agent-factory/src/wave/coder-delivery.ts:65-70` |
| [`sayToStartedCoder`](#interface-sayToStartedCoder) | function | ×1 | ×1 | Says `text` to the coder of a started task, the answer to the question it waits with if any; its pool has it then. | `packages/agent-factory/src/wave/coder-delivery.ts:54-59` |
| [`sayToTask`](#interface-sayToTask) | function | ×1 | ×1 | Says `text` to the coder of a started task, the answer to the question it waits with if any, and has the task take it.… | `packages/agent-factory/src/wave/coder-delivery.ts:46-51` |

<a id="interface-Speaker"></a>

**`Speaker`** · `packages/agent-factory/src/wave/coder-delivery.ts:37` · type · ×1 files · ×3 uses

```ts
export type Speaker
```

Who says something to a coder through a factory action.

<a id="interface-deliverToCoderPost"></a>

**`deliverToCoderPost`** · `packages/agent-factory/src/wave/coder-delivery.ts:98-112` · function · ×1 files · ×2 uses

```ts
export async function deliverToCoderPost(address: PostAddress, post: CoderPost, onHandoverError: (error: unknown) => void): Promise<void>
```

Has the task of the coder at `address` take what waits there. A task without a record gets it at its start. A handover
to a runner of an older release goes on after the call, its failure told to `onHandoverError`.

<a id="interface-returnMessagesOfEnded"></a>

**`returnMessagesOfEnded`** · `packages/agent-factory/src/wave/coder-delivery.ts:178-185` · function · ×1 files · ×2 uses

```ts
export async function returnMessagesOfEnded(post: PostAddress): Promise<void>
```

Sends back at once what still waits for a coder that ended. Best effort: the tool server's look does it as well.

<a id="interface-sayToCoder"></a>

**`sayToCoder`** · `packages/agent-factory/src/wave/coder-delivery.ts:65-70` · function · ×1 files · ×1 uses

```ts
export async function sayToCoder(seat: CoderSeat, text: string, speaker: Speaker, question?: MessageId | null): Promise<void>
```

Stores `text` in the coder's pool from its partner's address and tells an orchestrator that did not write it itself.
`question`: as `say` takes it.

<a id="interface-sayToStartedCoder"></a>

**`sayToStartedCoder`** · `packages/agent-factory/src/wave/coder-delivery.ts:54-59` · function · ×1 files · ×1 uses

```ts
export async function sayToStartedCoder(record: TaskRecord, text: string, speaker: Speaker): Promise<CoderSeat>
```

Says `text` to the coder of a started task, the answer to the question it waits with if any; its pool has it then.

<a id="interface-sayToTask"></a>

**`sayToTask`** · `packages/agent-factory/src/wave/coder-delivery.ts:46-51` · function · ×1 files · ×1 uses

```ts
export async function sayToTask(record: TaskRecord, text: string, speaker: Speaker, env: RunnerEnv | undefined): Promise<void>
```

Says `text` to the coder of a started task, the answer to the question it waits with if any, and has the task take it.
Throws when the runner it needs does not start; the message stays in the pool then. A lock held without a runner for
longer than `RUNNER_START_WAIT_MS` leaves the message to the tool server's look.
