# `packages/harness-bridge/src/pi/runHooks.ts`

Runs a program's callbacks on a Pi session: when a run ends, as usage grows, and before each tool call.

A program that embeds the engine can react to a session: send a follow-up when a run ends, stop a run that uses too much, or allow and deny tool calls. The callbacks live in the program's process, so this file follows the service's events and long polls and turns each callback's answer into an engine operation.

Consumes:
- The session's event stream and transcript, through the engine itself
- The service's long polls for run usage and for tool calls waiting for a decision
- The service's position of now in the session's events, asked before the first subscription

Provides:
- One run-end call per `turn.ended` it receives, in order and one at a time
- Usage calls that never overlap and skip to the latest update
- Tool call decisions, several at once
- Creating a session with its hooks registered, or none: a failed registration deletes the new session and rethrows the failure

Invariants:
- A session keeps its tool gate for life: attaching requires a `beforeTool` hook exactly when it was created with one
- A failing `beforeTool` hook denies the call; the other hooks fall back to doing nothing

State:
- Per connection and session: one event follower and one tool call decider, ended by close or the session's deletion, or when resuming fails for good

Facts:
- Registering a run-end or usage hook counts as done once a call sent after the subscription on the same connection is answered: the service then holds the subscription
- A tool call this connection could not answer stays waiting in the service, its tool not run, and is offered to the next poll of any connection
- Event following and tool call polling resume after a lost connection and give up when more than 5 attempts in a row fail; reaching a service again ends the row, since services can be replaced several times without any event
- Event following resumes from the last cursor, before the first event from the position asked ahead of the subscription, so a run end during the loss is still reported; after an expired cursor it goes on from now and misses those in between
- A failed usage poll is not retried: `onUsage` stays silent until the next turn starts or hooks are registered again, so a usage limit is not enforced for the rest of that run
- Registering again on the same connection replaces the hooks and keeps the running follower
- The first usage answer is only a baseline; updates from before the registration are not reported
- Stopping at a run's end interrupts the session, which also drops its pending messages
- The final text comes from the events when the follower saw the turn start, else from the stored transcript
- Failures of follow-up actions are dropped, since no caller waits for them
- An older busy service that cannot tell its position is followed from now: a connection lost before the first event then misses the run ends in between

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/client.ts`](client.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](launch.ts.md)
- [`packages/harness-bridge/src/pi/service/protocol.ts`](service/protocol.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](service/runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectionRunHooks`](#interface-ConnectionRunHooks) | class | ×1 | ×2 |  | `packages/harness-bridge/src/pi/runHooks.ts:73-156` |

<a id="interface-ConnectionRunHooks"></a>

**`ConnectionRunHooks`** · `packages/harness-bridge/src/pi/runHooks.ts:73-156` · class · ×1 files · ×2 uses

```ts
export class ConnectionRunHooks
```
