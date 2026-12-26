# `packages/harness-bridge/src/pi/runHooks.ts`

Runs a program's callbacks on a Pi session: at a run's end, as usage grows, before tool calls and between steps.

A program that embeds the engine can react to a session: send a follow-up when a run ends, stop a run that uses too much, or allow and deny tool calls. The callbacks live in the program's process, so this file follows the service's events and long polls and turns each callback's answer into an engine operation.

Consumes:
- The session's event stream and transcript, through the engine itself
- The service's long polls for run usage and for tool calls and steps waiting for a decision

Provides:
- At most one run-end call per `turn.ended` it receives, in order and one at a time; none when the follower was stopped before the call's turn came or the stored transcript needed for the final text cannot be read
- An `onFollowLost` call when event following gives up because the service stays out of reach, after the run ends already received were handled
- Usage calls that never overlap and skip to the latest update
- Creating a session with its hooks registered: a failed registration tries to delete the new session and rethrows the failure; when that deletion fails too, the session stays
- Tool call decisions, several at once, and step decisions

Invariants:
- A session keeps its tool gate and step hook for life: attaching requires `beforeTool` and `afterStep` exactly when it was created with them
- A failing `beforeTool` hook denies the call; a failing `afterStep` continues; the other hooks fall back to doing nothing

State:
- Per connection and session: one event follower, one tool call decider and one step decider, ended by close or the session's deletion, or when resuming fails for good; the follower also by a registration without run-end and usage hooks

Facts:
- Registering a run-end or usage hook counts as done once a call sent after the subscription on the same connection is answered: the service then holds the subscription
- Event following resumes from the last cursor, so a run end during the loss is still reported; before its first event, or after an expired cursor, it goes on from now and misses those in between
- A failed usage poll is not retried: `onUsage` stays silent until the next turn starts or hooks are registered again, so a usage limit is not enforced for the rest of that run
- Registering again on the same connection replaces the hooks and keeps the running follower, unless the new hooks have neither a run-end nor a usage hook
- The first usage answer is only a baseline; updates from before the registration are not reported
- Stopping at a run's end interrupts the session, which also drops its pending messages
- The final text comes from the events when the follower saw the turn start, else from the stored transcript
- Failures of follow-up actions are dropped, since no caller waits for them
- A tool call or step this connection could not answer stays waiting in the service and is offered to the next poll of any connection
- Event following and the deciders' polling resume after a lost connection and give up when more than 5 attempts in a row fail; reaching a service again ends the row, since services can be replaced several times without any event
- Only the event follower reports giving up; a decider that gives up alone reports nothing
- The polling goes on while a hook decides: the service reads it as the sign that a step's client is there
- Attaching reads `outdated` from a hook's check as "not hooked", so hooks an older, still busy service does have can be attached to it

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/client.ts`](client.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](launch.ts.md)
- [`packages/harness-bridge/src/pi/service/protocol.ts`](service/protocol.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](service/runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](service/stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectionRunHooks`](#interface-ConnectionRunHooks) | class | ×1 | ×2 |  | `packages/harness-bridge/src/pi/runHooks.ts:96-200` |
| [`HookSetup`](#interface-HookSetup) | type | ×0 | ×0 | What a session's creation fixes for the hooks it can have. | `packages/harness-bridge/src/pi/runHooks.ts:76` |

<a id="interface-ConnectionRunHooks"></a>

**`ConnectionRunHooks`** · `packages/harness-bridge/src/pi/runHooks.ts:96-200` · class · ×1 files · ×2 uses

```ts
export class ConnectionRunHooks
```

<a id="interface-HookSetup"></a>

**`HookSetup`** · `packages/harness-bridge/src/pi/runHooks.ts:76` · type · ×0 files · ×0 uses

```ts
export type HookSetup
```

What a session's creation fixes for the hooks it can have.
