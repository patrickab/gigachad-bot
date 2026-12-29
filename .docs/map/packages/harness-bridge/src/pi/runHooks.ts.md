# `packages/harness-bridge/src/pi/runHooks.ts`

Runs a program's callbacks on a Pi session: at a run's end, before tool calls and between steps.

A program that embeds the engine can react to a session: send a follow-up or stop when a run ends, allow or deny tool calls, and steer or stop between steps. The callbacks live in the program's process, so this file follows the service's events and long polls and turns each callback's answer into an engine operation.

Consumes:
- The session's event stream and transcript, through the engine itself
- The service's long polls for tool calls and steps waiting for a decision

Provides:
- At most one run-end call per `turn.ended` received, in order and one at a time; none when the follower was stopped before the call's turn came or the stored transcript needed for the final text cannot be read
- An `onFollowLost` call when event following gives up because the service stays out of reach, after the run ends already received were handled
- Creating a session with its hooks registered: a failed registration tries to delete the new session and rethrows; when that deletion fails too, it is logged and the session stays
- Tool call decisions, several at once, and step decisions

Invariants:
- A session keeps its tool gate and step hook for life: attaching requires `beforeTool` and `afterStep` exactly when it was created with them
- A failing `beforeTool` denies the call, a failing `afterStep` continues, a failing `onRunEnd` counts as done

State:
- Per connection and session: one event follower, one tool call decider and one step decider, ended by close or the session's deletion, or when resuming fails for good; the follower also by a registration without `onRunEnd`

Facts:
- The follower exists only with `onRunEnd`, so `onFollowLost` without it is never called
- Registering `onRunEnd` counts as done once a call sent after the subscription on the same connection is answered: the service then holds the subscription
- Event following resumes from the last cursor, so a run end during a loss is still reported; after an expired cursor it goes on from now and misses those in between
- Registering again on the same connection replaces the hooks and keeps the running follower, unless the new hooks have no `onRunEnd`
- `stop` at a run's end interrupts the session; `continue` queues its message when a turn already runs
- The final text is the last non-blank assistant text, from the events when the follower saw the turn start, else from the stored transcript
- A denial's reason is collapsed to one line
- A tool call or step this connection could not answer stays waiting in the service and is offered to a later poll
- Following and polling resume after a lost connection and give up when more than 5 attempts in a row fail; reaching the service again ends the row
- Only the event follower calls `onFollowLost`; a decider that gives up alone only logs it
- The polling goes on while a hook decides: the service reads it as the sign that a step's client is there
- Failures are logged as `Pi session <id>: <what> failed:`; `not_found` from a service call and failed calls after a stop are not

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/client.ts`](client.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](wire/operations.ts.md)
- [`packages/harness-bridge/src/pi/wire/protocol.ts`](wire/protocol.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectionRunHooks`](#interface-ConnectionRunHooks) | class | ×1 | ×2 |  | `packages/harness-bridge/src/pi/runHooks.ts:66-164` |
| [`HookSetup`](#interface-HookSetup) | type | ×0 | ×0 | What a session's creation fixes for the hooks it can have. | `packages/harness-bridge/src/pi/runHooks.ts:41` |

<a id="interface-ConnectionRunHooks"></a>

**`ConnectionRunHooks`** · `packages/harness-bridge/src/pi/runHooks.ts:66-164` · class · ×1 files · ×2 uses

```ts
export class ConnectionRunHooks
```

<a id="interface-HookSetup"></a>

**`HookSetup`** · `packages/harness-bridge/src/pi/runHooks.ts:41` · type · ×0 files · ×0 uses

```ts
export type HookSetup
```

What a session's creation fixes for the hooks it can have.
