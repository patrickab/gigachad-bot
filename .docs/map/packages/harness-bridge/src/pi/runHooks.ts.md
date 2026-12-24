# `packages/harness-bridge/src/pi/runHooks.ts`

Runs a program's callbacks on a Pi session: when a run ends, as usage grows, and before each tool call.

A program that embeds the engine can react to a session: send a follow-up when a run ends, stop a run that uses too much, or allow and deny tool calls. The callbacks live in the program's process, so this file follows the service's events and long polls and turns each callback's answer into an engine operation.

Consumes:
- The session's event stream and transcript, through the engine itself
- The service's long polls for run usage and for tool calls waiting for a decision

Provides:
- One run-end call per ended turn, in order and one at a time
- Usage calls that never overlap and skip to the latest update
- Tool call decisions, several at once
- Creating a session with its hooks registered, or none: a failed registration deletes the new session

Invariants:
- A session keeps its tool gate for life: attaching requires a `beforeTool` hook exactly when it was created with one
- A failing `beforeTool` hook denies the call; the other hooks fall back to doing nothing

State:
- Per connection and session: one event follower and one tool call decider, ended by close or the session's deletion

Facts:
- Registration counts as done once a call sent after the subscription on the same connection is answered: the service takes frames in order, so the subscription stands by then
- A tool call this connection could not answer stays waiting in the service and is offered to the next poll of any connection
- Following resumes from the last cursor after a lost connection and gives up when more than 5 attempts in a row fail; only a received event ends the row, reaching a service again does not
- After an expired cursor it goes on from now, so run ends in between are not reported
- Registering again on the same connection replaces the hooks and keeps the running follower
- The first usage answer is only a baseline; updates from before the registration are not reported
- Failures of follow-up actions are dropped, since no caller waits for them

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/client.ts`](client.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](launch.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](service/runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectionRunHooks`](#interface-ConnectionRunHooks) | class | ×1 | ×2 |  | `packages/harness-bridge/src/pi/runHooks.ts:69-152` |

<a id="interface-ConnectionRunHooks"></a>

**`ConnectionRunHooks`** · `packages/harness-bridge/src/pi/runHooks.ts:69-152` · class · ×1 files · ×2 uses

```ts
export class ConnectionRunHooks
```
