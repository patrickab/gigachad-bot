# `packages/harness-bridge/src/pi/service/waitingAsks.ts`

Holds the questions a Pi process waits on for one kind of run hook until a client decides them.

Tool call and step hooks run in a client's process, while Pi inside the service waits for the answer. Each of the two keeps its open asks here, and clients fetch them by long poll.

Consumes:
- The sessions' notices of a started live process, an ended turn and a deleted session
- A long-poll waiter shared by all sessions, woken at service stop

Provides:
- The session's oldest ask the caller is not already deciding, or `null` when a wait brought none
- Taking an ask to answer it; one that no longer waits rejects `not_found`
- An `onEnded` call once an ask waits no longer, for whatever reason

Invariants:
- An ask whose turn is no longer the running one is cancelled in Pi; one whose Pi process ended or whose session was deleted is dropped without an answer

State:
- The open asks in memory, in the order Pi asked them: a service restart loses them

Facts:
- The waiters are shared by all sessions, so an ask of another session ends a poll early with `null` and the client polls again
- `take` removes the ask before the caller has answered Pi, so the caller has to send the answer

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/longPoll.ts`](longPoll.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaitingAsks`](#interface-WaitingAsks) | class | ×2 | ×4 |  | `packages/harness-bridge/src/pi/service/waitingAsks.ts:21-87` |

<a id="interface-WaitingAsks"></a>

**`WaitingAsks`** · `packages/harness-bridge/src/pi/service/waitingAsks.ts:21-87` · class · ×2 files · ×4 uses

```ts
export class WaitingAsks<Content>
```
