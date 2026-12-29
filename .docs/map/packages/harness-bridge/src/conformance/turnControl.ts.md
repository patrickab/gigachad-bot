# `packages/harness-bridge/src/conformance/turnControl.ts`

Conformance tests for controlling turns: interrupting, steering, queueing and sending a message at most once.

Consumes:
- The subject's `busy`, `slowReply` and `fail` scenarios, and `stopEngine` for the restart check
- The capabilities `steer`, `queue` and, for the image-only keyed message, `images`; interrupt, the refusal of a second send and keyed sends are required of every harness

Provides:
- Proof that an interrupt ends the turn as interrupted and does nothing on an idle session
- Proof that a plain send during a running turn rejects `conflict` with the reason `running`
- Proof that a steer joins the running turn
- Proof that a failing turn does not block the queue or later sends
- Proof that a repeated `sendOnce` adds nothing and answers the first turn, while it runs, after it ended and on an engine started anew
- Proof that `sentTurn` answers null before the key is held and the turn after it

Facts:
- That a queued message runs as a turn of its own is checked by the pending-messages suite, not here
- Steer and queue tests join a slow reply, not a busy turn: nothing may be sent after an interrupted turn whose harness may not have seen it start
- How the turn queued behind a failing one ends is left open; only that it ends is required
- On an idle session, steer and queue behave like a plain send
- The restart test stops the engine under the suite's shared connection, which the tests after it keep using

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerTurnControlSuite`](#interface-registerTurnControlSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/turnControl.ts:20-257` |

<a id="interface-registerTurnControlSuite"></a>

**`registerTurnControlSuite`** · `packages/harness-bridge/src/conformance/turnControl.ts:20-257` · function · ×1 files · ×1 uses

```ts
export function registerTurnControlSuite(subject: ConformanceSubject): void
```
