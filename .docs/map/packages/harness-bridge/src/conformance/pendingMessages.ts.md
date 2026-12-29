# `packages/harness-bridge/src/conformance/pendingMessages.ts`

Conformance tests for messages waiting to be read: queued follow-ups and steers sent into a running turn.

A user can send messages while the agent works; until the harness reads them they are listed as pending. The suite checks the list, its live announcements, that a queued message runs as a turn of its own, and that an interrupt drops what is waiting.

Consumes:
- The capabilities `steer` and `queue`
- The subject's `holdSteer` scenario, without which the steer tests are skipped

Provides:
- Proof that a pending message is listed until its turn starts or the harness reads it
- Proof that a queued message runs as the next turn after the running one ends, and that a resume replays the pending changes
- Proof that an interrupt empties the list and announces it, and that a dropped message starts no turn and never reaches the conversation

Invariants:
- Wait for the announcement before reading the list: a read right after the send races the harness's own record

Facts:
- A steer that the harness reads at once is pending too briefly to observe, hence `holdSteer`
- The steer is sent only after the scenario's first assistant message: earlier the engine may park it as a queued turn

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerPendingMessageSuite`](#interface-registerPendingMessageSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/pendingMessages.ts:25-177` |

<a id="interface-registerPendingMessageSuite"></a>

**`registerPendingMessageSuite`** · `packages/harness-bridge/src/conformance/pendingMessages.ts:25-177` · function · ×1 files · ×1 uses

```ts
export function registerPendingMessageSuite(subject: ConformanceSubject): void
```
