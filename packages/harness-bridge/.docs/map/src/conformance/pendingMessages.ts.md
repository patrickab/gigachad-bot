# `src/conformance/pendingMessages.ts`

Conformance suite for pendingMessages and pending.updated events of queued follow-ups and held steers.

Consumes:
- scenarios slowReply, busy, holdSteer (optional)
- a second connection to resume events from a cursor
- readEvents from subject.ts: reads a session's events on demand (`until`, `seen`, `close`)

Provides:
- registerPendingMessageSuite(subject)

Invariants:
- Queue tests run when the harness declares queue; steer tests need steer and scenario holdSteer
- The steer is sent only after the scenario's first assistant item.added, because before the harness turn starts the engine may park a steer as a queued turn
- Each listing is awaited as its pending.updated event before pendingMessages is read
- An idle-session empty-list test runs when steer or queue is declared

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerPendingMessageSuite`](#interface-registerPendingMessageSuite) | function | ×1 | ×1 |  | `src/conformance/pendingMessages.ts:21-155` |

<a id="interface-registerPendingMessageSuite"></a>

**`registerPendingMessageSuite`** · `src/conformance/pendingMessages.ts:21-155` · function · ×1 files · ×1 uses

```ts
export function registerPendingMessageSuite(subject: ConformanceSubject): void
```
