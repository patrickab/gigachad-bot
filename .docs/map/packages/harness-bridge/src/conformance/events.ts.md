# `packages/harness-bridge/src/conformance/events.ts`

Conformance tests for the live event stream: order, resuming from a cursor, and ending cleanly.

Consumers follow a session, or all sessions, through an event stream they can resume after a disconnect. The suite checks that what they rebuild from events equals the stored transcript.

Consumes:
- The subject's `slowReply`, `reasoning` and `toolCall` scenarios; the slow reply must stream in several steps

Provides:
- Proof that replacing items by id over the item events yields the transcript's items
- Proof that a cursor resumes only its own scope kind, on any connection
- Proof that closing the engine ends an open iteration instead of failing it

Invariants:
- Item events carry whole items, never deltas
- A stream opened without a cursor yields nothing from before the call

Facts:
- Never count item updates: an engine may merge streamed updates of one item, also on a resume
- A later change of `updatedAt` alone need not be announced, so the last summary may be older there
- The all-sessions test expects only `session.updated` because it deletes nothing and opens no dialog; the scope also carries `session.deleted`, `dialog.requested` and `dialog.ended`, which the deletion and dialog suites check

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerEventSuite`](#interface-registerEventSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/events.ts:71-291` |

<a id="interface-registerEventSuite"></a>

**`registerEventSuite`** · `packages/harness-bridge/src/conformance/events.ts:71-291` · function · ×1 files · ×1 uses

```ts
export function registerEventSuite(subject: ConformanceSubject): void
```
