# `packages/harness-bridge/src/conformance/events.ts`

Conformance tests for the live event stream: order, resuming from a cursor, and ending cleanly.

Consumers follow a session, or all sessions, through an event stream they can resume after a disconnect. The suite checks that what they rebuild from events equals the stored transcript.

Consumes:
- The subject's `slowReply`, `reasoning` and `toolCall` scenarios; the slow reply must stream in several steps

Provides:
- Proof that merging the item events, added text (`item.appended`) included, yields the transcript's items
- Proof that a streamed assistant item ends with a whole `item.updated` equal to the stored item
- Proof that a session's cursor resumes on another connection, and that a cursor of the other scope kind rejects `invalid_input`
- Proof that a first turn announces the harness's own session id in both scopes
- Proof that closing the engine ends an open iteration instead of failing it

Invariants:
- A growing item may arrive as `item.updated` (whole) or `item.appended` (only the added text): the tests accept both
- A stream opened without a cursor yields no stored event from before the call; live values standing at that moment do come first
- Each stored event of a session has a cursor of its own; a live event carries the cursor of the last stored event, which with the Pi engine may be another session's

Facts:
- Never count item updates: an engine may merge streamed updates of one item, also on a resume
- Live events (activity, running tool output) are filtered out before cursors and replays are compared, since no replay holds them
- A later change of `updatedAt` alone need not be announced, so the last summary may be older there
- The all-sessions test accepts only `session.updated`, so a dialog or a deletion in any session of the engine during it fails the test, though the contract allows those events in that scope

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerEventSuite`](#interface-registerEventSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/events.ts:70-297` |

<a id="interface-registerEventSuite"></a>

**`registerEventSuite`** · `packages/harness-bridge/src/conformance/events.ts:70-297` · function · ×1 files · ×1 uses

```ts
export function registerEventSuite(subject: ConformanceSubject): void
```
