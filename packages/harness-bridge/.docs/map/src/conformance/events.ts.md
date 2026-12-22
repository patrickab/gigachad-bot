# `src/conformance/events.ts`

Conformance suite for live and resumable event streams in session and all scopes.

Consumes:
- scenarios slowReply, reasoning, toolCall
- subject.connect() for a second connection

Provides:
- registerEventSuite(subject)

Invariants:
- Not gated on any capability
- A session stream opened before a turn starts with no replay; the first session.updated is status running
- Cursors are unique per event and resumable from another connection, so the event log is shared by connections
- A cursor from the other scope kind rejects invalid_input; an unknown session rejects not_found
- The first turn announces a harnessSessionId (no slash) in session.updated of both scopes
- The slow reply assistant item arrives as item.added then item.updated with growing text

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerEventSuite`](#interface-registerEventSuite) | function | ×1 | ×1 |  | `src/conformance/events.ts:81-301` |

<a id="interface-registerEventSuite"></a>

**`registerEventSuite`** · `src/conformance/events.ts:81-301` · function · ×1 files · ×1 uses

```ts
export function registerEventSuite(subject: ConformanceSubject): void
```
