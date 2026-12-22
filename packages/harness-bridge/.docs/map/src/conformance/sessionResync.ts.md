# `src/conformance/sessionResync.ts`

Conformance suite for resyncNative on imported sessions.

Consumes:
- subject.nativeSession.appendExchange and continuedFile
- scenarios revealConversation, busy, reply

Provides:
- registerSessionResyncSuite(subject)

Invariants:
- All tests return early unless resyncSessions is declared
- Refusals are conflict running, conflict diverged, invalid_input (original removed, session not imported), not_found, each leaving transcript and continued file bytes unchanged
- The resynced exchange appears as exactly one user item then one assistant item after the earlier transcript items, and in the next turn's conversation after the file's two earlier messages

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerSessionResyncSuite`](#interface-registerSessionResyncSuite) | function | ×1 | ×1 |  | `src/conformance/sessionResync.ts:32-215` |

<a id="interface-registerSessionResyncSuite"></a>

**`registerSessionResyncSuite`** · `src/conformance/sessionResync.ts:32-215` · function · ×1 files · ×1 uses

```ts
export function registerSessionResyncSuite(subject: ConformanceSubject): void
```
