# `packages/harness-bridge/src/conformance/transcript.ts`

Conformance tests for reading a session's stored conversation: order, tool results, ids and paging.

Consumes:
- The subject's `reasoning` and `toolCall` scenarios, the latter also failing

Provides:
- Proof that items come oldest first and each turn opens with the user's message as sent
- Proof that a tool call is followed by its result with the same call id and the right error flag
- Proof that item ids are unique in the session and stable across reads
- Proof that paging yields every item once in the same order
- Proof that `skip` leaves out the first items, and that a negative one or one with a cursor rejects `invalid_input`

State:
- Two sessions played once before the tests and only read by them

Facts:
- Item kinds the suite does not check, such as `native`, may sit between the checked ones
- The failing tool call has a session of its own, so each session's tool items belong to one call

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerTranscriptSuite`](#interface-registerTranscriptSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/transcript.ts:25-147` |

<a id="interface-registerTranscriptSuite"></a>

**`registerTranscriptSuite`** · `packages/harness-bridge/src/conformance/transcript.ts:25-147` · function · ×1 files · ×1 uses

```ts
export function registerTranscriptSuite(subject: ConformanceSubject): void
```
