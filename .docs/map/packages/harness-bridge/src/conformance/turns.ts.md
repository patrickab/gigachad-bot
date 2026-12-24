# `packages/harness-bridge/src/conformance/turns.ts`

Conformance tests for turns run to their end: their result, their token usage and the session's state afterwards.

Consumes:
- The subject's `reportsTurnUsage` flag, which decides whether token counts or null are expected
- The subject's reply, fail, busy and slow-reply scenarios, for the tests of a session's summed usage

Provides:
- Proof that a session is idle, unarchived, unpinned and titled after its first turn
- Proof that the awaited result and the turn's end event are equal, usage included
- Proof that a session's summed usage equals its completed turns' usages, with failed, interrupted and running turns counting nothing

Facts:
- The single-turn tests send plain text instead of a scenario, so a subject's harness must complete on a message it does not recognise
- A turn caught between two finished steps is not tested here: no scenario can hold a turn there

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerTurnSuite`](#interface-registerTurnSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/turns.ts:21-146` |

<a id="interface-registerTurnSuite"></a>

**`registerTurnSuite`** · `packages/harness-bridge/src/conformance/turns.ts:21-146` · function · ×1 files · ×1 uses

```ts
export function registerTurnSuite(subject: ConformanceSubject): void
```
