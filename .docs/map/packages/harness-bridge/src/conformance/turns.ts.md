# `packages/harness-bridge/src/conformance/turns.ts`

Conformance tests for turns run to their end: their result, their token usage and the session's usage sums.

Consumes:
- The subject's `reportsTurnUsage` flag, which decides whether token counts or null are expected
- The subject's scenarios for a reply, a slow reply, a failing and a busy turn

Provides:
- Proof that a session is idle, unarchived, unpinned and titled after its first turn
- Proof that the awaited result and the turn's end event are equal, usage included
- Proof that the session sums equal the added usages of its turns, without the running, failed and interrupted ones

Facts:
- A harness that does not report token counts must answer null usage for a turn, but zeros and a null cost for the session sums
- The first tests send plain text instead of a scenario, so a subject's harness must complete on a message it does not recognise
- No scenario holds a turn between two finished steps; that case of the session sums is tested for Pi only, in `test/pi/turnControl.test.ts`

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerTurnSuite`](#interface-registerTurnSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/turns.ts:12-81` |

<a id="interface-registerTurnSuite"></a>

**`registerTurnSuite`** · `packages/harness-bridge/src/conformance/turns.ts:12-81` · function · ×1 files · ×1 uses

```ts
export function registerTurnSuite(subject: ConformanceSubject): void
```
