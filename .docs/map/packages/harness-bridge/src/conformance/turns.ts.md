# `packages/harness-bridge/src/conformance/turns.ts`

Conformance tests for the basic case: one message runs to completion and reports its token usage.

Consumes:
- The subject's `reportsTurnUsage` flag, which decides whether token counts or null are expected

Provides:
- Proof that a session is idle, unarchived, unpinned and titled after its first turn
- Proof that the awaited result and the turn's end event are equal, usage included

Facts:
- A harness that does not report token counts must answer null usage, not zeros
- It sends plain text instead of a scenario, so a subject's harness must complete on a message it does not recognise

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
