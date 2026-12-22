# `src/conformance/contextEdits.ts`

Conformance suite for context_folded and context_pruned items, live and stored.

Consumes:
- scenarios foldContext and pruneContext

Provides:
- registerContextEditSuite(subject)

Invariants:
- Gated per test on contextPrune or contextFold
- A resolved fold or prune record leaves no tool_call or tool_result item in the turn; the prune test expects exactly two tool calls and results from the scenario and freedTokensEstimated true

Facts:
- The t3 adapter's fallback for a fold in a rewound session that no longer resolves (stays a tool_call / tool_result pair) is tested in test/t3/forkBehaviour.test.ts, not here

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerContextEditSuite`](#interface-registerContextEditSuite) | function | ×1 | ×1 |  | `src/conformance/contextEdits.ts:20-146` |

<a id="interface-registerContextEditSuite"></a>

**`registerContextEditSuite`** · `src/conformance/contextEdits.ts:20-146` · function · ×1 files · ×1 uses

```ts
export function registerContextEditSuite(subject: ConformanceSubject): void
```
