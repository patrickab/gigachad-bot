# `packages/harness-bridge/src/conformance/structuredOutput.ts`

Conformance tests for turns that must answer with JSON matching a given schema.

Consumes:
- The subject's `reply` scenario, which sets the exact reply, also an empty one

Provides:
- Proof that a matching reply completes with the parsed value as the turn's output
- Proof that a bad reply fails `output_invalid` and an empty one `output_missing`
- Proof that the awaited result and the turn's end event agree

Facts:
- A turn sent without a schema must lack the output field entirely, even when its reply is valid JSON

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerStructuredOutputSuite`](#interface-registerStructuredOutputSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/structuredOutput.ts:19-78` |

<a id="interface-registerStructuredOutputSuite"></a>

**`registerStructuredOutputSuite`** · `packages/harness-bridge/src/conformance/structuredOutput.ts:19-78` · function · ×1 files · ×1 uses

```ts
export function registerStructuredOutputSuite(subject: ConformanceSubject): void
```
