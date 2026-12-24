# `packages/harness-bridge/src/conformance/harnesses.ts`

Conformance tests for the engine's list of available harnesses, their models and capabilities.

Most of the other suites read the harness's capabilities from this list to decide what to test.

Consumes:
- The harness and model ids the subject names

Provides:
- Proof that the subject's harness is listed with the subject's model
- Proof that no listed harness, not only the subject's, declares a capability the engine lacks

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerHarnessSuite`](#interface-registerHarnessSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/harnesses.ts:7-26` |

<a id="interface-registerHarnessSuite"></a>

**`registerHarnessSuite`** · `packages/harness-bridge/src/conformance/harnesses.ts:7-26` · function · ×1 files · ×1 uses

```ts
export function registerHarnessSuite(subject: ConformanceSubject): void
```
