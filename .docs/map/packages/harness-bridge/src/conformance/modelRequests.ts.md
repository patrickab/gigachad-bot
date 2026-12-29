# `packages/harness-bridge/src/conformance/modelRequests.ts`

Conformance tests that an engine reports every model request of a turn, also of failed and interrupted ones.

Consumes:
- The conformance subject: its `toolCall`, `fail` and `reportUsage` scenarios, its model and `reportsTurnUsage`
- The declared capability `modelRequests`: without it every test returns early and passes

Provides:
- Proof that each request is announced once as `model.request`, before the tool results of its calls, and equals what `modelRequests` answers
- Proof that the requests of a completed turn sum to its usage, where the subject reports turn usage
- Proof of paging by `cursor` and `skip`, of `invalid_input` for both together and of `not_found` for an unknown session

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerModelRequestSuite`](#interface-registerModelRequestSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/modelRequests.ts:22-113` |

<a id="interface-registerModelRequestSuite"></a>

**`registerModelRequestSuite`** · `packages/harness-bridge/src/conformance/modelRequests.ts:22-113` · function · ×1 files · ×1 uses

```ts
export function registerModelRequestSuite(subject: ConformanceSubject): void
```
