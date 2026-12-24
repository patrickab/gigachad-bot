# `packages/harness-bridge/src/conformance/btw.ts`

Conformance tests that asking an agent a side question or for a handoff leaves its conversation unchanged.

A side question (`btw`) gets an answer from the session's context without becoming part of it; a handoff gives the session's work as a value of a JSON schema. The suite checks both on any engine whose harness (agent program) declares them.

Consumes:
- The subject's `reply` scenario, a message that makes the harness answer a given text

Provides:
- Proof that a side question returns text and usage and leaves transcript and session summary as they were
- Proof that an answer that does not match the asked schema resolves `failed` with `output_invalid`, for side questions and handoffs
- Proof that a side question to an unknown session rejects `not_found` and an empty one `invalid_input`

Facts:
- The header comment speaks of idle or running sessions, but every test asks an idle session after one finished turn
- The failures `tool_call` and `output_missing` are not covered here
- A test of an undeclared capability returns early and shows as passed

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerBtwSuite`](#interface-registerBtwSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/btw.ts:14-73` |

<a id="interface-registerBtwSuite"></a>

**`registerBtwSuite`** · `packages/harness-bridge/src/conformance/btw.ts:14-73` · function · ×1 files · ×1 uses

```ts
export function registerBtwSuite(subject: ConformanceSubject): void
```
