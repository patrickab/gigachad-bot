# `packages/harness-bridge/src/conformance/contextBreakdown.ts`

Conformance tests for how a session's used context tokens are split into prompt, tools, skills and conversation.

The breakdown shows what fills a session's context window. The suite checks it before any turn, after a turn (where an engine may estimate the parts) and after the harness reported its own counts, which must then replace the estimates.

Consumes:
- The capability `contextUsage`; the test of reported counts also needs the subject's `reportContextUsage` scenario

Provides:
- Proof that the breakdown's used and window tokens equal what `contextUsage` answers
- Proof that reported parts and rows read `estimated: false`, with rows ordered largest first

Invariants:
- Rows of built-in tools and skills sum to at most the part they belong to; skills count within the system prompt

Facts:
- The parts are only checked to fit the used tokens when the conversation part is above zero
- The definition never lists `browser`, which would add an MCP server to the expected ones
- Estimated rows must name exactly the definition's tools and skills; reported rows only have to exist, as the harness names them
- A reported context file is sized not by an arbitrary count but as the labelled `<project_instructions>` block the agent gets it in, at 4 characters per token

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerContextBreakdownSuite`](#interface-registerContextBreakdownSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/contextBreakdown.ts:26-179` |

<a id="interface-registerContextBreakdownSuite"></a>

**`registerContextBreakdownSuite`** · `packages/harness-bridge/src/conformance/contextBreakdown.ts:26-179` · function · ×1 files · ×1 uses

```ts
export function registerContextBreakdownSuite(subject: ConformanceSubject): void
```
