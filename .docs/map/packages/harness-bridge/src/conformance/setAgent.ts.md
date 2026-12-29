# `packages/harness-bridge/src/conformance/setAgent.ts`

Conformance tests for replacing the agent definition of an existing session.

A session's prompt, tools, skills and context files can be swapped after creation. The suite checks when the new definition takes effect and that invalid ones are refused.

Consumes:
- The marked definitions, their check and the refused parts of the definitions suite
- The subject's optional `closeIdleProcess`, which ends an idle harness process as the engine would

Provides:
- Proof that a refused tool or context file gives the same code, field, harness and capability as at session creation
- Proof that invalid Pi extras reject `invalid_input` on a subject that reads them, and that the old definition stays after the refusals
- Proof that forks and the context breakdown follow the new definition
- Proof that a session's tool-call hook survives the replacement

Facts:
- A harness process running a turn keeps its old setup until it ends; an idle one may too, though the Pi engine closes it itself; without `closeIdleProcess` the check on a session that already ran is skipped
- The new definition must fully replace the old: none of the old markers may remain

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/definitions.ts`](definitions.ts.md)
- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerSetAgentSuite`](#interface-registerSetAgentSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/setAgent.ts:37-159` |

<a id="interface-registerSetAgentSuite"></a>

**`registerSetAgentSuite`** · `packages/harness-bridge/src/conformance/setAgent.ts:37-159` · function · ×1 files · ×1 uses

```ts
export function registerSetAgentSuite(subject: ConformanceSubject): void
```
