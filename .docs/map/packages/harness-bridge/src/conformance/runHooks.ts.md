# `packages/harness-bridge/src/conformance/runHooks.ts`

Conformance tests for callbacks on a run: at its end, on token usage and before tool calls that can write.

Run hooks let a consumer continue or stop an agent, end it on usage, and allow or deny tool calls. The suite checks them on sessions created with hooks and on hooks attached later from another connection, with a guard on file paths as the example.

Consumes:
- The subject's `reportUsage` scenario, and `readFile` plus a named read tool where the harness declares `toolHooks`

Provides:
- Proof that a tool hook fails closed: a throwing decision denies the call, and a call without a registered decision waits
- Proof that run-end and usage hooks fail open: a throw counts as done or continue
- Proof that the hook sees a file-writing call whole, with absolute paths of what it writes

Invariants:
- Whether tool calls are gated is fixed when a session is created: attaching a tool hook to an ungated session, or hooks without one to a gated session, rejects `invalid_input`
- Usage hook calls never overlap within a session

Facts:
- Read-only tools reach the decision only when `alsoTools` names them by the harness's own name
- The harness's approval mechanism behind a gated call must not leak as a dialog or `native` item
- Some checks prove that nothing happens by waiting a fixed time (no interrupt, no decision), so shortening those waits weakens them
- A denial reason spanning lines arrives in the tool result as one line

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerRunHookSuite`](#interface-registerRunHookSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/runHooks.ts:118-514` |

<a id="interface-registerRunHookSuite"></a>

**`registerRunHookSuite`** · `packages/harness-bridge/src/conformance/runHooks.ts:118-514` · function · ×1 files · ×1 uses

```ts
export function registerRunHookSuite(subject: ConformanceSubject): void
```
