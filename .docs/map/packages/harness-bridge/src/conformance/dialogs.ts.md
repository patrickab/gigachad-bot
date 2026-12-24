# `packages/harness-bridge/src/conformance/dialogs.ts`

Conformance tests for questions a harness extension asks the user: asking, answering, cancelling, replaying.

A running turn can stop at a select, confirm or input dialog until someone answers. The suite follows each kind from the request to its single end, including an interrupted turn and wrong answers.

Consumes:
- The subject's `askDialog` scenario, required where the harness declares `dialogs`; its turn replies with the answer as the harness received it

Provides:
- Proof that a dialog can be answered from another connection than the one that sees it
- Proof that a dialog ends exactly once, and as cancelled when its turn is interrupted
- Proof that a consumer following all sessions sees a dialog open and end, live and on a resume
- Proof that an answer of the wrong kind or outside the options rejects `invalid_input` and leaves the dialog open

Facts:
- `timeoutMs` is never asserted: an engine may carry the harness's timeout or not
- A cancelled dialog completes its turn; only an interrupt ends the turn as interrupted
- The all-sessions test reads up to the session's return to idle, so a missing dialog event fails at once instead of timing out

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerDialogSuite`](#interface-registerDialogSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/dialogs.ts:82-239` |

<a id="interface-registerDialogSuite"></a>

**`registerDialogSuite`** · `packages/harness-bridge/src/conformance/dialogs.ts:82-239` · function · ×1 files · ×1 uses

```ts
export function registerDialogSuite(subject: ConformanceSubject): void
```
