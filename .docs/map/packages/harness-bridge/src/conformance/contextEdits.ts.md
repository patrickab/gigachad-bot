# `packages/harness-bridge/src/conformance/contextEdits.ts`

Conformance tests for transcript entries recording that a harness folded or pruned its context.

A fold replaces a range of turns by a summary; a prune drops tool outputs from the context. The suite checks that both appear as items of their own, the same live and stored, and never as tool calls.

Consumes:
- The subject's `foldContext` and `pruneContext` scenarios, required where the harness declares `contextFold` or `contextPrune`

Provides:
- Proof that a fold's range ends point at transcript items of the turns it names
- Proof that a later fold over an earlier one lists it as a child with its title and ledger
- Proof that a prune names the pruned calls and frees tokens, marked as estimated

Invariants:
- The last live version of a fold or prune item equals the stored one
- A tool item seen live must also be stored as one of the turn's own: an engine may not show the fold or prune record as a tool call first and replace it later

Facts:
- Fold scenarios count turns from 1 and include the running turn, so the turn that makes the fold can be the end of its range
- Two folds are requested in one turn by sending one message with several text parts

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerContextEditSuite`](#interface-registerContextEditSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/contextEdits.ts:26-152` |

<a id="interface-registerContextEditSuite"></a>

**`registerContextEditSuite`** · `packages/harness-bridge/src/conformance/contextEdits.ts:26-152` · function · ×1 files · ×1 uses

```ts
export function registerContextEditSuite(subject: ConformanceSubject): void
```
