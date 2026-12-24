# `packages/harness-bridge/src/conformance/removeTurn.ts`

Conformance tests for removing a turn, and every later one, from a session.

Removal ends the conversation before the chosen turn and, where the harness can, puts the workspace files back. A dry run answers what would go without changing anything.

Consumes:
- The subject's `writeFile` scenario and the capabilities `checkpoints` and `fileRestore`

Provides:
- Proof that the dry run and the real removal answer the same list of turns
- Proof that removing the first turn leaves an empty session
- Proof that removing during a running turn rejects `conflict`

Invariants:
- The tests must run in order: each removal changes the one shared session the next test relies on

State:
- One session with three file-writing turns, shrunk by the tests

Facts:
- Without `fileRestore`, a removal with default options rejects `unsupported`; a caller must pass `restoreFiles: false`
- A dry run needs no `fileRestore`, even with default file options

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerRemoveTurnSuite`](#interface-registerRemoveTurnSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/removeTurn.ts:33-149` |

<a id="interface-registerRemoveTurnSuite"></a>

**`registerRemoveTurnSuite`** · `packages/harness-bridge/src/conformance/removeTurn.ts:33-149` · function · ×1 files · ×1 uses

```ts
export function registerRemoveTurnSuite(subject: ConformanceSubject): void
```
