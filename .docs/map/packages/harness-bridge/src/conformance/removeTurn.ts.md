# `packages/harness-bridge/src/conformance/removeTurn.ts`

Conformance tests for removing a turn, and every later one, from a session.

Removal ends the conversation before the chosen turn. The suite removes only the conversation and checks that the workspace files stay; a dry run answers what would go without changing anything.

Consumes:
- The subject's `writeFile` and `busy` scenarios and the capabilities `checkpoints` and `fileRestore`

Provides:
- Proof that the dry run and the real removal answer the same list of turns
- Proof that a removal with `restoreFiles: false` keeps the workspace files
- Proof that without `fileRestore` a removal that would restore files rejects `unsupported` and removes nothing
- Proof that removing the first turn leaves an empty session
- Proof that removing during a running turn rejects `conflict`

Invariants:
- The tests must run in order: each removal changes the one shared session the next test relies on

State:
- One session with three file-writing turns, shrunk by the tests

Facts:
- That `removeTurn` puts files back on a harness with `fileRestore` is not checked by this suite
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
| [`registerRemoveTurnSuite`](#interface-registerRemoveTurnSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/removeTurn.ts:29-126` |

<a id="interface-registerRemoveTurnSuite"></a>

**`registerRemoveTurnSuite`** · `packages/harness-bridge/src/conformance/removeTurn.ts:29-126` · function · ×1 files · ×1 uses

```ts
export function registerRemoveTurnSuite(subject: ConformanceSubject): void
```
