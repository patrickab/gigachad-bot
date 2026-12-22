# `src/conformance/checkpoints.ts`

Conformance suite for checkpoints, rewind, fork and diff over file-writing turns.

Consumes:
- scenario writeFile
- workspace files on disk

Provides:
- registerCheckpointSuite(subject)

Invariants:
- Per-test gating on checkpoints, diffs, fork and fileRestore
- Checkpoints answer one per turn, in turn order, with the same TurnIds as send
- diff against session start marks a file created in the session as added; a range from a checkpoint marks a changed file modified
- With fileRestore: rewind restores files and removes the later turns' items and checkpoints
- With checkpoints but without fileRestore: rewind with restoreFiles omitted or true rejects unsupported / fileRestore, leaving checkpoints, transcript and files unchanged
- restoreFiles false keeps the files and rewinds transcript and checkpoints, with or without fileRestore
- The not_found rewind passes restoreFiles false where the harness lacks fileRestore

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerCheckpointSuite`](#interface-registerCheckpointSuite) | function | ×1 | ×1 |  | `src/conformance/checkpoints.ts:36-186` |

<a id="interface-registerCheckpointSuite"></a>

**`registerCheckpointSuite`** · `src/conformance/checkpoints.ts:36-186` · function · ×1 files · ×1 uses

```ts
export function registerCheckpointSuite(subject: ConformanceSubject): void
```
