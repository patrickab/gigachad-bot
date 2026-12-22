# `src/conformance/removeTurn.ts`

Conformance suite for removeTurn on a harness declaring checkpoints.

Consumes:
- scenarios writeFile and busy
- workspace files on disk

Provides:
- registerRemoveTurnSuite(subject)

Invariants:
- Tests share one three-turn session and run in order, each removal changing it
- Removing the first turn must leave the transcript with no items at all (toEqual [])
- With fileRestore: removals omit restoreFiles and must restore files to the session's start state, so the workspace needs a baseline the engine can restore to
- Without fileRestore: a non-dry-run removal with restoreFiles omitted or true rejects unsupported / fileRestore and removes nothing; removals then run with restoreFiles false and leave the files as they are
- A dry run is called without restoreFiles on every harness

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerRemoveTurnSuite`](#interface-registerRemoveTurnSuite) | function | ×1 | ×1 |  | `src/conformance/removeTurn.ts:33-149` |

<a id="interface-registerRemoveTurnSuite"></a>

**`registerRemoveTurnSuite`** · `src/conformance/removeTurn.ts:33-149` · function · ×1 files · ×1 uses

```ts
export function registerRemoveTurnSuite(subject: ConformanceSubject): void
```
