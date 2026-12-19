# `ts/notes/status.ts`

The single rule deciding a file's note state from content hashes and imports.

Pure, no I/O.

Consumes:
- NoteBaseline (ts/notes/versions.ts)
- FileStatus, ContentHash (ts/notes/types.ts)

Provides:
- fileStatus(file, baseline, contentHashes) -> FileStatus
- FileFacts type

Invariants:
- No baseline: current with a header comment, else unexplored
- Content hash differing from the baseline: stale
- Same content but a changed or newly added direct import: check, with sorted changedImports
- A path absent from contentHashes counts as changed
- No commit is compared; only content decides

## Directory

- [`ts/notes/`](../notes.md)

## Imports

- [`ts/notes/types.ts`](types.ts.md)
- [`ts/notes/versions.ts`](versions.ts.md)

## Imported by

- [`ts/notes/read.ts`](read.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fileStatus`](#interface-fileStatus) | function | ×1 | ×1 | The state of a file from the baseline of its latest note (null: no note). | `ts/notes/status.ts:25-35` |
| [`FileFacts`](#interface-FileFacts) | interface | ×0 | ×0 | A file of the read as the rule needs it. | `ts/notes/status.ts:12-18` |

<a id="interface-fileStatus"></a>

**`fileStatus`** · `ts/notes/status.ts:25-35` · function · ×1 files · ×1 uses

```ts
export function fileStatus(
  file: FileFacts,
  baseline: NoteBaseline | null,
  contentHashes: ReadonlyMap<string, ContentHash>,
): FileStatus
```

The state of a file from the baseline of its latest note (null: no note).

`contentHashes` maps each path of the baseline's and the current imports that has content now to its hash.

<a id="interface-FileFacts"></a>

**`FileFacts`** · `ts/notes/status.ts:12-18` · interface · ×0 files · ×0 uses

```ts
export interface FileFacts
```

A file of the read as the rule needs it.
