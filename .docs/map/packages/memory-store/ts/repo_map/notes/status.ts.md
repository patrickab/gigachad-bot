# `packages/memory-store/ts/repo_map/notes/status.ts`

Decides whether a file's own note is current, stale, to be checked or missing; a moved file's note skips this rule.

Readers trust or distrust a note by this state. It compares contents and never commits, so a rebase or amend that leaves the content alone changes no state.

Consumes:
- The hashes a note was written or confirmed against, and the hashes of the file and its imports now

Provides:
- The state of a file and, for check, the imported files that changed

Invariants:
- Pure: no file access
- A change of the file itself wins over changed imports: stale is decided before check
- Only direct imports count

Facts:
- A file without a note is current when it has a header comment, so current does not mean that a note exists
- An import that is gone or has no content counts as changed; so does an import added since the note, while an import that was dropped but is unchanged does not

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/repo_map/notes/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](versions.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/notes/read.ts`](read.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fileStatus`](#interface-fileStatus) | function | ×1 | ×1 | The state of a file from the baseline of the note its read shows (null: no note). | `packages/memory-store/ts/repo_map/notes/status.ts:25-35` |
| [`FileFacts`](#interface-FileFacts) | interface | ×0 | ×0 | A file of the read as the rule needs it. | `packages/memory-store/ts/repo_map/notes/status.ts:12-18` |

<a id="interface-fileStatus"></a>

**`fileStatus`** · `packages/memory-store/ts/repo_map/notes/status.ts:25-35` · function · ×1 files · ×1 uses

```ts
export function fileStatus(
  file: FileFacts,
  baseline: NoteBaseline | null,
  contentHashes: ReadonlyMap<string, ContentHash>,
): FileStatus
```

The state of a file from the baseline of the note its read shows (null: no note).

`contentHashes` maps each path of the baseline's and the current imports that has content now to its hash.

<a id="interface-FileFacts"></a>

**`FileFacts`** · `packages/memory-store/ts/repo_map/notes/status.ts:12-18` · interface · ×0 files · ×0 uses

```ts
export interface FileFacts
```

A file of the read as the rule needs it.
