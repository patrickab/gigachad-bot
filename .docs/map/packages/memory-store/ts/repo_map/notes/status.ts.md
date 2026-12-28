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
- [`packages/memory-store/ts/repo_map/notes/write.ts`](write.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fileStatus`](#interface-fileStatus) | function | ×2 | ×2 | The state of a file whose note has `baseline` (null: no note); an import missing from `contentHashes`, its hash now,… | `packages/memory-store/ts/repo_map/notes/status.ts:13-23` |
| [`FileFacts`](#interface-FileFacts) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/notes/status.ts:5-10` |

<a id="interface-fileStatus"></a>

**`fileStatus`** · `packages/memory-store/ts/repo_map/notes/status.ts:13-23` · function · ×2 files · ×2 uses

```ts
export function fileStatus(
  file: FileFacts,
  baseline: NoteBaseline | null,
  contentHashes: ReadonlyMap<string, ContentHash>,
): FileStatus
```

The state of a file whose note has `baseline` (null: no note); an import missing from `contentHashes`, its hash now, counts as changed.

<a id="interface-FileFacts"></a>

**`FileFacts`** · `packages/memory-store/ts/repo_map/notes/status.ts:5-10` · interface · ×0 files · ×0 uses

```ts
export interface FileFacts
```
