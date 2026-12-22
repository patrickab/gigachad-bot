# `packages/memory-store/ts/repo_map/notes/status.ts`

The single state rule of a file of the map, by content only; pure, no I/O.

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
| [`fileStatus`](#interface-fileStatus) | function | ×1 | ×1 | The state of a file from the baseline of its latest note (null: no note). | `packages/memory-store/ts/repo_map/notes/status.ts:25-35` |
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

The state of a file from the baseline of its latest note (null: no note).

`contentHashes` maps each path of the baseline's and the current imports that has content now to its hash.

<a id="interface-FileFacts"></a>

**`FileFacts`** · `packages/memory-store/ts/repo_map/notes/status.ts:12-18` · interface · ×0 files · ×0 uses

```ts
export interface FileFacts
```

A file of the read as the rule needs it.
