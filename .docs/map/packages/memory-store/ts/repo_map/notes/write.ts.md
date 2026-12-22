# `packages/memory-store/ts/repo_map/notes/write.ts`

The writing of file notes: `writeNote` and `confirmNotes` of the notes contract.

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](versions.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](../pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`confirmNotes`](#interface-confirmNotes) | function | ×1 | ×0 | Store for each path one confirmation of its note against the content now; answers the entries sorted by path. | `packages/memory-store/ts/repo_map/notes/write.ts:43-62` |
| [`writeNote`](#interface-writeNote) | function | ×1 | ×0 | Store one new version of the note of `write.path`, written against `write.contentHash`; answers its entry. | `packages/memory-store/ts/repo_map/notes/write.ts:30-40` |

<a id="interface-confirmNotes"></a>

**`confirmNotes`** · `packages/memory-store/ts/repo_map/notes/write.ts:43-62` · function · ×1 files · ×0 uses

```ts
export async function confirmNotes(confirm: NotesConfirm): Promise<FileEntry[]>
```

Store for each path one confirmation of its note against the content now; answers the entries sorted by path.

<a id="interface-writeNote"></a>

**`writeNote`** · `packages/memory-store/ts/repo_map/notes/write.ts:30-40` · function · ×1 files · ×0 uses

```ts
export async function writeNote(write: NoteWrite): Promise<FileEntry>
```

Store one new version of the note of `write.path`, written against `write.contentHash`; answers its entry.
