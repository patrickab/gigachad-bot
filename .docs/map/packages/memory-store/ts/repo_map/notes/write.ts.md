# `packages/memory-store/ts/repo_map/notes/write.ts`

Checks and stores new file notes, and confirms existing ones against a file's present content.

A writer passes back the content hash it read, so a note about an older version of the file is refused. The hashes, version and time that later decide whether the note is stale are computed here and never taken from the writer.

Consumes:
- The working tree's current content and import hashes of the files
- The author check shared with overview writes and the map's line cut

Provides:
- A stored note version, answered as the file's new current entry
- Confirmations of several files, including notes that follow a moved file

Invariants:
- All checks run before the first append, so a refusal stores nothing for any path
- Each success appends exactly one version per path to that file's own log
- Summary and entry are one line within the line cut; every list item is one non-empty line

Facts:
- A confirm takes no content hash: it accepts the content as it is at that moment, also for a stale note
- Confirming a moved file's note stores its text under the new path; the log of the old path is never written
- A write whose text equals the text in force is stored as a confirmation
- Notes are checked against the working tree, never against a commit
- The answered entry is built from what was stored, so an import without content is missing from its import list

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
