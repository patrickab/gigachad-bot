# `packages/memory-store/ts/repo_map/notes/write.ts`

Checks and stores new file notes, one or many per call, and confirms existing ones against a file's present content.

A writer passes back the content hash it read, so a note about an older version of the file is refused. The hashes that later decide whether the note is stale come from the read of the working tree, the version and time from the note log; none is taken from the writer.

Consumes:
- The working tree's current content and import hashes of the files, read once per call through the store's parse cache
- The author check shared with overview writes and the map's line cut
- The rule choosing a file's note by its content, shared with reads

Provides:
- A stored note version, answered as the file's new current entry
- A batch write answering one result per note in the given order, an entry or the error a single write would throw
- Confirmations of several files, including notes that follow a moved file

Invariants:
- In a batch write a refused note stores nothing and blocks no other; an invalid author or a failed read of the working tree rejects the call before anything is written
- A confirm checks every path before the first append, so a refusal stores nothing for any path
- A confirm takes the text a read of the same checkout shows, also when another worktree wrote a newer version for other content
- Each success appends exactly one version to that file's own log
- Summary and entry are one line within the line cut; every list item is one non-empty line

Facts:
- A single write is a batch of one, so both share the same checks and append
- A file edited during a batch is stored with the baseline read at the start, so the next read shows its note stale
- A confirm takes no content hash: it accepts the content as it is at that moment, also for a stale note
- Confirming a moved file's note stores its text under the new path; the log of the old path is never written
- A confirm or write is stored without text only when its text equals the last text in the log, else with it
- Notes are checked against the working tree, never against a commit
- The answered entry takes imports and state from the read the write was checked against, so an import without content is listed and answers `check`, as the next read does

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/render.ts`](render.ts.md)
- [`packages/memory-store/ts/repo_map/notes/status.ts`](status.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](versions.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](../pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/test-support.ts`](../module-map/test-support.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`writeNote`](#interface-writeNote) | function | ×3 | ×2 | Store one new version of the note of `write.path` and answer its entry; throws when the note is refused. | `packages/memory-store/ts/repo_map/notes/write.ts:16-21` |
| [`confirmNotes`](#interface-confirmNotes) | function | ×1 | ×0 | Confirm for the content now the note a read of this checkout shows for each path, and answer the entries sorted by… | `packages/memory-store/ts/repo_map/notes/write.ts:46-69` |
| [`writeNotes`](#interface-writeNotes) | function | ×1 | ×0 | Store one new version per accepted note and answer one result per note, in the given order; a refused note blocks no… | `packages/memory-store/ts/repo_map/notes/write.ts:24-43` |

<a id="interface-writeNote"></a>

**`writeNote`** · `packages/memory-store/ts/repo_map/notes/write.ts:16-21` · function · ×3 files · ×2 uses

```ts
export async function writeNote(write: NoteWrite): Promise<FileEntry>
```

Store one new version of the note of `write.path` and answer its entry; throws when the note is refused.

<a id="interface-confirmNotes"></a>

**`confirmNotes`** · `packages/memory-store/ts/repo_map/notes/write.ts:46-69` · function · ×1 files · ×0 uses

```ts
export async function confirmNotes(confirm: NotesConfirm): Promise<FileEntry[]>
```

Confirm for the content now the note a read of this checkout shows for each path, and answer the entries sorted by path; one refused path stores nothing.

<a id="interface-writeNotes"></a>

**`writeNotes`** · `packages/memory-store/ts/repo_map/notes/write.ts:24-43` · function · ×1 files · ×0 uses

```ts
export async function writeNotes(write: NotesWrite): Promise<NoteWriteResult[]>
```

Store one new version per accepted note and answer one result per note, in the given order; a refused note blocks no other.
