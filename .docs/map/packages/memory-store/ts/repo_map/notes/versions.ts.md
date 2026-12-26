# `packages/memory-store/ts/repo_map/notes/versions.ts`

Stores every version of each file's note in an append-only log per file, and picks the one that fits a file's content.

Notes live outside the repository, one log for each file path, shared by all worktrees, so rewriting git history does not touch them. Because worktrees can hold different content of one file, a reader gets the newest version written for the content it has, and the newest of all when none matches. A confirmation is a version without text; reads fill in the text that was in force.

Consumes:
- The append-only log of memory-store and the store directory resolved by the caller
- The content hash of each file, supplied by the caller that read the tree

Provides:
- The one rule choosing a file's note among its versions, used by reads and confirms
- The full history of a path, and the newest note of each path whose file is gone
- An append that decides under the log's lock whether the text is stored or only confirmed

Invariants:
- The first version of a log holds text, else the read fails with store_malformed
- Whether a version has text is decided by its summary alone, because the entry line is also null in a version with text and no entry
- A read creates nothing; an append first creates the store when it is missing, and of the note logs touches only that of its own file
- Knows nothing of git

State:
- notes/<path>.jsonl under the store directory, one log per file path

Facts:
- An append compares its text with the last text in the log, not with the version its writer read: a version stored without text reads with exactly that last text
- Notes of files that are gone are taken by newest version only, not chosen by content
- The log is read before the append so that a damaged log fails as store_malformed before anything is written
- Logs whose confirmations repeat the text and logs from before the entry line existed are still read by the same rule
- A new text part must be added to the stored fields, the comparison list and the readers of a version, else a change in it is taken for a confirmation or lost
- Logs are opened one after the other so that a large tree does not open them all at once

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/notes/kept-snapshot.ts`](kept-snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/status.ts`](status.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](write.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NoteBaseline`](#interface-NoteBaseline) | interface | ×3 | ×9 | What a note was written or confirmed against, computed by the tool. | `packages/memory-store/ts/repo_map/notes/versions.ts:34-39` |
| [`StoredNote`](#interface-StoredNote) | interface | ×2 | ×11 |  | `packages/memory-store/ts/repo_map/notes/versions.ts:44-48` |
| [`notesForContents`](#interface-notesForContents) | function | ×2 | ×2 | The note of each file of `versionsByPath`: its newest version for the content the file has, else its newest version. | `packages/memory-store/ts/repo_map/notes/versions.ts:159-170` |
| [`versionsOfNotes`](#interface-versionsOfNotes) | function | ×2 | ×2 | Every version of the note of each of `paths` that has one, oldest first. | `packages/memory-store/ts/repo_map/notes/versions.ts:144-152` |
| [`NoteContent`](#interface-NoteContent) | type | ×1 | ×2 | The text parts of a note as they are stored. | `packages/memory-store/ts/repo_map/notes/versions.ts:42` |
| [`appendNote`](#interface-appendNote) | function | ×1 | ×2 | Append one version to the log of `next.path`; answers it as stored, with the text in force. | `packages/memory-store/ts/repo_map/notes/versions.ts:201-220` |
| [`noteContentOf`](#interface-noteContentOf) | function | ×1 | ×1 | The text parts of a stored note. | `packages/memory-store/ts/repo_map/notes/versions.ts:126-129` |
| [`noteLogFiles`](#interface-noteLogFiles) | function | ×1 | ×1 | The absolute path of every note log of the store, sorted; one listing of `notes/`. | `packages/memory-store/ts/repo_map/notes/versions.ts:178-183` |
| [`noteVersions`](#interface-noteVersions) | function | ×1 | ×1 | Every version of the note of `path`, oldest first, each with the text in force at it; [] without one. | `packages/memory-store/ts/repo_map/notes/versions.ts:138-141` |
| [`orphanNotes`](#interface-orphanNotes) | function | ×1 | ×2 | The latest version of every note stored under a path not in `files`; each log opened once. | `packages/memory-store/ts/repo_map/notes/versions.ts:186-194` |
| [`NoteAppend`](#interface-NoteAppend) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/notes/versions.ts:50-55` |
| [`latestNotes`](#interface-latestNotes) | function | ×0 | ×0 | The latest version of the note of each of `paths` that has one, whatever content it was written for. | `packages/memory-store/ts/repo_map/notes/versions.ts:173-175` |

<a id="interface-NoteBaseline"></a>

**`NoteBaseline`** · `packages/memory-store/ts/repo_map/notes/versions.ts:34-39` · interface · ×3 files · ×9 uses

```ts
export interface NoteBaseline
```

What a note was written or confirmed against, computed by the tool.

<a id="interface-StoredNote"></a>

**`StoredNote`** · `packages/memory-store/ts/repo_map/notes/versions.ts:44-48` · interface · ×2 files · ×11 uses

```ts
export interface StoredNote
```

<a id="interface-notesForContents"></a>

**`notesForContents`** · `packages/memory-store/ts/repo_map/notes/versions.ts:159-170` · function · ×2 files · ×2 uses

```ts
export function notesForContents(
  versionsByPath: ReadonlyMap<string, readonly StoredNote[]>,
  contentHashOf: (path: string) => ContentHash | null,
): Map<string, StoredNote>
```

The note of each file of `versionsByPath`: its newest version for the content the file has, else its newest version.

`contentHashOf` answers the hash of a file's content in the tree read, null without content.

<a id="interface-versionsOfNotes"></a>

**`versionsOfNotes`** · `packages/memory-store/ts/repo_map/notes/versions.ts:144-152` · function · ×2 files · ×2 uses

```ts
export async function versionsOfNotes(store: ResolvedStore, paths: readonly string[]): Promise<Map<string, StoredNote[]>>
```

Every version of the note of each of `paths` that has one, oldest first.

<a id="interface-NoteContent"></a>

**`NoteContent`** · `packages/memory-store/ts/repo_map/notes/versions.ts:42` · type · ×1 files · ×2 uses

```ts
export type NoteContent
```

The text parts of a note as they are stored.

<a id="interface-appendNote"></a>

**`appendNote`** · `packages/memory-store/ts/repo_map/notes/versions.ts:201-220` · function · ×1 files · ×2 uses

```ts
export async function appendNote(store: ResolvedStore, next: NoteAppend): Promise<StoredNote>
```

Append one version to the log of `next.path`; answers it as stored, with the text in force.
- `next.content` equal to the text in force is stored as a confirmation, without text
- Decided under the log's lock, so a concurrent write with other text is never confirmed by mistake

<a id="interface-noteContentOf"></a>

**`noteContentOf`** · `packages/memory-store/ts/repo_map/notes/versions.ts:126-129` · function · ×1 files · ×1 uses

```ts
export function noteContentOf({ note }: StoredNote): NoteContent
```

The text parts of a stored note.

<a id="interface-noteLogFiles"></a>

**`noteLogFiles`** · `packages/memory-store/ts/repo_map/notes/versions.ts:178-183` · function · ×1 files · ×1 uses

```ts
export async function noteLogFiles(store: ResolvedStore): Promise<string[]>
```

The absolute path of every note log of the store, sorted; one listing of `notes/`.

<a id="interface-noteVersions"></a>

**`noteVersions`** · `packages/memory-store/ts/repo_map/notes/versions.ts:138-141` · function · ×1 files · ×1 uses

```ts
export async function noteVersions(store: ResolvedStore, path: string): Promise<StoredNote[]>
```

Every version of the note of `path`, oldest first, each with the text in force at it; [] without one.

<a id="interface-orphanNotes"></a>

**`orphanNotes`** · `packages/memory-store/ts/repo_map/notes/versions.ts:186-194` · function · ×1 files · ×2 uses

```ts
export async function orphanNotes(store: ResolvedStore, files: ReadonlySet<string>): Promise<StoredNote[]>
```

The latest version of every note stored under a path not in `files`; each log opened once.

<a id="interface-NoteAppend"></a>

**`NoteAppend`** · `packages/memory-store/ts/repo_map/notes/versions.ts:50-55` · interface · ×0 files · ×0 uses

```ts
export interface NoteAppend
```

<a id="interface-latestNotes"></a>

**`latestNotes`** · `packages/memory-store/ts/repo_map/notes/versions.ts:173-175` · function · ×0 files · ×0 uses

```ts
export async function latestNotes(store: ResolvedStore, paths: readonly string[]): Promise<Map<string, StoredNote>>
```

The latest version of the note of each of `paths` that has one, whatever content it was written for.
