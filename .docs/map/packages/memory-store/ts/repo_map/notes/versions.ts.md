# `packages/memory-store/ts/repo_map/notes/versions.ts`

Stores every version of each file's note in an append-only log per file, and picks the one that fits a file's content.

Notes live outside the repository, one log for each file path, shared by all worktrees, so rewriting git history does not touch them. Because worktrees can hold different content of one file, a reader gets the newest version written for the content it has, and the newest of all when none matches. A confirmation is a version without text; reads fill in the text that was in force.

Consumes:
- The append-only log of memory-store and the store directory resolved by the caller
- The content hash of each file, supplied by the caller that read the tree
- The list parts of a note, which the comparison of two texts takes from the note renderer

Provides:
- The one rule choosing a file's note among its versions, used by reads and confirms
- The full history of a path, and the newest note of each path whose file is gone
- An append that decides under the log's lock whether the text is stored or only confirmed
- The comparison of two notes' texts, which reads also use to tell whether several orphan notes are one note that moved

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
- A damaged log fails as store_malformed and is left as it is, on a read and on an append
- Listing the note logs records notes/ and its subdirectories as read, so that a kept snapshot notices a new or removed log
- Logs whose confirmations repeat the text and logs from before the entry line existed are still read by the same rule
- A new text part must be added to the stored fields and both readers of a version here, else a change in it is lost; the comparison list follows the renderer's list parts, so a new non-list part must be added to it by hand
- Logs are opened one after the other so that a large tree does not open them all at once

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/notes/render.ts`](render.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/notes/read.ts`](read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/status.ts`](status.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](write.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NoteBaseline`](#interface-NoteBaseline) | interface | ×3 | ×5 | What a note was written or confirmed against. | `packages/memory-store/ts/repo_map/notes/versions.ts:14-18` |
| [`StoredNote`](#interface-StoredNote) | interface | ×2 | ×7 |  | `packages/memory-store/ts/repo_map/notes/versions.ts:22-26` |
| [`notesForContents`](#interface-notesForContents) | function | ×2 | ×2 | Of the versions of each note the newest for the content its file has, else the newest. | `packages/memory-store/ts/repo_map/notes/versions.ts:132-143` |
| [`versionsOfNotes`](#interface-versionsOfNotes) | function | ×2 | ×2 | `noteVersions` of each of `paths` that has a note. | `packages/memory-store/ts/repo_map/notes/versions.ts:121-129` |
| [`NoteContent`](#interface-NoteContent) | type | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/notes/versions.ts:20` |
| [`appendNote`](#interface-appendNote) | function | ×1 | ×2 | Append one version to the log of `next.path` and answer it; the same text as the newest version's is stored as a… | `packages/memory-store/ts/repo_map/notes/versions.ts:159-175` |
| [`isSameText`](#interface-isSameText) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/notes/versions.ts:110-112` |
| [`noteContentOf`](#interface-noteContentOf) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/notes/versions.ts:103-106` |
| [`orphanNotes`](#interface-orphanNotes) | function | ×1 | ×2 | The latest version of every note stored under a path not in `files`. | `packages/memory-store/ts/repo_map/notes/versions.ts:151-156` |
| [`NoteAppend`](#interface-NoteAppend) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/notes/versions.ts:28-33` |
| [`latestNotes`](#interface-latestNotes) | function | ×0 | ×0 | The latest version of the note of each of `paths` that has one, whatever content it was written for. | `packages/memory-store/ts/repo_map/notes/versions.ts:146-148` |
| [`noteVersions`](#interface-noteVersions) | function | ×0 | ×0 | Every version of the note of `path`, oldest first, a confirmation with the text it confirms. | `packages/memory-store/ts/repo_map/notes/versions.ts:115-118` |

<a id="interface-NoteBaseline"></a>

**`NoteBaseline`** · `packages/memory-store/ts/repo_map/notes/versions.ts:14-18` · interface · ×3 files · ×5 uses

```ts
export interface NoteBaseline
```

What a note was written or confirmed against.

<a id="interface-StoredNote"></a>

**`StoredNote`** · `packages/memory-store/ts/repo_map/notes/versions.ts:22-26` · interface · ×2 files · ×7 uses

```ts
export interface StoredNote
```

<a id="interface-notesForContents"></a>

**`notesForContents`** · `packages/memory-store/ts/repo_map/notes/versions.ts:132-143` · function · ×2 files · ×2 uses

```ts
export function notesForContents(
  versionsByPath: ReadonlyMap<string, readonly StoredNote[]>,
  contentHashes: ReadonlyMap<string, ContentHash>,
): Map<string, StoredNote>
```

Of the versions of each note the newest for the content its file has, else the newest.

<a id="interface-versionsOfNotes"></a>

**`versionsOfNotes`** · `packages/memory-store/ts/repo_map/notes/versions.ts:121-129` · function · ×2 files · ×2 uses

```ts
export async function versionsOfNotes(store: ResolvedStore, paths: readonly string[]): Promise<Map<string, StoredNote[]>>
```

`noteVersions` of each of `paths` that has a note.

<a id="interface-NoteContent"></a>

**`NoteContent`** · `packages/memory-store/ts/repo_map/notes/versions.ts:20` · type · ×1 files · ×2 uses

```ts
export type NoteContent
```

<a id="interface-appendNote"></a>

**`appendNote`** · `packages/memory-store/ts/repo_map/notes/versions.ts:159-175` · function · ×1 files · ×2 uses

```ts
export async function appendNote(store: ResolvedStore, next: NoteAppend): Promise<StoredNote>
```

Append one version to the log of `next.path` and answer it; the same text as the newest version's is stored as a confirmation.

<a id="interface-isSameText"></a>

**`isSameText`** · `packages/memory-store/ts/repo_map/notes/versions.ts:110-112` · function · ×1 files · ×1 uses

```ts
export function isSameText(first: NoteContent, second: NoteContent): boolean
```

<a id="interface-noteContentOf"></a>

**`noteContentOf`** · `packages/memory-store/ts/repo_map/notes/versions.ts:103-106` · function · ×1 files · ×1 uses

```ts
export function noteContentOf({ note }: StoredNote): NoteContent
```

<a id="interface-orphanNotes"></a>

**`orphanNotes`** · `packages/memory-store/ts/repo_map/notes/versions.ts:151-156` · function · ×1 files · ×2 uses

```ts
export async function orphanNotes(store: ResolvedStore, files: ReadonlySet<string>): Promise<StoredNote[]>
```

The latest version of every note stored under a path not in `files`.

<a id="interface-NoteAppend"></a>

**`NoteAppend`** · `packages/memory-store/ts/repo_map/notes/versions.ts:28-33` · interface · ×0 files · ×0 uses

```ts
export interface NoteAppend
```

<a id="interface-latestNotes"></a>

**`latestNotes`** · `packages/memory-store/ts/repo_map/notes/versions.ts:146-148` · function · ×0 files · ×0 uses

```ts
export async function latestNotes(store: ResolvedStore, paths: readonly string[]): Promise<Map<string, StoredNote>>
```

The latest version of the note of each of `paths` that has one, whatever content it was written for.

<a id="interface-noteVersions"></a>

**`noteVersions`** · `packages/memory-store/ts/repo_map/notes/versions.ts:115-118` · function · ×0 files · ×0 uses

```ts
export async function noteVersions(store: ResolvedStore, path: string): Promise<StoredNote[]>
```

Every version of the note of `path`, oldest first, a confirmation with the text it confirms.
