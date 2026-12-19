# `ts/notes/versions.ts`

Stores and reads the versions of file notes in one add-only memory-store log per file.

Each file's log is `notes/<path>.jsonl` under the resolved store. A confirmation stores no text, only author, time and baseline; readers always get the text in force.

Consumes:
- memory-store Log and field kinds
- readStoreLog, prepareStoreForAppend (ts/store.ts)

Provides:
- latestNotes, orphanNotes, noteVersions, appendNote, noteContentOf
- NoteBaseline, NoteContent, StoredNote, NoteAppend types

Invariants:
- A version stores text only when it differs from the text in force; a confirmation stores null in all eight text fields
- The first version of a log must have text, else store_malformed
- A malformed log fails reads and appends; the file is never rewritten
- Equality of text is decided under the log's lock, so a concurrent different write is never confirmed by mistake
- Orphan listing skips entries that are not .jsonl files (lock and temp files)

State:
- `<store>/notes/<path>.jsonl`

## Directory

- [`ts/notes/`](../notes.md)

## Imports

- [`ts/notes/types.ts`](types.ts.md)
- [`ts/store.ts`](../store.ts.md)
- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/notes/read.ts`](read.ts.md)
- [`ts/notes/status.ts`](status.ts.md)
- [`ts/notes/write.ts`](write.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NoteBaseline`](#interface-NoteBaseline) | interface | ×3 | ×7 | What a note was written or confirmed against, computed by the tool. | `ts/notes/versions.ts:28-33` |
| [`StoredNote`](#interface-StoredNote) | interface | ×2 | ×11 |  | `ts/notes/versions.ts:38-42` |
| [`latestNotes`](#interface-latestNotes) | function | ×2 | ×2 | The latest version of the note of each of `paths` that has one. | `ts/notes/versions.ts:138-146` |
| [`NoteContent`](#interface-NoteContent) | type | ×1 | ×2 | The text parts of a note as they are stored. | `ts/notes/versions.ts:36` |
| [`appendNote`](#interface-appendNote) | function | ×1 | ×2 | Append one version to the log of `next.path`; answers it as stored, with the text in force. | `ts/notes/versions.ts:166-185` |
| [`noteContentOf`](#interface-noteContentOf) | function | ×1 | ×1 | The text parts of a stored note. | `ts/notes/versions.ts:120-123` |
| [`noteVersions`](#interface-noteVersions) | function | ×1 | ×1 | Every version of the note of `path`, oldest first, each with the text in force at it; [] without one. | `ts/notes/versions.ts:132-135` |
| [`orphanNotes`](#interface-orphanNotes) | function | ×1 | ×2 | The latest version of every note stored under a path not in `files`; one listing of `notes/`, each log opened once. | `ts/notes/versions.ts:149-159` |
| [`NoteAppend`](#interface-NoteAppend) | interface | ×0 | ×0 |  | `ts/notes/versions.ts:44-49` |

<a id="interface-NoteBaseline"></a>

**`NoteBaseline`** · `ts/notes/versions.ts:28-33` · interface · ×3 files · ×7 uses

```ts
export interface NoteBaseline
```

What a note was written or confirmed against, computed by the tool.

<a id="interface-StoredNote"></a>

**`StoredNote`** · `ts/notes/versions.ts:38-42` · interface · ×2 files · ×11 uses

```ts
export interface StoredNote
```

<a id="interface-latestNotes"></a>

**`latestNotes`** · `ts/notes/versions.ts:138-146` · function · ×2 files · ×2 uses

```ts
export async function latestNotes(store: ResolvedStore, paths: readonly string[]): Promise<Map<string, StoredNote>>
```

The latest version of the note of each of `paths` that has one.

<a id="interface-NoteContent"></a>

**`NoteContent`** · `ts/notes/versions.ts:36` · type · ×1 files · ×2 uses

```ts
export type NoteContent
```

The text parts of a note as they are stored.

<a id="interface-appendNote"></a>

**`appendNote`** · `ts/notes/versions.ts:166-185` · function · ×1 files · ×2 uses

```ts
export async function appendNote(store: ResolvedStore, next: NoteAppend): Promise<StoredNote>
```

Append one version to the log of `next.path`; answers it as stored, with the text in force.
- `next.content` equal to the text in force is stored as a confirmation, without text
- Decided under the log's lock, so a concurrent write with other text is never confirmed by mistake

<a id="interface-noteContentOf"></a>

**`noteContentOf`** · `ts/notes/versions.ts:120-123` · function · ×1 files · ×1 uses

```ts
export function noteContentOf({ note }: StoredNote): NoteContent
```

The text parts of a stored note.

<a id="interface-noteVersions"></a>

**`noteVersions`** · `ts/notes/versions.ts:132-135` · function · ×1 files · ×1 uses

```ts
export async function noteVersions(store: ResolvedStore, path: string): Promise<StoredNote[]>
```

Every version of the note of `path`, oldest first, each with the text in force at it; [] without one.

<a id="interface-orphanNotes"></a>

**`orphanNotes`** · `ts/notes/versions.ts:149-159` · function · ×1 files · ×2 uses

```ts
export async function orphanNotes(store: ResolvedStore, files: ReadonlySet<string>): Promise<StoredNote[]>
```

The latest version of every note stored under a path not in `files`; one listing of `notes/`, each log opened once.

<a id="interface-NoteAppend"></a>

**`NoteAppend`** · `ts/notes/versions.ts:44-49` · interface · ×0 files · ×0 uses

```ts
export interface NoteAppend
```
