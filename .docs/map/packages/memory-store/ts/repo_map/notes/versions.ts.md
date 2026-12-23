# `packages/memory-store/ts/repo_map/notes/versions.ts`

Stored versions of file notes: one add-only log per file, confirmations stored without text.

A version stores the note's text only when it differs from the text in force; every read answers each version with the text in force at it. Knows nothing of git.

Consumes:
- memory-store Log and field constructors, through ts/plugin-kit.ts
- repo_map/store.ts readStoreLog, prepareStoreForAppend

Provides:
- latestNotes, orphanNotes, noteVersions, appendNote, noteContentOf, NoteBaseline, StoredNote, NoteContent, NoteAppend

Invariants:
- The first version of a log must have text, else store_malformed
- Equality of text is decided under the log's lock

Facts:
- Same Log-wrapper, checked-read, prepare-store, appendWith and item-from-action shape as pages/overviews.ts

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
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
| [`NoteBaseline`](#interface-NoteBaseline) | interface | ×3 | ×7 | What a note was written or confirmed against, computed by the tool. | `packages/memory-store/ts/repo_map/notes/versions.ts:28-33` |
| [`StoredNote`](#interface-StoredNote) | interface | ×2 | ×11 |  | `packages/memory-store/ts/repo_map/notes/versions.ts:38-42` |
| [`latestNotes`](#interface-latestNotes) | function | ×2 | ×2 | The latest version of the note of each of `paths` that has one. | `packages/memory-store/ts/repo_map/notes/versions.ts:138-146` |
| [`NoteContent`](#interface-NoteContent) | type | ×1 | ×2 | The text parts of a note as they are stored. | `packages/memory-store/ts/repo_map/notes/versions.ts:36` |
| [`appendNote`](#interface-appendNote) | function | ×1 | ×2 | Append one version to the log of `next.path`; answers it as stored, with the text in force. | `packages/memory-store/ts/repo_map/notes/versions.ts:166-185` |
| [`noteContentOf`](#interface-noteContentOf) | function | ×1 | ×1 | The text parts of a stored note. | `packages/memory-store/ts/repo_map/notes/versions.ts:120-123` |
| [`noteVersions`](#interface-noteVersions) | function | ×1 | ×1 | Every version of the note of `path`, oldest first, each with the text in force at it; [] without one. | `packages/memory-store/ts/repo_map/notes/versions.ts:132-135` |
| [`orphanNotes`](#interface-orphanNotes) | function | ×1 | ×2 | The latest version of every note stored under a path not in `files`; one listing of `notes/`, each log opened once. | `packages/memory-store/ts/repo_map/notes/versions.ts:149-159` |
| [`NoteAppend`](#interface-NoteAppend) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/notes/versions.ts:44-49` |

<a id="interface-NoteBaseline"></a>

**`NoteBaseline`** · `packages/memory-store/ts/repo_map/notes/versions.ts:28-33` · interface · ×3 files · ×7 uses

```ts
export interface NoteBaseline
```

What a note was written or confirmed against, computed by the tool.

<a id="interface-StoredNote"></a>

**`StoredNote`** · `packages/memory-store/ts/repo_map/notes/versions.ts:38-42` · interface · ×2 files · ×11 uses

```ts
export interface StoredNote
```

<a id="interface-latestNotes"></a>

**`latestNotes`** · `packages/memory-store/ts/repo_map/notes/versions.ts:138-146` · function · ×2 files · ×2 uses

```ts
export async function latestNotes(store: ResolvedStore, paths: readonly string[]): Promise<Map<string, StoredNote>>
```

The latest version of the note of each of `paths` that has one.

<a id="interface-NoteContent"></a>

**`NoteContent`** · `packages/memory-store/ts/repo_map/notes/versions.ts:36` · type · ×1 files · ×2 uses

```ts
export type NoteContent
```

The text parts of a note as they are stored.

<a id="interface-appendNote"></a>

**`appendNote`** · `packages/memory-store/ts/repo_map/notes/versions.ts:166-185` · function · ×1 files · ×2 uses

```ts
export async function appendNote(store: ResolvedStore, next: NoteAppend): Promise<StoredNote>
```

Append one version to the log of `next.path`; answers it as stored, with the text in force.
- `next.content` equal to the text in force is stored as a confirmation, without text
- Decided under the log's lock, so a concurrent write with other text is never confirmed by mistake

<a id="interface-noteContentOf"></a>

**`noteContentOf`** · `packages/memory-store/ts/repo_map/notes/versions.ts:120-123` · function · ×1 files · ×1 uses

```ts
export function noteContentOf({ note }: StoredNote): NoteContent
```

The text parts of a stored note.

<a id="interface-noteVersions"></a>

**`noteVersions`** · `packages/memory-store/ts/repo_map/notes/versions.ts:132-135` · function · ×1 files · ×1 uses

```ts
export async function noteVersions(store: ResolvedStore, path: string): Promise<StoredNote[]>
```

Every version of the note of `path`, oldest first, each with the text in force at it; [] without one.

<a id="interface-orphanNotes"></a>

**`orphanNotes`** · `packages/memory-store/ts/repo_map/notes/versions.ts:149-159` · function · ×1 files · ×2 uses

```ts
export async function orphanNotes(store: ResolvedStore, files: ReadonlySet<string>): Promise<StoredNote[]>
```

The latest version of every note stored under a path not in `files`; one listing of `notes/`, each log opened once.

<a id="interface-NoteAppend"></a>

**`NoteAppend`** · `packages/memory-store/ts/repo_map/notes/versions.ts:44-49` · interface · ×0 files · ×0 uses

```ts
export interface NoteAppend
```
