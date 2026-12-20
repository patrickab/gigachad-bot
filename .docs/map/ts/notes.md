# `ts/notes`

Reads, writes and versions per-file notes, decides their state, and reads a repository's whole map as one snapshot.

A note is stored as an add-only log per file; its state (current, stale, check, unexplored) comes from content hashes and import changes. The snapshot read is the base for the viewer, views and rendering; interface rows say what each file offers and who imports it. This directory also holds the guidance texts given to note and overview writers.

## Boundaries

- Depends on analysis, module-map and pages
- Notes are stored in the store, never in the checkout
- types.ts holds the shared shapes; status.ts, interfaces.ts and render.ts are pure

## Parent

- [`ts/`](../ts.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`guidance.ts`](notes/guidance.ts.md)     | The instruction texts for writers of notes and overviews and readers of notes, plus the owner's instructions file. |
| [`interfaces.ts`](notes/interfaces.ts.md) | Computes the interface rows: every name a file offers together with the files that import it and how often. |
| [`read.ts`](notes/read.ts.md)             | Reads module-tree files with notes, states, import edges and interface rows, from the working tree or a commit. |
| [`render.ts`](notes/render.ts.md)         | Renders file notes and state markers as compact markdown for agents and the CLI. |
| [`snapshot.ts`](notes/snapshot.ts.md)     | Reads a repository's whole map in one call: every file with note, state and edges, every directory with its overview. |
| [`status.ts`](notes/status.ts.md)         | The single rule deciding a file's note state from content hashes and imports. |
| [`types.ts`](notes/types.ts.md)           | Public data shapes of file notes, file views, interface rows and the repository snapshot. |
| [`versions.ts`](notes/versions.ts.md)     | Stores and reads the versions of file notes in one add-only memory-store log per file. |
| [`write.ts`](notes/write.ts.md)           | Writes and confirms file notes after checking author, text, path and content hash against the working tree. |

## Imports from

- [`ts/`](../ts.md)
- [`ts/analysis/`](analysis.md)
- [`ts/module-map/`](module-map.md)
- [`ts/pages/`](pages.md)

## Imported by

- [`ts/`](../ts.md)
- [`ts/analysis/`](analysis.md)
- [`ts/analysis/languages/`](analysis/languages.md)
- [`ts/cli/`](cli.md)
- [`ts/module-map/`](module-map.md)
- [`ts/pages/`](pages.md)
- [`ts/render/`](render.md)
- [`ts/views/`](views.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileState`](notes/types.ts.md#interface-FileState) | type | ×7 | ×17 |  | `ts/notes/types.ts:10` |
| [`FileInterface`](notes/types.ts.md#interface-FileInterface) | interface | ×6 | ×24 | One interface row: a name `path` offers (an exported definition or a name another file imports from it) and its… | `ts/notes/types.ts:110-136` |
| [`FileView`](notes/types.ts.md#interface-FileView) | interface | ×6 | ×5 |  | `ts/notes/types.ts:78-81` |
| [`FileStatus`](notes/types.ts.md#interface-FileStatus) | type | ×5 | ×5 |  | `ts/notes/types.ts:12-19` |
| [`InterfaceKind`](notes/types.ts.md#interface-InterfaceKind) | type | ×5 | ×5 | What an interface row offers, by the export or definition keyword; "interface" is a TypeScript interface declaration. | `ts/notes/types.ts:107` |
| [`NoteRead`](notes/types.ts.md#interface-NoteRead) | interface | ×4 | ×3 | One file read whole. | `ts/notes/types.ts:84-87` |
| [`RepositorySnapshot`](notes/types.ts.md#interface-RepositorySnapshot) | interface | ×4 | ×14 |  | `ts/notes/types.ts:144-152` |
| [`readRepository`](notes/snapshot.ts.md#interface-readRepository) | function | ×4 | ×7 | Every file of the module tree and every directory holding one, both sorted by path; one call for the whole map. | `ts/notes/snapshot.ts:24-37` |
| [`DirectoryView`](notes/types.ts.md#interface-DirectoryView) | interface | ×3 | ×2 |  | `ts/notes/types.ts:138-142` |
| [`FileEntry`](notes/types.ts.md#interface-FileEntry) | interface | ×3 | ×3 | A file of the map with its note, state and imports. | `ts/notes/types.ts:64-76` |
| [`FileNote`](notes/types.ts.md#interface-FileNote) | interface | ×3 | ×2 |  | `ts/notes/types.ts:27-45` |
| [`readEntries`](notes/read.ts.md#interface-readEntries) | function | ×3 | ×3 | The entries of those `paths` that are files of the tree, sorted by path, each once; reads only those files and what… | `ts/notes/read.ts:140-145` |
| [`stateMarker`](notes/render.ts.md#interface-stateMarker) | function | ×3 | ×3 | The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current. | `ts/notes/render.ts:33-35` |
| [`ContentHash`](notes/types.ts.md#interface-ContentHash) | type | ×2 | ×1 | sha256 hex of a file's bytes; opaque: pass back what a read gave. | `ts/notes/types.ts:25` |
| [`NotesReadOptions`](notes/types.ts.md#interface-NotesReadOptions) | type | ×2 | ×4 | `commit`: the tree read; omitted = the working tree. | `ts/notes/types.ts:90` |
| [`noteLines`](notes/render.ts.md#interface-noteLines) | function | ×2 | ×2 | The note's text alone as lines: summary, entry, description, each non-empty list under its heading. | `ts/notes/render.ts:38-48` |
| [`readWriterGuidance`](notes/guidance.ts.md#interface-readWriterGuidance) | function | ×2 | ×1 | What a note writer of this repository receives: NOTE_WRITER_GUIDANCE, then the repository's instructions when it has… | `ts/notes/guidance.ts:99-106` |
| [`renderNote`](notes/render.ts.md#interface-renderNote) | function | ×2 | ×1 | One file read whole as markdown: path, state with reason, content hash, note, imports and importers. | `ts/notes/render.ts:88-96` |
| [`NOTE_READER_GUIDANCE`](notes/guidance.ts.md#interface-NOTE_READER_GUIDANCE) | constant | ×1 | ×0 | How to read file notes: their authority and what each state means. | `ts/notes/guidance.ts:70-76` |
| [`NOTE_WRITER_GUIDANCE`](notes/guidance.ts.md#interface-NOTE_WRITER_GUIDANCE) | constant | ×1 | ×0 | How to write a file note: its reader, its parts, what belongs in it, and how writes and confirms are checked. | `ts/notes/guidance.ts:39-58` |
| [`NoteText`](notes/types.ts.md#interface-NoteText) | interface | ×1 | ×0 | The text of a note as its writer supplies it. | `ts/notes/types.ts:48-61` |
| [`NoteVersion`](notes/types.ts.md#interface-NoteVersion) | type | ×1 | ×0 | Opaque; compare for equality only. | `ts/notes/types.ts:22` |
| [`NoteWrite`](notes/types.ts.md#interface-NoteWrite) | interface | ×1 | ×0 |  | `ts/notes/types.ts:92-98` |
| [`NotesConfirm`](notes/types.ts.md#interface-NotesConfirm) | interface | ×1 | ×0 |  | `ts/notes/types.ts:100-104` |
| [`OVERVIEW_WRITER_GUIDANCE`](notes/guidance.ts.md#interface-OVERVIEW_WRITER_GUIDANCE) | constant | ×1 | ×0 | How to write a directory overview: its reader, its parts, and what it never holds. | `ts/notes/guidance.ts:61-67` |
| [`SnapshotDiagnostics`](notes/types.ts.md#interface-SnapshotDiagnostics) | interface | ×1 | ×0 | What the reads of a snapshot could not parse cleanly. | `ts/notes/types.ts:155-158` |
| [`confirmNotes`](notes/write.ts.md#interface-confirmNotes) | function | ×1 | ×0 | Store for each path one confirmation of its note against the content now; answers the entries sorted by path. | `ts/notes/write.ts:43-62` |
| [`noteStates`](notes/read.ts.md#interface-noteStates) | function | ×1 | ×0 | The entries of those `paths` that are files of the read's tree, sorted by path, each once; other paths are left out. | `ts/notes/read.ts:127-129` |
| [`readNote`](notes/read.ts.md#interface-readNote) | function | ×1 | ×0 | One file whole, with `importedBy` and its content hash; `no_such_file` when `path` is no file of the read's tree. | `ts/notes/read.ts:83-88` |
| [`readNoteVersions`](notes/read.ts.md#interface-readNoteVersions) | function | ×1 | ×0 | Every stored version of the note of `path`, oldest first; reads the store only, so it answers for a file that is gone. | `ts/notes/read.ts:132-137` |
| [`readNotesWithInterfaces`](notes/read.ts.md#interface-readNotesWithInterfaces) | function | ×1 | ×1 | `readNotes` plus the interface rows of the files in `notes` only. | `ts/notes/read.ts:99-107` |
| [`readTreeAnalyses`](notes/read.ts.md#interface-readTreeAnalyses) | function | ×1 | ×1 | The analysis of every file of the tree with a grammar and content, and the files of the tree that have content. | `ts/notes/read.ts:176-187` |
| [`readWriterInstructions`](notes/guidance.ts.md#interface-readWriterInstructions) | function | ×1 | ×0 | The repository's writer instructions, trimmed; null when it has none. | `ts/notes/guidance.ts:79-96` |
| [`writeNote`](notes/write.ts.md#interface-writeNote) | function | ×1 | ×0 | Store one new version of the note of `write.path`, written against `write.contentHash`; answers its entry. | `ts/notes/write.ts:30-40` |

**`FileState`** · `ts/notes/types.ts:10` · type · ×7 files · ×17 uses

```ts
export type FileState
```

**`FileInterface`** · `ts/notes/types.ts:110-136` · interface · ×6 files · ×24 uses

```ts
export interface FileInterface
```

One interface row: a name `path` offers (an exported definition or a name another file imports from it) and its importers.

**`FileView`** · `ts/notes/types.ts:78-81` · interface · ×6 files · ×5 uses

```ts
export interface FileView extends FileEntry
```

**`FileStatus`** · `ts/notes/types.ts:12-19` · type · ×5 files · ×5 uses

```ts
export type FileStatus
```

**`InterfaceKind`** · `ts/notes/types.ts:107` · type · ×5 files · ×5 uses

```ts
export type InterfaceKind
```

What an interface row offers, by the export or definition keyword; "interface" is a TypeScript interface declaration.

**`NoteRead`** · `ts/notes/types.ts:84-87` · interface · ×4 files · ×3 uses

```ts
export interface NoteRead extends FileView
```

One file read whole.

**`RepositorySnapshot`** · `ts/notes/types.ts:144-152` · interface · ×4 files · ×14 uses

```ts
export interface RepositorySnapshot
```

**`readRepository`** · `ts/notes/snapshot.ts:24-37` · function · ×4 files · ×7 uses

```ts
export async function readRepository(repositoryDir: string, options: NotesReadOptions = {}): Promise<RepositorySnapshot>
```

Every file of the module tree and every directory holding one, both sorted by path; one call for the whole map.

**`DirectoryView`** · `ts/notes/types.ts:138-142` · interface · ×3 files · ×2 uses

```ts
export interface DirectoryView
```

**`FileEntry`** · `ts/notes/types.ts:64-76` · interface · ×3 files · ×3 uses

```ts
export interface FileEntry
```

A file of the map with its note, state and imports.

**`FileNote`** · `ts/notes/types.ts:27-45` · interface · ×3 files · ×2 uses

```ts
export interface FileNote
```

**`readEntries`** · `ts/notes/read.ts:140-145` · function · ×3 files · ×3 uses

```ts
export async function readEntries(repositoryDir: string, paths: readonly string[], options: TreeReadOptions = {}): Promise<FileEntry[]>
```

The entries of those `paths` that are files of the tree, sorted by path, each once; reads only those files and what their state needs.

**`stateMarker`** · `ts/notes/render.ts:33-35` · function · ×3 files · ×3 uses

```ts
export function stateMarker(status: FileStatus): string
```

The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current.

**`ContentHash`** · `ts/notes/types.ts:25` · type · ×2 files · ×1 uses

```ts
export type ContentHash
```

sha256 hex of a file's bytes; opaque: pass back what a read gave.

**`NotesReadOptions`** · `ts/notes/types.ts:90` · type · ×2 files · ×4 uses

```ts
export type NotesReadOptions
```

`commit`: the tree read; omitted = the working tree.

**`noteLines`** · `ts/notes/render.ts:38-48` · function · ×2 files · ×2 uses

```ts
export function noteLines(note: FileNote): string[]
```

The note's text alone as lines: summary, entry, description, each non-empty list under its heading.

**`readWriterGuidance`** · `ts/notes/guidance.ts:99-106` · function · ×2 files · ×1 uses

```ts
export async function readWriterGuidance(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<string>
```

What a note writer of this repository receives: NOTE_WRITER_GUIDANCE, then the repository's instructions when it has some.

**`renderNote`** · `ts/notes/render.ts:88-96` · function · ×2 files · ×1 uses

```ts
export function renderNote(read: NoteRead): string
```

One file read whole as markdown: path, state with reason, content hash, note, imports and importers.

**`NOTE_READER_GUIDANCE`** · `ts/notes/guidance.ts:70-76` · constant · ×1 files · ×0 uses

```ts
export const NOTE_READER_GUIDANCE
```

How to read file notes: their authority and what each state means.

**`NOTE_WRITER_GUIDANCE`** · `ts/notes/guidance.ts:39-58` · constant · ×1 files · ×0 uses

```ts
export const NOTE_WRITER_GUIDANCE
```

How to write a file note: its reader, its parts, what belongs in it, and how writes and confirms are checked.

**`NoteText`** · `ts/notes/types.ts:48-61` · interface · ×1 files · ×0 uses

```ts
export interface NoteText
```

The text of a note as its writer supplies it.

**`NoteVersion`** · `ts/notes/types.ts:22` · type · ×1 files · ×0 uses

```ts
export type NoteVersion
```

Opaque; compare for equality only.

**`NoteWrite`** · `ts/notes/types.ts:92-98` · interface · ×1 files · ×0 uses

```ts
export interface NoteWrite extends NoteText, Partial<StoreOptions>
```

**`NotesConfirm`** · `ts/notes/types.ts:100-104` · interface · ×1 files · ×0 uses

```ts
export interface NotesConfirm extends Partial<StoreOptions>
```

**`OVERVIEW_WRITER_GUIDANCE`** · `ts/notes/guidance.ts:61-67` · constant · ×1 files · ×0 uses

```ts
export const OVERVIEW_WRITER_GUIDANCE
```

How to write a directory overview: its reader, its parts, and what it never holds.

**`SnapshotDiagnostics`** · `ts/notes/types.ts:155-158` · interface · ×1 files · ×0 uses

```ts
export interface SnapshotDiagnostics
```

What the reads of a snapshot could not parse cleanly.

**`confirmNotes`** · `ts/notes/write.ts:43-62` · function · ×1 files · ×0 uses

```ts
export async function confirmNotes(confirm: NotesConfirm): Promise<FileEntry[]>
```

Store for each path one confirmation of its note against the content now; answers the entries sorted by path.

**`noteStates`** · `ts/notes/read.ts:127-129` · function · ×1 files · ×0 uses

```ts
export async function noteStates(repositoryDir: string, paths: readonly string[], options: NotesReadOptions = {}): Promise<FileEntry[]>
```

The entries of those `paths` that are files of the read's tree, sorted by path, each once; other paths are left out.

**`readNote`** · `ts/notes/read.ts:83-88` · function · ×1 files · ×0 uses

```ts
export async function readNote(repositoryDir: string, path: string, options: NotesReadOptions = {}): Promise<NoteRead>
```

One file whole, with `importedBy` and its content hash; `no_such_file` when `path` is no file of the read's tree.

**`readNoteVersions`** · `ts/notes/read.ts:132-137` · function · ×1 files · ×0 uses

```ts
export async function readNoteVersions(repositoryDir: string, path: string, options: Partial<StoreOptions> = {}): Promise<FileNote[]>
```

Every stored version of the note of `path`, oldest first; reads the store only, so it answers for a file that is gone.

**`readNotesWithInterfaces`** · `ts/notes/read.ts:99-107` · function · ×1 files · ×1 uses

```ts
export async function readNotesWithInterfaces(
  repositoryDir: string,
  paths: readonly string[],
  options: NotesReadOptions = {},
): Promise<{ notes: Map<string, NoteRead>; interfaces: FileInterface[] }>
```

`readNotes` plus the interface rows of the files in `notes` only.

**`readTreeAnalyses`** · `ts/notes/read.ts:176-187` · function · ×1 files · ×1 uses

```ts
export async function readTreeAnalyses(
  repositoryDir: string,
  options: TreeReadOptions = {},
): Promise<{ analyses: Map<string, FileAnalysis>; filesWithContent: Set<string> }>
```

The analysis of every file of the tree with a grammar and content, and the files of the tree that have content.

- Reads no note; the store's directory holds the parse cache
- A file without grammar is read up to HEADER_READ_BYTES only, enough to tell whether it has content

**`readWriterInstructions`** · `ts/notes/guidance.ts:79-96` · function · ×1 files · ×0 uses

```ts
export async function readWriterInstructions(
  repositoryDir: string,
  options: Partial<StoreOptions> = {},
): Promise<string | null>
```

The repository's writer instructions, trimmed; null when it has none.

**`writeNote`** · `ts/notes/write.ts:30-40` · function · ×1 files · ×0 uses

```ts
export async function writeNote(write: NoteWrite): Promise<FileEntry>
```

Store one new version of the note of `write.path`, written against `write.contentHash`; answers its entry.
