# `packages/memory-store/ts/repo_map/notes`

Reads, checks and stores the notes that describe each file of a repository, and decides whether a note is still valid.

A file note is a short text telling a reader what one source file is for. Notes are kept outside the repository and tied to file contents instead of commits, so rewriting git history does not invalidate them. Every view of the map that shows files gets their notes, states and import links here, and the texts that teach agents to write notes and overviews live here too.

A read takes the files of the module tree from disk or from a commit, analyses their imports, chooses for each file the newest stored note version written for its present content, else the newest of all, and lets the status rule mark each file as current, stale, to be checked or unexplored. So a note one worktree writes for changed code leaves the file's note in other checkouts as it is. A file without a note is current when it has a header comment, and a moved file that carries its old note is current without the rule. A reader of directory overviews alone gets a cheaper read that opens no note and analyses no source. The map viewer's server gets the whole map from a snapshot kept in memory, which is read again once something it was read from changed on disk. A write takes one or many notes, each with the content hash its writer read, and checks them against one read of the working tree; a refused note stores nothing and blocks no other. A confirmation of several files takes the versions a read of that checkout shows and is stored only when all of them pass. Each accepted write or confirmation appends one version to that file's own log under the store directory.

## Boundaries

- Knows no caller's tool names: the guidance texts are embedded by callers and must not mention their tools
- The status rule, the interface computation and the note rendering stay pure, without file access

## Where to change

- Add a new part to a file note: `packages/memory-store/ts/repo_map/notes/guidance.ts`, `packages/memory-store/ts/repo_map/notes/render.ts`, `packages/memory-store/ts/repo_map/notes/types.ts`, `packages/memory-store/ts/repo_map/notes/versions.ts`, `packages/memory-store/ts/repo_map/notes/write.ts`
- Change the rules agents follow when writing notes or directory overviews: `packages/memory-store/ts/repo_map/notes/guidance.ts`
- Change which stored version of a note a reader gets: `packages/memory-store/ts/repo_map/notes/versions.ts`
- Change when a note counts as stale or to be checked: `packages/memory-store/ts/repo_map/notes/status.ts`
- Change how notes follow moved files: `packages/memory-store/ts/repo_map/notes/read.ts`, `packages/memory-store/ts/repo_map/notes/write.ts`
- Change what makes the map viewer read a repository again: `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                            | Description |
| ----------------------------------------------- | --- |
| [`guidance.ts`](notes/guidance.ts.md)           | The instruction texts that tell agents how to write and read file notes and directory overviews. |
| [`interfaces.ts`](notes/interfaces.ts.md)       | Works out which names each file offers to others, who imports each one and how often it is used. |
| [`kept-snapshot.ts`](notes/kept-snapshot.ts.md) | Keeps each repository's last read map in memory and reads it again only when something on disk changed. |
| [`read.ts`](notes/read.ts.md)                   | Reads files of the map with their notes, freshness state and import links, from the working tree or a commit. |
| [`render.ts`](notes/render.ts.md)               | Turns a file note into compact markdown for agents and for the rendered map pages people read. |
| [`snapshot.ts`](notes/snapshot.ts.md)           | Reads the whole map of a repository in one call, or only its directories with their overviews. |
| [`status.ts`](notes/status.ts.md)               | Decides whether a file's own note is current, stale, to be checked or missing; a moved file's note skips this rule. |
| [`types.ts`](notes/types.ts.md)                 | The data shapes of file notes: states, notes, file views, interface rows, whole-map snapshots and write requests. |
| [`versions.ts`](notes/versions.ts.md)           | Stores every version of each file's note in an append-only log per file, and picks the one that fits a file's content. |
| [`write.ts`](notes/write.ts.md)                 | Checks and stores new file notes, one or many per call, and confirms existing ones against a file's present content. |

## Imports from

- [`packages/memory-store/ts/`](../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/analysis/`](analysis.md)
- [`packages/memory-store/ts/repo_map/module-map/`](module-map.md)
- [`packages/memory-store/ts/repo_map/pages/`](pages.md)

## Imported by

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/analysis/`](analysis.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/`](analysis/languages.md)
- [`packages/memory-store/ts/repo_map/checks/`](checks.md)
- [`packages/memory-store/ts/repo_map/cli/`](cli.md)
- [`packages/memory-store/ts/repo_map/explore/`](explore.md)
- [`packages/memory-store/ts/repo_map/render/`](render.md)
- [`packages/memory-store/ts/repo_map/scouting/`](scouting.md)
- [`packages/memory-store/ts/repo_map/views/`](views.md)
- [`packages/memory-store/ts/repo_map/visualize/`](visualize.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileState`](notes/types.ts.md#interface-FileState) | type | ×8 | ×19 |  | `packages/memory-store/ts/repo_map/notes/types.ts:10` |
| [`FileView`](notes/types.ts.md#interface-FileView) | interface | ×8 | ×12 |  | `packages/memory-store/ts/repo_map/notes/types.ts:78-81` |
| [`readRepository`](notes/snapshot.ts.md#interface-readRepository) | function | ×8 | ×11 | Every file of the module tree and every directory holding one, both sorted by path; one call for the whole map. | `packages/memory-store/ts/repo_map/notes/snapshot.ts:35-45` |
| [`FileInterface`](notes/types.ts.md#interface-FileInterface) | interface | ×7 | ×25 | One interface row: a name `path` offers (an exported definition or a name another file imports from it) and its… | `packages/memory-store/ts/repo_map/notes/types.ts:121-147` |
| [`readDirectories`](notes/snapshot.ts.md#interface-readDirectories) | function | ×6 | ×10 | The directories of `readRepository` and every file's header comment, without reading notes or analysing source. | `packages/memory-store/ts/repo_map/notes/snapshot.ts:48-57` |
| [`DirectoryView`](notes/types.ts.md#interface-DirectoryView) | interface | ×5 | ×7 |  | `packages/memory-store/ts/repo_map/notes/types.ts:149-153` |
| [`InterfaceKind`](notes/types.ts.md#interface-InterfaceKind) | type | ×5 | ×5 | What an interface row offers, by the export or definition keyword; "interface" is a TypeScript interface declaration. | `packages/memory-store/ts/repo_map/notes/types.ts:118` |
| [`RepositorySnapshot`](notes/types.ts.md#interface-RepositorySnapshot) | interface | ×5 | ×17 |  | `packages/memory-store/ts/repo_map/notes/types.ts:155-163` |
| [`NoteRead`](notes/types.ts.md#interface-NoteRead) | interface | ×4 | ×3 | One file read whole. | `packages/memory-store/ts/repo_map/notes/types.ts:84-87` |
| [`FileEntry`](notes/types.ts.md#interface-FileEntry) | interface | ×3 | ×6 | A file of the map with its note, state and imports. | `packages/memory-store/ts/repo_map/notes/types.ts:64-76` |
| [`FileNote`](notes/types.ts.md#interface-FileNote) | interface | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/notes/types.ts:27-45` |
| [`FileStatus`](notes/types.ts.md#interface-FileStatus) | type | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/notes/types.ts:12-19` |
| [`noteStates`](notes/read.ts.md#interface-noteStates) | function | ×3 | ×2 | The entries of those `paths` that are files of the read's tree, sorted by path, each once; other paths are left out. | `packages/memory-store/ts/repo_map/notes/read.ts:131-133` |
| [`ContentHash`](notes/types.ts.md#interface-ContentHash) | type | ×2 | ×1 | sha256 hex of a file's bytes; opaque: pass back what a read gave. | `packages/memory-store/ts/repo_map/notes/types.ts:25` |
| [`NotesReadOptions`](notes/types.ts.md#interface-NotesReadOptions) | type | ×2 | ×5 | `commit`: the tree read; omitted = the working tree. | `packages/memory-store/ts/repo_map/notes/types.ts:90` |
| [`noteLines`](notes/render.ts.md#interface-noteLines) | function | ×2 | ×2 | The note's text alone as lines: summary, entry, description, each non-empty list under its heading. | `packages/memory-store/ts/repo_map/notes/render.ts:38-48` |
| [`readNotes`](notes/read.ts.md#interface-readNotes) | function | ×2 | ×2 | Those of `paths` that are files of the read's tree, each read whole as by `readNote`, keyed by path; other paths are… | `packages/memory-store/ts/repo_map/notes/read.ts:96-99` |
| [`readWriterGuidance`](notes/guidance.ts.md#interface-readWriterGuidance) | function | ×2 | ×1 | What a note writer of this repository receives: NOTE_WRITER_GUIDANCE, then the repository's instructions when it has… | `packages/memory-store/ts/repo_map/notes/guidance.ts:110-117` |
| [`renderNote`](notes/render.ts.md#interface-renderNote) | function | ×2 | ×1 | One file read whole as markdown: path, state with reason, content hash, note, imports and importers. | `packages/memory-store/ts/repo_map/notes/render.ts:88-96` |
| [`writeNote`](notes/write.ts.md#interface-writeNote) | function | ×2 | ×1 | Store one new version of the note of `write.path`, written against `write.contentHash`; answers its entry. | `packages/memory-store/ts/repo_map/notes/write.ts:35-40` |
| [`DirectoriesRead`](notes/snapshot.ts.md#interface-DirectoriesRead) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/notes/snapshot.ts:27-32` |
| [`NOTE_READER_GUIDANCE`](notes/guidance.ts.md#interface-NOTE_READER_GUIDANCE) | constant | ×1 | ×0 | How to read file notes: their authority and what each state means. | `packages/memory-store/ts/repo_map/notes/guidance.ts:81-87` |
| [`NOTE_WRITER_GUIDANCE`](notes/guidance.ts.md#interface-NOTE_WRITER_GUIDANCE) | constant | ×1 | ×0 | How to write a file note: its reader, its parts, what belongs in it, and how writes and confirms are checked. | `packages/memory-store/ts/repo_map/notes/guidance.ts:49-67` |
| [`NoteText`](notes/types.ts.md#interface-NoteText) | interface | ×1 | ×0 | The text of a note as its writer supplies it. | `packages/memory-store/ts/repo_map/notes/types.ts:48-61` |
| [`NoteVersion`](notes/types.ts.md#interface-NoteVersion) | type | ×1 | ×0 | Opaque; compare for equality only. | `packages/memory-store/ts/repo_map/notes/types.ts:22` |
| [`NoteWrite`](notes/types.ts.md#interface-NoteWrite) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/notes/types.ts:92-98` |
| [`NoteWriteResult`](notes/types.ts.md#interface-NoteWriteResult) | type | ×1 | ×0 | The entry of an accepted note, or what `writeNote` throws for a refused one. | `packages/memory-store/ts/repo_map/notes/types.ts:109` |
| [`NotesConfirm`](notes/types.ts.md#interface-NotesConfirm) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/notes/types.ts:111-115` |
| [`NotesWrite`](notes/types.ts.md#interface-NotesWrite) | interface | ×1 | ×0 | Many notes of one author, checked against one read of the working tree. | `packages/memory-store/ts/repo_map/notes/types.ts:101-106` |
| [`OVERVIEW_WRITER_GUIDANCE`](notes/guidance.ts.md#interface-OVERVIEW_WRITER_GUIDANCE) | constant | ×1 | ×0 | How to write a directory overview: its reader, its parts, and what it never holds. | `packages/memory-store/ts/repo_map/notes/guidance.ts:70-78` |
| [`SnapshotDiagnostics`](notes/types.ts.md#interface-SnapshotDiagnostics) | interface | ×1 | ×0 | What the reads of a snapshot could not parse cleanly. | `packages/memory-store/ts/repo_map/notes/types.ts:166-169` |
| [`confirmNotes`](notes/write.ts.md#interface-confirmNotes) | function | ×1 | ×0 | Store for each path one confirmation of the note this checkout reads against the content now; answers the entries… | `packages/memory-store/ts/repo_map/notes/write.ts:66-85` |
| [`createSnapshotKeeper`](notes/kept-snapshot.ts.md#interface-createSnapshotKeeper) | function | ×1 | ×1 | A keeper of the last snapshot of each repository read from its store under `root` (default memory-store's). | `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:58-82` |
| [`readCurrentBaselines`](notes/read.ts.md#interface-readCurrentBaselines) | function | ×1 | ×1 | The baseline of each of `paths` that is a file of the working tree, as it is now; null when the file has no content. | `packages/memory-store/ts/repo_map/notes/read.ts:206-224` |
| [`readEntries`](notes/read.ts.md#interface-readEntries) | function | ×1 | ×1 | The entries of those `paths` that are files of the tree, sorted by path, each once; reads only those files and what… | `packages/memory-store/ts/repo_map/notes/read.ts:144-149` |
| [`readNote`](notes/read.ts.md#interface-readNote) | function | ×1 | ×0 | One file whole, with `importedBy` and its content hash; `no_such_file` when `path` is no file of the read's tree. | `packages/memory-store/ts/repo_map/notes/read.ts:88-93` |
| [`readNoteVersions`](notes/read.ts.md#interface-readNoteVersions) | function | ×1 | ×0 | Every stored version of the note of `path`, oldest first; reads the store only, so it answers for a file that is gone. | `packages/memory-store/ts/repo_map/notes/read.ts:136-141` |
| [`readNotesWithInterfaces`](notes/read.ts.md#interface-readNotesWithInterfaces) | function | ×1 | ×1 | `readNotes` plus the interface rows of the files in `notes` only. | `packages/memory-store/ts/repo_map/notes/read.ts:104-112` |
| [`readTreeAnalyses`](notes/read.ts.md#interface-readTreeAnalyses) | function | ×1 | ×1 | The analysis of every file of the tree with a grammar and content, and the files of the tree that have content. | `packages/memory-store/ts/repo_map/notes/read.ts:187-198` |
| [`readWriterInstructions`](notes/guidance.ts.md#interface-readWriterInstructions) | function | ×1 | ×0 | The repository's writer instructions, trimmed; null when it has none. | `packages/memory-store/ts/repo_map/notes/guidance.ts:90-107` |
| [`stateMarker`](notes/render.ts.md#interface-stateMarker) | function | ×1 | ×1 | The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current. | `packages/memory-store/ts/repo_map/notes/render.ts:33-35` |
| [`writeNotes`](notes/write.ts.md#interface-writeNotes) | function | ×1 | ×0 | Store one new version per accepted note; answers one result per element of `write.notes`, in the given order. | `packages/memory-store/ts/repo_map/notes/write.ts:47-63` |

**`FileState`** · `packages/memory-store/ts/repo_map/notes/types.ts:10` · type · ×8 files · ×19 uses

```ts
export type FileState
```

**`FileView`** · `packages/memory-store/ts/repo_map/notes/types.ts:78-81` · interface · ×8 files · ×12 uses

```ts
export interface FileView extends FileEntry
```

**`readRepository`** · `packages/memory-store/ts/repo_map/notes/snapshot.ts:35-45` · function · ×8 files · ×11 uses

```ts
export async function readRepository(repositoryDir: string, options: NotesReadOptions = {}): Promise<RepositorySnapshot>
```

Every file of the module tree and every directory holding one, both sorted by path; one call for the whole map.

**`FileInterface`** · `packages/memory-store/ts/repo_map/notes/types.ts:121-147` · interface · ×7 files · ×25 uses

```ts
export interface FileInterface
```

One interface row: a name `path` offers (an exported definition or a name another file imports from it) and its importers.

**`readDirectories`** · `packages/memory-store/ts/repo_map/notes/snapshot.ts:48-57` · function · ×6 files · ×10 uses

```ts
export async function readDirectories(repositoryDir: string, options: NotesReadOptions = {}): Promise<DirectoriesRead>
```

The directories of `readRepository` and every file's header comment, without reading notes or analysing source.

**`DirectoryView`** · `packages/memory-store/ts/repo_map/notes/types.ts:149-153` · interface · ×5 files · ×7 uses

```ts
export interface DirectoryView
```

**`InterfaceKind`** · `packages/memory-store/ts/repo_map/notes/types.ts:118` · type · ×5 files · ×5 uses

```ts
export type InterfaceKind
```

What an interface row offers, by the export or definition keyword; "interface" is a TypeScript interface declaration.

**`RepositorySnapshot`** · `packages/memory-store/ts/repo_map/notes/types.ts:155-163` · interface · ×5 files · ×17 uses

```ts
export interface RepositorySnapshot
```

**`NoteRead`** · `packages/memory-store/ts/repo_map/notes/types.ts:84-87` · interface · ×4 files · ×3 uses

```ts
export interface NoteRead extends FileView
```

One file read whole.

**`FileEntry`** · `packages/memory-store/ts/repo_map/notes/types.ts:64-76` · interface · ×3 files · ×6 uses

```ts
export interface FileEntry
```

A file of the map with its note, state and imports.

**`FileNote`** · `packages/memory-store/ts/repo_map/notes/types.ts:27-45` · interface · ×3 files · ×2 uses

```ts
export interface FileNote
```

**`FileStatus`** · `packages/memory-store/ts/repo_map/notes/types.ts:12-19` · type · ×3 files · ×3 uses

```ts
export type FileStatus
```

**`noteStates`** · `packages/memory-store/ts/repo_map/notes/read.ts:131-133` · function · ×3 files · ×2 uses

```ts
export async function noteStates(repositoryDir: string, paths: readonly string[], options: NotesReadOptions = {}): Promise<FileEntry[]>
```

The entries of those `paths` that are files of the read's tree, sorted by path, each once; other paths are left out.

**`ContentHash`** · `packages/memory-store/ts/repo_map/notes/types.ts:25` · type · ×2 files · ×1 uses

```ts
export type ContentHash
```

sha256 hex of a file's bytes; opaque: pass back what a read gave.

**`NotesReadOptions`** · `packages/memory-store/ts/repo_map/notes/types.ts:90` · type · ×2 files · ×5 uses

```ts
export type NotesReadOptions
```

`commit`: the tree read; omitted = the working tree.

**`noteLines`** · `packages/memory-store/ts/repo_map/notes/render.ts:38-48` · function · ×2 files · ×2 uses

```ts
export function noteLines(note: FileNote): string[]
```

The note's text alone as lines: summary, entry, description, each non-empty list under its heading.

**`readNotes`** · `packages/memory-store/ts/repo_map/notes/read.ts:96-99` · function · ×2 files · ×2 uses

```ts
export async function readNotes(repositoryDir: string, paths: readonly string[], options: NotesReadOptions = {}): Promise<Map<string, NoteRead>>
```

Those of `paths` that are files of the read's tree, each read whole as by `readNote`, keyed by path; other paths are left out.

**`readWriterGuidance`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:110-117` · function · ×2 files · ×1 uses

```ts
export async function readWriterGuidance(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<string>
```

What a note writer of this repository receives: NOTE_WRITER_GUIDANCE, then the repository's instructions when it has some.

**`renderNote`** · `packages/memory-store/ts/repo_map/notes/render.ts:88-96` · function · ×2 files · ×1 uses

```ts
export function renderNote(read: NoteRead): string
```

One file read whole as markdown: path, state with reason, content hash, note, imports and importers.

**`writeNote`** · `packages/memory-store/ts/repo_map/notes/write.ts:35-40` · function · ×2 files · ×1 uses

```ts
export async function writeNote(write: NoteWrite): Promise<FileEntry>
```

Store one new version of the note of `write.path`, written against `write.contentHash`; answers its entry.

**`DirectoriesRead`** · `packages/memory-store/ts/repo_map/notes/snapshot.ts:27-32` · interface · ×1 files · ×0 uses

```ts
export interface DirectoriesRead
```

**`NOTE_READER_GUIDANCE`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:81-87` · constant · ×1 files · ×0 uses

```ts
export const NOTE_READER_GUIDANCE
```

How to read file notes: their authority and what each state means.

**`NOTE_WRITER_GUIDANCE`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:49-67` · constant · ×1 files · ×0 uses

```ts
export const NOTE_WRITER_GUIDANCE
```

How to write a file note: its reader, its parts, what belongs in it, and how writes and confirms are checked.

**`NoteText`** · `packages/memory-store/ts/repo_map/notes/types.ts:48-61` · interface · ×1 files · ×0 uses

```ts
export interface NoteText
```

The text of a note as its writer supplies it.

**`NoteVersion`** · `packages/memory-store/ts/repo_map/notes/types.ts:22` · type · ×1 files · ×0 uses

```ts
export type NoteVersion
```

Opaque; compare for equality only.

**`NoteWrite`** · `packages/memory-store/ts/repo_map/notes/types.ts:92-98` · interface · ×1 files · ×0 uses

```ts
export interface NoteWrite extends NoteText, Partial<StoreOptions>
```

**`NoteWriteResult`** · `packages/memory-store/ts/repo_map/notes/types.ts:109` · type · ×1 files · ×0 uses

```ts
export type NoteWriteResult
```

The entry of an accepted note, or what `writeNote` throws for a refused one.

**`NotesConfirm`** · `packages/memory-store/ts/repo_map/notes/types.ts:111-115` · interface · ×1 files · ×0 uses

```ts
export interface NotesConfirm extends Partial<StoreOptions>
```

**`NotesWrite`** · `packages/memory-store/ts/repo_map/notes/types.ts:101-106` · interface · ×1 files · ×0 uses

```ts
export interface NotesWrite extends Partial<StoreOptions>
```

Many notes of one author, checked against one read of the working tree.

**`OVERVIEW_WRITER_GUIDANCE`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:70-78` · constant · ×1 files · ×0 uses

```ts
export const OVERVIEW_WRITER_GUIDANCE
```

How to write a directory overview: its reader, its parts, and what it never holds.

**`SnapshotDiagnostics`** · `packages/memory-store/ts/repo_map/notes/types.ts:166-169` · interface · ×1 files · ×0 uses

```ts
export interface SnapshotDiagnostics
```

What the reads of a snapshot could not parse cleanly.

**`confirmNotes`** · `packages/memory-store/ts/repo_map/notes/write.ts:66-85` · function · ×1 files · ×0 uses

```ts
export async function confirmNotes(confirm: NotesConfirm): Promise<FileEntry[]>
```

Store for each path one confirmation of the note this checkout reads against the content now; answers the entries sorted by path.

**`createSnapshotKeeper`** · `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:58-82` · function · ×1 files · ×1 uses

```ts
export function createSnapshotKeeper(root?: string): SnapshotKeeper
```

A keeper of the last snapshot of each repository read from its store under `root` (default memory-store's).

- The check at each request takes about 10 ms at 5,700 files
- Concurrent requests share one pending read; a failed read is not kept

**`readCurrentBaselines`** · `packages/memory-store/ts/repo_map/notes/read.ts:206-224` · function · ×1 files · ×1 uses

```ts
export async function readCurrentBaselines(
  repositoryDir: string,
  paths: readonly string[],
  storeDirectory: string | null = null,
): Promise<Map<string, NoteBaseline | null>>
```

The baseline of each of `paths` that is a file of the working tree, as it is now; null when the file has no content.

- An import without content has no hash to store and is left out, so the file stays `check` until it has content again
- `storeDirectory`: where the parse cache lives; null uses none

**`readEntries`** · `packages/memory-store/ts/repo_map/notes/read.ts:144-149` · function · ×1 files · ×1 uses

```ts
export async function readEntries(repositoryDir: string, paths: readonly string[], options: TreeReadOptions = {}): Promise<FileEntry[]>
```

The entries of those `paths` that are files of the tree, sorted by path, each once; reads only those files and what their state needs.

**`readNote`** · `packages/memory-store/ts/repo_map/notes/read.ts:88-93` · function · ×1 files · ×0 uses

```ts
export async function readNote(repositoryDir: string, path: string, options: NotesReadOptions = {}): Promise<NoteRead>
```

One file whole, with `importedBy` and its content hash; `no_such_file` when `path` is no file of the read's tree.

**`readNoteVersions`** · `packages/memory-store/ts/repo_map/notes/read.ts:136-141` · function · ×1 files · ×0 uses

```ts
export async function readNoteVersions(repositoryDir: string, path: string, options: Partial<StoreOptions> = {}): Promise<FileNote[]>
```

Every stored version of the note of `path`, oldest first; reads the store only, so it answers for a file that is gone.

**`readNotesWithInterfaces`** · `packages/memory-store/ts/repo_map/notes/read.ts:104-112` · function · ×1 files · ×1 uses

```ts
export async function readNotesWithInterfaces(
  repositoryDir: string,
  paths: readonly string[],
  options: NotesReadOptions = {},
): Promise<{ notes: Map<string, NoteRead>; interfaces: FileInterface[] }>
```

`readNotes` plus the interface rows of the files in `notes` only.

**`readTreeAnalyses`** · `packages/memory-store/ts/repo_map/notes/read.ts:187-198` · function · ×1 files · ×1 uses

```ts
export async function readTreeAnalyses(
  repositoryDir: string,
  options: TreeReadOptions = {},
): Promise<{ analyses: Map<string, FileAnalysis>; filesWithContent: Set<string> }>
```

The analysis of every file of the tree with a grammar and content, and the files of the tree that have content.

- Reads no note; the store's directory holds the parse cache
- A file without grammar is read up to HEADER_READ_BYTES only, enough to tell whether it has content

**`readWriterInstructions`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:90-107` · function · ×1 files · ×0 uses

```ts
export async function readWriterInstructions(
  repositoryDir: string,
  options: Partial<StoreOptions> = {},
): Promise<string | null>
```

The repository's writer instructions, trimmed; null when it has none.

**`stateMarker`** · `packages/memory-store/ts/repo_map/notes/render.ts:33-35` · function · ×1 files · ×1 uses

```ts
export function stateMarker(status: FileStatus): string
```

The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current.

**`writeNotes`** · `packages/memory-store/ts/repo_map/notes/write.ts:47-63` · function · ×1 files · ×0 uses

```ts
export async function writeNotes(write: NotesWrite): Promise<NoteWriteResult[]>
```

Store one new version per accepted note; answers one result per element of `write.notes`, in the given order.

- An invalid author or a failed read of the working tree rejects the call before anything is written
