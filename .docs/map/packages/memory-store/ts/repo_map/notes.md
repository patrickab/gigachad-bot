# `packages/memory-store/ts/repo_map/notes`

Reads, checks and stores the notes that describe each file of a repository, and decides whether a note is still valid.

A file note is a short text telling a reader what one source file is for. Notes are kept outside the repository and tied to file contents instead of commits, so rewriting git history does not invalidate them. Every view of the map that shows files gets their notes, states and import links here, and the texts that teach agents to write notes and overviews live here too.

A read takes the files of the module tree from disk or from a commit, analyses their imports, chooses for each file the newest stored note version written for its present content, else the newest of all, and lets the status rule mark each file as current, stale, to be checked or unexplored. So a note one worktree writes for changed code leaves the file's note in other checkouts as it is. A file without a note is current when it has a header comment, and a moved file that carries its old note is current without the rule. A reader of directory overviews alone gets a cheaper read that opens no note and analyses no source. The map viewer's server gets the whole map from a snapshot kept in memory: the files and folders a read opens are recorded as it goes, and the map is read again once one of them changed on disk. A write takes one or many notes, each with the content hash its writer read, and checks them against one read of the working tree; a refused note stores nothing and blocks no other. A confirmation of several files takes the versions a read of that checkout shows and is stored only when all of them pass. Each accepted write or confirmation appends one version to that file's own log under the store directory.

## Boundaries

- Knows no caller's tool names: the guidance texts are embedded by callers and must not mention their tools
- The status rule, the interface computation and the note rendering stay pure, without file access

## Where to change

- Add a new part to a file note: `packages/memory-store/ts/repo_map/notes/guidance.ts`, `packages/memory-store/ts/repo_map/notes/render.ts`, `packages/memory-store/ts/repo_map/notes/types.ts`, `packages/memory-store/ts/repo_map/notes/versions.ts`, `packages/memory-store/ts/repo_map/notes/write.ts`
- Change the rules agents follow when writing notes or directory overviews: `packages/memory-store/ts/repo_map/notes/guidance.ts`
- Change which stored version of a note a reader gets: `packages/memory-store/ts/repo_map/notes/versions.ts`
- Change when a note counts as stale or to be checked: `packages/memory-store/ts/repo_map/notes/status.ts`
- Change how notes follow moved files: `packages/memory-store/ts/repo_map/notes/read.ts`, `packages/memory-store/ts/repo_map/notes/write.ts`
- Change when the map viewer reads a repository again: `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts`, `packages/memory-store/ts/repo_map/notes/read.ts`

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
- [`packages/memory-store/ts/repo_map/module-map/`](module-map.md)
- [`packages/memory-store/ts/repo_map/render/`](render.md)
- [`packages/memory-store/ts/repo_map/scouting/`](scouting.md)
- [`packages/memory-store/ts/repo_map/views/`](views.md)
- [`packages/memory-store/ts/repo_map/visualize/`](visualize.md)
- [`packages/memory-store/ts/repo_map/visualize/client/`](visualize/client.md)
- [`src/frontend/lib/repo-map/`](../../../../src/frontend/lib/repo-map.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileState`](notes/types.ts.md#interface-FileState) | type | ×13 | ×22 |  | `packages/memory-store/ts/repo_map/notes/types.ts:5` |
| [`FileInterface`](notes/types.ts.md#interface-FileInterface) | interface | ×11 | ×29 | A name a file offers, exported or imported by another file, with its importers. | `packages/memory-store/ts/repo_map/notes/types.ts:106-130` |
| [`FileView`](notes/types.ts.md#interface-FileView) | interface | ×8 | ×12 |  | `packages/memory-store/ts/repo_map/notes/types.ts:66-69` |
| [`readRepository`](notes/snapshot.ts.md#interface-readRepository) | function | ×8 | ×9 | The whole map of the working tree or of `options.commit`. | `packages/memory-store/ts/repo_map/notes/snapshot.ts:20-30` |
| [`readDirectories`](notes/snapshot.ts.md#interface-readDirectories) | function | ×7 | ×11 | The directories of `readRepository` and every file's header comment; reads no note and analyses no source. | `packages/memory-store/ts/repo_map/notes/snapshot.ts:33-42` |
| [`DirectoryView`](notes/types.ts.md#interface-DirectoryView) | interface | ×6 | ×8 |  | `packages/memory-store/ts/repo_map/notes/types.ts:132-137` |
| [`RepositorySnapshot`](notes/types.ts.md#interface-RepositorySnapshot) | interface | ×5 | ×21 |  | `packages/memory-store/ts/repo_map/notes/types.ts:139-147` |
| [`FileNote`](notes/types.ts.md#interface-FileNote) | interface | ×4 | ×3 |  | `packages/memory-store/ts/repo_map/notes/types.ts:22-36` |
| [`InterfaceKind`](notes/types.ts.md#interface-InterfaceKind) | type | ×4 | ×5 |  | `packages/memory-store/ts/repo_map/notes/types.ts:103` |
| [`NoteRead`](notes/types.ts.md#interface-NoteRead) | interface | ×4 | ×5 |  | `packages/memory-store/ts/repo_map/notes/types.ts:71-74` |
| [`noteStates`](notes/read.ts.md#interface-noteStates) | function | ×4 | ×3 | The entries of those `paths` that are files of the read's tree, sorted by path, each once. | `packages/memory-store/ts/repo_map/notes/read.ts:98-103` |
| [`FileEntry`](notes/types.ts.md#interface-FileEntry) | interface | ×3 | ×6 |  | `packages/memory-store/ts/repo_map/notes/types.ts:53-64` |
| [`FileStatus`](notes/types.ts.md#interface-FileStatus) | type | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/notes/types.ts:7-14` |
| [`NotesReadOptions`](notes/types.ts.md#interface-NotesReadOptions) | type | ×3 | ×6 | `commit`: read its tree instead of the working tree. | `packages/memory-store/ts/repo_map/notes/types.ts:77` |
| [`writeNote`](notes/write.ts.md#interface-writeNote) | function | ×3 | ×2 | Store one new version of the note of `write.path` and answer its entry; throws when the note is refused. | `packages/memory-store/ts/repo_map/notes/write.ts:16-21` |
| [`NOTE_LISTS`](notes/render.ts.md#interface-NOTE_LISTS) | constant | ×2 | ×2 | The list parts of a note with their headings, in the order they are shown. | `packages/memory-store/ts/repo_map/notes/render.ts:18-24` |
| [`NoteText`](notes/types.ts.md#interface-NoteText) | interface | ×2 | ×1 | The text of a note as its writer supplies it; each element of a list is one line. | `packages/memory-store/ts/repo_map/notes/types.ts:39-51` |
| [`noteLines`](notes/render.ts.md#interface-noteLines) | function | ×2 | ×2 | The whole text of a note as lines, without its version or the file's state. | `packages/memory-store/ts/repo_map/notes/render.ts:32-35` |
| [`readHeaders`](notes/read.ts.md#interface-readHeaders) | function | ×2 | ×1 | The whole header comment of every file of the tree, null without one; opens no store. | `packages/memory-store/ts/repo_map/notes/read.ts:118-121` |
| [`readNote`](notes/read.ts.md#interface-readNote) | function | ×2 | ×1 | One file of the read's tree with its importers and content hash; throws `no_such_file` for another path. | `packages/memory-store/ts/repo_map/notes/read.ts:46-51` |
| [`readNotes`](notes/read.ts.md#interface-readNotes) | function | ×2 | ×2 | `readNote` for those of `paths` that are files of the read's tree. | `packages/memory-store/ts/repo_map/notes/read.ts:54-57` |
| [`ContentHash`](notes/types.ts.md#interface-ContentHash) | type | ×1 | ×1 | Opaque: pass back what a read gave. | `packages/memory-store/ts/repo_map/notes/types.ts:20` |
| [`DirectoriesRead`](notes/snapshot.ts.md#interface-DirectoriesRead) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/notes/snapshot.ts:12-17` |
| [`NOTE_READER_GUIDANCE`](notes/guidance.ts.md#interface-NOTE_READER_GUIDANCE) | constant | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/notes/guidance.ts:61-69` |
| [`NOTE_WRITER_GUIDANCE`](notes/guidance.ts.md#interface-NOTE_WRITER_GUIDANCE) | constant | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/notes/guidance.ts:29-47` |
| [`OVERVIEW_WRITER_GUIDANCE`](notes/guidance.ts.md#interface-OVERVIEW_WRITER_GUIDANCE) | constant | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/notes/guidance.ts:49-59` |
| [`confirmNotes`](notes/write.ts.md#interface-confirmNotes) | function | ×1 | ×0 | Confirm for the content now the note a read of this checkout shows for each path, and answer the entries sorted by… | `packages/memory-store/ts/repo_map/notes/write.ts:46-69` |
| [`contentHashOnDisk`](notes/read.ts.md#interface-contentHashOnDisk) | function | ×1 | ×1 | The content hash of the file `path` on disk under `root` as it is now; null when it is missing or no regular file. | `packages/memory-store/ts/repo_map/notes/read.ts:330-333` |
| [`createSnapshotKeeper`](notes/kept-snapshot.ts.md#interface-createSnapshotKeeper) | function | ×1 | ×1 | A keeper of the snapshots of repositories whose stores lie under `root` (default memory-store's). | `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:26-50` |
| [`folderIdsOfTree`](notes/snapshot.ts.md#interface-folderIdsOfTree) | function | ×1 | ×1 | The ID of every directory of `tree`, those the map leaves out included, so that all reads of a tree agree on them. | `packages/memory-store/ts/repo_map/notes/snapshot.ts:60-63` |
| [`interfaceRows`](notes/interfaces.ts.md#interface-interfaceRows) | function | ×1 | ×1 | The rows of `askedPaths`, by default of every file, sorted by path then name; `analyses` holds the whole tree, whose… | `packages/memory-store/ts/repo_map/notes/interfaces.ts:34-40` |
| [`readContentHashes`](notes/read.ts.md#interface-readContentHashes) | function | ×1 | ×1 | The content hash of each of `paths`, null for one that has no content or is no file of the read's tree. | `packages/memory-store/ts/repo_map/notes/read.ts:87-95` |
| [`readCurrentBaselines`](notes/read.ts.md#interface-readCurrentBaselines) | function | ×1 | ×1 | The baseline of each of `readCurrentFiles`. | `packages/memory-store/ts/repo_map/notes/read.ts:165-172` |
| [`readModuleTree`](notes/snapshot.ts.md#interface-readModuleTree) | function | ×1 | ×1 | The module tree of the working tree or of `commit`. | `packages/memory-store/ts/repo_map/notes/snapshot.ts:66-68` |
| [`readNotesWithInterfaces`](notes/read.ts.md#interface-readNotesWithInterfaces) | function | ×1 | ×1 | `readNotes` with the interface rows of the files it answers. | `packages/memory-store/ts/repo_map/notes/read.ts:60-68` |
| [`readTreeAnalyses`](notes/read.ts.md#interface-readTreeAnalyses) | function | ×1 | ×1 | The analysis of every file of the tree with a grammar and content, and every file with content; reads no note. | `packages/memory-store/ts/repo_map/notes/read.ts:124-133` |
| [`readWriterGuidance`](notes/guidance.ts.md#interface-readWriterGuidance) | function | ×1 | ×1 | What a note writer of this repository receives: the general rules, then the owner's instructions. | `packages/memory-store/ts/repo_map/notes/guidance.ts:92-99` |
| [`readWriterInstructions`](notes/guidance.ts.md#interface-readWriterInstructions) | function | ×1 | ×0 | The repository's writer instructions, null when it has none; throws `invalid_instructions` for a text over the limit. | `packages/memory-store/ts/repo_map/notes/guidance.ts:72-89` |
| [`renderNote`](notes/render.ts.md#interface-renderNote) | function | ×1 | ×1 | `renderWrittenNote` with the content hash, the imports and the importers. | `packages/memory-store/ts/repo_map/notes/render.ts:89-97` |
| [`renderWrittenNote`](notes/render.ts.md#interface-renderWrittenNote) | function | ×1 | ×1 | What is written about a file, for below a heading that shows path, summary and entry: state with reason, and note. | `packages/memory-store/ts/repo_map/notes/render.ts:84-86` |
| [`stateMarker`](notes/render.ts.md#interface-stateMarker) | function | ×1 | ×1 | The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current. | `packages/memory-store/ts/repo_map/notes/render.ts:27-29` |
| [`writeNotes`](notes/write.ts.md#interface-writeNotes) | function | ×1 | ×0 | Store one new version per accepted note and answer one result per note, in the given order; a refused note blocks no… | `packages/memory-store/ts/repo_map/notes/write.ts:24-43` |

**`FileState`** · `packages/memory-store/ts/repo_map/notes/types.ts:5` · type · ×13 files · ×22 uses

```ts
export type FileState
```

**`FileInterface`** · `packages/memory-store/ts/repo_map/notes/types.ts:106-130` · interface · ×11 files · ×29 uses

```ts
export interface FileInterface
```

A name a file offers, exported or imported by another file, with its importers.

**`FileView`** · `packages/memory-store/ts/repo_map/notes/types.ts:66-69` · interface · ×8 files · ×12 uses

```ts
export interface FileView extends FileEntry
```

**`readRepository`** · `packages/memory-store/ts/repo_map/notes/snapshot.ts:20-30` · function · ×8 files · ×9 uses

```ts
export async function readRepository(repositoryDir: string, options: TreeReadOptions = {}): Promise<RepositorySnapshot>
```

The whole map of the working tree or of `options.commit`.

**`readDirectories`** · `packages/memory-store/ts/repo_map/notes/snapshot.ts:33-42` · function · ×7 files · ×11 uses

```ts
export async function readDirectories(repositoryDir: string, options: TreeReadOptions = {}): Promise<DirectoriesRead>
```

The directories of `readRepository` and every file's header comment; reads no note and analyses no source.

**`DirectoryView`** · `packages/memory-store/ts/repo_map/notes/types.ts:132-137` · interface · ×6 files · ×8 uses

```ts
export interface DirectoryView
```

**`RepositorySnapshot`** · `packages/memory-store/ts/repo_map/notes/types.ts:139-147` · interface · ×5 files · ×21 uses

```ts
export interface RepositorySnapshot
```

**`FileNote`** · `packages/memory-store/ts/repo_map/notes/types.ts:22-36` · interface · ×4 files · ×3 uses

```ts
export interface FileNote
```

**`InterfaceKind`** · `packages/memory-store/ts/repo_map/notes/types.ts:103` · type · ×4 files · ×5 uses

```ts
export type InterfaceKind
```

**`NoteRead`** · `packages/memory-store/ts/repo_map/notes/types.ts:71-74` · interface · ×4 files · ×5 uses

```ts
export interface NoteRead extends FileView
```

**`noteStates`** · `packages/memory-store/ts/repo_map/notes/read.ts:98-103` · function · ×4 files · ×3 uses

```ts
export async function noteStates(repositoryDir: string, paths: readonly string[], options: TreeReadOptions = {}): Promise<FileEntry[]>
```

The entries of those `paths` that are files of the read's tree, sorted by path, each once.

**`FileEntry`** · `packages/memory-store/ts/repo_map/notes/types.ts:53-64` · interface · ×3 files · ×6 uses

```ts
export interface FileEntry
```

**`FileStatus`** · `packages/memory-store/ts/repo_map/notes/types.ts:7-14` · type · ×3 files · ×3 uses

```ts
export type FileStatus
```

**`NotesReadOptions`** · `packages/memory-store/ts/repo_map/notes/types.ts:77` · type · ×3 files · ×6 uses

```ts
export type NotesReadOptions
```

`commit`: read its tree instead of the working tree.

**`writeNote`** · `packages/memory-store/ts/repo_map/notes/write.ts:16-21` · function · ×3 files · ×2 uses

```ts
export async function writeNote(write: NoteWrite): Promise<FileEntry>
```

Store one new version of the note of `write.path` and answer its entry; throws when the note is refused.

**`NOTE_LISTS`** · `packages/memory-store/ts/repo_map/notes/render.ts:18-24` · constant · ×2 files · ×2 uses

```ts
export const NOTE_LISTS: ReadonlyArray<[heading: string, key: "consumes" | "provides" | "invariants" | "state" | "facts"]>
```

The list parts of a note with their headings, in the order they are shown.

**`NoteText`** · `packages/memory-store/ts/repo_map/notes/types.ts:39-51` · interface · ×2 files · ×1 uses

```ts
export interface NoteText
```

The text of a note as its writer supplies it; each element of a list is one line.

**`noteLines`** · `packages/memory-store/ts/repo_map/notes/render.ts:32-35` · function · ×2 files · ×2 uses

```ts
export function noteLines(note: FileNote): string[]
```

The whole text of a note as lines, without its version or the file's state.

**`readHeaders`** · `packages/memory-store/ts/repo_map/notes/read.ts:118-121` · function · ×2 files · ×1 uses

```ts
export async function readHeaders(repositoryDir: string, options: TreeReadOptions = {}): Promise<Map<string, string | null>>
```

The whole header comment of every file of the tree, null without one; opens no store.

**`readNote`** · `packages/memory-store/ts/repo_map/notes/read.ts:46-51` · function · ×2 files · ×1 uses

```ts
export async function readNote(repositoryDir: string, path: string, options: NotesReadOptions = {}): Promise<NoteRead>
```

One file of the read's tree with its importers and content hash; throws `no_such_file` for another path.

**`readNotes`** · `packages/memory-store/ts/repo_map/notes/read.ts:54-57` · function · ×2 files · ×2 uses

```ts
export async function readNotes(repositoryDir: string, paths: readonly string[], options: NotesReadOptions = {}): Promise<Map<string, NoteRead>>
```

`readNote` for those of `paths` that are files of the read's tree.

**`ContentHash`** · `packages/memory-store/ts/repo_map/notes/types.ts:20` · type · ×1 files · ×1 uses

```ts
export type ContentHash
```

Opaque: pass back what a read gave.

**`DirectoriesRead`** · `packages/memory-store/ts/repo_map/notes/snapshot.ts:12-17` · interface · ×1 files · ×0 uses

```ts
export interface DirectoriesRead
```

**`NOTE_READER_GUIDANCE`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:61-69` · constant · ×1 files · ×0 uses

```ts
export const NOTE_READER_GUIDANCE
```

**`NOTE_WRITER_GUIDANCE`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:29-47` · constant · ×1 files · ×0 uses

```ts
export const NOTE_WRITER_GUIDANCE
```

**`OVERVIEW_WRITER_GUIDANCE`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:49-59` · constant · ×1 files · ×0 uses

```ts
export const OVERVIEW_WRITER_GUIDANCE
```

**`confirmNotes`** · `packages/memory-store/ts/repo_map/notes/write.ts:46-69` · function · ×1 files · ×0 uses

```ts
export async function confirmNotes(confirm: NotesConfirm): Promise<FileEntry[]>
```

Confirm for the content now the note a read of this checkout shows for each path, and answer the entries sorted by path; one refused path stores nothing.

**`contentHashOnDisk`** · `packages/memory-store/ts/repo_map/notes/read.ts:330-333` · function · ×1 files · ×1 uses

```ts
export async function contentHashOnDisk(root: string, path: string): Promise<ContentHash | null>
```

The content hash of the file `path` on disk under `root` as it is now; null when it is missing or no regular file.

**`createSnapshotKeeper`** · `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:26-50` · function · ×1 files · ×1 uses

```ts
export function createSnapshotKeeper(root?: string): SnapshotKeeper
```

A keeper of the snapshots of repositories whose stores lie under `root` (default memory-store's).

**`folderIdsOfTree`** · `packages/memory-store/ts/repo_map/notes/snapshot.ts:60-63` · function · ×1 files · ×1 uses

```ts
export function folderIdsOfTree({ paths, excluded }: ModuleTree): Map<DirectoryPath, string>
```

The ID of every directory of `tree`, those the map leaves out included, so that all reads of a tree agree on them.

**`interfaceRows`** · `packages/memory-store/ts/repo_map/notes/interfaces.ts:34-40` · function · ×1 files · ×1 uses

```ts
export function interfaceRows(analyses: ReadonlyMap<string, FileAnalysis>, askedPaths?: ReadonlySet<string>): FileInterface[]
```

The rows of `askedPaths`, by default of every file, sorted by path then name; `analyses` holds the whole tree, whose files are the importers.

**`readContentHashes`** · `packages/memory-store/ts/repo_map/notes/read.ts:87-95` · function · ×1 files · ×1 uses

```ts
export async function readContentHashes(
  repositoryDir: string,
  paths: readonly string[],
  options: TreeReadOptions = {},
): Promise<Map<string, ContentHash | null>>
```

The content hash of each of `paths`, null for one that has no content or is no file of the read's tree.

**`readCurrentBaselines`** · `packages/memory-store/ts/repo_map/notes/read.ts:165-172` · function · ×1 files · ×1 uses

```ts
export async function readCurrentBaselines(
  repositoryDir: string,
  paths: readonly string[],
  storeDirectory: string | null = null,
): Promise<Map<string, NoteBaseline | null>>
```

The baseline of each of `readCurrentFiles`.

**`readModuleTree`** · `packages/memory-store/ts/repo_map/notes/snapshot.ts:66-68` · function · ×1 files · ×1 uses

```ts
export function readModuleTree(repositoryDir: string, commit: string | undefined): Promise<ModuleTree>
```

The module tree of the working tree or of `commit`.

**`readNotesWithInterfaces`** · `packages/memory-store/ts/repo_map/notes/read.ts:60-68` · function · ×1 files · ×1 uses

```ts
export async function readNotesWithInterfaces(
  repositoryDir: string,
  paths: readonly string[],
  options: TreeReadOptions = {},
): Promise<{ notes: Map<string, NoteRead>; interfaces: FileInterface[] }>
```

`readNotes` with the interface rows of the files it answers.

**`readTreeAnalyses`** · `packages/memory-store/ts/repo_map/notes/read.ts:124-133` · function · ×1 files · ×1 uses

```ts
export async function readTreeAnalyses(
  repositoryDir: string,
  options: TreeReadOptions = {},
): Promise<{ analyses: Map<string, FileAnalysis>; filesWithContent: Set<string> }>
```

The analysis of every file of the tree with a grammar and content, and every file with content; reads no note.

**`readWriterGuidance`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:92-99` · function · ×1 files · ×1 uses

```ts
export async function readWriterGuidance(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<string>
```

What a note writer of this repository receives: the general rules, then the owner's instructions.

**`readWriterInstructions`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:72-89` · function · ×1 files · ×0 uses

```ts
export async function readWriterInstructions(
  repositoryDir: string,
  options: Partial<StoreOptions> = {},
): Promise<string | null>
```

The repository's writer instructions, null when it has none; throws `invalid_instructions` for a text over the limit.

**`renderNote`** · `packages/memory-store/ts/repo_map/notes/render.ts:89-97` · function · ×1 files · ×1 uses

```ts
export function renderNote(read: NoteRead): string
```

`renderWrittenNote` with the content hash, the imports and the importers.

**`renderWrittenNote`** · `packages/memory-store/ts/repo_map/notes/render.ts:84-86` · function · ×1 files · ×1 uses

```ts
export function renderWrittenNote(state: NoteState): string
```

What is written about a file, for below a heading that shows path, summary and entry: state with reason, and note.

**`stateMarker`** · `packages/memory-store/ts/repo_map/notes/render.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function stateMarker(status: FileStatus): string
```

The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current.

**`writeNotes`** · `packages/memory-store/ts/repo_map/notes/write.ts:24-43` · function · ×1 files · ×0 uses

```ts
export async function writeNotes(write: NotesWrite): Promise<NoteWriteResult[]>
```

Store one new version per accepted note and answer one result per note, in the given order; a refused note blocks no other.
