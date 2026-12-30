# `packages/memory-store/ts/repo_map/notes/read.ts`

Reads files of the map with their notes, freshness state and import links, from the working tree or a commit.

Every view of the map that shows file notes gets its data here. It combines the module tree, the file contents, the source analysis and the stored notes, and it recognises a moved file by its content so that its note follows it.

Consumes:
- The module tree, which decides which files belong to the map
- File bytes from disk or from a commit's git blobs
- The source analysis for import links, with its parse cache in the store directory
- The stored note versions and the rule choosing one by content, including versions under paths that no longer exist

Provides:
- Entries of some paths, or some or all files with their importers and interface rows; for all files also headers and parse diagnostics
- The header comments of all files alone, without opening a store or analysing source
- The content hashes of some paths, null where a path has no content or is no file of the tree
- The current content and import hashes a note write or confirm is stored against
- The analyses of the whole tree without notes, for the import graph of affected tests

Invariants:
- The working tree and a commit differ only in where the file list and the bytes come from; every later rule is the same
- Each file is read at most once per call and in a fixed number of batches, so the number of git processes does not grow with the files
- A tracked file that is missing or no regular file (a symlink) has no content and is no failure; any other failed read from disk rejects naming the file, a failed git call rejects with git's message
- Reads create nothing in the store but the checkout record, its directory and the parse cache

State:
- Contents, hashes and analyses are memoised for one call only
- The parse cache persists in the store directory; the read of baselines resolves no store and uses the cache only when its caller passes that directory

Facts:
- Noted files are loaded and hashed before their imports, because the note, and with it the imports of its baseline, is chosen by the file's hash
- Reading some notes whole still analyses every source file of the tree, because importers can only be found that way; notes, hashes and headers are read only for the asked files and what their state needs
- A malformed note log fails a read of some files only when it belongs to an asked file, or to a path outside the tree while an asked file has no own note
- A moved file carries an old note when the orphan notes whose newest version has its content hash all have the same text, and then the newest of them; with differing texts it carries none
- Disk files are read one after the other so that a large tree does not open every file at once
- Ask a tree read for hashes and analyses before heads: a file read only at its start is opened a second time when it is needed whole
- An import without content is left out of the stored baseline, so the importing file shows as check until that import has content again and the note is confirmed, or until the import no longer resolves to it
- A symlink, a submodule and a file missing on disk have no content, both on disk and at a commit

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/index.ts`](../analysis/index.ts.md)
- [`packages/memory-store/ts/repo_map/file-reads.ts`](../file-reads.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](../module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/interfaces.ts`](interfaces.ts.md)
- [`packages/memory-store/ts/repo_map/notes/status.ts`](status.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](versions.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](../affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/checks/records.ts`](../checks/records.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/test-support.ts`](../module-map/test-support.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](write.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/pack.ts`](../scouting/pack.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](../views/views.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](../visualize/graph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`noteStates`](#interface-noteStates) | function | ×4 | ×3 | The entries of those `paths` that are files of the read's tree, sorted by path, each once. | `packages/memory-store/ts/repo_map/notes/read.ts:98-103` |
| [`readHeaders`](#interface-readHeaders) | function | ×3 | ×2 | The whole header comment of every file of the tree, null without one; opens no store. | `packages/memory-store/ts/repo_map/notes/read.ts:118-121` |
| [`readNote`](#interface-readNote) | function | ×2 | ×1 | One file of the read's tree with its importers and content hash; throws `no_such_file` for another path. | `packages/memory-store/ts/repo_map/notes/read.ts:46-51` |
| [`readNotes`](#interface-readNotes) | function | ×2 | ×2 | `readNote` for those of `paths` that are files of the read's tree. | `packages/memory-store/ts/repo_map/notes/read.ts:54-57` |
| [`CurrentFile`](#interface-CurrentFile) | interface | ×1 | ×4 | A file of the working tree as a write of its note needs it. | `packages/memory-store/ts/repo_map/notes/read.ts:136-141` |
| [`TreeReadOptions`](#interface-TreeReadOptions) | type | ×1 | ×2 | `tree`: the module tree of the read's tree, when the caller already holds it. | `packages/memory-store/ts/repo_map/notes/read.ts:28` |
| [`carriedNotes`](#interface-carriedNotes) | function | ×1 | ×1 | The notes that files without a note of their own carry from an earlier path; `contentHashes` names those files with… | `packages/memory-store/ts/repo_map/notes/read.ts:175-183` |
| [`contentHashOnDisk`](#interface-contentHashOnDisk) | function | ×1 | ×1 | The content hash of the file `path` on disk under `root` as it is now; null when it is missing or no regular file. | `packages/memory-store/ts/repo_map/notes/read.ts:330-333` |
| [`noSuchFile`](#interface-noSuchFile) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/notes/read.ts:421-423` |
| [`readContentHashes`](#interface-readContentHashes) | function | ×1 | ×1 | The content hash of each of `paths`, null for one that has no content or is no file of the read's tree. | `packages/memory-store/ts/repo_map/notes/read.ts:87-95` |
| [`readCurrentBaselines`](#interface-readCurrentBaselines) | function | ×1 | ×1 | The baseline of each of `readCurrentFiles`. | `packages/memory-store/ts/repo_map/notes/read.ts:165-172` |
| [`readCurrentFiles`](#interface-readCurrentFiles) | function | ×1 | ×2 | Those of `paths` that are files of the working tree, as they are now; `storeDirectory` holds the parse cache, null uses… | `packages/memory-store/ts/repo_map/notes/read.ts:144-162` |
| [`readFileViewsWithHeaders`](#interface-readFileViewsWithHeaders) | function | ×1 | ×1 | Every file of the tree with its entry and importers, sorted by path, its whole header comment (null without one), every… | `packages/memory-store/ts/repo_map/notes/read.ts:106-115` |
| [`readNotesWithInterfaces`](#interface-readNotesWithInterfaces) | function | ×1 | ×1 | `readNotes` with the interface rows of the files it answers. | `packages/memory-store/ts/repo_map/notes/read.ts:60-68` |
| [`readTreeAnalyses`](#interface-readTreeAnalyses) | function | ×1 | ×1 | The analysis of every file of the tree with a grammar and content, and every file with content; reads no note. | `packages/memory-store/ts/repo_map/notes/read.ts:124-133` |

<a id="interface-noteStates"></a>

**`noteStates`** · `packages/memory-store/ts/repo_map/notes/read.ts:98-103` · function · ×4 files · ×3 uses

```ts
export async function noteStates(repositoryDir: string, paths: readonly string[], options: TreeReadOptions = {}): Promise<FileEntry[]>
```

The entries of those `paths` that are files of the read's tree, sorted by path, each once.

<a id="interface-readHeaders"></a>

**`readHeaders`** · `packages/memory-store/ts/repo_map/notes/read.ts:118-121` · function · ×3 files · ×2 uses

```ts
export async function readHeaders(repositoryDir: string, options: TreeReadOptions = {}): Promise<Map<string, string | null>>
```

The whole header comment of every file of the tree, null without one; opens no store.

<a id="interface-readNote"></a>

**`readNote`** · `packages/memory-store/ts/repo_map/notes/read.ts:46-51` · function · ×2 files · ×1 uses

```ts
export async function readNote(repositoryDir: string, path: string, options: NotesReadOptions = {}): Promise<NoteRead>
```

One file of the read's tree with its importers and content hash; throws `no_such_file` for another path.

<a id="interface-readNotes"></a>

**`readNotes`** · `packages/memory-store/ts/repo_map/notes/read.ts:54-57` · function · ×2 files · ×2 uses

```ts
export async function readNotes(repositoryDir: string, paths: readonly string[], options: NotesReadOptions = {}): Promise<Map<string, NoteRead>>
```

`readNote` for those of `paths` that are files of the read's tree.

<a id="interface-CurrentFile"></a>

**`CurrentFile`** · `packages/memory-store/ts/repo_map/notes/read.ts:136-141` · interface · ×1 files · ×4 uses

```ts
export interface CurrentFile
```

A file of the working tree as a write of its note needs it.

<a id="interface-TreeReadOptions"></a>

**`TreeReadOptions`** · `packages/memory-store/ts/repo_map/notes/read.ts:28` · type · ×1 files · ×2 uses

```ts
export type TreeReadOptions
```

`tree`: the module tree of the read's tree, when the caller already holds it.

<a id="interface-carriedNotes"></a>

**`carriedNotes`** · `packages/memory-store/ts/repo_map/notes/read.ts:175-183` · function · ×1 files · ×1 uses

```ts
export async function carriedNotes(
  repositoryDir: string,
  store: ResolvedStore,
  contentHashes: ReadonlyMap<string, ContentHash>,
): Promise<Map<string, StoredNote>>
```

The notes that files without a note of their own carry from an earlier path; `contentHashes` names those files with their hash now.

<a id="interface-contentHashOnDisk"></a>

**`contentHashOnDisk`** · `packages/memory-store/ts/repo_map/notes/read.ts:330-333` · function · ×1 files · ×1 uses

```ts
export async function contentHashOnDisk(root: string, path: string): Promise<ContentHash | null>
```

The content hash of the file `path` on disk under `root` as it is now; null when it is missing or no regular file.

<a id="interface-noSuchFile"></a>

**`noSuchFile`** · `packages/memory-store/ts/repo_map/notes/read.ts:421-423` · function · ×1 files · ×1 uses

```ts
export function noSuchFile(path: string): RepoMapError
```

<a id="interface-readContentHashes"></a>

**`readContentHashes`** · `packages/memory-store/ts/repo_map/notes/read.ts:87-95` · function · ×1 files · ×1 uses

```ts
export async function readContentHashes(
  repositoryDir: string,
  paths: readonly string[],
  options: TreeReadOptions = {},
): Promise<Map<string, ContentHash | null>>
```

The content hash of each of `paths`, null for one that has no content or is no file of the read's tree.

<a id="interface-readCurrentBaselines"></a>

**`readCurrentBaselines`** · `packages/memory-store/ts/repo_map/notes/read.ts:165-172` · function · ×1 files · ×1 uses

```ts
export async function readCurrentBaselines(
  repositoryDir: string,
  paths: readonly string[],
  storeDirectory: string | null = null,
): Promise<Map<string, NoteBaseline | null>>
```

The baseline of each of `readCurrentFiles`.

<a id="interface-readCurrentFiles"></a>

**`readCurrentFiles`** · `packages/memory-store/ts/repo_map/notes/read.ts:144-162` · function · ×1 files · ×2 uses

```ts
export async function readCurrentFiles(
  repositoryDir: string,
  paths: readonly string[],
  storeDirectory: string | null,
): Promise<Map<string, CurrentFile>>
```

Those of `paths` that are files of the working tree, as they are now; `storeDirectory` holds the parse cache, null uses none.

<a id="interface-readFileViewsWithHeaders"></a>

**`readFileViewsWithHeaders`** · `packages/memory-store/ts/repo_map/notes/read.ts:106-115` · function · ×1 files · ×1 uses

```ts
export async function readFileViewsWithHeaders(
  repositoryDir: string,
  options: TreeReadOptions = {},
): Promise<{ views: FileView[]; headers: Map<string, string | null>; interfaces: FileInterface[]; diagnostics: SnapshotDiagnostics }>
```

Every file of the tree with its entry and importers, sorted by path, its whole header comment (null without one), every interface row and what did not parse.

<a id="interface-readNotesWithInterfaces"></a>

**`readNotesWithInterfaces`** · `packages/memory-store/ts/repo_map/notes/read.ts:60-68` · function · ×1 files · ×1 uses

```ts
export async function readNotesWithInterfaces(
  repositoryDir: string,
  paths: readonly string[],
  options: TreeReadOptions = {},
): Promise<{ notes: Map<string, NoteRead>; interfaces: FileInterface[] }>
```

`readNotes` with the interface rows of the files it answers.

<a id="interface-readTreeAnalyses"></a>

**`readTreeAnalyses`** · `packages/memory-store/ts/repo_map/notes/read.ts:124-133` · function · ×1 files · ×1 uses

```ts
export async function readTreeAnalyses(
  repositoryDir: string,
  options: TreeReadOptions = {},
): Promise<{ analyses: Map<string, FileAnalysis>; filesWithContent: Set<string> }>
```

The analysis of every file of the tree with a grammar and content, and every file with content; reads no note.
