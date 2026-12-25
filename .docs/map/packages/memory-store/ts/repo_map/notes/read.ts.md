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
- A moved file carries an old note only when exactly one orphan note's newest version has its content hash; with several matches it carries none
- Disk files are read one after the other so that a large tree does not open every file at once
- Hashing a file that was only read up to its header throws: files to hash must be loaded whole first
- An import without content is left out of the stored baseline, so the importing file shows as check until that import has content again and the note is confirmed, or until the import no longer resolves to it

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/index.ts`](../analysis/index.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](../module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/interfaces.ts`](interfaces.ts.md)
- [`packages/memory-store/ts/repo_map/notes/status.ts`](status.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](versions.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](../affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/checks/records.ts`](../checks/records.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/index.ts`](../module-map/index.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](write.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](../pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/populate/pack.ts`](../populate/pack.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](../views/views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`noteStates`](#interface-noteStates) | function | ×3 | ×2 | The entries of those `paths` that are files of the read's tree, sorted by path, each once; other paths are left out. | `packages/memory-store/ts/repo_map/notes/read.ts:129-131` |
| [`readEntries`](#interface-readEntries) | function | ×3 | ×3 | The entries of those `paths` that are files of the tree, sorted by path, each once; reads only those files and what… | `packages/memory-store/ts/repo_map/notes/read.ts:142-147` |
| [`readCurrentBaselines`](#interface-readCurrentBaselines) | function | ×2 | ×3 | The baseline of each of `paths` that is a file of the working tree, as it is now; null when the file has no content. | `packages/memory-store/ts/repo_map/notes/read.ts:204-222` |
| [`readNotes`](#interface-readNotes) | function | ×2 | ×2 | Those of `paths` that are files of the read's tree, each read whole as by `readNote`, keyed by path; other paths are… | `packages/memory-store/ts/repo_map/notes/read.ts:94-97` |
| [`carriedNotes`](#interface-carriedNotes) | function | ×1 | ×1 | The note each of `contentHashes`' paths carries (paths without own note -> their content hash now), from the orphans of… | `packages/memory-store/ts/repo_map/notes/read.ts:225-233` |
| [`readFileViewsWithHeaders`](#interface-readFileViewsWithHeaders) | function | ×1 | ×1 | `readFileViews` plus each file's whole header comment (null without one or without content), every interface row and… | `packages/memory-store/ts/repo_map/notes/read.ts:160-170` |
| [`readHeaders`](#interface-readHeaders) | function | ×1 | ×1 | The whole header comment of every file of the tree, null without one or without content; opens no store and analyses… | `packages/memory-store/ts/repo_map/notes/read.ts:173-177` |
| [`readNote`](#interface-readNote) | function | ×1 | ×0 | One file whole, with `importedBy` and its content hash; `no_such_file` when `path` is no file of the read's tree. | `packages/memory-store/ts/repo_map/notes/read.ts:86-91` |
| [`readNoteVersions`](#interface-readNoteVersions) | function | ×1 | ×0 | Every stored version of the note of `path`, oldest first; reads the store only, so it answers for a file that is gone. | `packages/memory-store/ts/repo_map/notes/read.ts:134-139` |
| [`readNotesWithInterfaces`](#interface-readNotesWithInterfaces) | function | ×1 | ×1 | `readNotes` plus the interface rows of the files in `notes` only. | `packages/memory-store/ts/repo_map/notes/read.ts:102-110` |
| [`readTreeAnalyses`](#interface-readTreeAnalyses) | function | ×1 | ×1 | The analysis of every file of the tree with a grammar and content, and the files of the tree that have content. | `packages/memory-store/ts/repo_map/notes/read.ts:185-196` |
| [`TreeReadOptions`](#interface-TreeReadOptions) | type | ×0 | ×0 | `tree`: the module tree of the read's tree (working tree, or `commit`) when the caller already read it. | `packages/memory-store/ts/repo_map/notes/read.ts:65` |
| [`readFileViews`](#interface-readFileViews) | function | ×0 | ×0 | Every file of the tree with its entry and `importedBy`, sorted by path; analyses every source file. | `packages/memory-store/ts/repo_map/notes/read.ts:150-154` |

<a id="interface-noteStates"></a>

**`noteStates`** · `packages/memory-store/ts/repo_map/notes/read.ts:129-131` · function · ×3 files · ×2 uses

```ts
export async function noteStates(repositoryDir: string, paths: readonly string[], options: NotesReadOptions = {}): Promise<FileEntry[]>
```

The entries of those `paths` that are files of the read's tree, sorted by path, each once; other paths are left out.

<a id="interface-readEntries"></a>

**`readEntries`** · `packages/memory-store/ts/repo_map/notes/read.ts:142-147` · function · ×3 files · ×3 uses

```ts
export async function readEntries(repositoryDir: string, paths: readonly string[], options: TreeReadOptions = {}): Promise<FileEntry[]>
```

The entries of those `paths` that are files of the tree, sorted by path, each once; reads only those files and what their state needs.

<a id="interface-readCurrentBaselines"></a>

**`readCurrentBaselines`** · `packages/memory-store/ts/repo_map/notes/read.ts:204-222` · function · ×2 files · ×3 uses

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

<a id="interface-readNotes"></a>

**`readNotes`** · `packages/memory-store/ts/repo_map/notes/read.ts:94-97` · function · ×2 files · ×2 uses

```ts
export async function readNotes(repositoryDir: string, paths: readonly string[], options: NotesReadOptions = {}): Promise<Map<string, NoteRead>>
```

Those of `paths` that are files of the read's tree, each read whole as by `readNote`, keyed by path; other paths are left out.

<a id="interface-carriedNotes"></a>

**`carriedNotes`** · `packages/memory-store/ts/repo_map/notes/read.ts:225-233` · function · ×1 files · ×1 uses

```ts
export async function carriedNotes(
  repositoryDir: string,
  store: ResolvedStore,
  contentHashes: ReadonlyMap<string, ContentHash>,
): Promise<Map<string, StoredNote>>
```

The note each of `contentHashes`' paths carries (paths without own note -> their content hash now), from the orphans of the working tree.

<a id="interface-readFileViewsWithHeaders"></a>

**`readFileViewsWithHeaders`** · `packages/memory-store/ts/repo_map/notes/read.ts:160-170` · function · ×1 files · ×1 uses

```ts
export async function readFileViewsWithHeaders(
  repositoryDir: string,
  options: TreeReadOptions = {},
): Promise<{ views: FileView[]; headers: Map<string, string | null>; interfaces: FileInterface[]; diagnostics: SnapshotDiagnostics }>
```

`readFileViews` plus each file's whole header comment (null without one or without content), every interface row
and the files that did not parse cleanly; reads each file once.

<a id="interface-readHeaders"></a>

**`readHeaders`** · `packages/memory-store/ts/repo_map/notes/read.ts:173-177` · function · ×1 files · ×1 uses

```ts
export async function readHeaders(repositoryDir: string, options: TreeReadOptions = {}): Promise<Map<string, string | null>>
```

The whole header comment of every file of the tree, null without one or without content; opens no store and analyses nothing.

<a id="interface-readNote"></a>

**`readNote`** · `packages/memory-store/ts/repo_map/notes/read.ts:86-91` · function · ×1 files · ×0 uses

```ts
export async function readNote(repositoryDir: string, path: string, options: NotesReadOptions = {}): Promise<NoteRead>
```

One file whole, with `importedBy` and its content hash; `no_such_file` when `path` is no file of the read's tree.

<a id="interface-readNoteVersions"></a>

**`readNoteVersions`** · `packages/memory-store/ts/repo_map/notes/read.ts:134-139` · function · ×1 files · ×0 uses

```ts
export async function readNoteVersions(repositoryDir: string, path: string, options: Partial<StoreOptions> = {}): Promise<FileNote[]>
```

Every stored version of the note of `path`, oldest first; reads the store only, so it answers for a file that is gone.

<a id="interface-readNotesWithInterfaces"></a>

**`readNotesWithInterfaces`** · `packages/memory-store/ts/repo_map/notes/read.ts:102-110` · function · ×1 files · ×1 uses

```ts
export async function readNotesWithInterfaces(
  repositoryDir: string,
  paths: readonly string[],
  options: NotesReadOptions = {},
): Promise<{ notes: Map<string, NoteRead>; interfaces: FileInterface[] }>
```

`readNotes` plus the interface rows of the files in `notes` only.

<a id="interface-readTreeAnalyses"></a>

**`readTreeAnalyses`** · `packages/memory-store/ts/repo_map/notes/read.ts:185-196` · function · ×1 files · ×1 uses

```ts
export async function readTreeAnalyses(
  repositoryDir: string,
  options: TreeReadOptions = {},
): Promise<{ analyses: Map<string, FileAnalysis>; filesWithContent: Set<string> }>
```

The analysis of every file of the tree with a grammar and content, and the files of the tree that have content.

- Reads no note; the store's directory holds the parse cache
- A file without grammar is read up to HEADER_READ_BYTES only, enough to tell whether it has content

<a id="interface-TreeReadOptions"></a>

**`TreeReadOptions`** · `packages/memory-store/ts/repo_map/notes/read.ts:65` · type · ×0 files · ×0 uses

```ts
export type TreeReadOptions
```

`tree`: the module tree of the read's tree (working tree, or `commit`) when the caller already read it.

<a id="interface-readFileViews"></a>

**`readFileViews`** · `packages/memory-store/ts/repo_map/notes/read.ts:150-154` · function · ×0 files · ×0 uses

```ts
export async function readFileViews(repositoryDir: string, options: TreeReadOptions = {}): Promise<FileView[]>
```

Every file of the tree with its entry and `importedBy`, sorted by path; analyses every source file.
