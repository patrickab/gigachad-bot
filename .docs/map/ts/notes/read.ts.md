# `ts/notes/read.ts`

Reads module-tree files with notes, states, import edges and interface rows, from the working tree or a commit.

The working tree and a commit differ only in where bytes come from; everything after is one rule. One TreeRead memoises contents, heads, hashes and analyses so each file is read at most once per call and git processes do not scale with file count.

Consumes:
- ts/module-map (tree, header lines)
- ts/analysis (analyseFiles, languageOf, configPathsFor)
- ts/notes/versions.ts, status.ts, interfaces.ts
- ts/store.ts resolveStore
- ts/git.ts

Provides:
- readNote, readNotes, readNotesWithInterfaces, noteStates, readNoteVersions
- readEntries, readFileViews, readFileViewsWithHeaders, readTreeAnalyses
- readCurrentBaselines, carriedNotes

Invariants:
- A tracked file missing on disk or not a regular file has null content and a stale note, never a failure; any other read failure rejects naming the file
- Files are read whole only when hashed or analysed, else up to the header limit
- A file without own note whose content hash equals the baseline content of exactly one orphan note carries that note, state current
- readCurrentBaselines resolves no store and so writes no parse cache
- Orphan notes are listed at most once per call, and only when some file lacks a note

State:
- Writes the parse cache and the checkout record under the store directory only

## Directory

- [`ts/notes/`](../notes.md)

## Imports

- [`ts/analysis/index.ts`](../analysis/index.ts.md)
- [`ts/git.ts`](../git.ts.md)
- [`ts/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`ts/module-map/tree.ts`](../module-map/tree.ts.md)
- [`ts/notes/interfaces.ts`](interfaces.ts.md)
- [`ts/notes/status.ts`](status.ts.md)
- [`ts/notes/types.ts`](types.ts.md)
- [`ts/notes/versions.ts`](versions.ts.md)
- [`ts/store.ts`](../store.ts.md)
- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/affected-tests.ts`](../affected-tests.ts.md)
- [`ts/index.ts`](../index.ts.md)
- [`ts/module-map/index.ts`](../module-map/index.ts.md)
- [`ts/notes/snapshot.ts`](snapshot.ts.md)
- [`ts/notes/write.ts`](write.ts.md)
- [`ts/pages/page.ts`](../pages/page.ts.md)
- [`ts/views/views.ts`](../views/views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readEntries`](#interface-readEntries) | function | ×3 | ×3 | The entries of those `paths` that are files of the tree, sorted by path, each once; reads only those files and what… | `ts/notes/read.ts:140-145` |
| [`carriedNotes`](#interface-carriedNotes) | function | ×1 | ×1 | The note each of `contentHashes`' paths carries (paths without own note -> their content hash now), from the orphans of… | `ts/notes/read.ts:211-219` |
| [`noteStates`](#interface-noteStates) | function | ×1 | ×0 | The entries of those `paths` that are files of the read's tree, sorted by path, each once; other paths are left out. | `ts/notes/read.ts:127-129` |
| [`readCurrentBaselines`](#interface-readCurrentBaselines) | function | ×1 | ×2 | The baseline of each of `paths` that is a file of the working tree, as it is now; null when the file has no content. | `ts/notes/read.ts:194-208` |
| [`readFileViewsWithHeaders`](#interface-readFileViewsWithHeaders) | function | ×1 | ×1 | `readFileViews` plus each file's whole header comment (null without one or without content), every interface row and… | `ts/notes/read.ts:158-168` |
| [`readNote`](#interface-readNote) | function | ×1 | ×0 | One file whole, with `importedBy` and its content hash; `no_such_file` when `path` is no file of the read's tree. | `ts/notes/read.ts:83-88` |
| [`readNoteVersions`](#interface-readNoteVersions) | function | ×1 | ×0 | Every stored version of the note of `path`, oldest first; reads the store only, so it answers for a file that is gone. | `ts/notes/read.ts:132-137` |
| [`readNotesWithInterfaces`](#interface-readNotesWithInterfaces) | function | ×1 | ×1 | `readNotes` plus the interface rows of the files in `notes` only. | `ts/notes/read.ts:99-107` |
| [`readTreeAnalyses`](#interface-readTreeAnalyses) | function | ×1 | ×1 | The analysis of every file of the tree with a grammar and content, and the files of the tree that have content. | `ts/notes/read.ts:176-187` |
| [`TreeReadOptions`](#interface-TreeReadOptions) | type | ×0 | ×0 | `tree`: the module tree of the read's tree (working tree, or `commit`) when the caller already read it. | `ts/notes/read.ts:62` |
| [`readFileViews`](#interface-readFileViews) | function | ×0 | ×0 | Every file of the tree with its entry and `importedBy`, sorted by path; analyses every source file. | `ts/notes/read.ts:148-152` |
| [`readNotes`](#interface-readNotes) | function | ×0 | ×0 | Those of `paths` that are files of the read's tree, each read whole as by `readNote`, keyed by path; other paths are… | `ts/notes/read.ts:91-94` |

<a id="interface-readEntries"></a>

**`readEntries`** · `ts/notes/read.ts:140-145` · function · ×3 files · ×3 uses

```ts
export async function readEntries(repositoryDir: string, paths: readonly string[], options: TreeReadOptions = {}): Promise<FileEntry[]>
```

The entries of those `paths` that are files of the tree, sorted by path, each once; reads only those files and what their state needs.

<a id="interface-carriedNotes"></a>

**`carriedNotes`** · `ts/notes/read.ts:211-219` · function · ×1 files · ×1 uses

```ts
export async function carriedNotes(
  repositoryDir: string,
  store: ResolvedStore,
  contentHashes: ReadonlyMap<string, ContentHash>,
): Promise<Map<string, StoredNote>>
```

The note each of `contentHashes`' paths carries (paths without own note -> their content hash now), from the orphans of the working tree.

<a id="interface-noteStates"></a>

**`noteStates`** · `ts/notes/read.ts:127-129` · function · ×1 files · ×0 uses

```ts
export async function noteStates(repositoryDir: string, paths: readonly string[], options: NotesReadOptions = {}): Promise<FileEntry[]>
```

The entries of those `paths` that are files of the read's tree, sorted by path, each once; other paths are left out.

<a id="interface-readCurrentBaselines"></a>

**`readCurrentBaselines`** · `ts/notes/read.ts:194-208` · function · ×1 files · ×2 uses

```ts
export async function readCurrentBaselines(repositoryDir: string, paths: readonly string[]): Promise<Map<string, NoteBaseline | null>>
```

The baseline of each of `paths` that is a file of the working tree, as it is now; null when the file has no content.

- An import without content has no hash to store and is left out, so the file stays `check` until it has content again

<a id="interface-readFileViewsWithHeaders"></a>

**`readFileViewsWithHeaders`** · `ts/notes/read.ts:158-168` · function · ×1 files · ×1 uses

```ts
export async function readFileViewsWithHeaders(
  repositoryDir: string,
  options: TreeReadOptions = {},
): Promise<{ views: FileView[]; headers: Map<string, string | null>; interfaces: FileInterface[]; diagnostics: SnapshotDiagnostics }>
```

`readFileViews` plus each file's whole header comment (null without one or without content), every interface row
and the files that did not parse cleanly; reads each file once.

<a id="interface-readNote"></a>

**`readNote`** · `ts/notes/read.ts:83-88` · function · ×1 files · ×0 uses

```ts
export async function readNote(repositoryDir: string, path: string, options: NotesReadOptions = {}): Promise<NoteRead>
```

One file whole, with `importedBy` and its content hash; `no_such_file` when `path` is no file of the read's tree.

<a id="interface-readNoteVersions"></a>

**`readNoteVersions`** · `ts/notes/read.ts:132-137` · function · ×1 files · ×0 uses

```ts
export async function readNoteVersions(repositoryDir: string, path: string, options: Partial<StoreOptions> = {}): Promise<FileNote[]>
```

Every stored version of the note of `path`, oldest first; reads the store only, so it answers for a file that is gone.

<a id="interface-readNotesWithInterfaces"></a>

**`readNotesWithInterfaces`** · `ts/notes/read.ts:99-107` · function · ×1 files · ×1 uses

```ts
export async function readNotesWithInterfaces(
  repositoryDir: string,
  paths: readonly string[],
  options: NotesReadOptions = {},
): Promise<{ notes: Map<string, NoteRead>; interfaces: FileInterface[] }>
```

`readNotes` plus the interface rows of the files in `notes` only.

<a id="interface-readTreeAnalyses"></a>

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

<a id="interface-TreeReadOptions"></a>

**`TreeReadOptions`** · `ts/notes/read.ts:62` · type · ×0 files · ×0 uses

```ts
export type TreeReadOptions
```

`tree`: the module tree of the read's tree (working tree, or `commit`) when the caller already read it.

<a id="interface-readFileViews"></a>

**`readFileViews`** · `ts/notes/read.ts:148-152` · function · ×0 files · ×0 uses

```ts
export async function readFileViews(repositoryDir: string, options: TreeReadOptions = {}): Promise<FileView[]>
```

Every file of the tree with its entry and `importedBy`, sorted by path; analyses every source file.

<a id="interface-readNotes"></a>

**`readNotes`** · `ts/notes/read.ts:91-94` · function · ×0 files · ×0 uses

```ts
export async function readNotes(repositoryDir: string, paths: readonly string[], options: NotesReadOptions = {}): Promise<Map<string, NoteRead>>
```

Those of `paths` that are files of the read's tree, each read whole as by `readNote`, keyed by path; other paths are left out.
