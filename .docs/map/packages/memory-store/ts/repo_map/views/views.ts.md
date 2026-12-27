# `packages/memory-store/ts/repo_map/views/views.ts`

Computes what the map shows for the repository index and for a directory or file at each detail level.

The central place where stored notes and overviews become views, so the text output, the rendered pages and the browser viewer agree on a directory's state, children, entry points and imports. It answers either by reading the repository itself or from a read the caller already holds.

Consumes:
- The whole repository snapshot for the index with files and full directory views
- The directories read alone for the index without files and directory views at summary and description
- The notes reader, which reads the tree once for all paths of a files request

Provides:
- The repository index, optionally with each directory's own files
- One view per requested path in request order, with unknown paths answered as such
- The one rule for a directory's state and the one filter and order for interface rows (exported names with their importers)

Invariants:
- A directory is unexplored without overview, stale with at least one stale reason, else current
- Interface rows are ordered by importing files, then name, then path, compared by code unit
- A file shows all its interface rows; a directory shows only those imported from outside its subtree, with counts reduced to those importers

Facts:
- The projections cast their read to a whole snapshot where files or full detail are asked for; only their overloads keep a directories-only read away from there
- The root directory never has interface rows, since nothing lies outside it
- Errors are not turned into unknown entries: a malformed log that a read opens rejects the whole call; the index without files and directory views below full open no note log
- A directory's summary falls back to the first paragraph of a free-prose overview; the viewer's graph takes the overview text's first line instead

## Directory

- [`packages/memory-store/ts/repo_map/views/`](../views.md)

## Imports

- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)
- [`packages/memory-store/ts/repo_map/views/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](../render/pages.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](../visualize/graph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`directoryMapViewOf`](#interface-directoryMapViewOf) | function | ×4 | ×3 | The view of `directory` at `detail`, full only from the whole snapshot; unknown when it is no directory of the read. | `packages/memory-store/ts/repo_map/views/views.ts:132-136` |
| [`interfacesOfFile`](#interface-interfacesOfFile) | function | ×2 | ×2 | The rows of the file `path`, most imported first, then by name. | `packages/memory-store/ts/repo_map/views/views.ts:152-155` |
| [`readMapViews`](#interface-readMapViews) | function | ×2 | ×1 | One entry per requested path, in request order; a path that is no directory (resp. file) of the map is unknown. | `packages/memory-store/ts/repo_map/views/views.ts:54-58` |
| [`repositoryIndexOf`](#interface-repositoryIndexOf) | function | ×2 | ×1 | Every directory of the read, sorted by path; with `files`, which needs the whole snapshot, each with its own files. | `packages/memory-store/ts/repo_map/views/views.ts:114` |
| [`directoryStateOf`](#interface-directoryStateOf) | function | ×1 | ×1 | The state of a directory by its overview; the one home of this rule. | `packages/memory-store/ts/repo_map/views/views.ts:108-111` |
| [`fullFileMapViewOf`](#interface-fullFileMapViewOf) | function | ×1 | ×1 | The full view of the file `noteRead` reads, with its rows among `interfaces`. | `packages/memory-store/ts/repo_map/views/views.ts:83-85` |
| [`readRepositoryIndex`](#interface-readRepositoryIndex) | function | ×1 | ×0 | The repository's directories, each with state and summary, optionally with its own files. | `packages/memory-store/ts/repo_map/views/views.ts:44-51` |
| [`subtreeIndexOf`](#interface-subtreeIndexOf) | function | ×1 | ×0 | `index` cut down to `directory` and the directories below it; unknown when it is no directory of the index. | `packages/memory-store/ts/repo_map/views/views.ts:126-129` |
| [`interfacesOfDirectory`](#interface-interfacesOfDirectory) | function | ×0 | ×0 | The rows of the files in the subtree of `directory`, `importedBy` and the uses cut down to the files outside it. | `packages/memory-store/ts/repo_map/views/views.ts:163-169` |

<a id="interface-directoryMapViewOf"></a>

**`directoryMapViewOf`** · `packages/memory-store/ts/repo_map/views/views.ts:132-136` · function · ×4 files · ×3 uses

```ts
export function directoryMapViewOf(
  read: DirectoriesOnly,
  directory: string,
  detail: Exclude<MapDetail, "full">,
): DirectoryMapView | UnknownMapPath
```

The view of `directory` at `detail`, full only from the whole snapshot; unknown when it is no directory of the read.

<a id="interface-interfacesOfFile"></a>

**`interfacesOfFile`** · `packages/memory-store/ts/repo_map/views/views.ts:152-155` · function · ×2 files · ×2 uses

```ts
export function interfacesOfFile(interfaces: readonly FileInterface[], path: string): FileInterface[]
```

The rows of the file `path`, most imported first, then by name.

<a id="interface-readMapViews"></a>

**`readMapViews`** · `packages/memory-store/ts/repo_map/views/views.ts:54-58` · function · ×2 files · ×1 uses

```ts
export async function readMapViews(repositoryDir: string, request: MapViewRequest, options: NotesReadOptions = {}): Promise<MapViewEntry[]>
```

One entry per requested path, in request order; a path that is no directory (resp. file) of the map is unknown.

<a id="interface-repositoryIndexOf"></a>

**`repositoryIndexOf`** · `packages/memory-store/ts/repo_map/views/views.ts:114` · function · ×2 files · ×1 uses

```ts
export function repositoryIndexOf(read: DirectoriesOnly, options: { files: false }): RepositoryIndex
```

Every directory of the read, sorted by path; with `files`, which needs the whole snapshot, each with its own files.

<a id="interface-directoryStateOf"></a>

**`directoryStateOf`** · `packages/memory-store/ts/repo_map/views/views.ts:108-111` · function · ×1 files · ×1 uses

```ts
export function directoryStateOf(overview: Overview | null): DirectoryState
```

The state of a directory by its overview; the one home of this rule.

<a id="interface-fullFileMapViewOf"></a>

**`fullFileMapViewOf`** · `packages/memory-store/ts/repo_map/views/views.ts:83-85` · function · ×1 files · ×1 uses

```ts
export function fullFileMapViewOf(noteRead: NoteRead, interfaces: readonly FileInterface[]): FileMapView
```

The full view of the file `noteRead` reads, with its rows among `interfaces`.

<a id="interface-readRepositoryIndex"></a>

**`readRepositoryIndex`** · `packages/memory-store/ts/repo_map/views/views.ts:44-51` · function · ×1 files · ×0 uses

```ts
export async function readRepositoryIndex(
  repositoryDir: string,
  options: NotesReadOptions & { files?: boolean } = {},
): Promise<RepositoryIndex>
```

The repository's directories, each with state and summary, optionally with its own files.

<a id="interface-subtreeIndexOf"></a>

**`subtreeIndexOf`** · `packages/memory-store/ts/repo_map/views/views.ts:126-129` · function · ×1 files · ×0 uses

```ts
export function subtreeIndexOf(index: RepositoryIndex, directory: DirectoryPath): RepositoryIndex | UnknownMapPath
```

`index` cut down to `directory` and the directories below it; unknown when it is no directory of the index.

<a id="interface-interfacesOfDirectory"></a>

**`interfacesOfDirectory`** · `packages/memory-store/ts/repo_map/views/views.ts:163-169` · function · ×0 files · ×0 uses

```ts
export function interfacesOfDirectory(interfaces: readonly FileInterface[], directory: DirectoryPath): FileInterface[]
```

The rows of the files in the subtree of `directory`, `importedBy` and the uses cut down to the files outside it.

- Rows left without importer are dropped; the root has none, nothing lies outside it
- Most imported first, then by name, then by path
