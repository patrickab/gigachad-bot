# `packages/memory-store/ts/repo_map/views/views.ts`

Computes what the map shows for the repository index and for a directory, file or test path at each detail level.

The central place where stored notes and overviews become views, so the text output, the rendered pages and the browser viewer agree on a directory's state, children, entry points and imports. It answers either by reading the repository itself or from a read the caller already holds. Test files and test directories, which the map leaves out, get views of their own from their header comments, so a reader can still learn what tests exist.

Consumes:
- The whole repository snapshot for the index with files and full directory views
- The directories read alone for the index without files and directory views at summary and description
- The notes reader, which reads the tree once for all paths of a files request
- For test views and the test directories of a full directory read: the module tree's excluded paths, and the header comments of the named test files alone

Provides:
- The repository index, optionally with each directory's own files
- One view per requested path in request order, with unknown paths answered as such
- A test-file or test-directory view for a test path, and the test directories of a directory read at full, both only from `readMapViews`
- The one rule for a directory's state and the one filter and order for interface rows (exported names with their importers)

Invariants:
- A directory is unexplored without overview, stale with at least one stale reason, else current
- Interface rows are ordered by importing files, then name, then path, compared by code unit
- A file shows all its interface rows; a directory shows only those imported from outside its subtree, with counts reduced to those importers

Facts:
- The projections cast their read to a whole snapshot where files or full detail are asked for; only their overloads keep a directories-only read away from there
- The root directory never has interface rows, since nothing lies outside it
- Errors are not turned into unknown entries: a malformed log that a read opens rejects the whole call; the index without files and directory views below full open no note log
- A test view replaces only an entry the map answered as unknown; a test directory is a folder the module tree excludes that holds test files
- The projections from a held read know no test paths, so what is built on them shows no test view
- A shared helper of a test directory is a source file of a language with a grammar whose own name is no test's, `__init__.py` excepted; the test file count leaves helpers out

## Directory

- [`packages/memory-store/ts/repo_map/views/`](../views.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/index.ts`](../analysis/index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](../module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)
- [`packages/memory-store/ts/repo_map/views/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](../render/pages.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](../visualize/graph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`directoryMapViewOf`](#interface-directoryMapViewOf) | function | ×4 | ×3 |  | `packages/memory-store/ts/repo_map/views/views.ts:215-219` |
| [`interfacesOfFile`](#interface-interfacesOfFile) | function | ×2 | ×2 | Most imported first, then by name. | `packages/memory-store/ts/repo_map/views/views.ts:235-238` |
| [`repositoryIndexOf`](#interface-repositoryIndexOf) | function | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/views/views.ts:199` |
| [`directoryStateOf`](#interface-directoryStateOf) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/views/views.ts:194-197` |
| [`fullFileMapViewOf`](#interface-fullFileMapViewOf) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/views/views.ts:75-77` |
| [`readMapViews`](#interface-readMapViews) | function | ×1 | ×0 | One entry per requested path, in request order. | `packages/memory-store/ts/repo_map/views/views.ts:41-44` |
| [`readRepositoryIndex`](#interface-readRepositoryIndex) | function | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/views/views.ts:31-38` |
| [`subtreeIndexOf`](#interface-subtreeIndexOf) | function | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/views/views.ts:210-213` |
| [`interfacesOfDirectory`](#interface-interfacesOfDirectory) | function | ×0 | ×0 | The rows of the subtree of `directory` that files outside it import, counting those importers only. Most imported… | `packages/memory-store/ts/repo_map/views/views.ts:244-250` |

<a id="interface-directoryMapViewOf"></a>

**`directoryMapViewOf`** · `packages/memory-store/ts/repo_map/views/views.ts:215-219` · function · ×4 files · ×3 uses

```ts
export function directoryMapViewOf(
  read: DirectoriesOnly,
  directory: string,
  detail: Exclude<MapDetail, "full">,
): DirectoryMapView | UnknownMapPath
```

<a id="interface-interfacesOfFile"></a>

**`interfacesOfFile`** · `packages/memory-store/ts/repo_map/views/views.ts:235-238` · function · ×2 files · ×2 uses

```ts
export function interfacesOfFile(interfaces: readonly FileInterface[], path: string): FileInterface[]
```

Most imported first, then by name.

<a id="interface-repositoryIndexOf"></a>

**`repositoryIndexOf`** · `packages/memory-store/ts/repo_map/views/views.ts:199` · function · ×2 files · ×1 uses

```ts
export function repositoryIndexOf(read: DirectoriesOnly, options: { files: false }): RepositoryIndex
```

<a id="interface-directoryStateOf"></a>

**`directoryStateOf`** · `packages/memory-store/ts/repo_map/views/views.ts:194-197` · function · ×1 files · ×1 uses

```ts
export function directoryStateOf(overview: Overview | null): DirectoryState
```

<a id="interface-fullFileMapViewOf"></a>

**`fullFileMapViewOf`** · `packages/memory-store/ts/repo_map/views/views.ts:75-77` · function · ×1 files · ×1 uses

```ts
export function fullFileMapViewOf(noteRead: NoteRead, interfaces: readonly FileInterface[]): FileMapView
```

<a id="interface-readMapViews"></a>

**`readMapViews`** · `packages/memory-store/ts/repo_map/views/views.ts:41-44` · function · ×1 files · ×0 uses

```ts
export async function readMapViews(repositoryDir: string, request: MapViewRequest, options: NotesReadOptions = {}): Promise<MapViewEntry[]>
```

One entry per requested path, in request order.

<a id="interface-readRepositoryIndex"></a>

**`readRepositoryIndex`** · `packages/memory-store/ts/repo_map/views/views.ts:31-38` · function · ×1 files · ×0 uses

```ts
export async function readRepositoryIndex(
  repositoryDir: string,
  options: NotesReadOptions & { files?: boolean } = {},
): Promise<RepositoryIndex>
```

<a id="interface-subtreeIndexOf"></a>

**`subtreeIndexOf`** · `packages/memory-store/ts/repo_map/views/views.ts:210-213` · function · ×1 files · ×0 uses

```ts
export function subtreeIndexOf(index: RepositoryIndex, directory: DirectoryPath): RepositoryIndex | UnknownMapPath
```

<a id="interface-interfacesOfDirectory"></a>

**`interfacesOfDirectory`** · `packages/memory-store/ts/repo_map/views/views.ts:244-250` · function · ×0 files · ×0 uses

```ts
export function interfacesOfDirectory(interfaces: readonly FileInterface[], directory: DirectoryPath): FileInterface[]
```

The rows of the subtree of `directory` that files outside it import, counting those importers only. Most imported
first, then by name, then by path.
