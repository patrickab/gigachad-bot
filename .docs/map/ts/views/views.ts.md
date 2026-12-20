# `ts/views/views.ts`

Builds the repository index and the views of directories and files by detail level.

The one home of a directory's state, summary, subdirectories, entry points and importsFrom/importedBy, used by the file render and the viewer graph.

Consumes:
- readRepository (ts/notes/snapshot.ts)
- readEntries, readNotesWithInterfaces (ts/notes/read.ts)
- paragraphLine (ts/module-map/module-lines.ts)

Provides:
- readRepositoryIndex, readMapViews
- repositoryIndexOf, directoryMapViewOf, directoryStateOf
- fullFileMapViewOf: a file's full view from its whole read and interface rows; readMapViews and the viewer's kept snapshot both build file pages through it
- interfacesOfFile, interfacesOfDirectory

Invariants:
- A requested path that is no directory or file of the map is answered `unknown`; only store_malformed rejects the whole call
- Directory state: unexplored without overview, stale with stale reasons, else current
- A directory's interface rows keep only importers outside its subtree and drop rows left without any; the root has none
- Rows sort by importer count descending, then name, then path by code unit

## Directory

- [`ts/views/`](../views.md)

## Imports

- [`ts/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`ts/notes/read.ts`](../notes/read.ts.md)
- [`ts/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`ts/notes/types.ts`](../notes/types.ts.md)
- [`ts/types.ts`](../types.ts.md)
- [`ts/views/types.ts`](types.ts.md)

## Imported by

- [`ts/index.ts`](../index.ts.md)
- [`ts/render/pages.ts`](../render/pages.ts.md)
- [`ts/visualize/graph.ts`](../visualize/graph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`directoryMapViewOf`](#interface-directoryMapViewOf) | function | ×2 | ×2 | The view of `directory` at `detail`; unknown when it is no directory of `snapshot`. | `ts/views/views.ts:108-118` |
| [`interfacesOfFile`](#interface-interfacesOfFile) | function | ×2 | ×2 | The rows of the file `path`, most imported first, then by name. | `ts/views/views.ts:121-124` |
| [`readMapViews`](#interface-readMapViews) | function | ×2 | ×1 | One entry per requested path, in request order; a path that is no directory (resp. file) of the map is unknown. | `ts/views/views.ts:49-56` |
| [`directoryStateOf`](#interface-directoryStateOf) | function | ×1 | ×1 | The state of a directory by its overview; the one home of this rule. | `ts/views/views.ts:92-95` |
| [`fullFileMapViewOf`](#interface-fullFileMapViewOf) | function | ×1 | ×1 | The full view of the file `noteRead` reads, with its rows among `interfaces`. | `ts/views/views.ts:67-69` |
| [`readRepositoryIndex`](#interface-readRepositoryIndex) | function | ×1 | ×0 | The repository's directories, each with state and summary, optionally with its own files. | `ts/views/views.ts:39-46` |
| [`repositoryIndexOf`](#interface-repositoryIndexOf) | function | ×1 | ×1 | Every directory of `snapshot`, sorted by path; with `files`, each with its own files. | `ts/views/views.ts:98-105` |
| [`interfacesOfDirectory`](#interface-interfacesOfDirectory) | function | ×0 | ×0 | The rows of the files in the subtree of `directory`, `importedBy` and the uses cut down to the files outside it. | `ts/views/views.ts:132-138` |

<a id="interface-directoryMapViewOf"></a>

**`directoryMapViewOf`** · `ts/views/views.ts:108-118` · function · ×2 files · ×2 uses

```ts
export function directoryMapViewOf(snapshot: RepositorySnapshot, directory: string, detail: MapDetail): DirectoryMapView | UnknownMapPath
```

The view of `directory` at `detail`; unknown when it is no directory of `snapshot`.

<a id="interface-interfacesOfFile"></a>

**`interfacesOfFile`** · `ts/views/views.ts:121-124` · function · ×2 files · ×2 uses

```ts
export function interfacesOfFile(interfaces: readonly FileInterface[], path: string): FileInterface[]
```

The rows of the file `path`, most imported first, then by name.

<a id="interface-readMapViews"></a>

**`readMapViews`** · `ts/views/views.ts:49-56` · function · ×2 files · ×1 uses

```ts
export async function readMapViews(repositoryDir: string, request: MapViewRequest, options: NotesReadOptions = {}): Promise<MapViewEntry[]>
```

One entry per requested path, in request order; a path that is no directory (resp. file) of the map is unknown.

<a id="interface-directoryStateOf"></a>

**`directoryStateOf`** · `ts/views/views.ts:92-95` · function · ×1 files · ×1 uses

```ts
export function directoryStateOf(overview: Overview | null): DirectoryState
```

The state of a directory by its overview; the one home of this rule.

<a id="interface-fullFileMapViewOf"></a>

**`fullFileMapViewOf`** · `ts/views/views.ts:67-69` · function · ×1 files · ×1 uses

```ts
export function fullFileMapViewOf(noteRead: NoteRead, interfaces: readonly FileInterface[]): FileMapView
```

The full view of the file `noteRead` reads, with its rows among `interfaces`.

<a id="interface-readRepositoryIndex"></a>

**`readRepositoryIndex`** · `ts/views/views.ts:39-46` · function · ×1 files · ×0 uses

```ts
export async function readRepositoryIndex(
  repositoryDir: string,
  options: NotesReadOptions & { files?: boolean } = {},
): Promise<RepositoryIndex>
```

The repository's directories, each with state and summary, optionally with its own files.

<a id="interface-repositoryIndexOf"></a>

**`repositoryIndexOf`** · `ts/views/views.ts:98-105` · function · ×1 files · ×1 uses

```ts
export function repositoryIndexOf(snapshot: RepositorySnapshot, options: { files: boolean }): RepositoryIndex
```

Every directory of `snapshot`, sorted by path; with `files`, each with its own files.

<a id="interface-interfacesOfDirectory"></a>

**`interfacesOfDirectory`** · `ts/views/views.ts:132-138` · function · ×0 files · ×0 uses

```ts
export function interfacesOfDirectory(interfaces: readonly FileInterface[], directory: DirectoryPath): FileInterface[]
```

The rows of the files in the subtree of `directory`, `importedBy` and the uses cut down to the files outside it.

- Rows left without importer are dropped; the root has none, nothing lies outside it
- Most imported first, then by name, then by path
