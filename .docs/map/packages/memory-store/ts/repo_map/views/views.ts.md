# `packages/memory-store/ts/repo_map/views/views.ts`

The views on the computed map: the repository index and the views of directories and files by detail level.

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
| [`readMapViews`](#interface-readMapViews) | function | ×3 | ×2 | One entry per requested path, in request order; a path that is no directory (resp. file) of the map is unknown. | `packages/memory-store/ts/repo_map/views/views.ts:49-56` |
| [`directoryMapViewOf`](#interface-directoryMapViewOf) | function | ×2 | ×2 | The view of `directory` at `detail`; unknown when it is no directory of `snapshot`. | `packages/memory-store/ts/repo_map/views/views.ts:108-118` |
| [`interfacesOfFile`](#interface-interfacesOfFile) | function | ×2 | ×2 | The rows of the file `path`, most imported first, then by name. | `packages/memory-store/ts/repo_map/views/views.ts:121-124` |
| [`directoryStateOf`](#interface-directoryStateOf) | function | ×1 | ×1 | The state of a directory by its overview; the one home of this rule. | `packages/memory-store/ts/repo_map/views/views.ts:92-95` |
| [`fullFileMapViewOf`](#interface-fullFileMapViewOf) | function | ×1 | ×1 | The full view of the file `noteRead` reads, with its rows among `interfaces`. | `packages/memory-store/ts/repo_map/views/views.ts:67-69` |
| [`readRepositoryIndex`](#interface-readRepositoryIndex) | function | ×1 | ×0 | The repository's directories, each with state and summary, optionally with its own files. | `packages/memory-store/ts/repo_map/views/views.ts:39-46` |
| [`repositoryIndexOf`](#interface-repositoryIndexOf) | function | ×1 | ×1 | Every directory of `snapshot`, sorted by path; with `files`, each with its own files. | `packages/memory-store/ts/repo_map/views/views.ts:98-105` |
| [`interfacesOfDirectory`](#interface-interfacesOfDirectory) | function | ×0 | ×0 | The rows of the files in the subtree of `directory`, `importedBy` and the uses cut down to the files outside it. | `packages/memory-store/ts/repo_map/views/views.ts:132-138` |

<a id="interface-readMapViews"></a>

**`readMapViews`** · `packages/memory-store/ts/repo_map/views/views.ts:49-56` · function · ×3 files · ×2 uses

```ts
export async function readMapViews(repositoryDir: string, request: MapViewRequest, options: NotesReadOptions = {}): Promise<MapViewEntry[]>
```

One entry per requested path, in request order; a path that is no directory (resp. file) of the map is unknown.

<a id="interface-directoryMapViewOf"></a>

**`directoryMapViewOf`** · `packages/memory-store/ts/repo_map/views/views.ts:108-118` · function · ×2 files · ×2 uses

```ts
export function directoryMapViewOf(snapshot: RepositorySnapshot, directory: string, detail: MapDetail): DirectoryMapView | UnknownMapPath
```

The view of `directory` at `detail`; unknown when it is no directory of `snapshot`.

<a id="interface-interfacesOfFile"></a>

**`interfacesOfFile`** · `packages/memory-store/ts/repo_map/views/views.ts:121-124` · function · ×2 files · ×2 uses

```ts
export function interfacesOfFile(interfaces: readonly FileInterface[], path: string): FileInterface[]
```

The rows of the file `path`, most imported first, then by name.

<a id="interface-directoryStateOf"></a>

**`directoryStateOf`** · `packages/memory-store/ts/repo_map/views/views.ts:92-95` · function · ×1 files · ×1 uses

```ts
export function directoryStateOf(overview: Overview | null): DirectoryState
```

The state of a directory by its overview; the one home of this rule.

<a id="interface-fullFileMapViewOf"></a>

**`fullFileMapViewOf`** · `packages/memory-store/ts/repo_map/views/views.ts:67-69` · function · ×1 files · ×1 uses

```ts
export function fullFileMapViewOf(noteRead: NoteRead, interfaces: readonly FileInterface[]): FileMapView
```

The full view of the file `noteRead` reads, with its rows among `interfaces`.

<a id="interface-readRepositoryIndex"></a>

**`readRepositoryIndex`** · `packages/memory-store/ts/repo_map/views/views.ts:39-46` · function · ×1 files · ×0 uses

```ts
export async function readRepositoryIndex(
  repositoryDir: string,
  options: NotesReadOptions & { files?: boolean } = {},
): Promise<RepositoryIndex>
```

The repository's directories, each with state and summary, optionally with its own files.

<a id="interface-repositoryIndexOf"></a>

**`repositoryIndexOf`** · `packages/memory-store/ts/repo_map/views/views.ts:98-105` · function · ×1 files · ×1 uses

```ts
export function repositoryIndexOf(snapshot: RepositorySnapshot, options: { files: boolean }): RepositoryIndex
```

Every directory of `snapshot`, sorted by path; with `files`, each with its own files.

<a id="interface-interfacesOfDirectory"></a>

**`interfacesOfDirectory`** · `packages/memory-store/ts/repo_map/views/views.ts:132-138` · function · ×0 files · ×0 uses

```ts
export function interfacesOfDirectory(interfaces: readonly FileInterface[], directory: DirectoryPath): FileInterface[]
```

The rows of the files in the subtree of `directory`, `importedBy` and the uses cut down to the files outside it.

- Rows left without importer are dropped; the root has none, nothing lies outside it
- Most imported first, then by name, then by path
