# `ts/views`

Builds and renders the repository index and the directory and file views at summary, description or full detail.

Derives from a repository snapshot each directory's state, summary, subdirectories, entry points and import edges. It is the one home of those rules, shared by the text render and the viewer graph.

## Boundaries

- Depends on module-map and notes, and on memory-store for the index's tree lines
- Used by render and visualize
- Rendering is pure

## Parent

- [`ts/`](../ts.md)

## Contents

| Name                              | Description |
| --------------------------------- | --- |
| [`render.ts`](views/render.ts.md) | Renders the repository index and map views as compact markdown for agents and people. |
| [`types.ts`](views/types.ts.md)   | Shapes of the repository index and of directory and file views by detail level. |
| [`views.ts`](views/views.ts.md)   | Builds the repository index and the views of directories and files by detail level. |

## Imports from

- [`ts/`](../ts.md)
- [`ts/module-map/`](module-map.md)
- [`ts/notes/`](notes.md)

## Imported by

- [`ts/`](../ts.md)
- [`ts/render/`](render.md)
- [`ts/visualize/`](visualize.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DirectoryFull`](views/types.ts.md#interface-DirectoryFull) | interface | ×3 | ×5 |  | `ts/views/types.ts:54-66` |
| [`DirectoryMapView`](views/types.ts.md#interface-DirectoryMapView) | interface | ×3 | ×2 |  | `ts/views/types.ts:68-80` |
| [`FileMapView`](views/types.ts.md#interface-FileMapView) | interface | ×2 | ×1 |  | `ts/views/types.ts:38-52` |
| [`IndexDirectory`](views/types.ts.md#interface-IndexDirectory) | interface | ×2 | ×2 |  | `ts/views/types.ts:23-31` |
| [`IndexFile`](views/types.ts.md#interface-IndexFile) | interface | ×2 | ×2 |  | `ts/views/types.ts:15-21` |
| [`MapViewEntry`](views/types.ts.md#interface-MapViewEntry) | type | ×2 | ×2 |  | `ts/views/types.ts:88` |
| [`MapViewRequest`](views/types.ts.md#interface-MapViewRequest) | type | ×2 | ×1 |  | `ts/views/types.ts:90` |
| [`directoryMapViewOf`](views/views.ts.md#interface-directoryMapViewOf) | function | ×2 | ×2 | The view of `directory` at `detail`; unknown when it is no directory of `snapshot`. | `ts/views/views.ts:108-118` |
| [`interfacesOfFile`](views/views.ts.md#interface-interfacesOfFile) | function | ×2 | ×2 | The rows of the file `path`, most imported first, then by name. | `ts/views/views.ts:121-124` |
| [`readMapViews`](views/views.ts.md#interface-readMapViews) | function | ×2 | ×1 | One entry per requested path, in request order; a path that is no directory (resp. file) of the map is unknown. | `ts/views/views.ts:49-56` |
| [`DirectoryState`](views/types.ts.md#interface-DirectoryState) | type | ×1 | ×0 | State of a directory's overview: unexplored = none written; stale = Overview.stale non-empty; else current. | `ts/views/types.ts:11` |
| [`MapDetail`](views/types.ts.md#interface-MapDetail) | type | ×1 | ×0 |  | `ts/views/types.ts:13` |
| [`RepositoryIndex`](views/types.ts.md#interface-RepositoryIndex) | interface | ×1 | ×0 |  | `ts/views/types.ts:33-36` |
| [`UnknownMapPath`](views/types.ts.md#interface-UnknownMapPath) | interface | ×1 | ×0 | A path of the request that is no directory (resp. file) of the map at the read. | `ts/views/types.ts:83-86` |
| [`directoryStateOf`](views/views.ts.md#interface-directoryStateOf) | function | ×1 | ×1 | The state of a directory by its overview; the one home of this rule. | `ts/views/views.ts:92-95` |
| [`fullFileMapViewOf`](views/views.ts.md#interface-fullFileMapViewOf) | function | ×1 | ×1 | The full view of the file `noteRead` reads, with its rows among `interfaces`. | `ts/views/views.ts:67-69` |
| [`interfaceLocation`](views/render.ts.md#interface-interfaceLocation) | function | ×1 | ×2 | Where a row is defined: `&lt;path>:&lt;start>-&lt;end>` across lines, `&lt;path>:&lt;line>` on one, `&lt;path>` without a line; also the… | `ts/views/render.ts:124-128` |
| [`readRepositoryIndex`](views/views.ts.md#interface-readRepositoryIndex) | function | ×1 | ×0 | The repository's directories, each with state and summary, optionally with its own files. | `ts/views/views.ts:39-46` |
| [`renderMapViews`](views/render.ts.md#interface-renderMapViews) | function | ×1 | ×0 | Each entry in order, separated by a blank line; each shows exactly what its detail level holds. | `ts/views/render.ts:209-211` |
| [`renderRepositoryIndex`](views/render.ts.md#interface-renderRepositoryIndex) | function | ×1 | ×0 | The index as a tree: the root first, each directory under its parent, its own files right below it. | `ts/views/render.ts:115-118` |
| [`repositoryIndexOf`](views/views.ts.md#interface-repositoryIndexOf) | function | ×1 | ×1 | Every directory of `snapshot`, sorted by path; with `files`, each with its own files. | `ts/views/views.ts:98-105` |

**`DirectoryFull`** · `ts/views/types.ts:54-66` · interface · ×3 files · ×5 uses

```ts
export interface DirectoryFull
```

**`DirectoryMapView`** · `ts/views/types.ts:68-80` · interface · ×3 files · ×2 uses

```ts
export interface DirectoryMapView
```

**`FileMapView`** · `ts/views/types.ts:38-52` · interface · ×2 files · ×1 uses

```ts
export interface FileMapView
```

**`IndexDirectory`** · `ts/views/types.ts:23-31` · interface · ×2 files · ×2 uses

```ts
export interface IndexDirectory
```

**`IndexFile`** · `ts/views/types.ts:15-21` · interface · ×2 files · ×2 uses

```ts
export interface IndexFile
```

**`MapViewEntry`** · `ts/views/types.ts:88` · type · ×2 files · ×2 uses

```ts
export type MapViewEntry
```

**`MapViewRequest`** · `ts/views/types.ts:90` · type · ×2 files · ×1 uses

```ts
export type MapViewRequest
```

**`directoryMapViewOf`** · `ts/views/views.ts:108-118` · function · ×2 files · ×2 uses

```ts
export function directoryMapViewOf(snapshot: RepositorySnapshot, directory: string, detail: MapDetail): DirectoryMapView | UnknownMapPath
```

The view of `directory` at `detail`; unknown when it is no directory of `snapshot`.

**`interfacesOfFile`** · `ts/views/views.ts:121-124` · function · ×2 files · ×2 uses

```ts
export function interfacesOfFile(interfaces: readonly FileInterface[], path: string): FileInterface[]
```

The rows of the file `path`, most imported first, then by name.

**`readMapViews`** · `ts/views/views.ts:49-56` · function · ×2 files · ×1 uses

```ts
export async function readMapViews(repositoryDir: string, request: MapViewRequest, options: NotesReadOptions = {}): Promise<MapViewEntry[]>
```

One entry per requested path, in request order; a path that is no directory (resp. file) of the map is unknown.

**`DirectoryState`** · `ts/views/types.ts:11` · type · ×1 files · ×0 uses

```ts
export type DirectoryState
```

State of a directory's overview: unexplored = none written; stale = Overview.stale non-empty; else current.

**`MapDetail`** · `ts/views/types.ts:13` · type · ×1 files · ×0 uses

```ts
export type MapDetail
```

**`RepositoryIndex`** · `ts/views/types.ts:33-36` · interface · ×1 files · ×0 uses

```ts
export interface RepositoryIndex
```

**`UnknownMapPath`** · `ts/views/types.ts:83-86` · interface · ×1 files · ×0 uses

```ts
export interface UnknownMapPath
```

A path of the request that is no directory (resp. file) of the map at the read.

**`directoryStateOf`** · `ts/views/views.ts:92-95` · function · ×1 files · ×1 uses

```ts
export function directoryStateOf(overview: Overview | null): DirectoryState
```

The state of a directory by its overview; the one home of this rule.

**`fullFileMapViewOf`** · `ts/views/views.ts:67-69` · function · ×1 files · ×1 uses

```ts
export function fullFileMapViewOf(noteRead: NoteRead, interfaces: readonly FileInterface[]): FileMapView
```

The full view of the file `noteRead` reads, with its rows among `interfaces`.

**`interfaceLocation`** · `ts/views/render.ts:124-128` · function · ×1 files · ×2 uses

```ts
export function interfaceLocation(row: Pick<FileInterface, "path" | "line" | "endLine">): string
```

Where a row is defined: `<path>:<start>-<end>` across lines, `<path>:<line>` on one, `<path>` without a line; also the location of ts/render/pages.ts.

**`readRepositoryIndex`** · `ts/views/views.ts:39-46` · function · ×1 files · ×0 uses

```ts
export async function readRepositoryIndex(
  repositoryDir: string,
  options: NotesReadOptions & { files?: boolean } = {},
): Promise<RepositoryIndex>
```

The repository's directories, each with state and summary, optionally with its own files.

**`renderMapViews`** · `ts/views/render.ts:209-211` · function · ×1 files · ×0 uses

```ts
export function renderMapViews(entries: MapViewEntry[]): string
```

Each entry in order, separated by a blank line; each shows exactly what its detail level holds.

**`renderRepositoryIndex`** · `ts/views/render.ts:115-118` · function · ×1 files · ×0 uses

```ts
export function renderRepositoryIndex(index: RepositoryIndex): string
```

The index as a tree: the root first, each directory under its parent, its own files right below it.

**`repositoryIndexOf`** · `ts/views/views.ts:98-105` · function · ×1 files · ×1 uses

```ts
export function repositoryIndexOf(snapshot: RepositorySnapshot, options: { files: boolean }): RepositoryIndex
```

Every directory of `snapshot`, sorted by path; with `files`, each with its own files.
