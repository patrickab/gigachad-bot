# `packages/memory-store/ts/repo_map/views`

Computes what the map shows for the whole repository, a directory or a file, and formats it as text.

A reader can ask for the index of all directories, or for single paths at three detail levels: summary, description and full. The text output, the rendered documentation pages and the browser viewer all build on these views, so they agree on a directory's state, children, entry points and imports. Views are computed as data first, from a fresh read or from one the caller already holds; the text form formats them. The index without files and directory views below full read overviews and file headers only, every other directory answer needs the whole map. A path the map does not know is answered as unknown, while a damaged log that the read opens fails the whole call.

## Boundaries

- The computing step, not the text rendering, selects and orders files, subdirectories and interface rows; the text rendering puts the index parent first and leaves out a directory's imports and importers and the import and use counts of interface rows
- The agent factory embeds the text output, so a view without interface rows must render as if they did not exist

## Where to change

- Show something new at a detail level: `packages/memory-store/ts/repo_map/views/render.ts`, `packages/memory-store/ts/repo_map/views/types.ts`, `packages/memory-store/ts/repo_map/views/views.ts`
- Change which public interfaces a directory lists, or their order: `packages/memory-store/ts/repo_map/views/views.ts`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                              | Description |
| --------------------------------- | --- |
| [`render.ts`](views/render.ts.md) | Turns the repository index, directory and file views and single overviews into compact markdown for agents and people. |
| [`types.ts`](views/types.ts.md)   | Defines the data shapes of the map's index and of directory and file views at each detail level. |
| [`views.ts`](views/views.ts.md)   | Computes what the map shows for the repository index and for a directory or file at each detail level. |

## Imports from

- [`packages/memory-store/ts/`](../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/module-map/`](module-map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/pages/`](pages.md)

## Imported by

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/render/`](render.md)
- [`packages/memory-store/ts/repo_map/visualize/`](visualize.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DirectoryMapView`](views/types.ts.md#interface-DirectoryMapView) | interface | ×4 | ×4 |  | `packages/memory-store/ts/repo_map/views/types.ts:68-80` |
| [`directoryMapViewOf`](views/views.ts.md#interface-directoryMapViewOf) | function | ×4 | ×3 | The view of `directory` at `detail`, full only from the whole snapshot; unknown when it is no directory of the read. | `packages/memory-store/ts/repo_map/views/views.ts:132-136` |
| [`DirectoryFull`](views/types.ts.md#interface-DirectoryFull) | interface | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/views/types.ts:54-66` |
| [`FileMapView`](views/types.ts.md#interface-FileMapView) | interface | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/views/types.ts:38-52` |
| [`IndexDirectory`](views/types.ts.md#interface-IndexDirectory) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/views/types.ts:23-31` |
| [`IndexFile`](views/types.ts.md#interface-IndexFile) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/views/types.ts:15-21` |
| [`MapViewEntry`](views/types.ts.md#interface-MapViewEntry) | type | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/views/types.ts:88` |
| [`MapViewRequest`](views/types.ts.md#interface-MapViewRequest) | type | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/views/types.ts:90` |
| [`interfacesOfFile`](views/views.ts.md#interface-interfacesOfFile) | function | ×2 | ×2 | The rows of the file `path`, most imported first, then by name. | `packages/memory-store/ts/repo_map/views/views.ts:152-155` |
| [`readMapViews`](views/views.ts.md#interface-readMapViews) | function | ×2 | ×1 | One entry per requested path, in request order; a path that is no directory (resp. file) of the map is unknown. | `packages/memory-store/ts/repo_map/views/views.ts:54-58` |
| [`renderMapViews`](views/render.ts.md#interface-renderMapViews) | function | ×2 | ×1 | Each entry in order, separated by a blank line; each shows exactly what its detail level holds. | `packages/memory-store/ts/repo_map/views/render.ts:222-224` |
| [`repositoryIndexOf`](views/views.ts.md#interface-repositoryIndexOf) | function | ×2 | ×1 | Every directory of the read, sorted by path; with `files`, which needs the whole snapshot, each with its own files. | `packages/memory-store/ts/repo_map/views/views.ts:114` |
| [`DirectoryState`](views/types.ts.md#interface-DirectoryState) | type | ×1 | ×0 | State of a directory's overview: unexplored = none written; stale = Overview.stale non-empty; else current. | `packages/memory-store/ts/repo_map/views/types.ts:11` |
| [`MapDetail`](views/types.ts.md#interface-MapDetail) | type | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/views/types.ts:13` |
| [`RepositoryIndex`](views/types.ts.md#interface-RepositoryIndex) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/views/types.ts:33-36` |
| [`UnknownMapPath`](views/types.ts.md#interface-UnknownMapPath) | interface | ×1 | ×0 | A path of the request that is no directory (resp. file) of the map at the read. | `packages/memory-store/ts/repo_map/views/types.ts:83-86` |
| [`directoryStateOf`](views/views.ts.md#interface-directoryStateOf) | function | ×1 | ×1 | The state of a directory by its overview; the one home of this rule. | `packages/memory-store/ts/repo_map/views/views.ts:108-111` |
| [`fullFileMapViewOf`](views/views.ts.md#interface-fullFileMapViewOf) | function | ×1 | ×1 | The full view of the file `noteRead` reads, with its rows among `interfaces`. | `packages/memory-store/ts/repo_map/views/views.ts:83-85` |
| [`interfaceLocation`](views/render.ts.md#interface-interfaceLocation) | function | ×1 | ×2 | Where a row is defined: `&lt;path>:&lt;start>-&lt;end>` across lines, `&lt;path>:&lt;line>` on one, `&lt;path>` without a line; also the… | `packages/memory-store/ts/repo_map/views/render.ts:133-137` |
| [`readRepositoryIndex`](views/views.ts.md#interface-readRepositoryIndex) | function | ×1 | ×0 | The repository's directories, each with state and summary, optionally with its own files. | `packages/memory-store/ts/repo_map/views/views.ts:44-51` |
| [`renderOverview`](views/render.ts.md#interface-renderOverview) | function | ×1 | ×0 | A directory's whole overview under its name and summary line. | `packages/memory-store/ts/repo_map/views/render.ts:188-191` |
| [`renderRepositoryIndex`](views/render.ts.md#interface-renderRepositoryIndex) | function | ×1 | ×0 | The index as a tree: its top directory first, named by its full path, each directory under its parent, its own files… | `packages/memory-store/ts/repo_map/views/render.ts:123-127` |
| [`subtreeIndexOf`](views/views.ts.md#interface-subtreeIndexOf) | function | ×1 | ×0 | `index` cut down to `directory` and the directories below it; unknown when it is no directory of the index. | `packages/memory-store/ts/repo_map/views/views.ts:126-129` |

**`DirectoryMapView`** · `packages/memory-store/ts/repo_map/views/types.ts:68-80` · interface · ×4 files · ×4 uses

```ts
export interface DirectoryMapView
```

**`directoryMapViewOf`** · `packages/memory-store/ts/repo_map/views/views.ts:132-136` · function · ×4 files · ×3 uses

```ts
export function directoryMapViewOf(
  read: DirectoriesOnly,
  directory: string,
  detail: Exclude<MapDetail, "full">,
): DirectoryMapView | UnknownMapPath
```

The view of `directory` at `detail`, full only from the whole snapshot; unknown when it is no directory of the read.

**`DirectoryFull`** · `packages/memory-store/ts/repo_map/views/types.ts:54-66` · interface · ×3 files · ×5 uses

```ts
export interface DirectoryFull
```

**`FileMapView`** · `packages/memory-store/ts/repo_map/views/types.ts:38-52` · interface · ×2 files · ×1 uses

```ts
export interface FileMapView
```

**`IndexDirectory`** · `packages/memory-store/ts/repo_map/views/types.ts:23-31` · interface · ×2 files · ×2 uses

```ts
export interface IndexDirectory
```

**`IndexFile`** · `packages/memory-store/ts/repo_map/views/types.ts:15-21` · interface · ×2 files · ×2 uses

```ts
export interface IndexFile
```

**`MapViewEntry`** · `packages/memory-store/ts/repo_map/views/types.ts:88` · type · ×2 files · ×2 uses

```ts
export type MapViewEntry
```

**`MapViewRequest`** · `packages/memory-store/ts/repo_map/views/types.ts:90` · type · ×2 files · ×1 uses

```ts
export type MapViewRequest
```

**`interfacesOfFile`** · `packages/memory-store/ts/repo_map/views/views.ts:152-155` · function · ×2 files · ×2 uses

```ts
export function interfacesOfFile(interfaces: readonly FileInterface[], path: string): FileInterface[]
```

The rows of the file `path`, most imported first, then by name.

**`readMapViews`** · `packages/memory-store/ts/repo_map/views/views.ts:54-58` · function · ×2 files · ×1 uses

```ts
export async function readMapViews(repositoryDir: string, request: MapViewRequest, options: NotesReadOptions = {}): Promise<MapViewEntry[]>
```

One entry per requested path, in request order; a path that is no directory (resp. file) of the map is unknown.

**`renderMapViews`** · `packages/memory-store/ts/repo_map/views/render.ts:222-224` · function · ×2 files · ×1 uses

```ts
export function renderMapViews(entries: MapViewEntry[]): string
```

Each entry in order, separated by a blank line; each shows exactly what its detail level holds.

**`repositoryIndexOf`** · `packages/memory-store/ts/repo_map/views/views.ts:114` · function · ×2 files · ×1 uses

```ts
export function repositoryIndexOf(read: DirectoriesOnly, options: { files: false }): RepositoryIndex
```

Every directory of the read, sorted by path; with `files`, which needs the whole snapshot, each with its own files.

**`DirectoryState`** · `packages/memory-store/ts/repo_map/views/types.ts:11` · type · ×1 files · ×0 uses

```ts
export type DirectoryState
```

State of a directory's overview: unexplored = none written; stale = Overview.stale non-empty; else current.

**`MapDetail`** · `packages/memory-store/ts/repo_map/views/types.ts:13` · type · ×1 files · ×0 uses

```ts
export type MapDetail
```

**`RepositoryIndex`** · `packages/memory-store/ts/repo_map/views/types.ts:33-36` · interface · ×1 files · ×0 uses

```ts
export interface RepositoryIndex
```

**`UnknownMapPath`** · `packages/memory-store/ts/repo_map/views/types.ts:83-86` · interface · ×1 files · ×0 uses

```ts
export interface UnknownMapPath
```

A path of the request that is no directory (resp. file) of the map at the read.

**`directoryStateOf`** · `packages/memory-store/ts/repo_map/views/views.ts:108-111` · function · ×1 files · ×1 uses

```ts
export function directoryStateOf(overview: Overview | null): DirectoryState
```

The state of a directory by its overview; the one home of this rule.

**`fullFileMapViewOf`** · `packages/memory-store/ts/repo_map/views/views.ts:83-85` · function · ×1 files · ×1 uses

```ts
export function fullFileMapViewOf(noteRead: NoteRead, interfaces: readonly FileInterface[]): FileMapView
```

The full view of the file `noteRead` reads, with its rows among `interfaces`.

**`interfaceLocation`** · `packages/memory-store/ts/repo_map/views/render.ts:133-137` · function · ×1 files · ×2 uses

```ts
export function interfaceLocation(row: Pick<FileInterface, "path" | "line" | "endLine">): string
```

Where a row is defined: `<path>:<start>-<end>` across lines, `<path>:<line>` on one, `<path>` without a line; also the location of ts/render/pages.ts.

**`readRepositoryIndex`** · `packages/memory-store/ts/repo_map/views/views.ts:44-51` · function · ×1 files · ×0 uses

```ts
export async function readRepositoryIndex(
  repositoryDir: string,
  options: NotesReadOptions & { files?: boolean } = {},
): Promise<RepositoryIndex>
```

The repository's directories, each with state and summary, optionally with its own files.

**`renderOverview`** · `packages/memory-store/ts/repo_map/views/render.ts:188-191` · function · ×1 files · ×0 uses

```ts
export function renderOverview(directory: DirectoryPath, overview: Overview): string
```

A directory's whole overview under its name and summary line.

**`renderRepositoryIndex`** · `packages/memory-store/ts/repo_map/views/render.ts:123-127` · function · ×1 files · ×0 uses

```ts
export function renderRepositoryIndex(index: RepositoryIndex): string
```

The index as a tree: its top directory first, named by its full path, each directory under its parent, its own files
right below it. The top is the root, or the directory a subtree starts at.

**`subtreeIndexOf`** · `packages/memory-store/ts/repo_map/views/views.ts:126-129` · function · ×1 files · ×0 uses

```ts
export function subtreeIndexOf(index: RepositoryIndex, directory: DirectoryPath): RepositoryIndex | UnknownMapPath
```

`index` cut down to `directory` and the directories below it; unknown when it is no directory of the index.
