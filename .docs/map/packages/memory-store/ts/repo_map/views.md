# `packages/memory-store/ts/repo_map/views`

Computes what the map shows for the whole repository, a directory, a file or a test path, and formats it as text.

A reader can ask for the index of all directories, or for single paths at three detail levels: summary, description and full. The text output, the rendered documentation pages and the browser viewer all build on these views, so they agree on a directory's state, children, entry points and imports. Views are computed as data first, from a fresh read or from one the caller already holds; the text form formats them. The index without files and directory views below full read overviews and file headers only, every other view of mapped paths needs the whole map. Test files and test directories, which the map leaves out, get views of their own from their header comments, without notes or overviews, but only from a fresh read of the requested paths. Any other path the map does not know is answered as unknown, while a damaged log that the read opens fails the whole call. The text form also formats the usage of a file, that is who uses its exports and which tests load it, which `../usage.ts` computes.

## Boundaries

- The computing step, not the text rendering, selects and orders files, subdirectories and interface rows; the text rendering puts the index parent first and leaves out a directory's imports and importers and the import and use counts of interface rows
- The agent factory embeds the text output, so a view without interface rows must render as if they did not exist

## Where to change

- Show something new at a detail level: `packages/memory-store/ts/repo_map/views/render.ts`, `packages/memory-store/ts/repo_map/views/types.ts`, `packages/memory-store/ts/repo_map/views/views.ts`
- Change which public interfaces a directory lists, or their order: `packages/memory-store/ts/repo_map/views/views.ts`
- Change what a test file or test directory shows: `packages/memory-store/ts/repo_map/views/render.ts`, `packages/memory-store/ts/repo_map/views/views.ts`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                              | Description |
| --------------------------------- | --- |
| [`render.ts`](views/render.ts.md) | Turns the map's index, views, overviews and file usages into compact markdown for agents and people. |
| [`types.ts`](views/types.ts.md)   | Defines the data shapes of the map's index and of directory, file and test views at each detail level. |
| [`views.ts`](views/views.ts.md)   | Computes what the map shows for the repository index and for a directory, file or test path at each detail level. |

## Imports from

- [`packages/memory-store/ts/`](../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/analysis/`](analysis.md)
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
| [`DirectoryMapView`](views/types.ts.md#interface-DirectoryMapView) | interface | ×4 | ×4 |  | `packages/memory-store/ts/repo_map/views/types.ts:61-77` |
| [`directoryMapViewOf`](views/views.ts.md#interface-directoryMapViewOf) | function | ×4 | ×3 |  | `packages/memory-store/ts/repo_map/views/views.ts:215-219` |
| [`DirectoryFull`](views/types.ts.md#interface-DirectoryFull) | interface | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/views/types.ts:47-59` |
| [`FileMapView`](views/types.ts.md#interface-FileMapView) | interface | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/views/types.ts:33-45` |
| [`MapViewEntry`](views/types.ts.md#interface-MapViewEntry) | type | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/views/types.ts:109` |
| [`MapViewRequest`](views/types.ts.md#interface-MapViewRequest) | type | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/views/types.ts:111` |
| [`interfacesOfFile`](views/views.ts.md#interface-interfacesOfFile) | function | ×2 | ×2 | Most imported first, then by name. | `packages/memory-store/ts/repo_map/views/views.ts:235-238` |
| [`renderMapViews`](views/render.ts.md#interface-renderMapViews) | function | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/views/render.ts:225-227` |
| [`repositoryIndexOf`](views/views.ts.md#interface-repositoryIndexOf) | function | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/views/views.ts:199` |
| [`DirectoryState`](views/types.ts.md#interface-DirectoryState) | type | ×1 | ×0 | State of a directory's overview; unexplored = none written. | `packages/memory-store/ts/repo_map/views/types.ts:6` |
| [`IndexDirectory`](views/types.ts.md#interface-IndexDirectory) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/views/types.ts:18-26` |
| [`IndexFile`](views/types.ts.md#interface-IndexFile) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/views/types.ts:10-16` |
| [`MapDetail`](views/types.ts.md#interface-MapDetail) | type | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/views/types.ts:8` |
| [`RepositoryIndex`](views/types.ts.md#interface-RepositoryIndex) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/views/types.ts:28-31` |
| [`TestDirectoryFile`](views/types.ts.md#interface-TestDirectoryFile) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/views/types.ts:87-90` |
| [`TestDirectoryView`](views/types.ts.md#interface-TestDirectoryView) | interface | ×1 | ×0 | A directory the map leaves out that holds test files. | `packages/memory-store/ts/repo_map/views/types.ts:93-102` |
| [`TestFileView`](views/types.ts.md#interface-TestFileView) | interface | ×1 | ×0 | A test file: the map holds no note of it and names it in no directory. | `packages/memory-store/ts/repo_map/views/types.ts:80-85` |
| [`directoryStateOf`](views/views.ts.md#interface-directoryStateOf) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/views/views.ts:194-197` |
| [`fullFileMapViewOf`](views/views.ts.md#interface-fullFileMapViewOf) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/views/views.ts:75-77` |
| [`interfaceLocation`](views/render.ts.md#interface-interfaceLocation) | function | ×1 | ×2 | `&lt;path>:&lt;start>-&lt;end>` across lines, `&lt;path>:&lt;line>` on one, `&lt;path>` without a line. | `packages/memory-store/ts/repo_map/views/render.ts:116-120` |
| [`readMapViews`](views/views.ts.md#interface-readMapViews) | function | ×1 | ×0 | One entry per requested path, in request order. | `packages/memory-store/ts/repo_map/views/views.ts:41-44` |
| [`readRepositoryIndex`](views/views.ts.md#interface-readRepositoryIndex) | function | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/views/views.ts:31-38` |
| [`renderFileUsages`](views/render.ts.md#interface-renderFileUsages) | function | ×1 | ×0 | The usage of `paths` as text, in their order; a path without an entry is said to be no source file of the tree. | `packages/memory-store/ts/repo_map/views/render.ts:267-273` |
| [`renderOverview`](views/render.ts.md#interface-renderOverview) | function | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/views/render.ts:168-171` |
| [`renderRepositoryIndex`](views/render.ts.md#interface-renderRepositoryIndex) | function | ×1 | ×0 | The index as a tree below the root, or below the directory a subtree starts at, named by its full path. | `packages/memory-store/ts/repo_map/views/render.ts:106-110` |
| [`subtreeIndexOf`](views/views.ts.md#interface-subtreeIndexOf) | function | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/views/views.ts:210-213` |

**`DirectoryMapView`** · `packages/memory-store/ts/repo_map/views/types.ts:61-77` · interface · ×4 files · ×4 uses

```ts
export interface DirectoryMapView
```

**`directoryMapViewOf`** · `packages/memory-store/ts/repo_map/views/views.ts:215-219` · function · ×4 files · ×3 uses

```ts
export function directoryMapViewOf(
  read: DirectoriesOnly,
  directory: string,
  detail: Exclude<MapDetail, "full">,
): DirectoryMapView | UnknownMapPath
```

**`DirectoryFull`** · `packages/memory-store/ts/repo_map/views/types.ts:47-59` · interface · ×3 files · ×5 uses

```ts
export interface DirectoryFull
```

**`FileMapView`** · `packages/memory-store/ts/repo_map/views/types.ts:33-45` · interface · ×2 files · ×1 uses

```ts
export interface FileMapView
```

**`MapViewEntry`** · `packages/memory-store/ts/repo_map/views/types.ts:109` · type · ×2 files · ×2 uses

```ts
export type MapViewEntry
```

**`MapViewRequest`** · `packages/memory-store/ts/repo_map/views/types.ts:111` · type · ×2 files · ×1 uses

```ts
export type MapViewRequest
```

**`interfacesOfFile`** · `packages/memory-store/ts/repo_map/views/views.ts:235-238` · function · ×2 files · ×2 uses

```ts
export function interfacesOfFile(interfaces: readonly FileInterface[], path: string): FileInterface[]
```

Most imported first, then by name.

**`renderMapViews`** · `packages/memory-store/ts/repo_map/views/render.ts:225-227` · function · ×2 files · ×1 uses

```ts
export function renderMapViews(entries: MapViewEntry[]): string
```

**`repositoryIndexOf`** · `packages/memory-store/ts/repo_map/views/views.ts:199` · function · ×2 files · ×1 uses

```ts
export function repositoryIndexOf(read: DirectoriesOnly, options: { files: false }): RepositoryIndex
```

**`DirectoryState`** · `packages/memory-store/ts/repo_map/views/types.ts:6` · type · ×1 files · ×0 uses

```ts
export type DirectoryState
```

State of a directory's overview; unexplored = none written.

**`IndexDirectory`** · `packages/memory-store/ts/repo_map/views/types.ts:18-26` · interface · ×1 files · ×2 uses

```ts
export interface IndexDirectory
```

**`IndexFile`** · `packages/memory-store/ts/repo_map/views/types.ts:10-16` · interface · ×1 files · ×2 uses

```ts
export interface IndexFile
```

**`MapDetail`** · `packages/memory-store/ts/repo_map/views/types.ts:8` · type · ×1 files · ×0 uses

```ts
export type MapDetail
```

**`RepositoryIndex`** · `packages/memory-store/ts/repo_map/views/types.ts:28-31` · interface · ×1 files · ×0 uses

```ts
export interface RepositoryIndex
```

**`TestDirectoryFile`** · `packages/memory-store/ts/repo_map/views/types.ts:87-90` · interface · ×1 files · ×0 uses

```ts
export interface TestDirectoryFile
```

**`TestDirectoryView`** · `packages/memory-store/ts/repo_map/views/types.ts:93-102` · interface · ×1 files · ×0 uses

```ts
export interface TestDirectoryView
```

A directory the map leaves out that holds test files.

**`TestFileView`** · `packages/memory-store/ts/repo_map/views/types.ts:80-85` · interface · ×1 files · ×0 uses

```ts
export interface TestFileView
```

A test file: the map holds no note of it and names it in no directory.

**`directoryStateOf`** · `packages/memory-store/ts/repo_map/views/views.ts:194-197` · function · ×1 files · ×1 uses

```ts
export function directoryStateOf(overview: Overview | null): DirectoryState
```

**`fullFileMapViewOf`** · `packages/memory-store/ts/repo_map/views/views.ts:75-77` · function · ×1 files · ×1 uses

```ts
export function fullFileMapViewOf(noteRead: NoteRead, interfaces: readonly FileInterface[]): FileMapView
```

**`interfaceLocation`** · `packages/memory-store/ts/repo_map/views/render.ts:116-120` · function · ×1 files · ×2 uses

```ts
export function interfaceLocation(row: Pick<FileInterface, "path" | "line" | "endLine">): string
```

`<path>:<start>-<end>` across lines, `<path>:<line>` on one, `<path>` without a line.

**`readMapViews`** · `packages/memory-store/ts/repo_map/views/views.ts:41-44` · function · ×1 files · ×0 uses

```ts
export async function readMapViews(repositoryDir: string, request: MapViewRequest, options: NotesReadOptions = {}): Promise<MapViewEntry[]>
```

One entry per requested path, in request order.

**`readRepositoryIndex`** · `packages/memory-store/ts/repo_map/views/views.ts:31-38` · function · ×1 files · ×0 uses

```ts
export async function readRepositoryIndex(
  repositoryDir: string,
  options: NotesReadOptions & { files?: boolean } = {},
): Promise<RepositoryIndex>
```

**`renderFileUsages`** · `packages/memory-store/ts/repo_map/views/render.ts:267-273` · function · ×1 files · ×0 uses

```ts
export function renderFileUsages(paths: readonly string[], usages: ReadonlyMap<string, FileUsage>): string
```

The usage of `paths` as text, in their order; a path without an entry is said to be no source file of the tree.

**`renderOverview`** · `packages/memory-store/ts/repo_map/views/render.ts:168-171` · function · ×1 files · ×0 uses

```ts
export function renderOverview(directory: DirectoryPath, overview: Overview): string
```

**`renderRepositoryIndex`** · `packages/memory-store/ts/repo_map/views/render.ts:106-110` · function · ×1 files · ×0 uses

```ts
export function renderRepositoryIndex(index: RepositoryIndex): string
```

The index as a tree below the root, or below the directory a subtree starts at, named by its full path.

**`subtreeIndexOf`** · `packages/memory-store/ts/repo_map/views/views.ts:210-213` · function · ×1 files · ×0 uses

```ts
export function subtreeIndexOf(index: RepositoryIndex, directory: DirectoryPath): RepositoryIndex | UnknownMapPath
```
