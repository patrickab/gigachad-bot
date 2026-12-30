# `packages/memory-store/ts/repo_map/views/types.ts`

Defines the data shapes of the map's index and of directory, file and test views at each detail level.

Consumes:
- The overview shape of the map and the file status, note and interface shapes of its notes

Provides:
- The contract between the code computing views and everything showing them: text renderer, rendered pages, viewer
- Three detail levels: `short` (one line, for a directory also one per own file), `reduced` (all written text), `full` (also imports and interfaces)
- A request names one path with its own kind and level

Invariants:
- Types only, no behaviour
- A key's presence carries meaning: a directory view has `files` at short, `overview` at reduced, `full` and `interfaces` at full; a file view has `note` (and `carriedFrom` when carried) at reduced, `full` and `interfaces` at full
- `files` of the index exists only when it was read with files, `testDirectories` only on a full directory view from `readMapViews` that has some, `testFiles` only on a test directory at full
- A request's path is a full repository-relative path, never a folder ID

Facts:
- The root directory's path is the empty string
- Folder IDs (short names for directory paths, computed from one tree and never stored) sit on directory references; file and test-file views carry their directory's
- A directory's `importsFrom` and `importedBy` name directories outside its subtree, not files
- A requested path that is neither in the map nor a test file or test directory is an entry of kind `unknown`, not an error
- A test view carries no state, note or overview: a file's summary is the first paragraph of its header comment

## Directory

- [`packages/memory-store/ts/repo_map/views/`](../views.md)

## Imports

- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](../render/pages.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](render.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](views.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](../visualize/types.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DirectoryFull`](#interface-DirectoryFull) | interface | ×5 | ×5 |  | `packages/memory-store/ts/repo_map/views/types.ts:57-69` |
| [`DirectoryMapView`](#interface-DirectoryMapView) | interface | ×5 | ×10 |  | `packages/memory-store/ts/repo_map/views/types.ts:71-88` |
| [`FileMapView`](#interface-FileMapView) | interface | ×4 | ×6 |  | `packages/memory-store/ts/repo_map/views/types.ts:39-55` |
| [`IndexDirectory`](#interface-IndexDirectory) | interface | ×4 | ×8 |  | `packages/memory-store/ts/repo_map/views/types.ts:26-32` |
| [`DirectoryState`](#interface-DirectoryState) | type | ×3 | ×2 | State of a directory's overview; unexplored = none written. | `packages/memory-store/ts/repo_map/views/types.ts:6` |
| [`IndexFile`](#interface-IndexFile) | interface | ×3 | ×9 |  | `packages/memory-store/ts/repo_map/views/types.ts:18-24` |
| [`MapViewEntry`](#interface-MapViewEntry) | type | ×3 | ×4 |  | `packages/memory-store/ts/repo_map/views/types.ts:121` |
| [`MapViewRequest`](#interface-MapViewRequest) | interface | ×3 | ×11 | `path`: a full repository-relative path, never a folder ID; "" is the root. | `packages/memory-store/ts/repo_map/views/types.ts:124-128` |
| [`RepositoryIndex`](#interface-RepositoryIndex) | interface | ×3 | ×7 |  | `packages/memory-store/ts/repo_map/views/types.ts:34-37` |
| [`TestDirectoryFile`](#interface-TestDirectoryFile) | interface | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/views/types.ts:100-103` |
| [`TestDirectoryView`](#interface-TestDirectoryView) | interface | ×3 | ×2 | A directory the map leaves out that holds test files. | `packages/memory-store/ts/repo_map/views/types.ts:106-114` |
| [`DirectoryReference`](#interface-DirectoryReference) | interface | ×2 | ×3 |  | `packages/memory-store/ts/repo_map/views/types.ts:11-16` |
| [`MapDetail`](#interface-MapDetail) | type | ×2 | ×2 | short: one line, for a directory also one per own file. reduced: all written text. full: also imports and interfaces. | `packages/memory-store/ts/repo_map/views/types.ts:9` |
| [`TestFileView`](#interface-TestFileView) | interface | ×2 | ×1 | A test file: the map holds no note of it and names it in no directory. | `packages/memory-store/ts/repo_map/views/types.ts:91-98` |
| [`UnknownMapPath`](#interface-UnknownMapPath) | interface | ×1 | ×5 |  | `packages/memory-store/ts/repo_map/views/types.ts:116-119` |

<a id="interface-DirectoryFull"></a>

**`DirectoryFull`** · `packages/memory-store/ts/repo_map/views/types.ts:57-69` · interface · ×5 files · ×5 uses

```ts
export interface DirectoryFull
```

<a id="interface-DirectoryMapView"></a>

**`DirectoryMapView`** · `packages/memory-store/ts/repo_map/views/types.ts:71-88` · interface · ×5 files · ×10 uses

```ts
export interface DirectoryMapView extends DirectoryReference
```

<a id="interface-FileMapView"></a>

**`FileMapView`** · `packages/memory-store/ts/repo_map/views/types.ts:39-55` · interface · ×4 files · ×6 uses

```ts
export interface FileMapView
```

<a id="interface-IndexDirectory"></a>

**`IndexDirectory`** · `packages/memory-store/ts/repo_map/views/types.ts:26-32` · interface · ×4 files · ×8 uses

```ts
export interface IndexDirectory extends DirectoryReference
```

<a id="interface-DirectoryState"></a>

**`DirectoryState`** · `packages/memory-store/ts/repo_map/views/types.ts:6` · type · ×3 files · ×2 uses

```ts
export type DirectoryState
```

State of a directory's overview; unexplored = none written.

<a id="interface-IndexFile"></a>

**`IndexFile`** · `packages/memory-store/ts/repo_map/views/types.ts:18-24` · interface · ×3 files · ×9 uses

```ts
export interface IndexFile
```

<a id="interface-MapViewEntry"></a>

**`MapViewEntry`** · `packages/memory-store/ts/repo_map/views/types.ts:121` · type · ×3 files · ×4 uses

```ts
export type MapViewEntry
```

<a id="interface-MapViewRequest"></a>

**`MapViewRequest`** · `packages/memory-store/ts/repo_map/views/types.ts:124-128` · interface · ×3 files · ×11 uses

```ts
export interface MapViewRequest
```

`path`: a full repository-relative path, never a folder ID; "" is the root.

<a id="interface-RepositoryIndex"></a>

**`RepositoryIndex`** · `packages/memory-store/ts/repo_map/views/types.ts:34-37` · interface · ×3 files · ×7 uses

```ts
export interface RepositoryIndex
```

<a id="interface-TestDirectoryFile"></a>

**`TestDirectoryFile`** · `packages/memory-store/ts/repo_map/views/types.ts:100-103` · interface · ×3 files · ×2 uses

```ts
export interface TestDirectoryFile
```

<a id="interface-TestDirectoryView"></a>

**`TestDirectoryView`** · `packages/memory-store/ts/repo_map/views/types.ts:106-114` · interface · ×3 files · ×2 uses

```ts
export interface TestDirectoryView extends DirectoryReference
```

A directory the map leaves out that holds test files.

<a id="interface-DirectoryReference"></a>

**`DirectoryReference`** · `packages/memory-store/ts/repo_map/views/types.ts:11-16` · interface · ×2 files · ×3 uses

```ts
export interface DirectoryReference
```

<a id="interface-MapDetail"></a>

**`MapDetail`** · `packages/memory-store/ts/repo_map/views/types.ts:9` · type · ×2 files · ×2 uses

```ts
export type MapDetail
```

short: one line, for a directory also one per own file. reduced: all written text. full: also imports and interfaces.

<a id="interface-TestFileView"></a>

**`TestFileView`** · `packages/memory-store/ts/repo_map/views/types.ts:91-98` · interface · ×2 files · ×1 uses

```ts
export interface TestFileView
```

A test file: the map holds no note of it and names it in no directory.

<a id="interface-UnknownMapPath"></a>

**`UnknownMapPath`** · `packages/memory-store/ts/repo_map/views/types.ts:116-119` · interface · ×1 files · ×5 uses

```ts
export interface UnknownMapPath
```
