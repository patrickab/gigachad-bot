# `packages/memory-store/ts/repo_map/views/types.ts`

Defines the data shapes of the map's index and of directory, file and test views at each detail level.

Consumes:
- The overview shape of the map and the file status, note and interface shapes of its notes

Provides:
- The contract between the code computing views and everything showing them: text renderer, rendered pages, viewer

Invariants:
- Types only, no behaviour
- A key's presence carries meaning: `files` exists only when the index was read with files, `description` from the description level on, `full` and `interfaces` only at full, `testDirectories` only on a full directory view read through `readMapViews` that has some, `testFiles` only on a test directory at full

Facts:
- The root directory's path is the empty string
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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DirectoryMapView`](#interface-DirectoryMapView) | interface | ×6 | ×11 |  | `packages/memory-store/ts/repo_map/views/types.ts:61-77` |
| [`DirectoryFull`](#interface-DirectoryFull) | interface | ×5 | ×7 |  | `packages/memory-store/ts/repo_map/views/types.ts:47-59` |
| [`FileMapView`](#interface-FileMapView) | interface | ×4 | ×6 |  | `packages/memory-store/ts/repo_map/views/types.ts:33-45` |
| [`MapViewEntry`](#interface-MapViewEntry) | type | ×4 | ×18 |  | `packages/memory-store/ts/repo_map/views/types.ts:109` |
| [`DirectoryState`](#interface-DirectoryState) | type | ×3 | ×2 | State of a directory's overview; unexplored = none written. | `packages/memory-store/ts/repo_map/views/types.ts:6` |
| [`IndexDirectory`](#interface-IndexDirectory) | interface | ×3 | ×7 |  | `packages/memory-store/ts/repo_map/views/types.ts:18-26` |
| [`IndexFile`](#interface-IndexFile) | interface | ×3 | ×8 |  | `packages/memory-store/ts/repo_map/views/types.ts:10-16` |
| [`MapViewRequest`](#interface-MapViewRequest) | type | ×3 | ×4 |  | `packages/memory-store/ts/repo_map/views/types.ts:111` |
| [`RepositoryIndex`](#interface-RepositoryIndex) | interface | ×3 | ×7 |  | `packages/memory-store/ts/repo_map/views/types.ts:28-31` |
| [`TestDirectoryFile`](#interface-TestDirectoryFile) | interface | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/views/types.ts:87-90` |
| [`TestDirectoryView`](#interface-TestDirectoryView) | interface | ×3 | ×2 | A directory the map leaves out that holds test files. | `packages/memory-store/ts/repo_map/views/types.ts:93-102` |
| [`MapDetail`](#interface-MapDetail) | type | ×2 | ×7 |  | `packages/memory-store/ts/repo_map/views/types.ts:8` |
| [`TestFileView`](#interface-TestFileView) | interface | ×2 | ×1 | A test file: the map holds no note of it and names it in no directory. | `packages/memory-store/ts/repo_map/views/types.ts:80-85` |
| [`UnknownMapPath`](#interface-UnknownMapPath) | interface | ×1 | ×5 |  | `packages/memory-store/ts/repo_map/views/types.ts:104-107` |

<a id="interface-DirectoryMapView"></a>

**`DirectoryMapView`** · `packages/memory-store/ts/repo_map/views/types.ts:61-77` · interface · ×6 files · ×11 uses

```ts
export interface DirectoryMapView
```

<a id="interface-DirectoryFull"></a>

**`DirectoryFull`** · `packages/memory-store/ts/repo_map/views/types.ts:47-59` · interface · ×5 files · ×7 uses

```ts
export interface DirectoryFull
```

<a id="interface-FileMapView"></a>

**`FileMapView`** · `packages/memory-store/ts/repo_map/views/types.ts:33-45` · interface · ×4 files · ×6 uses

```ts
export interface FileMapView
```

<a id="interface-MapViewEntry"></a>

**`MapViewEntry`** · `packages/memory-store/ts/repo_map/views/types.ts:109` · type · ×4 files · ×18 uses

```ts
export type MapViewEntry
```

<a id="interface-DirectoryState"></a>

**`DirectoryState`** · `packages/memory-store/ts/repo_map/views/types.ts:6` · type · ×3 files · ×2 uses

```ts
export type DirectoryState
```

State of a directory's overview; unexplored = none written.

<a id="interface-IndexDirectory"></a>

**`IndexDirectory`** · `packages/memory-store/ts/repo_map/views/types.ts:18-26` · interface · ×3 files · ×7 uses

```ts
export interface IndexDirectory
```

<a id="interface-IndexFile"></a>

**`IndexFile`** · `packages/memory-store/ts/repo_map/views/types.ts:10-16` · interface · ×3 files · ×8 uses

```ts
export interface IndexFile
```

<a id="interface-MapViewRequest"></a>

**`MapViewRequest`** · `packages/memory-store/ts/repo_map/views/types.ts:111` · type · ×3 files · ×4 uses

```ts
export type MapViewRequest
```

<a id="interface-RepositoryIndex"></a>

**`RepositoryIndex`** · `packages/memory-store/ts/repo_map/views/types.ts:28-31` · interface · ×3 files · ×7 uses

```ts
export interface RepositoryIndex
```

<a id="interface-TestDirectoryFile"></a>

**`TestDirectoryFile`** · `packages/memory-store/ts/repo_map/views/types.ts:87-90` · interface · ×3 files · ×2 uses

```ts
export interface TestDirectoryFile
```

<a id="interface-TestDirectoryView"></a>

**`TestDirectoryView`** · `packages/memory-store/ts/repo_map/views/types.ts:93-102` · interface · ×3 files · ×2 uses

```ts
export interface TestDirectoryView
```

A directory the map leaves out that holds test files.

<a id="interface-MapDetail"></a>

**`MapDetail`** · `packages/memory-store/ts/repo_map/views/types.ts:8` · type · ×2 files · ×7 uses

```ts
export type MapDetail
```

<a id="interface-TestFileView"></a>

**`TestFileView`** · `packages/memory-store/ts/repo_map/views/types.ts:80-85` · interface · ×2 files · ×1 uses

```ts
export interface TestFileView
```

A test file: the map holds no note of it and names it in no directory.

<a id="interface-UnknownMapPath"></a>

**`UnknownMapPath`** · `packages/memory-store/ts/repo_map/views/types.ts:104-107` · interface · ×1 files · ×5 uses

```ts
export interface UnknownMapPath
```
