# `packages/memory-store/ts/repo_map/views/types.ts`

Defines the data shapes of the map's index and of directory and file views at each detail level.

Consumes:
- The overview shape of the map and the file status, note and interface shapes of its notes

Provides:
- The contract between the code computing views and everything showing them: text renderer, rendered pages, viewer

Invariants:
- Types only, no behaviour
- A key's presence carries meaning: `files` exists only when the index was read with files, `description` from the description level on, `full` and `interfaces` only at full

Facts:
- The root directory's path is the empty string
- A directory's `importsFrom` and `importedBy` name directories outside its subtree, not files
- A requested path that is not in the map is an entry of kind `unknown`, not an error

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
| [`DirectoryMapView`](#interface-DirectoryMapView) | interface | ×6 | ×9 |  | `packages/memory-store/ts/repo_map/views/types.ts:68-80` |
| [`DirectoryFull`](#interface-DirectoryFull) | interface | ×5 | ×7 |  | `packages/memory-store/ts/repo_map/views/types.ts:54-66` |
| [`FileMapView`](#interface-FileMapView) | interface | ×4 | ×6 |  | `packages/memory-store/ts/repo_map/views/types.ts:38-52` |
| [`IndexDirectory`](#interface-IndexDirectory) | interface | ×4 | ×7 |  | `packages/memory-store/ts/repo_map/views/types.ts:23-31` |
| [`IndexFile`](#interface-IndexFile) | interface | ×4 | ×8 |  | `packages/memory-store/ts/repo_map/views/types.ts:15-21` |
| [`MapViewEntry`](#interface-MapViewEntry) | type | ×4 | ×8 |  | `packages/memory-store/ts/repo_map/views/types.ts:88` |
| [`DirectoryState`](#interface-DirectoryState) | type | ×3 | ×2 | State of a directory's overview: unexplored = none written; stale = Overview.stale non-empty; else current. | `packages/memory-store/ts/repo_map/views/types.ts:11` |
| [`MapViewRequest`](#interface-MapViewRequest) | type | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/views/types.ts:90` |
| [`RepositoryIndex`](#interface-RepositoryIndex) | interface | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/views/types.ts:33-36` |
| [`MapDetail`](#interface-MapDetail) | type | ×2 | ×6 |  | `packages/memory-store/ts/repo_map/views/types.ts:13` |
| [`UnknownMapPath`](#interface-UnknownMapPath) | interface | ×2 | ×4 | A path of the request that is no directory (resp. file) of the map at the read. | `packages/memory-store/ts/repo_map/views/types.ts:83-86` |

<a id="interface-DirectoryMapView"></a>

**`DirectoryMapView`** · `packages/memory-store/ts/repo_map/views/types.ts:68-80` · interface · ×6 files · ×9 uses

```ts
export interface DirectoryMapView
```

<a id="interface-DirectoryFull"></a>

**`DirectoryFull`** · `packages/memory-store/ts/repo_map/views/types.ts:54-66` · interface · ×5 files · ×7 uses

```ts
export interface DirectoryFull
```

<a id="interface-FileMapView"></a>

**`FileMapView`** · `packages/memory-store/ts/repo_map/views/types.ts:38-52` · interface · ×4 files · ×6 uses

```ts
export interface FileMapView
```

<a id="interface-IndexDirectory"></a>

**`IndexDirectory`** · `packages/memory-store/ts/repo_map/views/types.ts:23-31` · interface · ×4 files · ×7 uses

```ts
export interface IndexDirectory
```

<a id="interface-IndexFile"></a>

**`IndexFile`** · `packages/memory-store/ts/repo_map/views/types.ts:15-21` · interface · ×4 files · ×8 uses

```ts
export interface IndexFile
```

<a id="interface-MapViewEntry"></a>

**`MapViewEntry`** · `packages/memory-store/ts/repo_map/views/types.ts:88` · type · ×4 files · ×8 uses

```ts
export type MapViewEntry
```

<a id="interface-DirectoryState"></a>

**`DirectoryState`** · `packages/memory-store/ts/repo_map/views/types.ts:11` · type · ×3 files · ×2 uses

```ts
export type DirectoryState
```

State of a directory's overview: unexplored = none written; stale = Overview.stale non-empty; else current.

<a id="interface-MapViewRequest"></a>

**`MapViewRequest`** · `packages/memory-store/ts/repo_map/views/types.ts:90` · type · ×3 files · ×2 uses

```ts
export type MapViewRequest
```

<a id="interface-RepositoryIndex"></a>

**`RepositoryIndex`** · `packages/memory-store/ts/repo_map/views/types.ts:33-36` · interface · ×3 files · ×5 uses

```ts
export interface RepositoryIndex
```

<a id="interface-MapDetail"></a>

**`MapDetail`** · `packages/memory-store/ts/repo_map/views/types.ts:13` · type · ×2 files · ×6 uses

```ts
export type MapDetail
```

<a id="interface-UnknownMapPath"></a>

**`UnknownMapPath`** · `packages/memory-store/ts/repo_map/views/types.ts:83-86` · interface · ×2 files · ×4 uses

```ts
export interface UnknownMapPath
```

A path of the request that is no directory (resp. file) of the map at the read.
