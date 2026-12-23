# `packages/memory-store/ts/repo_map/views/types.ts`

The shapes of the views on the computed map: the repository index and the views of directories and files by detail…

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
| [`DirectoryMapView`](#interface-DirectoryMapView) | interface | ×6 | ×7 |  | `packages/memory-store/ts/repo_map/views/types.ts:68-80` |
| [`DirectoryFull`](#interface-DirectoryFull) | interface | ×5 | ×7 |  | `packages/memory-store/ts/repo_map/views/types.ts:54-66` |
| [`FileMapView`](#interface-FileMapView) | interface | ×4 | ×6 |  | `packages/memory-store/ts/repo_map/views/types.ts:38-52` |
| [`IndexDirectory`](#interface-IndexDirectory) | interface | ×4 | ×7 |  | `packages/memory-store/ts/repo_map/views/types.ts:23-31` |
| [`IndexFile`](#interface-IndexFile) | interface | ×4 | ×8 |  | `packages/memory-store/ts/repo_map/views/types.ts:15-21` |
| [`MapViewEntry`](#interface-MapViewEntry) | type | ×4 | ×7 |  | `packages/memory-store/ts/repo_map/views/types.ts:88` |
| [`DirectoryState`](#interface-DirectoryState) | type | ×3 | ×2 | State of a directory's overview: unexplored = none written; stale = Overview.stale non-empty; else current. | `packages/memory-store/ts/repo_map/views/types.ts:11` |
| [`MapViewRequest`](#interface-MapViewRequest) | type | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/views/types.ts:90` |
| [`RepositoryIndex`](#interface-RepositoryIndex) | interface | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/views/types.ts:33-36` |
| [`MapDetail`](#interface-MapDetail) | type | ×2 | ×3 |  | `packages/memory-store/ts/repo_map/views/types.ts:13` |
| [`UnknownMapPath`](#interface-UnknownMapPath) | interface | ×2 | ×2 | A path of the request that is no directory (resp. file) of the map at the read. | `packages/memory-store/ts/repo_map/views/types.ts:83-86` |

<a id="interface-DirectoryMapView"></a>

**`DirectoryMapView`** · `packages/memory-store/ts/repo_map/views/types.ts:68-80` · interface · ×6 files · ×7 uses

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

**`MapViewEntry`** · `packages/memory-store/ts/repo_map/views/types.ts:88` · type · ×4 files · ×7 uses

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

**`RepositoryIndex`** · `packages/memory-store/ts/repo_map/views/types.ts:33-36` · interface · ×3 files · ×3 uses

```ts
export interface RepositoryIndex
```

<a id="interface-MapDetail"></a>

**`MapDetail`** · `packages/memory-store/ts/repo_map/views/types.ts:13` · type · ×2 files · ×3 uses

```ts
export type MapDetail
```

<a id="interface-UnknownMapPath"></a>

**`UnknownMapPath`** · `packages/memory-store/ts/repo_map/views/types.ts:83-86` · interface · ×2 files · ×2 uses

```ts
export interface UnknownMapPath
```

A path of the request that is no directory (resp. file) of the map at the read.
