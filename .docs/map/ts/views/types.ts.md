# `ts/views/types.ts`

Shapes of the repository index and of directory and file views by detail level.

Types only.

Consumes:
- Overview (ts/types.ts)
- FileInterface, FileStatus, NoteRead (ts/notes/types.ts)

Provides:
- RepositoryIndex, IndexDirectory, IndexFile, DirectoryState, MapDetail
- FileMapView, DirectoryMapView, DirectoryFull, UnknownMapPath, MapViewEntry, MapViewRequest

Invariants:
- IndexDirectory.files is present exactly when the index was read with files
- `full` and `interfaces` are present only at detail full

## Directory

- [`ts/views/`](../views.md)

## Imports

- [`ts/notes/types.ts`](../notes/types.ts.md)
- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/index.ts`](../index.ts.md)
- [`ts/render/pages.ts`](../render/pages.ts.md)
- [`ts/views/render.ts`](render.ts.md)
- [`ts/views/views.ts`](views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DirectoryFull`](#interface-DirectoryFull) | interface | ×5 | ×7 |  | `ts/views/types.ts:54-66` |
| [`DirectoryMapView`](#interface-DirectoryMapView) | interface | ×5 | ×5 |  | `ts/views/types.ts:68-80` |
| [`FileMapView`](#interface-FileMapView) | interface | ×4 | ×6 |  | `ts/views/types.ts:38-52` |
| [`IndexDirectory`](#interface-IndexDirectory) | interface | ×4 | ×7 |  | `ts/views/types.ts:23-31` |
| [`IndexFile`](#interface-IndexFile) | interface | ×4 | ×8 |  | `ts/views/types.ts:15-21` |
| [`MapViewEntry`](#interface-MapViewEntry) | type | ×4 | ×7 |  | `ts/views/types.ts:88` |
| [`DirectoryState`](#interface-DirectoryState) | type | ×3 | ×2 | State of a directory's overview: unexplored = none written; stale = Overview.stale non-empty; else current. | `ts/views/types.ts:11` |
| [`MapViewRequest`](#interface-MapViewRequest) | type | ×3 | ×2 |  | `ts/views/types.ts:90` |
| [`RepositoryIndex`](#interface-RepositoryIndex) | interface | ×3 | ×3 |  | `ts/views/types.ts:33-36` |
| [`MapDetail`](#interface-MapDetail) | type | ×2 | ×3 |  | `ts/views/types.ts:13` |
| [`UnknownMapPath`](#interface-UnknownMapPath) | interface | ×2 | ×2 | A path of the request that is no directory (resp. file) of the map at the read. | `ts/views/types.ts:83-86` |

<a id="interface-DirectoryFull"></a>

**`DirectoryFull`** · `ts/views/types.ts:54-66` · interface · ×5 files · ×7 uses

```ts
export interface DirectoryFull
```

<a id="interface-DirectoryMapView"></a>

**`DirectoryMapView`** · `ts/views/types.ts:68-80` · interface · ×5 files · ×5 uses

```ts
export interface DirectoryMapView
```

<a id="interface-FileMapView"></a>

**`FileMapView`** · `ts/views/types.ts:38-52` · interface · ×4 files · ×6 uses

```ts
export interface FileMapView
```

<a id="interface-IndexDirectory"></a>

**`IndexDirectory`** · `ts/views/types.ts:23-31` · interface · ×4 files · ×7 uses

```ts
export interface IndexDirectory
```

<a id="interface-IndexFile"></a>

**`IndexFile`** · `ts/views/types.ts:15-21` · interface · ×4 files · ×8 uses

```ts
export interface IndexFile
```

<a id="interface-MapViewEntry"></a>

**`MapViewEntry`** · `ts/views/types.ts:88` · type · ×4 files · ×7 uses

```ts
export type MapViewEntry
```

<a id="interface-DirectoryState"></a>

**`DirectoryState`** · `ts/views/types.ts:11` · type · ×3 files · ×2 uses

```ts
export type DirectoryState
```

State of a directory's overview: unexplored = none written; stale = Overview.stale non-empty; else current.

<a id="interface-MapViewRequest"></a>

**`MapViewRequest`** · `ts/views/types.ts:90` · type · ×3 files · ×2 uses

```ts
export type MapViewRequest
```

<a id="interface-RepositoryIndex"></a>

**`RepositoryIndex`** · `ts/views/types.ts:33-36` · interface · ×3 files · ×3 uses

```ts
export interface RepositoryIndex
```

<a id="interface-MapDetail"></a>

**`MapDetail`** · `ts/views/types.ts:13` · type · ×2 files · ×3 uses

```ts
export type MapDetail
```

<a id="interface-UnknownMapPath"></a>

**`UnknownMapPath`** · `ts/views/types.ts:83-86` · interface · ×2 files · ×2 uses

```ts
export interface UnknownMapPath
```

A path of the request that is no directory (resp. file) of the map at the read.
