# `packages/memory-store/ts/repo_map/types.ts`

The shapes of repo-map's directory pages: data, write request and result, and the error class.

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/fixtures/faulty-worker.ts`](analysis/fixtures/faulty-worker.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/grammars.ts`](analysis/grammars.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/pool.ts`](analysis/pool.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/index.ts`](module-map/index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/render.ts`](module-map/render.ts.md)
- [`packages/memory-store/ts/repo_map/notes/guidance.ts`](notes/guidance.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](notes/versions.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](notes/write.ts.md)
- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](pages/overviews.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/pages/render.ts`](pages/render.ts.md)
- [`packages/memory-store/ts/repo_map/pages/staleness.ts`](pages/staleness.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](render/pages.ts.md)
- [`packages/memory-store/ts/repo_map/render/render.ts`](render/render.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](store.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](views/render.ts.md)
- [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](views/views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DirectoryPath`](#interface-DirectoryPath) | type | ×12 | ×55 | Repository-relative POSIX path of a directory: "" is the root, else no leading "./", no trailing "/". | `packages/memory-store/ts/repo_map/types.ts:10` |
| [`RepoMapError`](#interface-RepoMapError) | class | ×12 | ×28 |  | `packages/memory-store/ts/repo_map/types.ts:129-150` |
| [`StoreOptions`](#interface-StoreOptions) | interface | ×10 | ×16 | Root: memory-store root, passed through. | `packages/memory-store/ts/repo_map/types.ts:104-107` |
| [`Overview`](#interface-Overview) | interface | ×9 | ×13 |  | `packages/memory-store/ts/repo_map/types.ts:58-73` |
| [`Author`](#interface-Author) | interface | ×5 | ×7 | Who wrote a version. Both non-empty, one line. | `packages/memory-store/ts/repo_map/types.ts:13-16` |
| [`StaleReason`](#interface-StaleReason) | type | ×5 | ×9 | Why an overview is stale; `path` is repository-relative. | `packages/memory-store/ts/repo_map/types.ts:22-24` |
| [`PageFile`](#interface-PageFile) | interface | ×4 | ×4 |  | `packages/memory-store/ts/repo_map/types.ts:75-83` |
| [`OverviewParts`](#interface-OverviewParts) | interface | ×3 | ×10 | The parts of a directory overview. | `packages/memory-store/ts/repo_map/types.ts:35-44` |
| [`Page`](#interface-Page) | interface | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/types.ts:91-101` |
| [`ChangeRow`](#interface-ChangeRow) | interface | ×2 | ×3 | One row of where-to-change: a kind of change and the paths that own it; stored and read back in the parts, shown… | `packages/memory-store/ts/repo_map/types.ts:27-32` |
| [`OverviewPartsWrite`](#interface-OverviewPartsWrite) | interface | ×2 | ×1 | The parts of a structured overview write; validated, then stored trimmed and normalised. | `packages/memory-store/ts/repo_map/types.ts:47-56` |
| [`OverviewVersion`](#interface-OverviewVersion) | type | ×2 | ×2 | Opaque version id of an overview; compare only for equality, never parse. | `packages/memory-store/ts/repo_map/types.ts:19` |
| [`OverviewWrite`](#interface-OverviewWrite) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/types.ts:109-121` |
| [`PageChild`](#interface-PageChild) | interface | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/types.ts:85-89` |
| [`WriteResult`](#interface-WriteResult) | type | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/types.ts:123-127` |

<a id="interface-DirectoryPath"></a>

**`DirectoryPath`** · `packages/memory-store/ts/repo_map/types.ts:10` · type · ×12 files · ×55 uses

```ts
export type DirectoryPath
```

Repository-relative POSIX path of a directory: "" is the root, else no leading "./", no trailing "/".

<a id="interface-RepoMapError"></a>

**`RepoMapError`** · `packages/memory-store/ts/repo_map/types.ts:129-150` · class · ×12 files · ×28 uses

```ts
export class RepoMapError extends Error
```

<a id="interface-StoreOptions"></a>

**`StoreOptions`** · `packages/memory-store/ts/repo_map/types.ts:104-107` · interface · ×10 files · ×16 uses

```ts
export interface StoreOptions
```

Root: memory-store root, passed through.

<a id="interface-Overview"></a>

**`Overview`** · `packages/memory-store/ts/repo_map/types.ts:58-73` · interface · ×9 files · ×13 uses

```ts
export interface Overview
```

<a id="interface-Author"></a>

**`Author`** · `packages/memory-store/ts/repo_map/types.ts:13-16` · interface · ×5 files · ×7 uses

```ts
export interface Author
```

Who wrote a version. Both non-empty, one line.

<a id="interface-StaleReason"></a>

**`StaleReason`** · `packages/memory-store/ts/repo_map/types.ts:22-24` · type · ×5 files · ×9 uses

```ts
export type StaleReason
```

Why an overview is stale; `path` is repository-relative.

<a id="interface-PageFile"></a>

**`PageFile`** · `packages/memory-store/ts/repo_map/types.ts:75-83` · interface · ×4 files · ×4 uses

```ts
export interface PageFile
```

<a id="interface-OverviewParts"></a>

**`OverviewParts`** · `packages/memory-store/ts/repo_map/types.ts:35-44` · interface · ×3 files · ×10 uses

```ts
export interface OverviewParts
```

The parts of a directory overview.

<a id="interface-Page"></a>

**`Page`** · `packages/memory-store/ts/repo_map/types.ts:91-101` · interface · ×3 files · ×2 uses

```ts
export interface Page
```

<a id="interface-ChangeRow"></a>

**`ChangeRow`** · `packages/memory-store/ts/repo_map/types.ts:27-32` · interface · ×2 files · ×3 uses

```ts
export interface ChangeRow
```

One row of where-to-change: a kind of change and the paths that own it; stored and read back in the parts, shown nowhere.

<a id="interface-OverviewPartsWrite"></a>

**`OverviewPartsWrite`** · `packages/memory-store/ts/repo_map/types.ts:47-56` · interface · ×2 files · ×1 uses

```ts
export interface OverviewPartsWrite
```

The parts of a structured overview write; validated, then stored trimmed and normalised.

<a id="interface-OverviewVersion"></a>

**`OverviewVersion`** · `packages/memory-store/ts/repo_map/types.ts:19` · type · ×2 files · ×2 uses

```ts
export type OverviewVersion
```

Opaque version id of an overview; compare only for equality, never parse.

<a id="interface-OverviewWrite"></a>

**`OverviewWrite`** · `packages/memory-store/ts/repo_map/types.ts:109-121` · interface · ×2 files · ×2 uses

```ts
export interface OverviewWrite extends StoreOptions
```

<a id="interface-PageChild"></a>

**`PageChild`** · `packages/memory-store/ts/repo_map/types.ts:85-89` · interface · ×2 files · ×1 uses

```ts
export interface PageChild
```

<a id="interface-WriteResult"></a>

**`WriteResult`** · `packages/memory-store/ts/repo_map/types.ts:123-127` · type · ×2 files · ×1 uses

```ts
export type WriteResult
```
