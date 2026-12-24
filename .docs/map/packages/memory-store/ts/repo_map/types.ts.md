# `packages/memory-store/ts/repo_map/types.ts`

Shared data shapes of directory pages and overviews, and the repository map's own error type with its codes.

Defines what a directory's page and its overview (the stored text explaining a directory) contain, how an overview is written and why it counts as stale. The shapes of file notes are defined separately, beside the notes.

Consumes:
- The file note shapes, because a directory page shows the notes of its files

Provides:
- The full set of error codes callers can test for, for pages, notes, settings and store damage
- The result of an overview write, where a newer version by someone else is a returned answer and not an error

Invariants:
- The root directory is the empty string; no other directory path has a leading `./` or a trailing `/`
- Version ids are compared for equality only, never parsed
- A null summary marks an overview written as free prose; its whole text is then the description

Facts:
- Where-to-change rows are documented here as stored and read back but never part of an overview's text; the README says they are shown there
- An overview write with neither text nor parts confirms the current version; with both it is refused as `invalid_overview`
- A page file without a note has no note fields at all, rather than null ones

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/grammars.ts`](analysis/grammars.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/pool.ts`](analysis/pool.ts.md)
- [`packages/memory-store/ts/repo_map/checks/records.ts`](checks/records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/coupling.ts`](explore/coupling.ts.md)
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
| [`DirectoryPath`](#interface-DirectoryPath) | type | ×13 | ×58 | Repository-relative POSIX path of a directory: "" is the root, else no leading "./", no trailing "/". | `packages/memory-store/ts/repo_map/types.ts:10` |
| [`RepoMapError`](#interface-RepoMapError) | class | ×11 | ×27 |  | `packages/memory-store/ts/repo_map/types.ts:129-150` |
| [`StoreOptions`](#interface-StoreOptions) | interface | ×11 | ×18 | Root: memory-store root, passed through. | `packages/memory-store/ts/repo_map/types.ts:104-107` |
| [`Overview`](#interface-Overview) | interface | ×9 | ×13 |  | `packages/memory-store/ts/repo_map/types.ts:58-73` |
| [`Author`](#interface-Author) | interface | ×5 | ×8 | Who wrote a version. Both non-empty, one line. | `packages/memory-store/ts/repo_map/types.ts:13-16` |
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

**`DirectoryPath`** · `packages/memory-store/ts/repo_map/types.ts:10` · type · ×13 files · ×58 uses

```ts
export type DirectoryPath
```

Repository-relative POSIX path of a directory: "" is the root, else no leading "./", no trailing "/".

<a id="interface-RepoMapError"></a>

**`RepoMapError`** · `packages/memory-store/ts/repo_map/types.ts:129-150` · class · ×11 files · ×27 uses

```ts
export class RepoMapError extends Error
```

<a id="interface-StoreOptions"></a>

**`StoreOptions`** · `packages/memory-store/ts/repo_map/types.ts:104-107` · interface · ×11 files · ×18 uses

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

**`Author`** · `packages/memory-store/ts/repo_map/types.ts:13-16` · interface · ×5 files · ×8 uses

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
