# `packages/memory-store/ts/repo_map/types.ts`

Shared data shapes of directory overviews, and the repository map's own error type with its codes.

Defines what a directory's overview (the stored text explaining a directory) contains, how it is written and why it counts as stale. The shapes of file notes are defined separately, beside the notes.

Provides:
- The full set of error codes callers can test for, for overviews, notes, settings and store damage
- The result of an overview write, where a newer version by someone else is a returned answer and not an error

Invariants:
- The root directory is the empty string; no other directory path has a leading `./` or a trailing `/`
- Version ids are compared for equality only, never parsed
- A null summary marks an overview written as free prose; its whole text is then the description

Facts:
- The field comments say where-to-change rows are never part of an overview's text and are shown nowhere, but ts/pages/page.ts renders them into the text of a structured overview
- An overview write with neither text nor parts confirms the current version; with both it is refused as `invalid_overview`

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/grammars.ts`](analysis/grammars.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/pool.ts`](analysis/pool.ts.md)
- [`packages/memory-store/ts/repo_map/checks/records.ts`](checks/records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/coupling.ts`](explore/coupling.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](index.ts.md)
- [`packages/memory-store/ts/repo_map/notes/guidance.ts`](notes/guidance.ts.md)
- [`packages/memory-store/ts/repo_map/notes/kept-snapshot.ts`](notes/kept-snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](notes/versions.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](notes/write.ts.md)
- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](pages/overviews.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](pages/page.ts.md)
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
| [`DirectoryPath`](#interface-DirectoryPath) | type | ×12 | ×62 | Repository-relative POSIX path of a directory: "" is the root, else no leading "./", no trailing "/". | `packages/memory-store/ts/repo_map/types.ts:8` |
| [`RepoMapError`](#interface-RepoMapError) | class | ×10 | ×26 |  | `packages/memory-store/ts/repo_map/types.ts:105-126` |
| [`StoreOptions`](#interface-StoreOptions) | interface | ×9 | ×15 | Root: memory-store root, passed through. | `packages/memory-store/ts/repo_map/types.ts:80-83` |
| [`Overview`](#interface-Overview) | interface | ×7 | ×12 |  | `packages/memory-store/ts/repo_map/types.ts:56-71` |
| [`Author`](#interface-Author) | interface | ×5 | ×8 | Who wrote a version. Both non-empty, one line. | `packages/memory-store/ts/repo_map/types.ts:11-14` |
| [`StaleReason`](#interface-StaleReason) | type | ×4 | ×8 | Why an overview is stale; `path` is repository-relative. | `packages/memory-store/ts/repo_map/types.ts:20-22` |
| [`OverviewParts`](#interface-OverviewParts) | interface | ×3 | ×10 | The parts of a directory overview. | `packages/memory-store/ts/repo_map/types.ts:33-42` |
| [`PageFile`](#interface-PageFile) | interface | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/types.ts:73-77` |
| [`ChangeRow`](#interface-ChangeRow) | interface | ×2 | ×3 | One row of where-to-change: a kind of change and the paths that own it; stored and read back in the parts, shown… | `packages/memory-store/ts/repo_map/types.ts:25-30` |
| [`OverviewPartsWrite`](#interface-OverviewPartsWrite) | interface | ×2 | ×1 | The parts of a structured overview write; validated, then stored trimmed and normalised. | `packages/memory-store/ts/repo_map/types.ts:45-54` |
| [`OverviewVersion`](#interface-OverviewVersion) | type | ×2 | ×2 | Opaque version id of an overview; compare only for equality, never parse. | `packages/memory-store/ts/repo_map/types.ts:17` |
| [`OverviewWrite`](#interface-OverviewWrite) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/types.ts:85-97` |
| [`WriteResult`](#interface-WriteResult) | type | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/types.ts:99-103` |

<a id="interface-DirectoryPath"></a>

**`DirectoryPath`** · `packages/memory-store/ts/repo_map/types.ts:8` · type · ×12 files · ×62 uses

```ts
export type DirectoryPath
```

Repository-relative POSIX path of a directory: "" is the root, else no leading "./", no trailing "/".

<a id="interface-RepoMapError"></a>

**`RepoMapError`** · `packages/memory-store/ts/repo_map/types.ts:105-126` · class · ×10 files · ×26 uses

```ts
export class RepoMapError extends Error
```

<a id="interface-StoreOptions"></a>

**`StoreOptions`** · `packages/memory-store/ts/repo_map/types.ts:80-83` · interface · ×9 files · ×15 uses

```ts
export interface StoreOptions
```

Root: memory-store root, passed through.

<a id="interface-Overview"></a>

**`Overview`** · `packages/memory-store/ts/repo_map/types.ts:56-71` · interface · ×7 files · ×12 uses

```ts
export interface Overview
```

<a id="interface-Author"></a>

**`Author`** · `packages/memory-store/ts/repo_map/types.ts:11-14` · interface · ×5 files · ×8 uses

```ts
export interface Author
```

Who wrote a version. Both non-empty, one line.

<a id="interface-StaleReason"></a>

**`StaleReason`** · `packages/memory-store/ts/repo_map/types.ts:20-22` · type · ×4 files · ×8 uses

```ts
export type StaleReason
```

Why an overview is stale; `path` is repository-relative.

<a id="interface-OverviewParts"></a>

**`OverviewParts`** · `packages/memory-store/ts/repo_map/types.ts:33-42` · interface · ×3 files · ×10 uses

```ts
export interface OverviewParts
```

The parts of a directory overview.

<a id="interface-PageFile"></a>

**`PageFile`** · `packages/memory-store/ts/repo_map/types.ts:73-77` · interface · ×3 files · ×2 uses

```ts
export interface PageFile
```

<a id="interface-ChangeRow"></a>

**`ChangeRow`** · `packages/memory-store/ts/repo_map/types.ts:25-30` · interface · ×2 files · ×3 uses

```ts
export interface ChangeRow
```

One row of where-to-change: a kind of change and the paths that own it; stored and read back in the parts, shown nowhere.

<a id="interface-OverviewPartsWrite"></a>

**`OverviewPartsWrite`** · `packages/memory-store/ts/repo_map/types.ts:45-54` · interface · ×2 files · ×1 uses

```ts
export interface OverviewPartsWrite
```

The parts of a structured overview write; validated, then stored trimmed and normalised.

<a id="interface-OverviewVersion"></a>

**`OverviewVersion`** · `packages/memory-store/ts/repo_map/types.ts:17` · type · ×2 files · ×2 uses

```ts
export type OverviewVersion
```

Opaque version id of an overview; compare only for equality, never parse.

<a id="interface-OverviewWrite"></a>

**`OverviewWrite`** · `packages/memory-store/ts/repo_map/types.ts:85-97` · interface · ×2 files · ×2 uses

```ts
export interface OverviewWrite extends StoreOptions
```

<a id="interface-WriteResult"></a>

**`WriteResult`** · `packages/memory-store/ts/repo_map/types.ts:99-103` · type · ×2 files · ×1 uses

```ts
export type WriteResult
```
