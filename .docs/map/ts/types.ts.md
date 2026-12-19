# `ts/types.ts`

Shared data shapes of directory pages and overviews, store options, and the RepoMapError class.

Types are imported by nearly every module of repo-map; only the error class has behaviour.

Consumes:
- Note shapes from ts/notes/types.ts (type only)

Provides:
- Overview, OverviewParts, OverviewWrite, WriteResult, Page, PageFile, PageChild, StaleReason
- Author, DirectoryPath, StoreOptions
- RepoMapError with the code union (no_such_directory, no_overview, invalid_*, store_malformed, grammar_unavailable, invalid_setting, ...)

Invariants:
- A structured overview's summary is null only for a free-prose overview

## Directory

- [`ts/`](../ts.md)

## Imports

- [`ts/notes/types.ts`](notes/types.ts.md)

## Imported by

- [`ts/affected-tests.ts`](affected-tests.ts.md)
- [`ts/analysis/grammars.ts`](analysis/grammars.ts.md)
- [`ts/analysis/pool.ts`](analysis/pool.ts.md)
- [`ts/index.ts`](index.ts.md)
- [`ts/module-map/index.ts`](module-map/index.ts.md)
- [`ts/module-map/render.ts`](module-map/render.ts.md)
- [`ts/notes/guidance.ts`](notes/guidance.ts.md)
- [`ts/notes/read.ts`](notes/read.ts.md)
- [`ts/notes/snapshot.ts`](notes/snapshot.ts.md)
- [`ts/notes/types.ts`](notes/types.ts.md)
- [`ts/notes/versions.ts`](notes/versions.ts.md)
- [`ts/notes/write.ts`](notes/write.ts.md)
- [`ts/pages/overviews.ts`](pages/overviews.ts.md)
- [`ts/pages/page.ts`](pages/page.ts.md)
- [`ts/pages/render.ts`](pages/render.ts.md)
- [`ts/pages/staleness.ts`](pages/staleness.ts.md)
- [`ts/render/pages.ts`](render/pages.ts.md)
- [`ts/render/render.ts`](render/render.ts.md)
- [`ts/store.ts`](store.ts.md)
- [`ts/views/render.ts`](views/render.ts.md)
- [`ts/views/types.ts`](views/types.ts.md)
- [`ts/views/views.ts`](views/views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DirectoryPath`](#interface-DirectoryPath) | type | ×12 | ×56 | Repository-relative POSIX path of a directory: "" is the root, else no leading "./", no trailing "/". | `ts/types.ts:10` |
| [`RepoMapError`](#interface-RepoMapError) | class | ×11 | ×27 |  | `ts/types.ts:129-150` |
| [`StoreOptions`](#interface-StoreOptions) | interface | ×10 | ×15 | Root: memory-store root, passed through. | `ts/types.ts:104-107` |
| [`Overview`](#interface-Overview) | interface | ×7 | ×10 |  | `ts/types.ts:58-73` |
| [`Author`](#interface-Author) | interface | ×5 | ×7 | Who wrote a version. Both non-empty, one line. | `ts/types.ts:13-16` |
| [`StaleReason`](#interface-StaleReason) | type | ×5 | ×9 | Why an overview is stale; `path` is repository-relative. | `ts/types.ts:22-24` |
| [`PageFile`](#interface-PageFile) | interface | ×4 | ×4 |  | `ts/types.ts:75-83` |
| [`OverviewParts`](#interface-OverviewParts) | interface | ×3 | ×11 | The parts of a directory overview. | `ts/types.ts:35-44` |
| [`Page`](#interface-Page) | interface | ×3 | ×2 |  | `ts/types.ts:91-101` |
| [`ChangeRow`](#interface-ChangeRow) | interface | ×2 | ×2 | One row of where-to-change: a kind of change and the paths that own it; stored and read back in the parts, shown… | `ts/types.ts:27-32` |
| [`OverviewPartsWrite`](#interface-OverviewPartsWrite) | interface | ×2 | ×1 | The parts of a structured overview write; validated, then stored trimmed and normalised. | `ts/types.ts:47-56` |
| [`OverviewVersion`](#interface-OverviewVersion) | type | ×2 | ×2 | Opaque version id of an overview; compare only for equality, never parse. | `ts/types.ts:19` |
| [`OverviewWrite`](#interface-OverviewWrite) | interface | ×2 | ×2 |  | `ts/types.ts:109-121` |
| [`PageChild`](#interface-PageChild) | interface | ×2 | ×1 |  | `ts/types.ts:85-89` |
| [`WriteResult`](#interface-WriteResult) | type | ×2 | ×1 |  | `ts/types.ts:123-127` |

<a id="interface-DirectoryPath"></a>

**`DirectoryPath`** · `ts/types.ts:10` · type · ×12 files · ×56 uses

```ts
export type DirectoryPath
```

Repository-relative POSIX path of a directory: "" is the root, else no leading "./", no trailing "/".

<a id="interface-RepoMapError"></a>

**`RepoMapError`** · `ts/types.ts:129-150` · class · ×11 files · ×27 uses

```ts
export class RepoMapError extends Error
```

<a id="interface-StoreOptions"></a>

**`StoreOptions`** · `ts/types.ts:104-107` · interface · ×10 files · ×15 uses

```ts
export interface StoreOptions
```

Root: memory-store root, passed through.

<a id="interface-Overview"></a>

**`Overview`** · `ts/types.ts:58-73` · interface · ×7 files · ×10 uses

```ts
export interface Overview
```

<a id="interface-Author"></a>

**`Author`** · `ts/types.ts:13-16` · interface · ×5 files · ×7 uses

```ts
export interface Author
```

Who wrote a version. Both non-empty, one line.

<a id="interface-StaleReason"></a>

**`StaleReason`** · `ts/types.ts:22-24` · type · ×5 files · ×9 uses

```ts
export type StaleReason
```

Why an overview is stale; `path` is repository-relative.

<a id="interface-PageFile"></a>

**`PageFile`** · `ts/types.ts:75-83` · interface · ×4 files · ×4 uses

```ts
export interface PageFile
```

<a id="interface-OverviewParts"></a>

**`OverviewParts`** · `ts/types.ts:35-44` · interface · ×3 files · ×11 uses

```ts
export interface OverviewParts
```

The parts of a directory overview.

<a id="interface-Page"></a>

**`Page`** · `ts/types.ts:91-101` · interface · ×3 files · ×2 uses

```ts
export interface Page
```

<a id="interface-ChangeRow"></a>

**`ChangeRow`** · `ts/types.ts:27-32` · interface · ×2 files · ×2 uses

```ts
export interface ChangeRow
```

One row of where-to-change: a kind of change and the paths that own it; stored and read back in the parts, shown nowhere.

<a id="interface-OverviewPartsWrite"></a>

**`OverviewPartsWrite`** · `ts/types.ts:47-56` · interface · ×2 files · ×1 uses

```ts
export interface OverviewPartsWrite
```

The parts of a structured overview write; validated, then stored trimmed and normalised.

<a id="interface-OverviewVersion"></a>

**`OverviewVersion`** · `ts/types.ts:19` · type · ×2 files · ×2 uses

```ts
export type OverviewVersion
```

Opaque version id of an overview; compare only for equality, never parse.

<a id="interface-OverviewWrite"></a>

**`OverviewWrite`** · `ts/types.ts:109-121` · interface · ×2 files · ×2 uses

```ts
export interface OverviewWrite extends StoreOptions
```

<a id="interface-PageChild"></a>

**`PageChild`** · `ts/types.ts:85-89` · interface · ×2 files · ×1 uses

```ts
export interface PageChild
```

<a id="interface-WriteResult"></a>

**`WriteResult`** · `ts/types.ts:123-127` · type · ×2 files · ×1 uses

```ts
export type WriteResult
```
