# `packages/memory-store/ts/repo_map/types.ts`

Shared data shapes of directory overviews, and the repository map's own error type with its codes.

Defines what a directory's overview (the stored text explaining a directory) contains, how it is written or confirmed and why it counts as stale. The shapes of file notes are defined separately, beside the notes.

Provides:
- The full set of error codes callers can test for, for overviews, notes, settings and store damage
- The result of an overview write, where a refusal (another version fits the writer's tree, or the base names none) is a returned answer and not an error

Invariants:
- The root directory is the empty string; no other directory path has a leading `./` or a trailing `/`
- Version ids are compared for equality only, never parsed
- Every overview has parts with a one-line summary; its text is their markdown rendering

Facts:
- An overview write takes structured parts; confirming a base version is a request of its own, without them
- An overview names an earlier path (`carriedFrom`) only when a renamed directory shows the overview stored under it

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/grammars.ts`](analysis/grammars.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/pool.ts`](analysis/pool.ts.md)
- [`packages/memory-store/ts/repo_map/explore/coupling.ts`](explore/coupling.ts.md)
- [`packages/memory-store/ts/repo_map/folder-ids.ts`](folder-ids.ts.md)
- [`packages/memory-store/ts/repo_map/folder-moves.ts`](folder-moves.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](index.ts.md)
- [`packages/memory-store/ts/repo_map/map-addresses.ts`](map-addresses.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/test-support.ts`](module-map/test-support.ts.md)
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
- [`packages/memory-store/ts/repo_map/paths.ts`](paths.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](render/pages.ts.md)
- [`packages/memory-store/ts/repo_map/render/render.ts`](render/render.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](store.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](views/render.ts.md)
- [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](views/views.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](visualize/client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](visualize/types.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DirectoryPath`](#interface-DirectoryPath) | type | ×17 | ×107 | Repository-relative POSIX path of a directory: "" is the root, else no leading "./", no trailing "/". | `packages/memory-store/ts/repo_map/types.ts:4` |
| [`KnownRepository`](#interface-KnownRepository) | interface | ×11 | ×22 | A repository whose checkout is recorded in a store. | `packages/memory-store/ts/repo_map/types.ts:119-126` |
| [`RepoMapError`](#interface-RepoMapError) | class | ×9 | ×23 |  | `packages/memory-store/ts/repo_map/types.ts:96-116` |
| [`StoreOptions`](#interface-StoreOptions) | interface | ×9 | ×12 |  | `packages/memory-store/ts/repo_map/types.ts:69-73` |
| [`Overview`](#interface-Overview) | interface | ×8 | ×12 |  | `packages/memory-store/ts/repo_map/types.ts:49-61` |
| [`Author`](#interface-Author) | interface | ×6 | ×10 | Who wrote a version. Both non-empty, one line. | `packages/memory-store/ts/repo_map/types.ts:7-10` |
| [`StaleReason`](#interface-StaleReason) | type | ×4 | ×8 | Why an overview is stale; `path` is repository-relative. | `packages/memory-store/ts/repo_map/types.ts:16-18` |
| [`OverviewParts`](#interface-OverviewParts) | interface | ×2 | ×7 |  | `packages/memory-store/ts/repo_map/types.ts:28-36` |
| [`OverviewPartsWrite`](#interface-OverviewPartsWrite) | interface | ×2 | ×2 | The parts of an overview to write; stored trimmed, a row's paths sorted and each once. | `packages/memory-store/ts/repo_map/types.ts:39-47` |
| [`PageFile`](#interface-PageFile) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/types.ts:63-67` |
| [`WriteResult`](#interface-WriteResult) | type | ×2 | ×3 |  | `packages/memory-store/ts/repo_map/types.ts:90-94` |
| [`ChangeRow`](#interface-ChangeRow) | interface | ×1 | ×3 | One row of where-to-change: a kind of change and the paths that own it. | `packages/memory-store/ts/repo_map/types.ts:21-26` |
| [`OverviewConfirm`](#interface-OverviewConfirm) | interface | ×1 | ×3 | Which version of which overview to confirm, and who does it. | `packages/memory-store/ts/repo_map/types.ts:76-84` |
| [`OverviewVersion`](#interface-OverviewVersion) | type | ×1 | ×2 | Opaque version id of an overview; compare only for equality, never parse. | `packages/memory-store/ts/repo_map/types.ts:13` |
| [`OverviewWrite`](#interface-OverviewWrite) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/types.ts:86-88` |

<a id="interface-DirectoryPath"></a>

**`DirectoryPath`** · `packages/memory-store/ts/repo_map/types.ts:4` · type · ×17 files · ×107 uses

```ts
export type DirectoryPath
```

Repository-relative POSIX path of a directory: "" is the root, else no leading "./", no trailing "/".

<a id="interface-KnownRepository"></a>

**`KnownRepository`** · `packages/memory-store/ts/repo_map/types.ts:119-126` · interface · ×11 files · ×22 uses

```ts
export interface KnownRepository
```

A repository whose checkout is recorded in a store.

<a id="interface-RepoMapError"></a>

**`RepoMapError`** · `packages/memory-store/ts/repo_map/types.ts:96-116` · class · ×9 files · ×23 uses

```ts
export class RepoMapError extends Error
```

<a id="interface-StoreOptions"></a>

**`StoreOptions`** · `packages/memory-store/ts/repo_map/types.ts:69-73` · interface · ×9 files · ×12 uses

```ts
export interface StoreOptions
```

<a id="interface-Overview"></a>

**`Overview`** · `packages/memory-store/ts/repo_map/types.ts:49-61` · interface · ×8 files · ×12 uses

```ts
export interface Overview
```

<a id="interface-Author"></a>

**`Author`** · `packages/memory-store/ts/repo_map/types.ts:7-10` · interface · ×6 files · ×10 uses

```ts
export interface Author
```

Who wrote a version. Both non-empty, one line.

<a id="interface-StaleReason"></a>

**`StaleReason`** · `packages/memory-store/ts/repo_map/types.ts:16-18` · type · ×4 files · ×8 uses

```ts
export type StaleReason
```

Why an overview is stale; `path` is repository-relative.

<a id="interface-OverviewParts"></a>

**`OverviewParts`** · `packages/memory-store/ts/repo_map/types.ts:28-36` · interface · ×2 files · ×7 uses

```ts
export interface OverviewParts
```

<a id="interface-OverviewPartsWrite"></a>

**`OverviewPartsWrite`** · `packages/memory-store/ts/repo_map/types.ts:39-47` · interface · ×2 files · ×2 uses

```ts
export interface OverviewPartsWrite
```

The parts of an overview to write; stored trimmed, a row's paths sorted and each once.

<a id="interface-PageFile"></a>

**`PageFile`** · `packages/memory-store/ts/repo_map/types.ts:63-67` · interface · ×2 files · ×2 uses

```ts
export interface PageFile
```

<a id="interface-WriteResult"></a>

**`WriteResult`** · `packages/memory-store/ts/repo_map/types.ts:90-94` · type · ×2 files · ×3 uses

```ts
export type WriteResult
```

<a id="interface-ChangeRow"></a>

**`ChangeRow`** · `packages/memory-store/ts/repo_map/types.ts:21-26` · interface · ×1 files · ×3 uses

```ts
export interface ChangeRow
```

One row of where-to-change: a kind of change and the paths that own it.

<a id="interface-OverviewConfirm"></a>

**`OverviewConfirm`** · `packages/memory-store/ts/repo_map/types.ts:76-84` · interface · ×1 files · ×3 uses

```ts
export interface OverviewConfirm extends StoreOptions
```

Which version of which overview to confirm, and who does it.

<a id="interface-OverviewVersion"></a>

**`OverviewVersion`** · `packages/memory-store/ts/repo_map/types.ts:13` · type · ×1 files · ×2 uses

```ts
export type OverviewVersion
```

Opaque version id of an overview; compare only for equality, never parse.

<a id="interface-OverviewWrite"></a>

**`OverviewWrite`** · `packages/memory-store/ts/repo_map/types.ts:86-88` · interface · ×1 files · ×1 uses

```ts
export interface OverviewWrite extends OverviewConfirm
```
