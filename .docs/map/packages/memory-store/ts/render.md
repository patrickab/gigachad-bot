# `packages/memory-store/ts/render`

Shared helpers for generated documentation: print a tree of paths as text and keep a folder of pages in sync.

The tree helper gives the repository map's text trees and the user memory's topic lists one line format. The sync brings a folder in line with a complete set of generated pages, as the repository map's `.docs` pages need: changed pages are written, leftovers removed and unchanged ones left untouched. Unless the caller names the paths it owns, any other file in the folder counts as a leftover and is deleted. The two helpers work independently of each other. A sync that fails halfway is repaired by running it again, except when a page and a folder claim the same path.

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                           | Description |
| ------------------------------ | --- |
| [`sync.ts`](render/sync.ts.md) | Makes a folder hold exactly a given set of generated pages, writing changed ones and removing leftovers. |
| [`tree.ts`](render/tree.ts.md) | Renders a tree of paths as nested bullets with a one-line description each. |

## Imports from

- [`packages/memory-store/ts/`](../ts.md)

## Imported by

- [`packages/memory-store/ts/`](../ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TreeNode`](render/tree.ts.md#interface-TreeNode) | interface | ×3 | ×3 |  | `packages/memory-store/ts/render/tree.ts:7-13` |
| [`renderTree`](render/tree.ts.md#interface-renderTree) | function | ×3 | ×2 |  | `packages/memory-store/ts/render/tree.ts:81-89` |
| [`SyncResult`](render/sync.ts.md#interface-SyncResult) | interface | ×2 | ×1 |  | `packages/memory-store/ts/render/sync.ts:9-15` |
| [`syncPages`](render/sync.ts.md#interface-syncPages) | function | ×2 | ×1 | `pages` maps a path relative to the absolute `dir` (POSIX) to the file's whole text. An invalid path is refused before… | `packages/memory-store/ts/render/sync.ts:34-50` |
| [`SyncOptions`](render/sync.ts.md#interface-SyncOptions) | interface | ×1 | ×0 |  | `packages/memory-store/ts/render/sync.ts:17-20` |
| [`TreeRenderOptions`](render/tree.ts.md#interface-TreeRenderOptions) | interface | ×1 | ×0 |  | `packages/memory-store/ts/render/tree.ts:15-20` |

**`TreeNode`** · `packages/memory-store/ts/render/tree.ts:7-13` · interface · ×3 files · ×3 uses

```ts
export interface TreeNode
```

**`renderTree`** · `packages/memory-store/ts/render/tree.ts:81-89` · function · ×3 files · ×2 uses

```ts
export function renderTree(nodes: readonly TreeNode[], options: TreeRenderOptions = {}): string
```

**`SyncResult`** · `packages/memory-store/ts/render/sync.ts:9-15` · interface · ×2 files · ×1 uses

```ts
export interface SyncResult
```

**`syncPages`** · `packages/memory-store/ts/render/sync.ts:34-50` · function · ×2 files · ×1 uses

```ts
export async function syncPages(dir: string, pages: ReadonlyMap<string, string>, options: SyncOptions = {}): Promise<SyncResult>
```

`pages` maps a path relative to the absolute `dir` (POSIX) to the file's whole text. An invalid path is refused
before anything changes; after another failure a rerun completes the sync.

**`SyncOptions`** · `packages/memory-store/ts/render/sync.ts:17-20` · interface · ×1 files · ×0 uses

```ts
export interface SyncOptions
```

**`TreeRenderOptions`** · `packages/memory-store/ts/render/tree.ts:15-20` · interface · ×1 files · ×0 uses

```ts
export interface TreeRenderOptions
```
