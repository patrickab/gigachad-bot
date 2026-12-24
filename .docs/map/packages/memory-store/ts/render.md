# `packages/memory-store/ts/render`

Shared helpers for generated documentation: print a tree of paths as text and keep a folder of pages in sync.

The user memory's topic pages and the repository map's pages are both generated files that must follow their source. These helpers give them one tree format and one way of bringing a folder in line: changed pages are written, leftovers removed and unchanged ones left untouched. The two helpers work independently of each other. A sync that fails halfway is repaired by running it again.

## Boundaries

- The tree's output format must stay byte for byte, because the repository map renders through it
- A sync without a list of owned paths treats every file in the target folder as its own and deletes those that are no page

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
| [`TreeNode`](render/tree.ts.md#interface-TreeNode) | interface | ×5 | ×5 |  | `packages/memory-store/ts/render/tree.ts:12-19` |
| [`renderTree`](render/tree.ts.md#interface-renderTree) | function | ×5 | ×4 | One line per shown node, in the order of `nodes`; "" when no node is shown. | `packages/memory-store/ts/render/tree.ts:88-95` |
| [`SyncResult`](render/sync.ts.md#interface-SyncResult) | interface | ×4 | ×2 |  | `packages/memory-store/ts/render/sync.ts:15-22` |
| [`syncPages`](render/sync.ts.md#interface-syncPages) | function | ×3 | ×2 | `pages`: path relative to `dir` (POSIX) -> the file's whole UTF-8 text. `dir` absolute. | `packages/memory-store/ts/render/sync.ts:38-54` |
| [`SyncOptions`](render/sync.ts.md#interface-SyncOptions) | interface | ×1 | ×0 |  | `packages/memory-store/ts/render/sync.ts:24-27` |
| [`TreeRenderOptions`](render/tree.ts.md#interface-TreeRenderOptions) | interface | ×1 | ×0 |  | `packages/memory-store/ts/render/tree.ts:21-26` |

**`TreeNode`** · `packages/memory-store/ts/render/tree.ts:12-19` · interface · ×5 files · ×5 uses

```ts
export interface TreeNode
```

**`renderTree`** · `packages/memory-store/ts/render/tree.ts:88-95` · function · ×5 files · ×4 uses

```ts
export function renderTree(nodes: readonly TreeNode[], options: TreeRenderOptions = {}): string
```

One line per shown node, in the order of `nodes`; "" when no node is shown.

**`SyncResult`** · `packages/memory-store/ts/render/sync.ts:15-22` · interface · ×4 files · ×2 uses

```ts
export interface SyncResult
```

**`syncPages`** · `packages/memory-store/ts/render/sync.ts:38-54` · function · ×3 files · ×2 uses

```ts
export async function syncPages(dir: string, pages: ReadonlyMap<string, string>, options: SyncOptions = {}): Promise<SyncResult>
```

`pages`: path relative to `dir` (POSIX) -> the file's whole UTF-8 text. `dir` absolute.

**`SyncOptions`** · `packages/memory-store/ts/render/sync.ts:24-27` · interface · ×1 files · ×0 uses

```ts
export interface SyncOptions
```

**`TreeRenderOptions`** · `packages/memory-store/ts/render/tree.ts:21-26` · interface · ×1 files · ×0 uses

```ts
export interface TreeRenderOptions
```
