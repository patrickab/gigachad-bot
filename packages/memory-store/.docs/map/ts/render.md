# `ts/render`

?

## Parent

- [`ts/`](../ts.md)

## Contents

| Name                           | Description |
| ------------------------------ | --- |
| [`sync.ts`](render/sync.ts.md) | Make a folder hold exactly a set of rendered pages (contract markdown-sync): the one page sync of the user_memory… |
| [`tree.ts`](render/tree.ts.md) | Renders a nested-bullet tree of nodes with one-line descriptors (contract tree-render); pure, no I/O. |

## Imports from

- [`ts/`](../ts.md)

## Imported by

- [`ts/`](../ts.md)
- [`ts/user_memory/`](user_memory.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SyncResult`](render/sync.ts.md#interface-SyncResult) | interface | ×3 | ×1 |  | `ts/render/sync.ts:15-22` |
| [`TreeNode`](render/tree.ts.md#interface-TreeNode) | interface | ×3 | ×2 |  | `ts/render/tree.ts:12-19` |
| [`renderTree`](render/tree.ts.md#interface-renderTree) | function | ×3 | ×2 | One line per shown node, in the order of `nodes`; "" when no node is shown. | `ts/render/tree.ts:88-95` |
| [`syncPages`](render/sync.ts.md#interface-syncPages) | function | ×2 | ×1 | `pages`: path relative to `dir` (POSIX) -> the file's whole UTF-8 text. `dir` absolute. | `ts/render/sync.ts:38-54` |
| [`SyncOptions`](render/sync.ts.md#interface-SyncOptions) | interface | ×1 | ×0 |  | `ts/render/sync.ts:24-27` |
| [`TreeRenderOptions`](render/tree.ts.md#interface-TreeRenderOptions) | interface | ×1 | ×0 |  | `ts/render/tree.ts:21-26` |

**`SyncResult`** · `ts/render/sync.ts:15-22` · interface · ×3 files · ×1 uses

```ts
export interface SyncResult
```

**`TreeNode`** · `ts/render/tree.ts:12-19` · interface · ×3 files · ×2 uses

```ts
export interface TreeNode
```

**`renderTree`** · `ts/render/tree.ts:88-95` · function · ×3 files · ×2 uses

```ts
export function renderTree(nodes: readonly TreeNode[], options: TreeRenderOptions = {}): string
```

One line per shown node, in the order of `nodes`; "" when no node is shown.

**`syncPages`** · `ts/render/sync.ts:38-54` · function · ×2 files · ×1 uses

```ts
export async function syncPages(dir: string, pages: ReadonlyMap<string, string>, options: SyncOptions = {}): Promise<SyncResult>
```

`pages`: path relative to `dir` (POSIX) -> the file's whole UTF-8 text. `dir` absolute.

**`SyncOptions`** · `ts/render/sync.ts:24-27` · interface · ×1 files · ×0 uses

```ts
export interface SyncOptions
```

**`TreeRenderOptions`** · `ts/render/tree.ts:21-26` · interface · ×1 files · ×0 uses

```ts
export interface TreeRenderOptions
```
