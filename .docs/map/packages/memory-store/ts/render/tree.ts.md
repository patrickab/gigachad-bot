# `packages/memory-store/ts/render/tree.ts`

Renders a nested-bullet tree of nodes with one-line descriptors (contract tree-render); pure, no I/O.

## Directory

- [`packages/memory-store/ts/render/`](../render.md)

## Imports

- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Imported by

- [`packages/memory-store/ts/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/user_memory/lines.ts`](../user_memory/lines.ts.md)
- [`packages/memory-store/ts/user_memory/pages.ts`](../user_memory/pages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TreeNode`](#interface-TreeNode) | interface | ×5 | ×5 |  | `packages/memory-store/ts/render/tree.ts:12-19` |
| [`renderTree`](#interface-renderTree) | function | ×5 | ×4 | One line per shown node, in the order of `nodes`; "" when no node is shown. | `packages/memory-store/ts/render/tree.ts:88-95` |
| [`TreeRenderOptions`](#interface-TreeRenderOptions) | interface | ×1 | ×0 |  | `packages/memory-store/ts/render/tree.ts:21-26` |

<a id="interface-TreeNode"></a>

**`TreeNode`** · `packages/memory-store/ts/render/tree.ts:12-19` · interface · ×5 files · ×5 uses

```ts
export interface TreeNode
```

<a id="interface-renderTree"></a>

**`renderTree`** · `packages/memory-store/ts/render/tree.ts:88-95` · function · ×5 files · ×4 uses

```ts
export function renderTree(nodes: readonly TreeNode[], options: TreeRenderOptions = {}): string
```

One line per shown node, in the order of `nodes`; "" when no node is shown.

<a id="interface-TreeRenderOptions"></a>

**`TreeRenderOptions`** · `packages/memory-store/ts/render/tree.ts:21-26` · interface · ×1 files · ×0 uses

```ts
export interface TreeRenderOptions
```
