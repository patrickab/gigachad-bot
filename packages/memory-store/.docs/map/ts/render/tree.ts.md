# `ts/render/tree.ts`

Renders a nested-bullet tree of nodes with one-line descriptors (contract tree-render); pure, no I/O.

## Directory

- [`ts/render/`](../render.md)

## Imports

- [`ts/util.ts`](../util.ts.md)

## Imported by

- [`ts/index.ts`](../index.ts.md)
- [`ts/user_memory/lines.ts`](../user_memory/lines.ts.md)
- [`ts/user_memory/pages.ts`](../user_memory/pages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TreeNode`](#interface-TreeNode) | interface | ×3 | ×2 |  | `ts/render/tree.ts:12-19` |
| [`renderTree`](#interface-renderTree) | function | ×3 | ×2 | One line per shown node, in the order of `nodes`; "" when no node is shown. | `ts/render/tree.ts:88-95` |
| [`TreeRenderOptions`](#interface-TreeRenderOptions) | interface | ×1 | ×0 |  | `ts/render/tree.ts:21-26` |

<a id="interface-TreeNode"></a>

**`TreeNode`** · `ts/render/tree.ts:12-19` · interface · ×3 files · ×2 uses

```ts
export interface TreeNode
```

<a id="interface-renderTree"></a>

**`renderTree`** · `ts/render/tree.ts:88-95` · function · ×3 files · ×2 uses

```ts
export function renderTree(nodes: readonly TreeNode[], options: TreeRenderOptions = {}): string
```

One line per shown node, in the order of `nodes`; "" when no node is shown.

<a id="interface-TreeRenderOptions"></a>

**`TreeRenderOptions`** · `ts/render/tree.ts:21-26` · interface · ×1 files · ×0 uses

```ts
export interface TreeRenderOptions
```
