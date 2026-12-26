# `packages/memory-store/ts/render/tree.ts`

Renders a tree of paths as nested bullets with a one-line description each.

The repository map's module map text and index are printed through it, so that these trees have the same form; the tree on the rendered `module-map.md` page is drawn by the map's own page renderer. Callers put markers and counts into the texts themselves.

Consumes:
- Nodes with unique paths, already in the order to show

Provides:
- One line per node, indented by its depth, optionally narrowed to a subtree or a number of levels

Invariants:
- The order of the nodes is kept; nothing is sorted and a missing parent gets no line
- Narrowing only hides lines and never changes an indent
- The output format must stay byte for byte, because the repository map renders through it

Facts:
- Labels and descriptions with a line break are refused, as are empty path segments and repeated paths
- An unknown subtree fails as `not_found`, everything else as `invalid`

## Directory

- [`packages/memory-store/ts/render/`](../render.md)

## Imports

- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Imported by

- [`packages/memory-store/ts/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TreeNode`](#interface-TreeNode) | interface | ×3 | ×3 |  | `packages/memory-store/ts/render/tree.ts:12-19` |
| [`renderTree`](#interface-renderTree) | function | ×3 | ×2 | One line per shown node, in the order of `nodes`; "" when no node is shown. | `packages/memory-store/ts/render/tree.ts:88-95` |
| [`TreeRenderOptions`](#interface-TreeRenderOptions) | interface | ×1 | ×0 |  | `packages/memory-store/ts/render/tree.ts:21-26` |

<a id="interface-TreeNode"></a>

**`TreeNode`** · `packages/memory-store/ts/render/tree.ts:12-19` · interface · ×3 files · ×3 uses

```ts
export interface TreeNode
```

<a id="interface-renderTree"></a>

**`renderTree`** · `packages/memory-store/ts/render/tree.ts:88-95` · function · ×3 files · ×2 uses

```ts
export function renderTree(nodes: readonly TreeNode[], options: TreeRenderOptions = {}): string
```

One line per shown node, in the order of `nodes`; "" when no node is shown.

<a id="interface-TreeRenderOptions"></a>

**`TreeRenderOptions`** · `packages/memory-store/ts/render/tree.ts:21-26` · interface · ×1 files · ×0 uses

```ts
export interface TreeRenderOptions
```
