# `packages/memory-store/ts/render/tree.ts`

Renders a tree of paths as nested bullets with a one-line description each.

The repository map's module map text and index are printed through it, so that these trees have the same form; the tree on the rendered `module-map.md` page is drawn by the map's own page renderer. Callers put markers and counts into the texts themselves.

Consumes:
- Nodes with unique paths, already in the order to show

Provides:
- One line per node, indented by its depth, optionally narrowed to one subtree with its ancestors

Invariants:
- The order of the nodes is kept; nothing is sorted and a missing parent gets no line
- Narrowing only hides lines and never changes an indent
- The output format must stay byte for byte, because the repository map renders through it

Facts:
- Labels and descriptions with a line break are refused, as are empty path segments and repeated paths; a node with the empty path is the tree's root, needs a label and indents all others below it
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
| [`TreeNode`](#interface-TreeNode) | interface | ×3 | ×3 |  | `packages/memory-store/ts/render/tree.ts:7-13` |
| [`renderTree`](#interface-renderTree) | function | ×3 | ×2 |  | `packages/memory-store/ts/render/tree.ts:75-83` |
| [`TreeRenderOptions`](#interface-TreeRenderOptions) | interface | ×1 | ×0 |  | `packages/memory-store/ts/render/tree.ts:15-18` |

<a id="interface-TreeNode"></a>

**`TreeNode`** · `packages/memory-store/ts/render/tree.ts:7-13` · interface · ×3 files · ×3 uses

```ts
export interface TreeNode
```

<a id="interface-renderTree"></a>

**`renderTree`** · `packages/memory-store/ts/render/tree.ts:75-83` · function · ×3 files · ×2 uses

```ts
export function renderTree(nodes: readonly TreeNode[], { under }: TreeRenderOptions = {}): string
```

<a id="interface-TreeRenderOptions"></a>

**`TreeRenderOptions`** · `packages/memory-store/ts/render/tree.ts:15-18` · interface · ×1 files · ×0 uses

```ts
export interface TreeRenderOptions
```
