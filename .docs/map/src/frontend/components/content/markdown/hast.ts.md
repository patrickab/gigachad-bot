# `src/frontend/components/content/markdown/hast.ts`

The rendered markdown tree (hast) as the app's own steps read it: the fields they use, and the text of a node.

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imported by

- [`src/frontend/components/content/markdown/SortableTable.tsx`](SortableTable.tsx.md)
- [`src/frontend/components/content/markdown/addresses.ts`](addresses.ts.md)
- [`src/frontend/components/content/markdown/formulas.tsx`](formulas.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HastNode`](#interface-HastNode) | interface | ×3 | ×13 |  | `src/frontend/components/content/markdown/hast.ts:4-10` |
| [`textOf`](#interface-textOf) | function | ×2 | ×2 |  | `src/frontend/components/content/markdown/hast.ts:12-16` |

<a id="interface-HastNode"></a>

**`HastNode`** · `src/frontend/components/content/markdown/hast.ts:4-10` · interface · ×3 files · ×13 uses

```ts
export interface HastNode
```

<a id="interface-textOf"></a>

**`textOf`** · `src/frontend/components/content/markdown/hast.ts:12-16` · function · ×2 files · ×2 uses

```ts
export function textOf(node: HastNode | undefined): string
```
