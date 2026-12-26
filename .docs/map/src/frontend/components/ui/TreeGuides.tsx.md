# `src/frontend/components/ui/TreeGuides.tsx`

Drawing parts of the compact tree lists: connecting lines, row marks and aligned value columns.

The factory's plan tree and docs map tree share it, so both show parents and children with the same thin guides and typography. It is separate from the sidebar's file tree.

Consumes:
- Each row's placement, derived from its parent's while walking the tree

Provides:
- Guides that run through multi-line rows and detail blocks to the next sibling
- Value columns that line up across rows and with their header

Invariants:
- A row's frame must be `relative` and as tall as its lines: guides are placed absolutely over it
- Column widths count characters of the small monospace meta text: another font there breaks the alignment

Facts:
- The mark, the elbow and the text offset all derive from one indentation width

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](../../features/factory/panel/FactoryDocs.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../../features/factory/panel/PlanTree.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Placement`](#interface-Placement) | interface | ×2 | ×7 | Where a row sits in the tree: its depth, whether it is its parent's last child, and which guides of the levels above… | `src/frontend/components/ui/TreeGuides.tsx:30` |
| [`ROOT_PLACEMENT`](#interface-ROOT_PLACEMENT) | constant | ×2 | ×3 |  | `src/frontend/components/ui/TreeGuides.tsx:32` |
| [`TREE_LABEL_TEXT`](#interface-TREE_LABEL_TEXT) | constant | ×2 | ×4 | A row's label text; the caller adds its ink. | `src/frontend/components/ui/TreeGuides.tsx:25` |
| [`TREE_LINE_HEIGHT_PX`](#interface-TREE_LINE_HEIGHT_PX) | constant | ×2 | ×5 | One line of a row. | `src/frontend/components/ui/TreeGuides.tsx:16` |
| [`TREE_ROW`](#interface-TREE_ROW) | constant | ×2 | ×2 | A row's frame: `relative` for its guides, a hover tint and a keyboard focus ring. | `src/frontend/components/ui/TreeGuides.tsx:23` |
| [`TreeChevron`](#interface-TreeChevron) | function | ×2 | ×3 | A chevron that turns while its row is open. | `src/frontend/components/ui/TreeGuides.tsx:53-55` |
| [`TreeLead`](#interface-TreeLead) | function | ×2 | ×3 | A row's tree marks, placed over the whole row: the guides of the levels above, the elbow into its mark slot, the guide… | `src/frontend/components/ui/TreeGuides.tsx:79-107` |
| [`TreeMark`](#interface-TreeMark) | function | ×2 | ×6 | A row's mark (a status glyph, a chevron), centred in the slot at `depth`; with `label` it is an image of that name. | `src/frontend/components/ui/TreeGuides.tsx:58-72` |
| [`TreeMeta`](#interface-TreeMeta) | function | ×2 | ×4 | A row's meta values, or the columns' headers when `texts` is omitted, right-aligned in their columns. `cell` names the… | `src/frontend/components/ui/TreeGuides.tsx:121-134` |
| [`TreeMetaColumn`](#interface-TreeMetaColumn) | interface | ×2 | ×2 | A right-aligned meta column: its key, its header and its width in characters of the meta text. | `src/frontend/components/ui/TreeGuides.tsx:110` |
| [`childPlacement`](#interface-childPlacement) | function | ×2 | ×7 |  | `src/frontend/components/ui/TreeGuides.tsx:34-37` |
| [`textStartPx`](#interface-textStartPx) | constant | ×2 | ×7 | Where a row's text starts after `slots` mark-wide slots (its mark, a chevron). | `src/frontend/components/ui/TreeGuides.tsx:40` |
| [`TREE_META_TEXT`](#interface-TREE_META_TEXT) | constant | ×1 | ×1 | The meta columns' text: small, monospace, tabular. | `src/frontend/components/ui/TreeGuides.tsx:27` |
| [`TreeContinuingGuides`](#interface-TreeContinuingGuides) | function | ×1 | ×1 | The guides of the levels above that run on, over the full height of the enclosing `relative` box. | `src/frontend/components/ui/TreeGuides.tsx:48-50` |
| [`INDENT_PX`](#interface-INDENT_PX) | constant | ×0 | ×0 | One indentation level: also the width of a row's mark slot. | `src/frontend/components/ui/TreeGuides.tsx:14` |

<a id="interface-Placement"></a>

**`Placement`** · `src/frontend/components/ui/TreeGuides.tsx:30` · interface · ×2 files · ×7 uses

```tsx
export interface Placement
```

Where a row sits in the tree: its depth, whether it is its parent's last child, and which guides of the levels above run on.

<a id="interface-ROOT_PLACEMENT"></a>

**`ROOT_PLACEMENT`** · `src/frontend/components/ui/TreeGuides.tsx:32` · constant · ×2 files · ×3 uses

```tsx
export const ROOT_PLACEMENT: Placement
```

<a id="interface-TREE_LABEL_TEXT"></a>

**`TREE_LABEL_TEXT`** · `src/frontend/components/ui/TreeGuides.tsx:25` · constant · ×2 files · ×4 uses

```tsx
export const TREE_LABEL_TEXT
```

A row's label text; the caller adds its ink.

<a id="interface-TREE_LINE_HEIGHT_PX"></a>

**`TREE_LINE_HEIGHT_PX`** · `src/frontend/components/ui/TreeGuides.tsx:16` · constant · ×2 files · ×5 uses

```tsx
export const TREE_LINE_HEIGHT_PX
```

One line of a row.

<a id="interface-TREE_ROW"></a>

**`TREE_ROW`** · `src/frontend/components/ui/TreeGuides.tsx:23` · constant · ×2 files · ×2 uses

```tsx
export const TREE_ROW
```

A row's frame: `relative` for its guides, a hover tint and a keyboard focus ring.

<a id="interface-TreeChevron"></a>

**`TreeChevron`** · `src/frontend/components/ui/TreeGuides.tsx:53-55` · function · ×2 files · ×3 uses

```tsx
export function TreeChevron({ isOpen }: { isOpen: boolean })
```

A chevron that turns while its row is open.

<a id="interface-TreeLead"></a>

**`TreeLead`** · `src/frontend/components/ui/TreeGuides.tsx:79-107` · function · ×2 files · ×3 uses

```tsx
export function TreeLead({ placement, mark, hasChildrenShown = false, chevron, lineHeight = TREE_LINE_HEIGHT_PX }: {
  placement: Placement
  mark?: ReactNode
  hasChildrenShown?: boolean
  chevron?: ReactNode
  lineHeight?: number
})
```

A row's tree marks, placed over the whole row: the guides of the levels above, the elbow into its mark slot, the
guide down to its children, its `mark` (a TreeMark), and an optional `chevron` after the mark (its box also covers
the mark, as a toggle's hit area).

<a id="interface-TreeMark"></a>

**`TreeMark`** · `src/frontend/components/ui/TreeGuides.tsx:58-72` · function · ×2 files · ×6 uses

```tsx
export function TreeMark({ depth, lineHeight = TREE_LINE_HEIGHT_PX, label, className, children }: {
  depth: number
  lineHeight?: number
  label?: string
  className?: string
  children: ReactNode
})
```

A row's mark (a status glyph, a chevron), centred in the slot at `depth`; with `label` it is an image of that name.

<a id="interface-TreeMeta"></a>

**`TreeMeta`** · `src/frontend/components/ui/TreeGuides.tsx:121-134` · function · ×2 files · ×4 uses

```tsx
export function TreeMeta<Key extends string>({ columns, texts, cell, style }: {
  columns: readonly TreeMetaColumn<Key>[]
  texts?: Record<Key, ReactNode>
  cell: string
  style?: CSSProperties
})
```

A row's meta values, or the columns' headers when `texts` is omitted, right-aligned in their columns.
`cell` names the box (`data-cell`); `style` places it, e.g. its height or grid cell.

<a id="interface-TreeMetaColumn"></a>

**`TreeMetaColumn`** · `src/frontend/components/ui/TreeGuides.tsx:110` · interface · ×2 files · ×2 uses

```tsx
export interface TreeMetaColumn<Key extends string = string>
```

A right-aligned meta column: its key, its header and its width in characters of the meta text.

<a id="interface-childPlacement"></a>

**`childPlacement`** · `src/frontend/components/ui/TreeGuides.tsx:34-37` · function · ×2 files · ×7 uses

```tsx
export function childPlacement(parent: Placement, isLast: boolean): Placement
```

<a id="interface-textStartPx"></a>

**`textStartPx`** · `src/frontend/components/ui/TreeGuides.tsx:40` · constant · ×2 files · ×7 uses

```tsx
export const textStartPx
```

Where a row's text starts after `slots` mark-wide slots (its mark, a chevron).

<a id="interface-TREE_META_TEXT"></a>

**`TREE_META_TEXT`** · `src/frontend/components/ui/TreeGuides.tsx:27` · constant · ×1 files · ×1 uses

```tsx
export const TREE_META_TEXT
```

The meta columns' text: small, monospace, tabular.

<a id="interface-TreeContinuingGuides"></a>

**`TreeContinuingGuides`** · `src/frontend/components/ui/TreeGuides.tsx:48-50` · function · ×1 files · ×1 uses

```tsx
export function TreeContinuingGuides({ continues }: { continues: readonly boolean[] })
```

The guides of the levels above that run on, over the full height of the enclosing `relative` box.

<a id="interface-INDENT_PX"></a>

**`INDENT_PX`** · `src/frontend/components/ui/TreeGuides.tsx:14` · constant · ×0 files · ×0 uses

```tsx
export const INDENT_PX
```

One indentation level: also the width of a row's mark slot.
