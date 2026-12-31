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

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](file-tree/FileTree.tsx.md)
- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](../../features/factory/panel/FactoryDocs.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../../features/factory/panel/PlanTree.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](../../features/pi/repo-map/RepoMapSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TreeChevron`](#interface-TreeChevron) | function | ×4 | ×5 | A chevron that turns while its row is open. | `src/frontend/components/ui/TreeGuides.tsx:64-66` |
| [`Placement`](#interface-Placement) | interface | ×3 | ×7 | Where a row sits in the tree; `continues` tells per level above whether its guide runs on past the row. | `src/frontend/components/ui/TreeGuides.tsx:28` |
| [`ROOT_PLACEMENT`](#interface-ROOT_PLACEMENT) | constant | ×3 | ×4 |  | `src/frontend/components/ui/TreeGuides.tsx:30` |
| [`TREE_LABEL_TEXT`](#interface-TREE_LABEL_TEXT) | constant | ×3 | ×5 | A row's label text; the caller adds its ink. | `src/frontend/components/ui/TreeGuides.tsx:24` |
| [`TREE_LINE_HEIGHT_PX`](#interface-TREE_LINE_HEIGHT_PX) | constant | ×3 | ×6 | One line of a row. | `src/frontend/components/ui/TreeGuides.tsx:12` |
| [`TREE_ROW`](#interface-TREE_ROW) | constant | ×3 | ×3 | A row's frame. | `src/frontend/components/ui/TreeGuides.tsx:22` |
| [`TreeLead`](#interface-TreeLead) | function | ×3 | ×4 | All a row shows left of its text: guides, its `mark` (a `TreeMark`) and a `chevron`, whose box also covers the mark. | `src/frontend/components/ui/TreeGuides.tsx:86-114` |
| [`TreeMark`](#interface-TreeMark) | function | ×3 | ×8 | A row's mark, e.g. a status glyph, centred in the slot at `depth`; with `label` it is an image of that name. | `src/frontend/components/ui/TreeGuides.tsx:69-83` |
| [`childPlacement`](#interface-childPlacement) | function | ×3 | ×7 |  | `src/frontend/components/ui/TreeGuides.tsx:32-35` |
| [`textStartPx`](#interface-textStartPx) | constant | ×3 | ×8 | Where a row's text starts after `slots` mark-wide slots (its mark, a chevron). | `src/frontend/components/ui/TreeGuides.tsx:38` |
| [`TreeMetaColumn`](#interface-TreeMetaColumn) | interface | ×2 | ×2 | A right-aligned meta column, `chars` characters wide. | `src/frontend/components/ui/TreeGuides.tsx:117` |
| [`TreeMetaHeaders`](#interface-TreeMetaHeaders) | function | ×2 | ×2 | The headers of the meta columns, lined up with the values below. | `src/frontend/components/ui/TreeGuides.tsx:145-147` |
| [`TreeMetaValues`](#interface-TreeMetaValues) | function | ×2 | ×2 | A row's meta values, each in its column. | `src/frontend/components/ui/TreeGuides.tsx:140-142` |
| [`TREE_META_TEXT`](#interface-TREE_META_TEXT) | constant | ×1 | ×1 |  | `src/frontend/components/ui/TreeGuides.tsx:25` |
| [`TREE_STEP_PX`](#interface-TREE_STEP_PX) | constant | ×1 | ×1 | One indentation level of a tree whose rows have no mark of their own. | `src/frontend/components/ui/TreeGuides.tsx:17` |
| [`TreeElbow`](#interface-TreeElbow) | function | ×1 | ×1 | From the parent's guide to a `relative` row one `TREE_STEP_PX` further in; the last child also ends the guide. | `src/frontend/components/ui/TreeGuides.tsx:55-61` |
| [`TreeGuide`](#interface-TreeGuide) | function | ×1 | ×2 | For rows laid out in the flow: a guide down a whole `relative` block, below the mark whose slot starts at `left`. | `src/frontend/components/ui/TreeGuides.tsx:50-52` |
| [`INDENT_PX`](#interface-INDENT_PX) | constant | ×0 | ×0 | One indentation level: also the width of a row's mark slot. | `src/frontend/components/ui/TreeGuides.tsx:10` |
| [`TreeContinuingGuides`](#interface-TreeContinuingGuides) | function | ×0 | ×0 | The guides of the levels above, for a block below a row that has no mark of its own. | `src/frontend/components/ui/TreeGuides.tsx:45-47` |

<a id="interface-TreeChevron"></a>

**`TreeChevron`** · `src/frontend/components/ui/TreeGuides.tsx:64-66` · function · ×4 files · ×5 uses

```tsx
export function TreeChevron({ isOpen }: { isOpen: boolean })
```

A chevron that turns while its row is open.

<a id="interface-Placement"></a>

**`Placement`** · `src/frontend/components/ui/TreeGuides.tsx:28` · interface · ×3 files · ×7 uses

```tsx
export interface Placement
```

Where a row sits in the tree; `continues` tells per level above whether its guide runs on past the row.

<a id="interface-ROOT_PLACEMENT"></a>

**`ROOT_PLACEMENT`** · `src/frontend/components/ui/TreeGuides.tsx:30` · constant · ×3 files · ×4 uses

```tsx
export const ROOT_PLACEMENT: Placement
```

<a id="interface-TREE_LABEL_TEXT"></a>

**`TREE_LABEL_TEXT`** · `src/frontend/components/ui/TreeGuides.tsx:24` · constant · ×3 files · ×5 uses

```tsx
export const TREE_LABEL_TEXT
```

A row's label text; the caller adds its ink.

<a id="interface-TREE_LINE_HEIGHT_PX"></a>

**`TREE_LINE_HEIGHT_PX`** · `src/frontend/components/ui/TreeGuides.tsx:12` · constant · ×3 files · ×6 uses

```tsx
export const TREE_LINE_HEIGHT_PX
```

One line of a row.

<a id="interface-TREE_ROW"></a>

**`TREE_ROW`** · `src/frontend/components/ui/TreeGuides.tsx:22` · constant · ×3 files · ×3 uses

```tsx
export const TREE_ROW
```

A row's frame.

<a id="interface-TreeLead"></a>

**`TreeLead`** · `src/frontend/components/ui/TreeGuides.tsx:86-114` · function · ×3 files · ×4 uses

```tsx
export function TreeLead({ placement, mark, hasChildrenShown = false, chevron, lineHeight = TREE_LINE_HEIGHT_PX }: {
  placement: Placement
  mark?: ReactNode
  hasChildrenShown?: boolean
  chevron?: ReactNode
  lineHeight?: number
})
```

All a row shows left of its text: guides, its `mark` (a `TreeMark`) and a `chevron`, whose box also covers the mark.

<a id="interface-TreeMark"></a>

**`TreeMark`** · `src/frontend/components/ui/TreeGuides.tsx:69-83` · function · ×3 files · ×8 uses

```tsx
export function TreeMark({ depth, lineHeight = TREE_LINE_HEIGHT_PX, label, className, children }: {
  depth: number
  lineHeight?: number
  label?: string
  className?: string
  children: ReactNode
})
```

A row's mark, e.g. a status glyph, centred in the slot at `depth`; with `label` it is an image of that name.

<a id="interface-childPlacement"></a>

**`childPlacement`** · `src/frontend/components/ui/TreeGuides.tsx:32-35` · function · ×3 files · ×7 uses

```tsx
export function childPlacement(parent: Placement, isLast: boolean): Placement
```

<a id="interface-textStartPx"></a>

**`textStartPx`** · `src/frontend/components/ui/TreeGuides.tsx:38` · constant · ×3 files · ×8 uses

```tsx
export const textStartPx
```

Where a row's text starts after `slots` mark-wide slots (its mark, a chevron).

<a id="interface-TreeMetaColumn"></a>

**`TreeMetaColumn`** · `src/frontend/components/ui/TreeGuides.tsx:117` · interface · ×2 files · ×2 uses

```tsx
export interface TreeMetaColumn<Key extends string = string>
```

A right-aligned meta column, `chars` characters wide.

<a id="interface-TreeMetaHeaders"></a>

**`TreeMetaHeaders`** · `src/frontend/components/ui/TreeGuides.tsx:145-147` · function · ×2 files · ×2 uses

```tsx
export function TreeMetaHeaders<Key extends string>(props: TreeMetaProps<Key>)
```

The headers of the meta columns, lined up with the values below.

<a id="interface-TreeMetaValues"></a>

**`TreeMetaValues`** · `src/frontend/components/ui/TreeGuides.tsx:140-142` · function · ×2 files · ×2 uses

```tsx
export function TreeMetaValues<Key extends string>({ texts, ...props }: TreeMetaProps<Key> & { texts: Record<Key, ReactNode> })
```

A row's meta values, each in its column.

<a id="interface-TREE_META_TEXT"></a>

**`TREE_META_TEXT`** · `src/frontend/components/ui/TreeGuides.tsx:25` · constant · ×1 files · ×1 uses

```tsx
export const TREE_META_TEXT
```

<a id="interface-TREE_STEP_PX"></a>

**`TREE_STEP_PX`** · `src/frontend/components/ui/TreeGuides.tsx:17` · constant · ×1 files · ×1 uses

```tsx
export const TREE_STEP_PX
```

One indentation level of a tree whose rows have no mark of their own.

<a id="interface-TreeElbow"></a>

**`TreeElbow`** · `src/frontend/components/ui/TreeGuides.tsx:55-61` · function · ×1 files · ×1 uses

```tsx
export function TreeElbow({ isLast }: { isLast: boolean })
```

From the parent's guide to a `relative` row one `TREE_STEP_PX` further in; the last child also ends the guide.

<a id="interface-TreeGuide"></a>

**`TreeGuide`** · `src/frontend/components/ui/TreeGuides.tsx:50-52` · function · ×1 files · ×2 uses

```tsx
export function TreeGuide({ left }: { left: number })
```

For rows laid out in the flow: a guide down a whole `relative` block, below the mark whose slot starts at `left`.

<a id="interface-INDENT_PX"></a>

**`INDENT_PX`** · `src/frontend/components/ui/TreeGuides.tsx:10` · constant · ×0 files · ×0 uses

```tsx
export const INDENT_PX
```

One indentation level: also the width of a row's mark slot.

<a id="interface-TreeContinuingGuides"></a>

**`TreeContinuingGuides`** · `src/frontend/components/ui/TreeGuides.tsx:45-47` · function · ×0 files · ×0 uses

```tsx
export function TreeContinuingGuides({ continues }: { continues: readonly boolean[] })
```

The guides of the levels above, for a block below a row that has no mark of its own.
