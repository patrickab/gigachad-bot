# `src/frontend/components/content/markdown`

?

## Parent

- [`src/frontend/components/content/`](../content.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`BlockLayer.tsx`](markdown/BlockLayer.tsx.md)           | Editing of a markdown document block by block: the block's source in place, a pencil in the gutter on hover. |
| [`Outline.tsx`](markdown/Outline.tsx.md)                 | Outline of a long markdown text: one tick per heading beside it, the titles on hover or focus, each a `#slug` link… |
| [`SortableTable.tsx`](markdown/SortableTable.tsx.md)     | Read-only table whose headers sort the shown rows: ascending, descending, as written. The markdown itself never changes. |
| [`TableCellEditor.tsx`](markdown/TableCellEditor.tsx.md) | Editing of the pipe tables a markdown root renders: the clicked cell's source in a textarea laid over it. |
| [`anchors.ts`](markdown/anchors.ts.md)                   | Markdown anchors: `[Title](#title)` jumps to the heading with that GitHub slug, or to an explicit `&lt;a id="title">`.… |
| [`boxGlyphs.ts`](markdown/boxGlyphs.ts.md)               | Box characters models type for tasks (☐ ☑ ⬜ ✅) shown as the checkboxes `- [ ]` gives. |
| [`components.tsx`](markdown/components.tsx.md)           | ? |
| [`literalTags.ts`](markdown/literalTags.ts.md)           | Raw HTML tags the markdown renderer shows as text: tags its sanitizer would drop, and allowed tags left unpaired. |
| [`markdownTables.ts`](markdown/markdownTables.ts.md)     | Pipe tables of a markdown source, and edits of one cell, row or column written back into that source. |
| [`math.ts`](markdown/math.ts.md)                         | Pandoc-style dollar math for the markdown renderer: which `$` open math, `\( \)` delimiters, math inside raw HTML. |
| [`sourceBlocks.ts`](markdown/sourceBlocks.ts.md)         | Top-level blocks and task items of a markdown source, as a markdown root renders them, and edits of one of them. |

## Imports from

- [`src/frontend/packages/chat-ui/src/`](../../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/components/content/`](../content.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BlockLayer`](markdown/BlockLayer.tsx.md#interface-BlockLayer) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/BlockLayer.tsx:44-118` |
| [`EDITABLE_TABLE_COMPONENTS`](markdown/components.tsx.md#interface-EDITABLE_TABLE_COMPONENTS) | constant | ×1 | ×1 | Table elements of an editable document: focusable cells and the strips that add a row or a column (TableCellEditor.tsx… | `src/frontend/components/content/markdown/components.tsx:26-39` |
| [`Outline`](markdown/Outline.tsx.md#interface-Outline) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/Outline.tsx:28-55` |
| [`TASK_CHECKBOX`](markdown/boxGlyphs.ts.md#interface-TASK_CHECKBOX) | constant | ×1 | ×1 | Selects task checkboxes, which have a `[ ]` in the source. | `src/frontend/components/content/markdown/boxGlyphs.ts:20` |
| [`anchorTarget`](markdown/anchors.ts.md#interface-anchorTarget) | function | ×1 | ×1 | What `href` (`#slug`) names inside `root`. | `src/frontend/components/content/markdown/anchors.ts:32-40` |
| [`escapeCurrencyDollars`](markdown/math.ts.md#interface-escapeCurrencyDollars) | function | ×1 | ×1 | Pandoc's rule for single-dollar math: an opening `$` is followed by a non-space, a closing `$` is preceded by a… | `src/frontend/components/content/markdown/math.ts:57-69` |
| [`jumpTo`](markdown/anchors.ts.md#interface-jumpTo) | function | ×1 | ×1 | Smooth unless the user prefers reduced motion. Opens the toggles the element is folded in. | `src/frontend/components/content/markdown/anchors.ts:14-18` |
| [`normalizeMathDelimiters`](markdown/math.ts.md#interface-normalizeMathDelimiters) | function | ×1 | ×1 | Rewrite `\( \)` and `\[ \]` to `$` and `$$` outside code spans and fences. | `src/frontend/components/content/markdown/math.ts:72-85` |
| [`proseComponents`](markdown/components.tsx.md#interface-proseComponents) | function | ×1 | ×1 | Plain elements instead of Streamdown's Tailwind-styled defaults, so `markdown.css` styles them. Fenced code goes to… | `src/frontend/components/content/markdown/components.tsx:45-83` |
| [`remarkBoxGlyphs`](markdown/boxGlyphs.ts.md#interface-remarkBoxGlyphs) | function | ×1 | ×1 | Remark plugin: box characters become read-only checkboxes. | `src/frontend/components/content/markdown/boxGlyphs.ts:69-71` |
| [`remarkHtmlMath`](markdown/math.ts.md#interface-remarkHtmlMath) | function | ×1 | ×1 | Remark plugin: render `$…$` math inside raw HTML, which remark-math never sees (MinerU's `&lt;table>` cells). | `src/frontend/components/content/markdown/math.ts:129-131` |
| [`remarkLiteralTags`](markdown/literalTags.ts.md#interface-remarkLiteralTags) | function | ×1 | ×1 | Remark plugin: raw HTML tags outside `allowedTags`, and unpaired allowed ones, render as literal text. | `src/frontend/components/content/markdown/literalTags.ts:82-92` |
| [`sourceTables`](markdown/markdownTables.ts.md#interface-sourceTables) | function | ×1 | ×1 | The pipe tables of `source` in document order. Empty when it also holds raw HTML tables: rendered tables could then not… | `src/frontend/components/content/markdown/markdownTables.ts:42-65` |
| [`useTableEditing`](markdown/TableCellEditor.tsx.md#interface-useTableEditing) | function | ×1 | ×1 | Table editing of one markdown root: its event handlers, and the open cell editor as `editor`. | `src/frontend/components/content/markdown/TableCellEditor.tsx:44-167` |
| [`withTask`](markdown/sourceBlocks.ts.md#interface-withTask) | function | ×1 | ×1 | `source` with task `index` checked or unchecked, or null when it does not hold the `count` tasks shown. | `src/frontend/components/content/markdown/sourceBlocks.ts:69-74` |

**`BlockLayer`** · `src/frontend/components/content/markdown/BlockLayer.tsx:44-118` · function · ×1 files · ×1 uses

```tsx
export function BlockLayer({ root, readSource, writeSource, onEditingChange }: {
  root: RefObject<HTMLDivElement | null>
  readSource: () => string
  writeSource: (next: string) => void
  onEditingChange?: (cancel: (() => void) | null) => void
})
```

**`EDITABLE_TABLE_COMPONENTS`** · `src/frontend/components/content/markdown/components.tsx:26-39` · constant · ×1 files · ×1 uses

```tsx
export const EDITABLE_TABLE_COMPONENTS: Components
```

Table elements of an editable document: focusable cells and the strips that add a row or a column (TableCellEditor.tsx handles both).

**`Outline`** · `src/frontend/components/content/markdown/Outline.tsx:28-55` · function · ×1 files · ×1 uses

```tsx
export function Outline({ root }: { root: RefObject<HTMLDivElement | null> })
```

**`TASK_CHECKBOX`** · `src/frontend/components/content/markdown/boxGlyphs.ts:20` · constant · ×1 files · ×1 uses

```ts
export const TASK_CHECKBOX
```

Selects task checkboxes, which have a `[ ]` in the source.

**`anchorTarget`** · `src/frontend/components/content/markdown/anchors.ts:32-40` · function · ×1 files · ×1 uses

```ts
export function anchorTarget(root: Element, href: string): Element | null
```

What `href` (`#slug`) names inside `root`.

**`escapeCurrencyDollars`** · `src/frontend/components/content/markdown/math.ts:57-69` · function · ×1 files · ×1 uses

```ts
export function escapeCurrencyDollars(input: string): string
```

Pandoc's rule for single-dollar math: an opening `$` is followed by a non-space, a closing `$` is
preceded by a non-space and, stricter than pandoc, not followed by a letter, digit or `_`.
Every other `$` becomes `\$`, so "costs $5 and $10" stays text.
Code spans, fences and already escaped `\$` are untouched. Run before `normalizeMathDelimiters`.

**`jumpTo`** · `src/frontend/components/content/markdown/anchors.ts:14-18` · function · ×1 files · ×1 uses

```ts
export function jumpTo(element: Element)
```

Smooth unless the user prefers reduced motion. Opens the toggles the element is folded in.

**`normalizeMathDelimiters`** · `src/frontend/components/content/markdown/math.ts:72-85` · function · ×1 files · ×1 uses

```ts
export function normalizeMathDelimiters(input: string): string
```

Rewrite `\( \)` and `\[ \]` to `$` and `$$` outside code spans and fences.

**`proseComponents`** · `src/frontend/components/content/markdown/components.tsx:45-83` · function · ×1 files · ×1 uses

```tsx
export function proseComponents(renderers: CodeRenderers): Components
```

Plain elements instead of Streamdown's Tailwind-styled defaults, so `markdown.css` styles them.
Fenced code goes to `renderers`, links and images are LaTeXMarkdown.tsx's own.

**`remarkBoxGlyphs`** · `src/frontend/components/content/markdown/boxGlyphs.ts:69-71` · function · ×1 files · ×1 uses

```ts
export function remarkBoxGlyphs()
```

Remark plugin: box characters become read-only checkboxes.

**`remarkHtmlMath`** · `src/frontend/components/content/markdown/math.ts:129-131` · function · ×1 files · ×1 uses

```ts
export function remarkHtmlMath()
```

Remark plugin: render `$…$` math inside raw HTML, which remark-math never sees (MinerU's `<table>` cells).

- KaTeX picks the `language-math` code up after the sanitizer, which keeps `language-*` classes

**`remarkLiteralTags`** · `src/frontend/components/content/markdown/literalTags.ts:82-92` · function · ×1 files · ×1 uses

```ts
export function remarkLiteralTags(allowedTags: string[])
```

Remark plugin: raw HTML tags outside `allowedTags`, and unpaired allowed ones, render as literal text.

**`sourceTables`** · `src/frontend/components/content/markdown/markdownTables.ts:42-65` · function · ×1 files · ×1 uses

```ts
export function sourceTables(source: string): SourceTable[]
```

The pipe tables of `source` in document order. Empty when it also holds raw HTML tables: rendered tables could then not be told apart.

**`useTableEditing`** · `src/frontend/components/content/markdown/TableCellEditor.tsx:44-167` · function · ×1 files · ×1 uses

```tsx
export function useTableEditing({ root, readSource, writeSource, onEditingChange }: {
  root: RefObject<HTMLDivElement | null>
  /** The latest source, an edit written just before included. */
  readSource: () => string
  /** Unset -> tables are read-only. */
  writeSource?: (next: string) => void
  onEditingChange?: (cancel: (() => void) | null) => void
})
```

Table editing of one markdown root: its event handlers, and the open cell editor as `editor`.

**`withTask`** · `src/frontend/components/content/markdown/sourceBlocks.ts:69-74` · function · ×1 files · ×1 uses

```ts
export function withTask(source: string, index: number, count: number, checked: boolean): string | null
```

`source` with task `index` checked or unchecked, or null when it does not hold the `count` tasks shown.
