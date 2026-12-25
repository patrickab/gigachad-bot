# `src/frontend/components/content/markdown`

Styles, rendering rules, copying and in-place editing for markdown shown in the app.

Markdown written by models or read from documents breaks a plain renderer: prices look like formulas, unknown tags vanish, equal headings clash across texts on one page. The markdown component one level up uses these parts to clean the text before and while it is parsed, to draw and style its elements, to copy a selection back as markdown (`selectionToMarkdown.ts`), and to let a reader edit the result where it stands.

Editing changes the markdown source, not the rendered text, and only where the host takes edits. A click on a block or table cell opens its markdown source in a text field over it (`BlockLayer.tsx`, `TableCellEditor.tsx`). Opening an editor matches rendered elements to source text by their order, and saving builds the whole new source (`sourceBlocks.ts`, `markdownTables.ts`), which the editor hands to the host. Where the counts do not match, no edit is offered. If the table row being edited changed in the source meanwhile, or no block of the source still has exactly the edited block's original text, the editor stays open on save so nothing typed is lost.

## Boundaries

- The parsing extensions used to find blocks and tables in the source must match the renderer's, or edits land on the wrong text
- The address step, left out for texts with a document folder or file links, runs after the renderer's sanitizer and before the formula step: both rely on what the sanitizer removed
- The message box's live math (src/frontend/components/ui/composerEditor/liveMath.ts) imports the single-dollar rule from `math.ts`, so a change to it reaches drafts too
- Features render markdown through the component in src/frontend/components/content; chat messages also use the outline and the heading links directly, for an answer that spans several texts, and quoted answer passages use the copy code

## Where to change

- Change which dollar signs count as math or money: `src/frontend/components/content/markdown/math.ts`
- Change how a code block, diagram or table element is drawn: `src/frontend/components/content/markdown/components.tsx`
- Render a new kind of element so that it is styled and still copies as markdown: `src/frontend/components/content/markdown/markdown.css`, `src/frontend/components/content/markdown/selectionToMarkdown.ts`
- Add a table editing action such as a new row or column operation: `src/frontend/components/content/markdown/TableCellEditor.tsx`, `src/frontend/components/content/markdown/markdownTables.ts`
- Fix ticking a task checkbox that changes the wrong item: `src/frontend/components/content/markdown/boxGlyphs.ts`, `src/frontend/components/content/markdown/sourceBlocks.ts`

## Parent

- [`src/frontend/components/content/`](../content.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`BlockLayer.tsx`](markdown/BlockLayer.tsx.md)                 | Lets the user edit a rendered markdown document in place, one paragraph, heading or list at a time. |
| [`Outline.tsx`](markdown/Outline.tsx.md)                       | Shows a table of contents beside a long markdown text, with a link to each heading. |
| [`SortableTable.tsx`](markdown/SortableTable.tsx.md)           | Read-only markdown tables whose rows the reader can sort by clicking a column header. |
| [`TableCellEditor.tsx`](markdown/TableCellEditor.tsx.md)       | Lets the user edit the tables of a rendered markdown document cell by cell and add or remove rows and columns. |
| [`addresses.ts`](markdown/addresses.ts.md)                     | Blocks links and images in rendered markdown whose address is not known to be safe; safe links open in a new tab. |
| [`anchors.ts`](markdown/anchors.ts.md)                         | Resolves `#heading` links inside a markdown text to the heading they name and scrolls to it. |
| [`boxGlyphs.ts`](markdown/boxGlyphs.ts.md)                     | Shows box characters such as ☐ and ☑ in model-written markdown as real checkboxes. |
| [`components.tsx`](markdown/components.tsx.md)                 | Maps markdown elements to the HTML and components that draw them, including which code blocks become diagrams. |
| [`formulas.tsx`](markdown/formulas.tsx.md)                     | Draws math formulas in rendered markdown with KaTeX and reuses each drawing when the text is parsed again. |
| [`hast.ts`](markdown/hast.ts.md)                               | Describes the parsed markdown tree for the app's own rendering steps, and reads the plain text of a part of it. |
| [`literalTags.ts`](markdown/literalTags.ts.md)                 | Makes unknown or unclosed HTML tags in markdown show as text instead of vanishing or breaking the formatting. |
| [`markdown.css`](markdown/markdown.css.md)                     | Prose presentation of the app's markdown component (`LaTeXMarkdown.tsx`). |
| [`markdownTables.ts`](markdown/markdownTables.ts.md)           | Finds the tables in a markdown source and writes edits of a cell, row or column back into it. |
| [`math.ts`](markdown/math.ts.md)                               | Decides which dollar signs in markdown are math and which are money or shell variables. |
| [`modules.d.ts`](markdown/modules.d.ts.md)                     | Types for the untyped Turndown plugin of `selectionToMarkdown.ts`. |
| [`selectionToMarkdown.ts`](markdown/selectionToMarkdown.ts.md) | Copy as markdown: turns a selection in rendered markdown back into its source, for LaTeXMarkdown.tsx and quoted… |
| [`sourceBlocks.ts`](markdown/sourceBlocks.ts.md)               | Finds the blocks and task items of a markdown source and writes an edited block or ticked checkbox back. |

## Imports from

- [`src/frontend/components/ui/composerEditor/`](../ui/composerEditor.md)
- [`src/frontend/packages/chat-ui/src/`](../../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/components/content/`](../content.md)
- [`src/frontend/components/content/passages/`](passages.md)
- [`src/frontend/components/ui/composerEditor/`](../ui/composerEditor.md)
- [`src/frontend/features/chat/messages/`](../../features/chat/messages.md)
- [`src/frontend/features/conversation/`](../../features/conversation.md)
- [`src/frontend/features/workbench/`](../../features/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`selectionToMarkdown`](markdown/selectionToMarkdown.ts.md#interface-selectionToMarkdown) | function | ×3 | ×3 | Markdown for the current selection inside `root`, or null when nothing is selected. | `src/frontend/components/content/markdown/selectionToMarkdown.ts:139-148` |
| [`Outline`](markdown/Outline.tsx.md#interface-Outline) | function | ×2 | ×2 |  | `src/frontend/components/content/markdown/Outline.tsx:30-57` |
| [`followAnchorLink`](markdown/anchors.ts.md#interface-followAnchorLink) | function | ×2 | ×2 | Click handler of a root: jumps to what the clicked link names inside it. False leaves the click to others, such as the… | `src/frontend/components/content/markdown/anchors.ts:55-63` |
| [`BlockLayer`](markdown/BlockLayer.tsx.md#interface-BlockLayer) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/BlockLayer.tsx:100-184` |
| [`EDITABLE_TABLE_COMPONENTS`](markdown/components.tsx.md#interface-EDITABLE_TABLE_COMPONENTS) | constant | ×1 | ×1 | Table elements of an editable document: focusable cells and the strips that add a row or a column (TableCellEditor.tsx… | `src/frontend/components/content/markdown/components.tsx:31-44` |
| [`FORMULA_COMPONENTS`](markdown/formulas.tsx.md#interface-FORMULA_COMPONENTS) | constant | ×1 | ×1 |  | `src/frontend/components/content/markdown/formulas.tsx:78` |
| [`TASK_CHECKBOX`](markdown/boxGlyphs.ts.md#interface-TASK_CHECKBOX) | constant | ×1 | ×1 | Selects task checkboxes, which have a `[ ]` in the source. | `src/frontend/components/content/markdown/boxGlyphs.ts:20` |
| [`blocksShownBy`](markdown/sourceBlocks.ts.md#interface-blocksShownBy) | function | ×1 | ×1 | The blocks of `source`, or null when they are not one to one what `elements` show. | `src/frontend/components/content/markdown/sourceBlocks.ts:50-55` |
| [`copyAcrossTexts`](markdown/selectionToMarkdown.ts.md#interface-copyAcrossTexts) | function | ×1 | ×1 | Document-level `copy` handler for a selection no single text contains: across messages, or begun beside one. Leaves… | `src/frontend/components/content/markdown/selectionToMarkdown.ts:154-165` |
| [`escapeCurrencyDollars`](markdown/math.ts.md#interface-escapeCurrencyDollars) | function | ×1 | ×1 | Pandoc's rule for single-dollar math: an opening `$` is followed by a non-space, a closing `$` is preceded by a… | `src/frontend/components/content/markdown/math.ts:103-114` |
| [`normalizeMathDelimiters`](markdown/math.ts.md#interface-normalizeMathDelimiters) | function | ×1 | ×1 | Rewrite `\( \)` and `\[ \]` to `$` and `$$` outside code. | `src/frontend/components/content/markdown/math.ts:117-120` |
| [`proseComponents`](markdown/components.tsx.md#interface-proseComponents) | function | ×1 | ×1 | Plain elements instead of Streamdown's Tailwind-styled defaults, so `markdown.css` styles them. Fenced code goes to… | `src/frontend/components/content/markdown/components.tsx:50-94` |
| [`rehypeFormulas`](markdown/formulas.tsx.md#interface-rehypeFormulas) | function | ×1 | ×1 | Rehype plugin: marks every formula for `FORMULA_COMPONENTS` to draw. | `src/frontend/components/content/markdown/formulas.tsx:41-43` |
| [`rehypeSafeAddresses`](markdown/addresses.ts.md#interface-rehypeSafeAddresses) | function | ×1 | ×1 | Rehype plugin: opens safe links in a new tab and shows links and images with any other address as blocked. | `src/frontend/components/content/markdown/addresses.ts:74-76` |
| [`remarkBoxGlyphs`](markdown/boxGlyphs.ts.md#interface-remarkBoxGlyphs) | function | ×1 | ×1 | Remark plugin: box characters become read-only checkboxes. | `src/frontend/components/content/markdown/boxGlyphs.ts:69-71` |
| [`remarkHtmlMath`](markdown/math.ts.md#interface-remarkHtmlMath) | function | ×1 | ×1 | Remark plugin: render `$…$` math inside raw HTML, which remark-math never sees (MinerU's `&lt;table>` cells). | `src/frontend/components/content/markdown/math.ts:163-165` |
| [`remarkLiteralTags`](markdown/literalTags.ts.md#interface-remarkLiteralTags) | function | ×1 | ×1 | Remark plugin: raw HTML tags outside `allowedTags`, and unpaired allowed ones, render as literal text. | `src/frontend/components/content/markdown/literalTags.ts:82-92` |
| [`singleDollarEnd`](markdown/math.ts.md#interface-singleDollarEnd) | function | ×1 | ×1 | Index of the closing `$` of the math opened at `open`, or -1 when it is a literal dollar. | `src/frontend/components/content/markdown/math.ts:51-60` |
| [`sourceTables`](markdown/markdownTables.ts.md#interface-sourceTables) | function | ×1 | ×1 | The pipe tables of `source` in document order. Empty when it also holds raw HTML tables: rendered tables could then not… | `src/frontend/components/content/markdown/markdownTables.ts:43-66` |
| [`useTableEditing`](markdown/TableCellEditor.tsx.md#interface-useTableEditing) | function | ×1 | ×1 | Table editing of one markdown root: its event handlers, and the open cell editor as `editor`. | `src/frontend/components/content/markdown/TableCellEditor.tsx:44-167` |
| [`withTask`](markdown/sourceBlocks.ts.md#interface-withTask) | function | ×1 | ×1 | `source` with task `index` checked or unchecked, or null when it does not hold the `count` tasks shown. | `src/frontend/components/content/markdown/sourceBlocks.ts:77-82` |

**`selectionToMarkdown`** · `src/frontend/components/content/markdown/selectionToMarkdown.ts:139-148` · function · ×3 files · ×3 uses

```ts
export function selectionToMarkdown(selection: Selection, root: HTMLElement): string | null
```

Markdown for the current selection inside `root`, or null when nothing is selected.

**`Outline`** · `src/frontend/components/content/markdown/Outline.tsx:30-57` · function · ×2 files · ×2 uses

```tsx
export function Outline({ root }: { root: RefObject<HTMLDivElement | null> })
```

**`followAnchorLink`** · `src/frontend/components/content/markdown/anchors.ts:55-63` · function · ×2 files · ×2 uses

```ts
export function followAnchorLink(event: MouseEvent<Element>): boolean
```

Click handler of a root: jumps to what the clicked link names inside it. False leaves the click to others, such as the root around it.

**`BlockLayer`** · `src/frontend/components/content/markdown/BlockLayer.tsx:100-184` · function · ×1 files · ×1 uses

```tsx
export function BlockLayer({ root, readSource, writeSource, savesWhileTyping = false, onEditingChange }: {
  root: RefObject<HTMLDivElement | null>
  readSource: () => string
  writeSource: (next: string) => void
  savesWhileTyping?: boolean
  onEditingChange?: (cancel: (() => void) | null) => void
})
```

**`EDITABLE_TABLE_COMPONENTS`** · `src/frontend/components/content/markdown/components.tsx:31-44` · constant · ×1 files · ×1 uses

```tsx
export const EDITABLE_TABLE_COMPONENTS: Components
```

Table elements of an editable document: focusable cells and the strips that add a row or a column (TableCellEditor.tsx handles both).

**`FORMULA_COMPONENTS`** · `src/frontend/components/content/markdown/formulas.tsx:78` · constant · ×1 files · ×1 uses

```tsx
export const FORMULA_COMPONENTS: Components
```

**`TASK_CHECKBOX`** · `src/frontend/components/content/markdown/boxGlyphs.ts:20` · constant · ×1 files · ×1 uses

```ts
export const TASK_CHECKBOX
```

Selects task checkboxes, which have a `[ ]` in the source.

**`blocksShownBy`** · `src/frontend/components/content/markdown/sourceBlocks.ts:50-55` · function · ×1 files · ×1 uses

```ts
export function blocksShownBy(elements: readonly Element[], source: string): SourceBlock[] | null
```

The blocks of `source`, or null when they are not one to one what `elements` show.

**`copyAcrossTexts`** · `src/frontend/components/content/markdown/selectionToMarkdown.ts:154-165` · function · ×1 files · ×1 uses

```ts
export function copyAcrossTexts(event: ClipboardEvent): void
```

Document-level `copy` handler for a selection no single text contains: across messages, or begun beside one.
Leaves editors and selections without rendered markdown to the browser.

**`escapeCurrencyDollars`** · `src/frontend/components/content/markdown/math.ts:103-114` · function · ×1 files · ×1 uses

```ts
export function escapeCurrencyDollars(input: string): string
```

Pandoc's rule for single-dollar math: an opening `$` is followed by a non-space, a closing `$` is
preceded by a non-space and, stricter than pandoc, not followed by a letter, digit or `_`.
Every other `$` becomes `\$`, so "costs $5 and $10" stays text.
Code spans, fences and already escaped `\$` are untouched. Run before `normalizeMathDelimiters`.

**`normalizeMathDelimiters`** · `src/frontend/components/content/markdown/math.ts:117-120` · function · ×1 files · ×1 uses

```ts
export function normalizeMathDelimiters(input: string): string
```

Rewrite `\( \)` and `\[ \]` to `$` and `$$` outside code.

**`proseComponents`** · `src/frontend/components/content/markdown/components.tsx:50-94` · function · ×1 files · ×1 uses

```tsx
export function proseComponents(renderers: CodeRenderers): Components
```

Plain elements instead of Streamdown's Tailwind-styled defaults, so `markdown.css` styles them.
Fenced code goes to `renderers`, links and images are LaTeXMarkdown.tsx's own.

**`rehypeFormulas`** · `src/frontend/components/content/markdown/formulas.tsx:41-43` · function · ×1 files · ×1 uses

```tsx
export function rehypeFormulas()
```

Rehype plugin: marks every formula for `FORMULA_COMPONENTS` to draw.

**`rehypeSafeAddresses`** · `src/frontend/components/content/markdown/addresses.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function rehypeSafeAddresses()
```

Rehype plugin: opens safe links in a new tab and shows links and images with any other address as blocked.

**`remarkBoxGlyphs`** · `src/frontend/components/content/markdown/boxGlyphs.ts:69-71` · function · ×1 files · ×1 uses

```ts
export function remarkBoxGlyphs()
```

Remark plugin: box characters become read-only checkboxes.

**`remarkHtmlMath`** · `src/frontend/components/content/markdown/math.ts:163-165` · function · ×1 files · ×1 uses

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

**`singleDollarEnd`** · `src/frontend/components/content/markdown/math.ts:51-60` · function · ×1 files · ×1 uses

```ts
export function singleDollarEnd(text: string, open: number): number
```

Index of the closing `$` of the math opened at `open`, or -1 when it is a literal dollar.

**`sourceTables`** · `src/frontend/components/content/markdown/markdownTables.ts:43-66` · function · ×1 files · ×1 uses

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

**`withTask`** · `src/frontend/components/content/markdown/sourceBlocks.ts:77-82` · function · ×1 files · ×1 uses

```ts
export function withTask(source: string, index: number, count: number, checked: boolean): string | null
```

`source` with task `index` checked or unchecked, or null when it does not hold the `count` tasks shown.
