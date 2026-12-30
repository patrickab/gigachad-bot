# `src/frontend/components/content/markdown`

Styles, rendering rules, copying and in-place editing for markdown shown in the app.

Markdown written by models or read from documents breaks a plain renderer: prices look like formulas, unknown tags vanish, equal headings clash across texts on one page. The markdown component one level up draws with `MarkdownRenderer.tsx` here, which loads on first use and until then leaves the source as plain text. The renderer uses the other parts to clean the text before and while it is parsed, to draw and style its elements, to copy a selection back as markdown (`selectionToMarkdown.ts`), and to let a reader edit the result where it stands. A click on a display equation copies its LaTeX and says so in place when that fails.

Editing changes the markdown source, not the rendered text, and only where the host takes edits. A click on a block or table cell opens its markdown source in a text field over it (`BlockLayer.tsx`, `TableCellEditor.tsx`). Opening an editor matches rendered elements to source text by their order, and saving builds the whole new source (`sourceBlocks.ts`, `markdownTables.ts`), which the editor hands to the host. Where the counts do not match, no edit is offered. If the table row being edited changed in the source meanwhile, or no block of the source still has exactly the edited block's original text, the editor stays open on save so nothing typed is lost.

## Boundaries

- The parsing extensions used to find blocks and tables in the source must match the renderer's, or edits land on the wrong text
- The address check runs after the renderer's sanitizer and before the formula step, and both rely on what the sanitizer removed; a text with file links skips it, one with a document folder has only its links checked
- The message box's live math (src/frontend/components/ui/composerEditor/liveMath.ts) imports the single-dollar rule from `math.ts` and KaTeX from `katex.ts`, so a change to them reaches drafts too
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
| [`MarkdownRenderer.tsx`](markdown/MarkdownRenderer.tsx.md)     | Draws the app's markdown with math, code, diagrams and copy as markdown, and makes it editable on request. |
| [`Outline.tsx`](markdown/Outline.tsx.md)                       | Shows a table of contents beside a long markdown text, with a link to each heading. |
| [`SortableTable.tsx`](markdown/SortableTable.tsx.md)           | Read-only markdown tables whose rows the reader can sort by clicking a column header. |
| [`TableCellEditor.tsx`](markdown/TableCellEditor.tsx.md)       | Lets the user edit the tables of a rendered markdown document cell by cell and add or remove rows and columns. |
| [`addresses.ts`](markdown/addresses.ts.md)                     | Blocks links and images in rendered markdown whose address is not known to be safe; safe links open in a new tab. |
| [`anchors.ts`](markdown/anchors.ts.md)                         | Resolves `#heading` links inside a markdown text to the heading they name and scrolls to it. |
| [`boxGlyphs.ts`](markdown/boxGlyphs.ts.md)                     | Shows box characters such as ☐ and ☑ in model-written markdown as real checkboxes. |
| [`components.tsx`](markdown/components.tsx.md)                 | Maps markdown elements to the HTML and components that draw them, including which code blocks become diagrams. |
| [`formulas.tsx`](markdown/formulas.tsx.md)                     | Draws math formulas in rendered markdown with KaTeX and reuses each drawing when the text is parsed again. |
| [`hast.ts`](markdown/hast.ts.md)                               | Describes the parsed markdown tree for the app's own rendering steps, and reads the plain text of a part of it. |
| [`insertBlock.ts`](markdown/insertBlock.ts.md)                 | Where a block that is inserted into a Markdown source goes. |
| [`katex.ts`](markdown/katex.ts.md)                             | Loads the KaTeX formula renderer only when the first formula appears. |
| [`literalTags.ts`](markdown/literalTags.ts.md)                 | Makes unknown or unclosed HTML tags in markdown show as text instead of vanishing or breaking the formatting. |
| [`loadRenderer.ts`](markdown/loadRenderer.ts.md)               | Loads the markdown renderer on demand and names the properties it takes. |
| [`markdown.css`](markdown/markdown.css.md)                     | Styles the text of the app's rendered markdown: headings, lists, tables, checkboxes, editing controls and outline. |
| [`markdownTables.ts`](markdown/markdownTables.ts.md)           | Finds the tables in a markdown source and writes edits of a cell, row or column back into it. |
| [`math.ts`](markdown/math.ts.md)                               | Decides which dollar signs in markdown are math and which are money or shell variables. |
| [`modules.d.ts`](markdown/modules.d.ts.md)                     | Type declaration for the Turndown plugin that ships no types. |
| [`selectionToMarkdown.ts`](markdown/selectionToMarkdown.ts.md) | Turns a selection in rendered markdown back into markdown, so copied text keeps formulas, code and tables. |
| [`sourceBlocks.ts`](markdown/sourceBlocks.ts.md)               | Finds the blocks and task items of a markdown source and writes an edited block or ticked checkbox back. |

## Imports from

- [`src/frontend/components/content/`](../content.md)
- [`src/frontend/components/content/passages/`](passages.md)
- [`src/frontend/components/diagram/`](../diagram.md)
- [`src/frontend/components/ui/composerEditor/`](../ui/composerEditor.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/packages/chat-ui/src/`](../../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/components/content/`](../content.md)
- [`src/frontend/components/content/passages/`](passages.md)
- [`src/frontend/components/ui/composerEditor/`](../ui/composerEditor.md)
- [`src/frontend/features/chat/`](../../features/chat.md)
- [`src/frontend/features/chat/messages/`](../../features/chat/messages.md)
- [`src/frontend/features/editor/`](../../features/editor.md)
- [`src/frontend/features/mobile/canvas/`](../../features/mobile/canvas.md)
- [`src/frontend/features/mobile/factory/`](../../features/mobile/factory.md)
- [`src/frontend/features/mobile/files/`](../../features/mobile/files.md)
- [`src/frontend/features/mobile/thread/`](../../features/mobile/thread.md)
- [`src/frontend/features/pi/`](../../features/pi.md)
- [`src/frontend/features/workbench/`](../../features/workbench.md)
- [`src/frontend/features/zettelkasten/`](../../features/zettelkasten.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileLinks`](markdown/loadRenderer.ts.md#interface-FileLinks) | interface | ×10 | ×16 | Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path. | `src/frontend/components/content/markdown/loadRenderer.ts:5-9` |
| [`loadMarkdownRenderer`](markdown/loadRenderer.ts.md#interface-loadMarkdownRenderer) | function | ×4 | ×4 | Load the renderer unless it is there; a load that failed is tried again by the next call. | `src/frontend/components/content/markdown/loadRenderer.ts:50-53` |
| [`blocksShownBy`](markdown/sourceBlocks.ts.md#interface-blocksShownBy) | function | ×2 | ×2 | The blocks of `source`, or null when they are not one to one what `elements` show. | `src/frontend/components/content/markdown/sourceBlocks.ts:54-59` |
| [`selectionToMarkdown`](markdown/selectionToMarkdown.ts.md#interface-selectionToMarkdown) | function | ×2 | ×2 | Markdown for the current selection inside `root`, or null when nothing is selected. | `src/frontend/components/content/markdown/selectionToMarkdown.ts:136-145` |
| [`withBlockBelow`](markdown/insertBlock.ts.md#interface-withBlockBelow) | function | ×2 | ×2 | `source` with `block` below the line of `cursor`, or at the end without one and while it is in the YAML header, which… | `src/frontend/components/content/markdown/insertBlock.ts:6-11` |
| [`MarkdownProps`](markdown/loadRenderer.ts.md#interface-MarkdownProps) | interface | ×1 | ×1 |  | `src/frontend/components/content/markdown/loadRenderer.ts:11-30` |
| [`Outline`](markdown/Outline.tsx.md#interface-Outline) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/Outline.tsx:28-55` |
| [`currentMarkdownRenderer`](markdown/loadRenderer.ts.md#interface-currentMarkdownRenderer) | constant | ×1 | ×2 |  | `src/frontend/components/content/markdown/loadRenderer.ts:60` |
| [`followAnchorLink`](markdown/anchors.ts.md#interface-followAnchorLink) | function | ×1 | ×1 | Click handler of a root: jumps to what the clicked link names inside it, false when it names nothing there. | `src/frontend/components/content/markdown/anchors.ts:53-61` |
| [`formulaSource`](markdown/katex.ts.md#interface-formulaSource) | function | ×1 | ×1 | The formula as it is written in markdown, shown until KaTeX is loaded. | `src/frontend/components/content/markdown/katex.ts:37-40` |
| [`katexIfLoaded`](markdown/katex.ts.md#interface-katexIfLoaded) | constant | ×1 | ×1 |  | `src/frontend/components/content/markdown/katex.ts:10` |
| [`loadKatex`](markdown/katex.ts.md#interface-loadKatex) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/katex.ts:12-22` |
| [`paddedStyle`](markdown/loadRenderer.ts.md#interface-paddedStyle) | function | ×1 | ×1 | The root's `style` with `padding`, less above and below for the space a line has over its letters, so all sides look… | `src/frontend/components/content/markdown/loadRenderer.ts:33-37` |
| [`singleDollarEnd`](markdown/math.ts.md#interface-singleDollarEnd) | function | ×1 | ×1 | Index of the closing `$` of the math opened at `open`, or -1 when it is a literal dollar. | `src/frontend/components/content/markdown/math.ts:50-59` |
| [`subscribeMarkdownRenderer`](markdown/loadRenderer.ts.md#interface-subscribeMarkdownRenderer) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/loadRenderer.ts:55-58` |

**`FileLinks`** · `src/frontend/components/content/markdown/loadRenderer.ts:5-9` · interface · ×10 files · ×16 uses

```ts
export interface FileLinks
```

Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path.

**`loadMarkdownRenderer`** · `src/frontend/components/content/markdown/loadRenderer.ts:50-53` · function · ×4 files · ×4 uses

```ts
export function loadMarkdownRenderer(): void
```

Load the renderer unless it is there; a load that failed is tried again by the next call.

**`blocksShownBy`** · `src/frontend/components/content/markdown/sourceBlocks.ts:54-59` · function · ×2 files · ×2 uses

```ts
export function blocksShownBy(elements: readonly Element[], source: string): readonly SourceBlock[] | null
```

The blocks of `source`, or null when they are not one to one what `elements` show.

**`selectionToMarkdown`** · `src/frontend/components/content/markdown/selectionToMarkdown.ts:136-145` · function · ×2 files · ×2 uses

```ts
export function selectionToMarkdown(selection: Selection, root: HTMLElement): string | null
```

Markdown for the current selection inside `root`, or null when nothing is selected.

**`withBlockBelow`** · `src/frontend/components/content/markdown/insertBlock.ts:6-11` · function · ×2 files · ×2 uses

```ts
export function withBlockBelow(source: string, cursor: number | null, block: string): string
```

`source` with `block` below the line of `cursor`, or at the end without one and while it is in the YAML header, which must stay first.

**`MarkdownProps`** · `src/frontend/components/content/markdown/loadRenderer.ts:11-30` · interface · ×1 files · ×1 uses

```ts
export interface MarkdownProps
```

**`Outline`** · `src/frontend/components/content/markdown/Outline.tsx:28-55` · function · ×1 files · ×1 uses

```tsx
export function Outline({ root }: { root: RefObject<HTMLDivElement | null> })
```

**`currentMarkdownRenderer`** · `src/frontend/components/content/markdown/loadRenderer.ts:60` · constant · ×1 files · ×2 uses

```ts
export const currentMarkdownRenderer
```

**`followAnchorLink`** · `src/frontend/components/content/markdown/anchors.ts:53-61` · function · ×1 files · ×1 uses

```ts
export function followAnchorLink(event: MouseEvent<Element>): boolean
```

Click handler of a root: jumps to what the clicked link names inside it, false when it names nothing there.

**`formulaSource`** · `src/frontend/components/content/markdown/katex.ts:37-40` · function · ×1 files · ×1 uses

```ts
export function formulaSource(tex: string, isDisplay: boolean): string
```

The formula as it is written in markdown, shown until KaTeX is loaded.

**`katexIfLoaded`** · `src/frontend/components/content/markdown/katex.ts:10` · constant · ×1 files · ×1 uses

```ts
export const katexIfLoaded
```

**`loadKatex`** · `src/frontend/components/content/markdown/katex.ts:12-22` · function · ×1 files · ×1 uses

```ts
export function loadKatex(): Promise<Katex>
```

**`paddedStyle`** · `src/frontend/components/content/markdown/loadRenderer.ts:33-37` · function · ×1 files · ×1 uses

```ts
export function paddedStyle(style: CSSProperties | undefined, padding: number | undefined): CSSProperties | undefined
```

The root's `style` with `padding`, less above and below for the space a line has over its letters, so all sides look alike.

**`singleDollarEnd`** · `src/frontend/components/content/markdown/math.ts:50-59` · function · ×1 files · ×1 uses

```ts
export function singleDollarEnd(text: string, open: number): number
```

Index of the closing `$` of the math opened at `open`, or -1 when it is a literal dollar.

Pandoc's rule: no space after the opening and before the closing `$`. Stricter than pandoc, no letter, digit or `_`
follows the closing one, so `"$HOME" "$PATH"` stays text.

**`subscribeMarkdownRenderer`** · `src/frontend/components/content/markdown/loadRenderer.ts:55-58` · function · ×1 files · ×1 uses

```ts
export function subscribeMarkdownRenderer(listener: () => void): () => void
```
