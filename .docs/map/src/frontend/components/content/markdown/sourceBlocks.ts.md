# `src/frontend/components/content/markdown/sourceBlocks.ts`

Finds the blocks and task items of a markdown source and writes an edited block or ticked checkbox back.

This is the source side of editing on a rendered document: it maps what the page shows, by order, to text ranges in the markdown. Where the mapping is not certain it returns nothing, so the page offers no edit.

Consumes:
- A markdown parse with the same table and math extensions the renderer uses
- The renderer's void tag lists from literalTags.ts

Provides:
- The top-level blocks of a source that render an element, checked against the elements shown
- New sources with one block replaced or one task checked or unchecked

Invariants:
- A block is offered for editing, and a task is toggled, only when the count of blocks or tasks equals what is rendered; replacing the text of an open block does not compare again
- Callers must not mutate the returned blocks: the same array is handed out again for the same source
- It parses without the renderer's `escapeCurrencyDollars`, which is safe only while that step changes inline text and never the block structure

State:
- The blocks of the last source parsed, one entry for the whole module

Facts:
- Blocks are parsed from the math-normalized text and their positions mapped back, so `\[…\]` and `\(…\)` sources are editable
- An HTML element spread over blank lines, such as `<details>`, counts as one block with all it holds
- Link definitions are skipped because they render nothing
- Top-level raw HTML without any tag, such as a plain comment, or with only void tags the sanitizer drops, is skipped
- Emptying a block also removes the blank lines after it
- Task toggling parses the source itself, without the kept blocks

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/literalTags.ts`](literalTags.ts.md)
- [`src/frontend/components/content/markdown/math.ts`](math.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/BlockLayer.tsx`](BlockLayer.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)
- [`src/frontend/components/content/passages/sourceLines.ts`](../passages/sourceLines.ts.md)
- [`src/frontend/features/editor/MarkdownEditor.tsx`](../../../features/editor/MarkdownEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`blocksShownBy`](#interface-blocksShownBy) | function | ×3 | ×3 | The blocks of `source`, or null when they are not one to one what `elements` show. | `src/frontend/components/content/markdown/sourceBlocks.ts:54-59` |
| [`SourceBlock`](#interface-SourceBlock) | interface | ×1 | ×1 |  | `src/frontend/components/content/markdown/sourceBlocks.ts:9` |
| [`sourceBlocks`](#interface-sourceBlocks) | function | ×1 | ×1 | The blocks of `source` that render an element, in order. An HTML element spread over blank lines (`&lt;details>`) is one… | `src/frontend/components/content/markdown/sourceBlocks.ts:32-35` |
| [`withBlock`](#interface-withBlock) | function | ×1 | ×1 | `source` with `block` replaced by `text`; an emptied block goes with the blank lines after it. | `src/frontend/components/content/markdown/sourceBlocks.ts:89-93` |
| [`withTask`](#interface-withTask) | function | ×1 | ×1 | `source` with task `index` checked or unchecked, or null when it does not hold the `count` tasks shown. | `src/frontend/components/content/markdown/sourceBlocks.ts:81-86` |

<a id="interface-blocksShownBy"></a>

**`blocksShownBy`** · `src/frontend/components/content/markdown/sourceBlocks.ts:54-59` · function · ×3 files · ×3 uses

```ts
export function blocksShownBy(elements: readonly Element[], source: string): readonly SourceBlock[] | null
```

The blocks of `source`, or null when they are not one to one what `elements` show.

<a id="interface-SourceBlock"></a>

**`SourceBlock`** · `src/frontend/components/content/markdown/sourceBlocks.ts:9` · interface · ×1 files · ×1 uses

```ts
export interface SourceBlock
```

<a id="interface-sourceBlocks"></a>

**`sourceBlocks`** · `src/frontend/components/content/markdown/sourceBlocks.ts:32-35` · function · ×1 files · ×1 uses

```ts
export function sourceBlocks(source: string): readonly SourceBlock[]
```

The blocks of `source` that render an element, in order. An HTML element spread over blank lines (`<details>`) is one block with all it holds.

<a id="interface-withBlock"></a>

**`withBlock`** · `src/frontend/components/content/markdown/sourceBlocks.ts:89-93` · function · ×1 files · ×1 uses

```ts
export function withBlock(source: string, block: SourceBlock, text: string): string
```

`source` with `block` replaced by `text`; an emptied block goes with the blank lines after it.

<a id="interface-withTask"></a>

**`withTask`** · `src/frontend/components/content/markdown/sourceBlocks.ts:81-86` · function · ×1 files · ×1 uses

```ts
export function withTask(source: string, index: number, count: number, checked: boolean): string | null
```

`source` with task `index` checked or unchecked, or null when it does not hold the `count` tasks shown.
