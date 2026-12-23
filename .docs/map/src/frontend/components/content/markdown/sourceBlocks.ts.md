# `src/frontend/components/content/markdown/sourceBlocks.ts`

Top-level blocks and task items of a markdown source, as a markdown root renders them, and edits of one of them.

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/math.ts`](math.ts.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/markdown/BlockLayer.tsx`](BlockLayer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`blocksShownBy`](#interface-blocksShownBy) | function | ×1 | ×1 | The blocks of `source`, or null when they are not one to one what `elements` show. | `src/frontend/components/content/markdown/sourceBlocks.ts:42-47` |
| [`withBlock`](#interface-withBlock) | function | ×1 | ×1 | `source` with `block` replaced by `text`; an emptied block goes with the blank lines after it. | `src/frontend/components/content/markdown/sourceBlocks.ts:77-81` |
| [`withTask`](#interface-withTask) | function | ×1 | ×1 | `source` with task `index` checked or unchecked, or null when it does not hold the `count` tasks shown. | `src/frontend/components/content/markdown/sourceBlocks.ts:69-74` |
| [`SourceBlock`](#interface-SourceBlock) | interface | ×0 | ×0 |  | `src/frontend/components/content/markdown/sourceBlocks.ts:8` |
| [`sourceBlocks`](#interface-sourceBlocks) | function | ×0 | ×0 | The blocks of `source` in order. An HTML element spread over blank lines (`&lt;details>`) is one block with all it holds. | `src/frontend/components/content/markdown/sourceBlocks.ts:25-39` |

<a id="interface-blocksShownBy"></a>

**`blocksShownBy`** · `src/frontend/components/content/markdown/sourceBlocks.ts:42-47` · function · ×1 files · ×1 uses

```ts
export function blocksShownBy(elements: readonly Element[], source: string): SourceBlock[] | null
```

The blocks of `source`, or null when they are not one to one what `elements` show.

<a id="interface-withBlock"></a>

**`withBlock`** · `src/frontend/components/content/markdown/sourceBlocks.ts:77-81` · function · ×1 files · ×1 uses

```ts
export function withBlock(source: string, block: SourceBlock, text: string): string
```

`source` with `block` replaced by `text`; an emptied block goes with the blank lines after it.

<a id="interface-withTask"></a>

**`withTask`** · `src/frontend/components/content/markdown/sourceBlocks.ts:69-74` · function · ×1 files · ×1 uses

```ts
export function withTask(source: string, index: number, count: number, checked: boolean): string | null
```

`source` with task `index` checked or unchecked, or null when it does not hold the `count` tasks shown.

<a id="interface-SourceBlock"></a>

**`SourceBlock`** · `src/frontend/components/content/markdown/sourceBlocks.ts:8` · interface · ×0 files · ×0 uses

```ts
export interface SourceBlock
```

<a id="interface-sourceBlocks"></a>

**`sourceBlocks`** · `src/frontend/components/content/markdown/sourceBlocks.ts:25-39` · function · ×0 files · ×0 uses

```ts
export function sourceBlocks(source: string): SourceBlock[]
```

The blocks of `source` in order. An HTML element spread over blank lines (`<details>`) is one block with all it holds.
