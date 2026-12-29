# `src/frontend/components/content/passages/sourceLines.ts`

Finds where the markdown source holds a passage selected in the rendered view.

Consumes:
- The mapping of rendered blocks to source ranges

Provides:
- Source offsets and lines of a selection, or nothing when the blocks cannot be matched
- A position as row and UTF-8 byte column, as editors count it

Facts:
- Matching compares letters and digits only, all that rendering keeps of the source
- A passage not found inside its blocks, such as a formula, gets the place of the whole blocks

## Directory

- [`src/frontend/components/content/passages/`](../passages.md)

## Imports

- [`src/frontend/components/content/markdown/sourceBlocks.ts`](../markdown/sourceBlocks.ts.md)
- [`src/frontend/components/content/passages/passage.ts`](passage.ts.md)

## Imported by

- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SourcePlace`](#interface-SourcePlace) | interface | ×1 | ×1 |  | `src/frontend/components/content/passages/sourceLines.ts:6` |
| [`rowAndColumn`](#interface-rowAndColumn) | function | ×1 | ×2 | A place in a text as editors count it: 0-based row and 0-based UTF-8 byte column. | `src/frontend/components/content/passages/sourceLines.ts:9-12` |
| [`sourcePlaceOf`](#interface-sourcePlaceOf) | function | ×1 | ×1 | Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it. A passage not found… | `src/frontend/components/content/passages/sourceLines.ts:38-56` |

<a id="interface-SourcePlace"></a>

**`SourcePlace`** · `src/frontend/components/content/passages/sourceLines.ts:6` · interface · ×1 files · ×1 uses

```ts
export interface SourcePlace extends LineRange
```

<a id="interface-rowAndColumn"></a>

**`rowAndColumn`** · `src/frontend/components/content/passages/sourceLines.ts:9-12` · function · ×1 files · ×2 uses

```ts
export function rowAndColumn(text: string, offset: number): [number, number]
```

A place in a text as editors count it: 0-based row and 0-based UTF-8 byte column.

<a id="interface-sourcePlaceOf"></a>

**`sourcePlaceOf`** · `src/frontend/components/content/passages/sourceLines.ts:38-56` · function · ×1 files · ×1 uses

```ts
export function sourcePlaceOf(markdownRoot: HTMLElement, source: string, range: Range): SourcePlace | null
```

Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it.
A passage not found inside its blocks (a formula, an entity) gets the place of the whole blocks.
