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
| [`sourcePlaceOf`](#interface-sourcePlaceOf) | function | ×1 | ×1 | Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it. A passage not found… | `src/frontend/components/content/passages/sourceLines.ts:32-50` |
| [`SourcePlace`](#interface-SourcePlace) | interface | ×0 | ×0 |  | `src/frontend/components/content/passages/sourceLines.ts:6` |

<a id="interface-sourcePlaceOf"></a>

**`sourcePlaceOf`** · `src/frontend/components/content/passages/sourceLines.ts:32-50` · function · ×1 files · ×1 uses

```ts
export function sourcePlaceOf(markdownRoot: HTMLElement, source: string, range: Range): SourcePlace | null
```

Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it.
A passage not found inside its blocks (a formula, an entity) gets the place of the whole blocks.

<a id="interface-SourcePlace"></a>

**`SourcePlace`** · `src/frontend/components/content/passages/sourceLines.ts:6` · interface · ×0 files · ×0 uses

```ts
export interface SourcePlace extends LineRange
```
