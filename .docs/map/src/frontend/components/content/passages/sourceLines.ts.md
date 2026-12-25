# `src/frontend/components/content/passages/sourceLines.ts`

The source lines of a passage selected in rendered Markdown, for the agent and for showing it in Neovim.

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
| [`SourcePlace`](#interface-SourcePlace) | interface | ×1 | ×1 |  | `src/frontend/components/content/passages/sourceLines.ts:8` |
| [`rowAndColumn`](#interface-rowAndColumn) | function | ×1 | ×2 | A place in a text as editors count it: 0-based row and 0-based UTF-8 byte column. | `src/frontend/components/content/passages/sourceLines.ts:11-14` |
| [`sourcePlaceOf`](#interface-sourcePlaceOf) | function | ×1 | ×1 | Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it. | `src/frontend/components/content/passages/sourceLines.ts:37-55` |

<a id="interface-SourcePlace"></a>

**`SourcePlace`** · `src/frontend/components/content/passages/sourceLines.ts:8` · interface · ×1 files · ×1 uses

```ts
export interface SourcePlace extends LineRange
```

<a id="interface-rowAndColumn"></a>

**`rowAndColumn`** · `src/frontend/components/content/passages/sourceLines.ts:11-14` · function · ×1 files · ×2 uses

```ts
export function rowAndColumn(text: string, offset: number): [number, number]
```

A place in a text as editors count it: 0-based row and 0-based UTF-8 byte column.

<a id="interface-sourcePlaceOf"></a>

**`sourcePlaceOf`** · `src/frontend/components/content/passages/sourceLines.ts:37-55` · function · ×1 files · ×1 uses

```ts
export function sourcePlaceOf(markdownRoot: HTMLElement, source: string, range: Range): SourcePlace | null
```

Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it.
