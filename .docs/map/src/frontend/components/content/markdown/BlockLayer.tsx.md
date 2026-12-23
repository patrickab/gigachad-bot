# `src/frontend/components/content/markdown/BlockLayer.tsx`

Editing of a markdown document block by block: the block's source in place, a pencil in the gutter on hover.

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/sourceBlocks.ts`](sourceBlocks.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../LaTeXMarkdown.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BlockLayer`](#interface-BlockLayer) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/BlockLayer.tsx:44-118` |

<a id="interface-BlockLayer"></a>

**`BlockLayer`** · `src/frontend/components/content/markdown/BlockLayer.tsx:44-118` · function · ×1 files · ×1 uses

```tsx
export function BlockLayer({ root, readSource, writeSource, onEditingChange }: {
  root: RefObject<HTMLDivElement | null>
  readSource: () => string
  writeSource: (next: string) => void
  onEditingChange?: (cancel: (() => void) | null) => void
})
```
