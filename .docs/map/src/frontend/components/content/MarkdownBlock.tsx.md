# `src/frontend/components/content/MarkdownBlock.tsx`

Markdown shown as its source, in the code block of the chat.

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/hooks/useThemeName.ts`](../../hooks/useThemeName.ts.md)
- [`src/frontend/packages/chat-ui/src/code.css`](../../packages/chat-ui/src/code.css.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](../../features/factory/panel/FactoryDocs.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoNodePage.tsx`](../../features/pi/repo-map/RepoNodePage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MarkdownBlock`](#interface-MarkdownBlock) | function | ×2 | ×2 | `onOpenLine` gets the 0-based number of a clicked line that `isLineOpenable` accepts. | `src/frontend/components/content/MarkdownBlock.tsx:18-39` |

<a id="interface-MarkdownBlock"></a>

**`MarkdownBlock`** · `src/frontend/components/content/MarkdownBlock.tsx:18-39` · function · ×2 files · ×2 uses

```tsx
export function MarkdownBlock({ text, onOpenLine, isLineOpenable = () => false }: {
  text: string
  onOpenLine?: (line: number) => void
  isLineOpenable?: (line: number) => boolean
})
```

`onOpenLine` gets the 0-based number of a clicked line that `isLineOpenable` accepts.
