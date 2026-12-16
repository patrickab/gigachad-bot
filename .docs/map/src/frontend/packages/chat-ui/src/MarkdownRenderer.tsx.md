# `src/frontend/packages/chat-ui/src/MarkdownRenderer.tsx`

Markdown renderer of chat, Pi and factory surfaces: Streamdown with KaTeX math, host code renderers, copy-as-markdown.

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/components.tsx`](components.tsx.md)
- [`src/frontend/packages/chat-ui/src/literalTags.ts`](literalTags.ts.md)
- [`src/frontend/packages/chat-ui/src/math.ts`](math.ts.md)
- [`src/frontend/packages/chat-ui/src/selectionToMarkdown.ts`](selectionToMarkdown.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MarkdownRenderer`](#interface-MarkdownRenderer) | constant | ×2 | ×1 | Markdown with KaTeX math, host-rendered code and diagrams, copy-as-markdown and optional checkbox toggling. The host… | `src/frontend/packages/chat-ui/src/MarkdownRenderer.tsx:161` |
| [`MarkdownRendererProps`](#interface-MarkdownRendererProps) | interface | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/MarkdownRenderer.tsx:32-54` |

<a id="interface-MarkdownRenderer"></a>

**`MarkdownRenderer`** · `src/frontend/packages/chat-ui/src/MarkdownRenderer.tsx:161` · constant · ×2 files · ×1 uses

```tsx
export const MarkdownRenderer
```

Markdown with KaTeX math, host-rendered code and diagrams, copy-as-markdown and optional checkbox toggling.
The host loads `katex/dist/katex.min.css` and the package's `markdown.css`, a CSS import in the package would break server-side externalization.

<a id="interface-MarkdownRendererProps"></a>

**`MarkdownRendererProps`** · `src/frontend/packages/chat-ui/src/MarkdownRenderer.tsx:32-54` · interface · ×0 files · ×0 uses

```tsx
export interface MarkdownRendererProps
```
