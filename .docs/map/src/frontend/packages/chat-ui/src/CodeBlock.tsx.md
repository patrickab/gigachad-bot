# `src/frontend/packages/chat-ui/src/CodeBlock.tsx`

?

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/components.tsx`](components.tsx.md)
- [`src/frontend/packages/chat-ui/src/useCopyFeedback.ts`](useCopyFeedback.ts.md)
- [`src/frontend/packages/chat-ui/src/useHighlightedHtml.ts`](useHighlightedHtml.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](MarkmapDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](MermaidDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CodeBlock`](#interface-CodeBlock) | function | ×5 | ×4 | Syntax-highlighted code under a header with its language and a copy button, lines numbered. Shared by markdown-rendered… | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:20-54` |
| [`ColorScheme`](#interface-ColorScheme) | type | ×2 | ×4 | Color scheme of the code and diagram renderers. The host passes its own, the package reads no theme state. | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:10` |
| [`ThemedCodeBlockProps`](#interface-ThemedCodeBlockProps) | interface | ×0 | ×0 | Props of the package's fenced-code renderers: the fence plus the host's color scheme. | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:13-15` |

<a id="interface-CodeBlock"></a>

**`CodeBlock`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:20-54` · function · ×5 files · ×4 uses

```tsx
export function CodeBlock({ codeString, language, plain = false, theme }: ThemedCodeBlockProps)
```

Syntax-highlighted code under a header with its language and a copy button, lines numbered. Shared by
 markdown-rendered fenced code and any other surface that needs to show a script (e.g. a tool call's source).
 `plain` skips highlighting and line numbers, for diagrams drawn with text characters. Styled by `code.css`.

<a id="interface-ColorScheme"></a>

**`ColorScheme`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:10` · type · ×2 files · ×4 uses

```tsx
export type ColorScheme
```

Color scheme of the code and diagram renderers. The host passes its own, the package reads no theme state.

<a id="interface-ThemedCodeBlockProps"></a>

**`ThemedCodeBlockProps`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:13-15` · interface · ×0 files · ×0 uses

```tsx
export interface ThemedCodeBlockProps extends CodeBlockProps
```

Props of the package's fenced-code renderers: the fence plus the host's color scheme.
