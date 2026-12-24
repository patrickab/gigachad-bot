# `src/frontend/packages/chat-ui/src/CodeBlock.tsx`

Shows a block of code with syntax colors, line numbers, its language and a copy button.

Used for code in chat answers and other rendered markdown, and for the scripts and code tool calls show. Diagram renderers fall back to it when a diagram cannot be drawn.

Consumes:
- Highlighted markup from the package's Shiki wrapper, which arrives asynchronously
- `code.css` for all styling and for the line numbers

Provides:
- Code that is readable at once: plain lines show until highlighting resolves, without a layout shift
- The `data-code-language` attribute, from which copying a selection rebuilds the markdown fence

Invariants:
- The color scheme comes from the host as a prop; the component reads no theme state
- Only Shiki's own output, which escapes the code, may go in as raw HTML
- The plain fallback uses the same `.line` spans as Shiki, or line numbers appear late and the block shifts

Facts:
- Finished lines and the last line are separate DOM nodes, so a streamed character replaces only the last line's markup
- `plain` mode is for diagrams drawn with text characters: no highlighting, no line numbers, no language label

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/useCopyFeedback.ts`](useCopyFeedback.ts.md)
- [`src/frontend/packages/chat-ui/src/useHighlightedHtml.ts`](useHighlightedHtml.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](MarkmapDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](MermaidDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CodeBlock`](#interface-CodeBlock) | function | ×6 | ×5 | Syntax-highlighted code under a header with its language and a copy button, lines numbered. Shared by markdown-rendered… | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:26-60` |
| [`CodeBlockProps`](#interface-CodeBlockProps) | interface | ×3 | ×2 | A code fence. `plain` skips highlighting, for diagrams drawn with text characters. | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:12-16` |
| [`ColorScheme`](#interface-ColorScheme) | type | ×2 | ×4 | Color scheme of the code and diagram renderers. The host passes its own, the package reads no theme state. | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:9` |
| [`ThemedCodeBlockProps`](#interface-ThemedCodeBlockProps) | interface | ×0 | ×0 | Props of the package's fenced-code renderers: the fence plus the host's color scheme. | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:19-21` |

<a id="interface-CodeBlock"></a>

**`CodeBlock`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:26-60` · function · ×6 files · ×5 uses

```tsx
export function CodeBlock({ codeString, language, plain = false, theme }: ThemedCodeBlockProps)
```

Syntax-highlighted code under a header with its language and a copy button, lines numbered. Shared by
 markdown-rendered fenced code and any other surface that needs to show a script (e.g. a tool call's source).
 `plain` skips highlighting and line numbers, for diagrams drawn with text characters. Styled by `code.css`.

<a id="interface-CodeBlockProps"></a>

**`CodeBlockProps`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:12-16` · interface · ×3 files · ×2 uses

```tsx
export interface CodeBlockProps
```

A code fence. `plain` skips highlighting, for diagrams drawn with text characters.

<a id="interface-ColorScheme"></a>

**`ColorScheme`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:9` · type · ×2 files · ×4 uses

```tsx
export type ColorScheme
```

Color scheme of the code and diagram renderers. The host passes its own, the package reads no theme state.

<a id="interface-ThemedCodeBlockProps"></a>

**`ThemedCodeBlockProps`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:19-21` · interface · ×0 files · ×0 uses

```tsx
export interface ThemedCodeBlockProps extends CodeBlockProps
```

Props of the package's fenced-code renderers: the fence plus the host's color scheme.
