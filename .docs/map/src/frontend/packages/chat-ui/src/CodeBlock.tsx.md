# `src/frontend/packages/chat-ui/src/CodeBlock.tsx`

Shows a block of code with syntax colors, line numbers, its language and a copy button.

Used for code in chat answers and other rendered markdown, and for the scripts and code tool calls show. Diagram renderers fall back to it when a diagram cannot be drawn.

Consumes:
- Highlighted markup from the package's Shiki wrapper, which arrives asynchronously
- The package's clipboard copy, which also works over plain http, and its short-lived feedback on the outcome
- `code.css` for all styling and for the line numbers

Provides:
- Code that is readable at once: plain lines show until highlighting resolves, without a layout shift
- A copy button that shows success or failure for a moment and announces a failure to screen readers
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

- [`src/frontend/packages/chat-ui/src/CopyFailedAlert.tsx`](CopyFailedAlert.tsx.md)
- [`src/frontend/packages/chat-ui/src/copyText.ts`](copyText.ts.md)
- [`src/frontend/packages/chat-ui/src/useActionFeedback.ts`](useActionFeedback.ts.md)
- [`src/frontend/packages/chat-ui/src/useHighlightedHtml.ts`](useHighlightedHtml.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](MarkmapDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](MermaidDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CodeBlock`](#interface-CodeBlock) | function | ×7 | ×6 | Highlighted code with numbered lines under a header with its language and a copy button. Needs `code.css`. | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:26-59` |
| [`CodeBlockProps`](#interface-CodeBlockProps) | interface | ×3 | ×2 |  | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:12-19` |
| [`ColorScheme`](#interface-ColorScheme) | type | ×2 | ×3 |  | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:10` |
| [`ThemedCodeBlockProps`](#interface-ThemedCodeBlockProps) | interface | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:21-23` |

<a id="interface-CodeBlock"></a>

**`CodeBlock`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:26-59` · function · ×7 files · ×6 uses

```tsx
export function CodeBlock({ codeString, language, plain = false, wraps = false, theme }: ThemedCodeBlockProps)
```

Highlighted code with numbered lines under a header with its language and a copy button. Needs `code.css`.

<a id="interface-CodeBlockProps"></a>

**`CodeBlockProps`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:12-19` · interface · ×3 files · ×2 uses

```tsx
export interface CodeBlockProps
```

<a id="interface-ColorScheme"></a>

**`ColorScheme`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:10` · type · ×2 files · ×3 uses

```tsx
export type ColorScheme
```

<a id="interface-ThemedCodeBlockProps"></a>

**`ThemedCodeBlockProps`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:21-23` · interface · ×0 files · ×0 uses

```tsx
export interface ThemedCodeBlockProps extends CodeBlockProps
```
