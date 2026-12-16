# `src/frontend/packages/chat-ui/src/components.tsx`

?

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](CodeBlock.tsx.md)
- [`src/frontend/packages/chat-ui/src/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CodeBlockProps`](#interface-CodeBlockProps) | interface | ×3 | ×2 | Props of the host's fenced-code component. `plain` skips highlighting, for diagrams drawn with text characters. | `src/frontend/packages/chat-ui/src/components.tsx:5-9` |
| [`CodeRenderers`](#interface-CodeRenderers) | interface | ×3 | ×2 | Host-supplied renderers for fenced code. A host without a diagram renderer shows those fences as code. | `src/frontend/packages/chat-ui/src/components.tsx:12-16` |
| [`proseComponents`](#interface-proseComponents) | function | ×1 | ×1 | Plain elements instead of Streamdown's Tailwind-styled defaults, so the package's `markdown.css` styles them. Fenced… | `src/frontend/packages/chat-ui/src/components.tsx:34-80` |

<a id="interface-CodeBlockProps"></a>

**`CodeBlockProps`** · `src/frontend/packages/chat-ui/src/components.tsx:5-9` · interface · ×3 files · ×2 uses

```tsx
export interface CodeBlockProps
```

Props of the host's fenced-code component. `plain` skips highlighting, for diagrams drawn with text characters.

<a id="interface-CodeRenderers"></a>

**`CodeRenderers`** · `src/frontend/packages/chat-ui/src/components.tsx:12-16` · interface · ×3 files · ×2 uses

```tsx
export interface CodeRenderers
```

Host-supplied renderers for fenced code. A host without a diagram renderer shows those fences as code.

<a id="interface-proseComponents"></a>

**`proseComponents`** · `src/frontend/packages/chat-ui/src/components.tsx:34-80` · function · ×1 files · ×1 uses

```tsx
export function proseComponents(renderers: CodeRenderers): Components
```

Plain elements instead of Streamdown's Tailwind-styled defaults, so the package's `markdown.css` styles them.
Fenced code is routed to the host's renderers.
