# `src/frontend/components/content/markdown/components.tsx`

Maps markdown elements to the HTML and components that draw them, including which code blocks become diagrams.

Consumes:
- Renderers for code, Mermaid diagrams and mind maps, already bound to the app's theme by the markdown component
- The `data-block` mark Streamdown sets on code inside a `pre`, which tells fenced from inline code

Provides:
- Plain elements in place of Streamdown's Tailwind-styled defaults, so the shared markdown stylesheet styles them
- Editable table markup with focusable cells and strips that add a row or a column

Invariants:
- The editable table's classes and `data-table-add` values are what the table cell editor looks for
- The `code` component keeps its identity: a new one mounts every code block and diagram of a text anew

Facts:
- Streamdown's `inlineCode` entry is not used: it wraps `code` in a new component whenever the component map changes
- A fence's language is its leading run of letters, digits, `_`, `+`, `#`, `.` and `-`, so names such as `c++` stay whole
- A tag starting with another character, such as `{python}`, is labelled `text` but not treated as plain text, so it never becomes a Mermaid diagram
- A block tagged `mermaid` in any case is drawn as a diagram; an untagged or `text` block only when it starts with a Mermaid keyword; `markmap` blocks are drawn as mind maps
- A block with no language match and at least 8 box-drawing characters over 3 lines is shown as plain text art

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/SortableTable.tsx`](SortableTable.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EDITABLE_TABLE_COMPONENTS`](#interface-EDITABLE_TABLE_COMPONENTS) | constant | ×1 | ×1 | Table elements of an editable document: focusable cells and the strips that add a row or a column (TableCellEditor.tsx… | `src/frontend/components/content/markdown/components.tsx:31-44` |
| [`proseComponents`](#interface-proseComponents) | function | ×1 | ×1 | Plain elements instead of Streamdown's Tailwind-styled defaults, so `markdown.css` styles them. Fenced code goes to… | `src/frontend/components/content/markdown/components.tsx:50-94` |
| [`CodeRenderers`](#interface-CodeRenderers) | interface | ×0 | ×0 | Renderers of fenced code, bound to the app's theme by LaTeXMarkdown.tsx. | `src/frontend/components/content/markdown/components.tsx:12-16` |

<a id="interface-EDITABLE_TABLE_COMPONENTS"></a>

**`EDITABLE_TABLE_COMPONENTS`** · `src/frontend/components/content/markdown/components.tsx:31-44` · constant · ×1 files · ×1 uses

```tsx
export const EDITABLE_TABLE_COMPONENTS: Components
```

Table elements of an editable document: focusable cells and the strips that add a row or a column (TableCellEditor.tsx handles both).

<a id="interface-proseComponents"></a>

**`proseComponents`** · `src/frontend/components/content/markdown/components.tsx:50-94` · function · ×1 files · ×1 uses

```tsx
export function proseComponents(renderers: CodeRenderers): Components
```

Plain elements instead of Streamdown's Tailwind-styled defaults, so `markdown.css` styles them.
Fenced code goes to `renderers`, links and images are LaTeXMarkdown.tsx's own.

<a id="interface-CodeRenderers"></a>

**`CodeRenderers`** · `src/frontend/components/content/markdown/components.tsx:12-16` · interface · ×0 files · ×0 uses

```tsx
export interface CodeRenderers
```

Renderers of fenced code, bound to the app's theme by LaTeXMarkdown.tsx.
