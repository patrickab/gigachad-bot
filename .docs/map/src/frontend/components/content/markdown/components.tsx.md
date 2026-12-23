# `src/frontend/components/content/markdown/components.tsx`

?

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/SortableTable.tsx`](SortableTable.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../LaTeXMarkdown.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EDITABLE_TABLE_COMPONENTS`](#interface-EDITABLE_TABLE_COMPONENTS) | constant | ×1 | ×1 | Table elements of an editable document: focusable cells and the strips that add a row or a column (TableCellEditor.tsx… | `src/frontend/components/content/markdown/components.tsx:26-39` |
| [`proseComponents`](#interface-proseComponents) | function | ×1 | ×1 | Plain elements instead of Streamdown's Tailwind-styled defaults, so `markdown.css` styles them. Fenced code goes to… | `src/frontend/components/content/markdown/components.tsx:45-83` |
| [`CodeRenderers`](#interface-CodeRenderers) | interface | ×0 | ×0 | Renderers of fenced code, bound to the app's theme by LaTeXMarkdown.tsx. | `src/frontend/components/content/markdown/components.tsx:7-11` |

<a id="interface-EDITABLE_TABLE_COMPONENTS"></a>

**`EDITABLE_TABLE_COMPONENTS`** · `src/frontend/components/content/markdown/components.tsx:26-39` · constant · ×1 files · ×1 uses

```tsx
export const EDITABLE_TABLE_COMPONENTS: Components
```

Table elements of an editable document: focusable cells and the strips that add a row or a column (TableCellEditor.tsx handles both).

<a id="interface-proseComponents"></a>

**`proseComponents`** · `src/frontend/components/content/markdown/components.tsx:45-83` · function · ×1 files · ×1 uses

```tsx
export function proseComponents(renderers: CodeRenderers): Components
```

Plain elements instead of Streamdown's Tailwind-styled defaults, so `markdown.css` styles them.
Fenced code goes to `renderers`, links and images are LaTeXMarkdown.tsx's own.

<a id="interface-CodeRenderers"></a>

**`CodeRenderers`** · `src/frontend/components/content/markdown/components.tsx:7-11` · interface · ×0 files · ×0 uses

```tsx
export interface CodeRenderers
```

Renderers of fenced code, bound to the app's theme by LaTeXMarkdown.tsx.
