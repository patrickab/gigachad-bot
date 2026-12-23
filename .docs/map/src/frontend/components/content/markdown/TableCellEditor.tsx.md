# `src/frontend/components/content/markdown/TableCellEditor.tsx`

Editing of the pipe tables a markdown root renders: the clicked cell's source in a textarea laid over it.

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/markdownTables.ts`](markdownTables.ts.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../LaTeXMarkdown.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTableEditing`](#interface-useTableEditing) | function | ×1 | ×1 | Table editing of one markdown root: its event handlers, and the open cell editor as `editor`. | `src/frontend/components/content/markdown/TableCellEditor.tsx:44-167` |

<a id="interface-useTableEditing"></a>

**`useTableEditing`** · `src/frontend/components/content/markdown/TableCellEditor.tsx:44-167` · function · ×1 files · ×1 uses

```tsx
export function useTableEditing({ root, readSource, writeSource, onEditingChange }: {
  root: RefObject<HTMLDivElement | null>
  /** The latest source, an edit written just before included. */
  readSource: () => string
  /** Unset -> tables are read-only. */
  writeSource?: (next: string) => void
  onEditingChange?: (cancel: (() => void) | null) => void
})
```

Table editing of one markdown root: its event handlers, and the open cell editor as `editor`.
