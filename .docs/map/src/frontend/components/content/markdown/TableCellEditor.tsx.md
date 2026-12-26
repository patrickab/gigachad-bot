# `src/frontend/components/content/markdown/TableCellEditor.tsx`

Lets the user edit the tables of a rendered markdown document cell by cell and add or remove rows and columns.

A click on a cell opens its markdown source in a text field laid over it, while the rendered table stays untouched. Saving rewrites the affected table lines in the source.

Consumes:
- Table positions and line edits from the markdown tables helper
- The editable table markup of the markdown component: its frame and wrap classes and the buttons marked `data-table-add`

Provides:
- Click and key handlers for a markdown root, plus the open cell's editor to render inside it
- Keyboard movement with Tab and Shift+Tab, saving each cell on the way
- A cancel function handed to the host while a cell is open

Invariants:
- Editing starts only when source and rendered tables match in number and in row counts
- A cell is written only while its row still holds the cells it was opened with

State:
- The open cell is kept in React state and also in a ref, which the blur following a cancel or a move reads before React re-renders

Facts:
- When the row changed underneath, saving is refused and the editor stays open so no typed text is lost
- Backspace in an empty cell removes its row when that is empty and not the header, else its column when that is empty and not the last one
- Ctrl/Cmd+S saves the cell and lets the host's own shortcut continue
- Without a write function every handler is inert and the table is read-only

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/markdownTables.ts`](markdownTables.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)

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
