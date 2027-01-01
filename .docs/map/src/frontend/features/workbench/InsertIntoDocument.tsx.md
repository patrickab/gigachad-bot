# `src/frontend/features/workbench/InsertIntoDocument.tsx`

Inserts a saved plot or diagram into the workbench document being edited in Neovim.

Consumes:
- The shared visual picker and the storing of plots and diagrams as images beside a document
- The workbench editor's way to send Neovim a command
- The workbench notice, for failures

Provides:
- The workbench's Insert control

Invariants:
- Nothing is inserted when another document is shown by the time the visual is ready, else Neovim writes it there

Facts:
- A Markdown document gets a diagram as its fenced source; other documents get it as an image
- A plot is inserted as an image

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/content/visualFiles.ts`](../../components/content/visualFiles.ts.md)
- [`src/frontend/features/editor/InsertVisual.tsx`](../editor/InsertVisual.tsx.md)
- [`src/frontend/features/editor/clipboardPaste.ts`](../editor/clipboardPaste.ts.md)
- [`src/frontend/features/editor/neovimProtocol.ts`](../editor/neovimProtocol.ts.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)
- [`src/frontend/features/workbench/useWorkbenchNotice.ts`](useWorkbenchNotice.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../lib/domain/latex.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexWorkbench.tsx`](../latex/LatexWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InsertIntoDocument`](#interface-InsertIntoDocument) | function | ×1 | ×1 |  | `src/frontend/features/workbench/InsertIntoDocument.tsx:15-47` |

<a id="interface-InsertIntoDocument"></a>

**`InsertIntoDocument`** · `src/frontend/features/workbench/InsertIntoDocument.tsx:15-47` · function · ×1 files · ×1 uses

```tsx
export function InsertIntoDocument({ path, projectSlug, editor, onNotice }: {
  path: string
  /** The project whose saved visuals are offered beside the global ones, null for a file outside any. */
  projectSlug: string | null
  editor: WorkbenchEditorActions
  onNotice: ReportNotice
})
```
