# `src/frontend/features/workbench/InsertIntoDocument.tsx`

The workbench's "Insert" control: a saved plot or diagram goes below Neovim's cursor, or into the image placeholder of…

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
- [`src/frontend/lib/domain/workbench.ts`](../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexWorkbench.tsx`](../latex/LatexWorkbench.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InsertIntoDocument`](#interface-InsertIntoDocument) | function | ×2 | ×2 |  | `src/frontend/features/workbench/InsertIntoDocument.tsx:16-48` |

<a id="interface-InsertIntoDocument"></a>

**`InsertIntoDocument`** · `src/frontend/features/workbench/InsertIntoDocument.tsx:16-48` · function · ×2 files · ×2 uses

```tsx
export function InsertIntoDocument({ path, projectSlug, editor, onNotice }: {
  path: string
  /** The project whose saved visuals are offered beside the global ones, null for a file outside any. */
  projectSlug: string | null
  editor: WorkbenchEditorActions
  onNotice: ReportNotice
})
```
