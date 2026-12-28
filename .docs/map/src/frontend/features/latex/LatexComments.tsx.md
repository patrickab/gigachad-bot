# `src/frontend/features/latex/LatexComments.tsx`

Comments and questions on the built PDF of a LaTeX project: they go to the project's chat, named by their source lines.

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imports

- [`src/frontend/components/content/passages/CommentTray.tsx`](../../components/content/passages/CommentTray.tsx.md)
- [`src/frontend/components/content/passages/Passages.tsx`](../../components/content/passages/Passages.tsx.md)
- [`src/frontend/components/content/passages/commentStore.ts`](../../components/content/passages/commentStore.ts.md)
- [`src/frontend/components/content/passages/passage.ts`](../../components/content/passages/passage.ts.md)
- [`src/frontend/components/content/passages/useSendComments.ts`](../../components/content/passages/useSendComments.ts.md)
- [`src/frontend/components/content/pdf/pdfPassages.ts`](../../components/content/pdf/pdfPassages.ts.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)
- [`src/frontend/features/workbench/useWorkbenchNotice.ts`](../workbench/useWorkbenchNotice.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexWorkbench.tsx`](LatexWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LatexComments`](#interface-LatexComments) | function | ×1 | ×2 |  | `src/frontend/features/latex/LatexComments.tsx:39-90` |

<a id="interface-LatexComments"></a>

**`LatexComments`** · `src/frontend/features/latex/LatexComments.tsx:39-90` · function · ×1 files · ×2 uses

```tsx
export function LatexComments({ root, path, showPassage, comments, saveUnsaved, onNotice, children }: {
  root: string | null
  /** The file open in Neovim. */
  path: string
  showPassage: WorkbenchPane["showPassage"]
  comments: WorkbenchComments
  saveUnsaved: () => Promise<void>
  onNotice: ReportNotice
  children: ReactNode
})
```
