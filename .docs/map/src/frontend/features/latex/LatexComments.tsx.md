# `src/frontend/features/latex/LatexComments.tsx`

Comments and questions on a LaTeX project's built PDF, sent to its chat with their source lines

Consumes:
- The shared passage comment store, selection overlay and tray
- SyncTeX lookups from a PDF spot to a source line, and the source files' text
- The workbench's chat recipient, Neovim passage marking and saving of unsaved edits

Provides:
- Commenting on text selected in the PDF, and sending the collected comments
- Marking a pointed comment's source lines in Neovim when they lie in the open file

Invariants:
- Before sending, unsaved edits are saved and each comment's text is located again in the saved source, as the PDF may lag behind

Facts:
- A comment keeps its page and full quote when SyncTeX finds no source, its ends lie in two files, or the lines no longer hold its words
- A comment whose source text is not found on sending goes out marked as changed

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
