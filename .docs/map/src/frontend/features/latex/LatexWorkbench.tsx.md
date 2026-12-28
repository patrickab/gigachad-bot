# `src/frontend/features/latex/LatexWorkbench.tsx`

The desktop LaTeX workbench: Neovim over a project's files beside its live-built PDF, with a chat about the project.
Entry: Desktop LaTeX workbench tab

Fills the shared workbench frame (editor, side pane, chat drawer) with everything LaTeX-specific. Opening a file reads its project, meaning its folder and root document; the root is built on open and after changes in the folder, except to build output, `.git`, `node_modules` and editor scratch files, and the PDF pane shows the result. Lookups run both ways between source lines and PDF spots (SyncTeX), any built PDF can be presented, and presentations can additionally get slides inserted.

Consumes:
- The LaTeX project of the shown file from the backend: folder, root, candidate roots
- The shared LaTeX build hook, which builds the root and follows the project folder
- The shared workbench frame and its Neovim commands for revealing a line and inserting a frame
- The presentation template set of the root, which decides whether slide features show

Provides:
- Reports the shown file's project folder so the tab can remember it
- Passes project folder and root to the frame, so the files of one project share one chat

Invariants:
- The root builds, never merely the shown file
- Slide insertion and gap choice exist only for presentation roots; both and the PDF double-click also need Neovim to be enabled

Facts:
- A failed build keeps the last good PDF; its message fills the pane only when no PDF exists
- Switching to another file of the workbench keeps the old project until the new one is read, so the workbench never blanks
- Saving the shown file reads the project again, because a magic comment in it can change the root

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/features/latex/AddSlide.tsx`](AddSlide.tsx.md)
- [`src/frontend/features/latex/DownloadPdfButton.tsx`](DownloadPdfButton.tsx.md)
- [`src/frontend/features/latex/LatexBuildStatus.tsx`](LatexBuildStatus.tsx.md)
- [`src/frontend/features/latex/LatexComments.tsx`](LatexComments.tsx.md)
- [`src/frontend/features/latex/LatexPdfPane.tsx`](LatexPdfPane.tsx.md)
- [`src/frontend/features/latex/LatexRootPicker.tsx`](LatexRootPicker.tsx.md)
- [`src/frontend/features/latex/present/PresentButton.tsx`](present/PresentButton.tsx.md)
- [`src/frontend/features/latex/useLatexTemplates.ts`](useLatexTemplates.ts.md)
- [`src/frontend/features/latex/useSynctex.ts`](useSynctex.ts.md)
- [`src/frontend/features/latex/useTexProject.ts`](useTexProject.ts.md)
- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](../workbench/InsertIntoDocument.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)
- [`src/frontend/features/workbench/useWorkbenchNotice.ts`](../workbench/useWorkbenchNotice.ts.md)
- [`src/frontend/hooks/useLatexBuild.ts`](../../hooks/useLatexBuild.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../lib/domain/latex.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/features/latex/LazyLatexWorkbench.ts`](LazyLatexWorkbench.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LatexWorkbench`](#interface-LatexWorkbench) | function | ×0 | ×0 | The LaTeX project of the shown file: Neovim, the PDF built from the project's root and the chat drawer. The chat… | `src/frontend/features/latex/LatexWorkbench.tsx:41-56` |

<a id="interface-LatexWorkbench"></a>

**`LatexWorkbench`** · `src/frontend/features/latex/LatexWorkbench.tsx:41-56` · function · ×0 files · ×0 uses

```tsx
export function LatexWorkbench({ texFolder, onTexFolder, ...props }: LatexWorkbenchProps)
```

The LaTeX project of the shown file: Neovim, the PDF built from the project's root and the chat drawer.
The chat belongs to the project folder, so all its files share it. The PDF rebuilds on any change in that folder.
