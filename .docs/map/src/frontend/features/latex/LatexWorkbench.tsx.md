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
| [`LatexWorkbench`](#interface-LatexWorkbench) | function | ×0 | ×0 | The LaTeX project of the shown file in the workbench: Neovim over its files, the built PDF and the Pi chat drawer. | `src/frontend/features/latex/LatexWorkbench.tsx:57-72` |

<a id="interface-LatexWorkbench"></a>

**`LatexWorkbench`** · `src/frontend/features/latex/LatexWorkbench.tsx:57-72` · function · ×0 files · ×0 uses

```tsx
export function LatexWorkbench({ texFolder, onTexFolder, ...props }: LatexWorkbenchProps)
```

The LaTeX project of the shown file in the workbench: Neovim over its files, the built PDF and the Pi chat drawer.

- The project (folder, root) is read from the shown file, a new `path` under the same workbench is a buffer switch and reads it again
- The chat belongs to the project folder, so every file of the project shares it
- The root builds, not the shown file: on open, and whenever any file in the folder changes, whoever wrote it (a `:w`, the agent, another device, a `.bib`, an image)
- Builds go through one queue, so they never overlap and a burst of edits collapses into one follow-up build
- A failed build, e.g. of a half-written file, keeps the last good PDF
- Without a root the PDF pane lists the files that could be one, choosing writes it into the shown file
- The build status sits in the top bar's `workbenchStatus` slot, with a button that saves the PDF as `<root name>.pdf` and one that opens the presenter window
- With Neovim, double-clicking the PDF puts Neovim's cursor on the source line of that spot (SyncTeX), in whichever project file it is, and focuses Neovim
- `<leader>v` in Neovim scrolls the PDF to the spot of the cursor line and marks it, bringing the PDF pane back when the view hides it
- A presentation root (its theme is a template set) gets an "Add slide" button in the top bar's `center` slot, the picked slide primitive lands after the frame under Neovim's cursor
- With Neovim, a click in the gap between two pages of a presentation puts Neovim's cursor after the slide above it and marks the gap, so the next slide lands there. The insert, another gap or Escape clears the mark
- One notice in the top bar says why the latest lookup, insert or file switch did not work
