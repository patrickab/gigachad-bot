# `src/frontend/features/latex/LatexWorkbench.tsx`

The desktop LaTeX workbench: Neovim over a project's files, its built PDF (`hooks/useLatexBuild`) with SyncTeX both…

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/features/latex/AddSlide.tsx`](AddSlide.tsx.md)
- [`src/frontend/features/latex/DownloadPdfButton.tsx`](DownloadPdfButton.tsx.md)
- [`src/frontend/features/latex/LatexBuildStatus.tsx`](LatexBuildStatus.tsx.md)
- [`src/frontend/features/latex/LatexPdfPane.tsx`](LatexPdfPane.tsx.md)
- [`src/frontend/features/latex/LatexRootPicker.tsx`](LatexRootPicker.tsx.md)
- [`src/frontend/features/latex/present/PresentButton.tsx`](present/PresentButton.tsx.md)
- [`src/frontend/features/latex/useLatexTemplates.ts`](useLatexTemplates.ts.md)
- [`src/frontend/features/latex/useSynctex.ts`](useSynctex.ts.md)
- [`src/frontend/features/latex/useTexProject.ts`](useTexProject.ts.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)
- [`src/frontend/features/workbench/useWorkbenchNotice.ts`](../workbench/useWorkbenchNotice.ts.md)
- [`src/frontend/hooks/useLatexBuild.ts`](../../hooks/useLatexBuild.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../lib/domain/latex.ts.md)

## Imported by

- [`src/frontend/features/latex/LazyLatexWorkbench.ts`](LazyLatexWorkbench.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LatexWorkbench`](#interface-LatexWorkbench) | function | ×0 | ×0 | The LaTeX project of the shown file in the workbench: Neovim over its files, the built PDF and the Pi chat drawer. | `src/frontend/features/latex/LatexWorkbench.tsx:51-63` |

<a id="interface-LatexWorkbench"></a>

**`LatexWorkbench`** · `src/frontend/features/latex/LatexWorkbench.tsx:51-63` · function · ×0 files · ×0 uses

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
