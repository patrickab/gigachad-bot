# `src/frontend/features/latex`

The desktop LaTeX workbench: edit a LaTeX project beside its live-built PDF, add slides and present the deck.

It fills the app's shared workbench frame (editor, side pane, chat) with what LaTeX needs. A LaTeX project is a folder with a root document, the file that gets compiled; the user can edit the `.tex`, `.bib`, `.sty` and `.cls` files of the project, but the root is what builds. Documents recognised as presentations also get ready-made slides to insert; the presentation mode is there for any project with a root, once a PDF is built.

When a file opens, `useTexProject.ts` asks the backend for its project, and `LatexRootPicker.tsx` lets the user choose when the root is unknown and the backend found files that could be it. `LatexWorkbench.tsx` builds the root on open and after changes in the folder, except to build output, `.git`, `node_modules` and editor scratch files, and `LatexPdfPane.tsx` swaps in the new PDF at the same reading position. `useSynctex.ts` links the two sides through SyncTeX, TeX's record of which source line produced which spot in the PDF, and `LatexComments.tsx` uses it to send comments on PDF passages to the project's chat, named by their source lines. A failed build keeps the last good PDF and shows its errors in the top bar; a new PDF that cannot be loaded replaces the shown one with its load error.

## Boundaries

- Start page code loads the workbench only through `LazyLatexWorkbench.ts`: a static import puts it in the start page's bundle
- Builds, project detection, slide templates and SyncTeX lookups run on the backend; nothing here compiles LaTeX

## Where to change

- Change when the document builds or what the workbench's top bar offers: `src/frontend/features/latex/LatexWorkbench.tsx`
- Change jumping between source and PDF, or where a new slide is inserted: `src/frontend/features/latex/LatexPdfPane.tsx`, `src/frontend/features/latex/useSynctex.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                      | Description |
| --------------------------------------------------------- | --- |
| [`present/`](latex/present.md)                            | Presents a built LaTeX slide deck: full-screen audience window and presenter view with notes and timer. |
| [`AddSlide.tsx`](latex/AddSlide.tsx.md)                   | Picker in the LaTeX workbench's top bar for adding a ready-made slide to a presentation, with a rendered preview. |
| [`DownloadPdfButton.tsx`](latex/DownloadPdfButton.tsx.md) | Button in the LaTeX workbench that saves the built PDF under the document's own name. |
| [`LatexBuildStatus.tsx`](latex/LatexBuildStatus.tsx.md)   | Top bar indicator of the LaTeX build: building, built or failed, with the TeX errors and log tail on click. |
| [`LatexComments.tsx`](latex/LatexComments.tsx.md)         | Comments and questions on the built PDF of a LaTeX project: they go to the project's chat, named by the source lines… |
| [`LatexPdfPane.tsx`](latex/LatexPdfPane.tsx.md)           | PDF side of the LaTeX workbench: shows the built document and swaps in new builds without losing the reader's place. |
| [`LatexRootPicker.tsx`](latex/LatexRootPicker.tsx.md)     | List shown in place of the PDF when a LaTeX file has candidates but no known root document, to choose which file builds. |
| [`LatexWorkbench.tsx`](latex/LatexWorkbench.tsx.md)       | The desktop LaTeX workbench: Neovim over a project's files beside its live-built PDF, with a chat about the project. |
| [`LazyLatexWorkbench.ts`](latex/LazyLatexWorkbench.ts.md) | Loads the LaTeX workbench on demand so its code stays out of the start page's bundle. |
| [`useLatexTemplates.ts`](latex/useLatexTemplates.ts.md)   | Finds out whether a LaTeX document is a presentation, and which theme and ready-made slides it offers. |
| [`useSynctex.ts`](latex/useSynctex.ts.md)                 | Lookups between LaTeX source lines and spots in the built PDF, both ways, plus where to insert the next slide. |
| [`useTexProject.ts`](latex/useTexProject.ts.md)           | Reads which LaTeX project a file belongs to: its folder, its root document, or the files that could be the root. |

## Entry points

- [`src/frontend/features/latex/LatexWorkbench.tsx`](latex/LatexWorkbench.tsx.md) — Desktop LaTeX workbench tab

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/passages/`](../components/content/passages.md)
- [`src/frontend/components/content/pdf/`](../components/content/pdf.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/features/workbench/`](workbench.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/perf/`](../lib/perf.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/app/present/`](../app/present.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyLatexWorkbench`](latex/LazyLatexWorkbench.ts.md#interface-LazyLatexWorkbench) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the LaTeX workbench in the start page's bundle. | `src/frontend/features/latex/LazyLatexWorkbench.ts:6-9` |
| [`parsePresentQuery`](latex/present/presentParams.ts.md#interface-parsePresentQuery) | function | ×1 | ×1 | The presentation window a `/present` query string describes, null when it is incomplete. | `src/frontend/features/latex/present/presentParams.ts:23-30` |

**`LazyLatexWorkbench`** · `src/frontend/features/latex/LazyLatexWorkbench.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyLatexWorkbench
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the LaTeX workbench in the start page's bundle.

**`parsePresentQuery`** · `src/frontend/features/latex/present/presentParams.ts:23-30` · function · ×1 files · ×1 uses

```ts
export function parsePresentQuery(search: string): PresentParams | null
```

The presentation window a `/present` query string describes, null when it is incomplete.
