# `src/frontend/features/latex`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                      | Description |
| --------------------------------------------------------- | --- |
| [`present/`](latex/present.md)                            | ? |
| [`AddSlide.tsx`](latex/AddSlide.tsx.md)                   | Picker in the LaTeX workbench's top bar for adding a ready-made slide to a presentation, with a rendered preview. |
| [`DownloadPdfButton.tsx`](latex/DownloadPdfButton.tsx.md) | Button in the LaTeX workbench that saves the built PDF under the document's own name. |
| [`LatexBuildStatus.tsx`](latex/LatexBuildStatus.tsx.md)   | Top bar indicator of the LaTeX build: building, built or failed, with the TeX errors and log tail on click. |
| [`LatexPdfPane.tsx`](latex/LatexPdfPane.tsx.md)           | PDF side of the LaTeX workbench: shows the built document and swaps in new builds without losing the reader's place. |
| [`LatexRootPicker.tsx`](latex/LatexRootPicker.tsx.md)     | List shown in place of the PDF when a LaTeX file has no known root document, to choose which file builds. |
| [`LatexWorkbench.tsx`](latex/LatexWorkbench.tsx.md)       | The desktop LaTeX workbench: Neovim over a project's files beside its live-built PDF, with a chat about the project. |
| [`LazyLatexWorkbench.ts`](latex/LazyLatexWorkbench.ts.md) | Loads the LaTeX workbench on demand so its code stays out of the start page's bundle. |
| [`useLatexTemplates.ts`](latex/useLatexTemplates.ts.md)   | Finds out whether a LaTeX document is a presentation, and which theme and ready-made slides it offers. |
| [`useSynctex.ts`](latex/useSynctex.ts.md)                 | Lookups between LaTeX source lines and spots in the built PDF, both ways, plus where to insert the next slide. |
| [`useTexProject.ts`](latex/useTexProject.ts.md)           | Reads which LaTeX project a file belongs to: its folder, its root document, or the files that could be the root. |

## Entry points

- [`src/frontend/features/latex/LatexWorkbench.tsx`](latex/LatexWorkbench.tsx.md) — Desktop LaTeX workbench tab

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/pdf/`](../components/content/pdf.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/features/workbench/`](workbench.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)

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
