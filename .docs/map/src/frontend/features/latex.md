# `src/frontend/features/latex`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                      | Description |
| --------------------------------------------------------- | --- |
| [`present/`](latex/present.md)                            | ? |
| [`AddSlide.tsx`](latex/AddSlide.tsx.md)                   | ? |
| [`DownloadPdfButton.tsx`](latex/DownloadPdfButton.tsx.md) | ? |
| [`LatexBuildStatus.tsx`](latex/LatexBuildStatus.tsx.md)   | ? |
| [`LatexPdfPane.tsx`](latex/LatexPdfPane.tsx.md)           | ? |
| [`LatexRootPicker.tsx`](latex/LatexRootPicker.tsx.md)     | ? |
| [`LatexWorkbench.tsx`](latex/LatexWorkbench.tsx.md)       | ? |
| [`LazyLatexWorkbench.ts`](latex/LazyLatexWorkbench.ts.md) | ? |
| [`latexBuild.ts`](latex/latexBuild.ts.md)                 | Run `build` one at a time. The returned trigger resolves once a build that started after the call has finished. |
| [`useLatexBuild.ts`](latex/useLatexBuild.ts.md)           | ? |
| [`useLatexTemplates.ts`](latex/useLatexTemplates.ts.md)   | ? |
| [`useSynctex.ts`](latex/useSynctex.ts.md)                 | ? |
| [`useTexProject.ts`](latex/useTexProject.ts.md)           | ? |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/pdf/`](../components/content/pdf.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/features/workbench/`](workbench.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/backend/`](../lib/backend.md)
- [`src/frontend/lib/backend/api/`](../lib/backend/api.md)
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
