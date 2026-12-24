# `src/frontend/features/latex/LazyLatexWorkbench.ts`

Loads the LaTeX workbench on demand so its code stays out of the start page's bundle.

Provides:
- The LaTeX workbench as a client-only component fetched when first rendered

Invariants:
- Importing the workbench statically instead puts it in the start page's bundle

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imports

- [`src/frontend/features/latex/LatexWorkbench.tsx`](LatexWorkbench.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyLatexWorkbench`](#interface-LazyLatexWorkbench) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the LaTeX workbench in the start page's bundle. | `src/frontend/features/latex/LazyLatexWorkbench.ts:6-9` |

<a id="interface-LazyLatexWorkbench"></a>

**`LazyLatexWorkbench`** · `src/frontend/features/latex/LazyLatexWorkbench.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyLatexWorkbench
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the LaTeX workbench in the start page's bundle.
