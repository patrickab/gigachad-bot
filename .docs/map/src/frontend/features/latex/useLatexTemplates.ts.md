# `src/frontend/features/latex/useLatexTemplates.ts`

Finds out whether a LaTeX document is a presentation, and which theme and ready-made slides it offers.

Consumes:
- The backend's template set lookup for a root document
- The workbench's notice reporter, for a failed lookup

Provides:
- A theme only for presentations; the workbench shows its slide features when a theme is present and Neovim is enabled

Facts:
- No root, a lookup still running and a failed lookup all count as no presentation
- A failed lookup is reported as a workbench notice under the source `slide templates`

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imports

- [`src/frontend/features/workbench/useWorkbenchNotice.ts`](../workbench/useWorkbenchNotice.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../lib/domain/latex.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexWorkbench.tsx`](LatexWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useLatexTemplates`](#interface-useLatexTemplates) | function | ×1 | ×1 | The template set of the LaTeX `root`, that of no presentation while it loads. A failed read goes to `report`. | `src/frontend/features/latex/useLatexTemplates.ts:15-20` |

<a id="interface-useLatexTemplates"></a>

**`useLatexTemplates`** · `src/frontend/features/latex/useLatexTemplates.ts:15-20` · function · ×1 files · ×1 uses

```ts
export function useLatexTemplates(root: string | null, report: ReportNotice): LatexTemplates
```

The template set of the LaTeX `root`, that of no presentation while it loads. A failed read goes to `report`.
