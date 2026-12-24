# `src/frontend/features/latex/useLatexTemplates.ts`

Finds out whether a LaTeX document is a presentation, and which theme and ready-made slides it offers.

Consumes:
- The backend's template set lookup for a root document

Provides:
- A theme only for presentations; the workbench shows its slide features when a theme is present and Neovim is enabled

Facts:
- No root, a lookup still running and a failed lookup all count as no presentation, so a failure is silent

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imports

- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../lib/domain/latex.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexWorkbench.tsx`](LatexWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useLatexTemplates`](#interface-useLatexTemplates) | function | ×1 | ×1 | The template set of the LaTeX `root`: its theme and slide primitives when it is a presentation. | `src/frontend/features/latex/useLatexTemplates.ts:16-18` |

<a id="interface-useLatexTemplates"></a>

**`useLatexTemplates`** · `src/frontend/features/latex/useLatexTemplates.ts:16-18` · function · ×1 files · ×1 uses

```ts
export function useLatexTemplates(root: string | null): LatexTemplates
```

The template set of the LaTeX `root`: its theme and slide primitives when it is a presentation.

- Read again whenever `root` changes, until the answer comes the root counts as no presentation
- No root, or a read that failed, is no presentation
