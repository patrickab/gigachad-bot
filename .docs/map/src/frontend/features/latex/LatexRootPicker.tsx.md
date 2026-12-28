# `src/frontend/features/latex/LatexRootPicker.tsx`

List shown in place of the PDF when a LaTeX file has candidates but no known root document, to choose which file builds.

Consumes:
- Candidate root files the backend found for the shown file

Provides:
- Runs the caller's choice once at a time and shows its failure below the list

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexWorkbench.tsx`](LatexWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LatexRootPicker`](#interface-LatexRootPicker) | function | ×1 | ×1 |  | `src/frontend/features/latex/LatexRootPicker.tsx:8-33` |

<a id="interface-LatexRootPicker"></a>

**`LatexRootPicker`** · `src/frontend/features/latex/LatexRootPicker.tsx:8-33` · function · ×1 files · ×1 uses

```tsx
export function LatexRootPicker({ folder, candidates, onChoose }: {
  folder: string
  candidates: string[]
  onChoose: (root: string) => Promise<void>
})
```
