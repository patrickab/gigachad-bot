# `src/frontend/features/latex/LatexRootPicker.tsx`

?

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
| [`LatexRootPicker`](#interface-LatexRootPicker) | function | ×1 | ×1 | The PDF pane of a file no root was found for: the files that could be its root, named relative to its `folder`.… | `src/frontend/features/latex/LatexRootPicker.tsx:11-36` |

<a id="interface-LatexRootPicker"></a>

**`LatexRootPicker`** · `src/frontend/features/latex/LatexRootPicker.tsx:11-36` · function · ×1 files · ×1 uses

```tsx
export function LatexRootPicker({ folder, candidates, onChoose }: {
  folder: string
  candidates: string[]
  onChoose: (root: string) => Promise<void>
})
```

The PDF pane of a file no root was found for: the files that could be its root, named relative to its `folder`.
Choosing one goes to `onChoose`, a failure shows below the list.
