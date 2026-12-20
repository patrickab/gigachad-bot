# `src/frontend/features/latex/AddSlide.tsx`

The LaTeX workbench's "Add slide" picker: slide primitives by group, the highlighted one previewed.

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imports

- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../lib/domain/latex.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexWorkbench.tsx`](LatexWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AddSlide`](#interface-AddSlide) | function | ×1 | ×1 | The top bar's "Add slide" button: a filterable list of the presentation's slide primitives by group, the highlighted… | `src/frontend/features/latex/AddSlide.tsx:22-53` |

<a id="interface-AddSlide"></a>

**`AddSlide`** · `src/frontend/features/latex/AddSlide.tsx:22-53` · function · ×1 files · ×1 uses

```tsx
export function AddSlide({ theme, primitives, onInsert }: { theme: string; primitives: LatexPrimitive[]; onInsert: (text: string) => boolean })
```

The top bar's "Add slide" button: a filterable list of the presentation's slide primitives by group, the highlighted one rendered in the preview window, the picked one goes to `onInsert`, the list stays open when it returns false.
