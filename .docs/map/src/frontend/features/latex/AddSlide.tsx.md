# `src/frontend/features/latex/AddSlide.tsx`

Picker in the LaTeX workbench's top bar for adding a ready-made slide to a presentation, with a rendered preview.

Shown only for LaTeX roots that are presentations. The user searches the theme's slide primitives (ready-made frame snippets), which are listed by group, sees the highlighted one rendered, and the picked snippet's text goes to the workbench, which inserts it through Neovim.

Consumes:
- Slide primitives and theme of the presentation, as the backend's template set lists them
- Preview images served by the backend per theme, primitive and preview version

Provides:
- Hands the picked primitive's text to the caller; the list stays open when the caller answers false

Invariants:
- Groups and primitives keep the order the backend gives

State:
- Preview URLs that failed to load, in component state; they show no preview window until remount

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
