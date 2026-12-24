# `src/frontend/features/editor/diff/LazyDiffViewer.ts`

Loads the code review views (folder diff, branch diff) on demand, in the browser only

Keeps the diff and review interface out of the start page's bundle.

Provides:
- The folder diff and the branch diff as separately loaded components without server rendering

Invariants:
- It must stay a module of its own: a static import of either view pulls the diff and review code into the start page's bundle

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyDiffViewer`](#interface-LazyDiffViewer) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surface in the start page's… | `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` |

<a id="interface-LazyDiffViewer"></a>

**`LazyDiffViewer`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyDiffViewer
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surface in the start page's bundle.
