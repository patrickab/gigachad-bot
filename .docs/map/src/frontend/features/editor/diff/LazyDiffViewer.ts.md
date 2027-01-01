# `src/frontend/features/editor/diff/LazyDiffViewer.ts`

Loads the code review views (folder diff, branch diff) on demand, in the browser only.

Keeps the diff and review interface out of the start page's bundle.

Provides:
- The folder diff (`DiffViewer`) and the branch diff (`DiffSurface` itself) as separately loaded components without server rendering

Invariants:
- It must stay a module of its own: a static import of either view in code the start page loads pulls the diff and review code into its bundle; the factory task view, itself loaded on demand, imports `DiffSurface` statically

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/features/editor/diff/DiffSurface.tsx`](DiffSurface.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../../pi/useThreadWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyDiffViewer`](#interface-LazyDiffViewer) | constant | ×2 | ×2 |  | `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` |
| [`LazyBranchDiff`](#interface-LazyBranchDiff) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/LazyDiffViewer.ts:11-14` |

<a id="interface-LazyDiffViewer"></a>

**`LazyDiffViewer`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` · constant · ×2 files · ×2 uses

```ts
export const LazyDiffViewer
```

<a id="interface-LazyBranchDiff"></a>

**`LazyBranchDiff`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:11-14` · constant · ×1 files · ×1 uses

```ts
export const LazyBranchDiff
```
