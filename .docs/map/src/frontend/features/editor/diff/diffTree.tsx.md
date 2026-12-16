# `src/frontend/features/editor/diff/diffTree.tsx`

?

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../../../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](FileSection.tsx.md)
- [`src/frontend/features/factory/TaskDiff.tsx`](../../factory/TaskDiff.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChangeSummary`](#interface-ChangeSummary) | function | ×2 | ×2 | Pull-request style totals: changed files, then added and removed lines. | `src/frontend/features/editor/diff/diffTree.tsx:78-84` |
| [`ChangedFiles`](#interface-ChangedFiles) | function | ×2 | ×2 |  | `src/frontend/features/editor/diff/diffTree.tsx:70-75` |
| [`LineCountLabel`](#interface-LineCountLabel) | function | ×1 | ×1 |  | `src/frontend/features/editor/diff/diffTree.tsx:18-23` |

<a id="interface-ChangeSummary"></a>

**`ChangeSummary`** · `src/frontend/features/editor/diff/diffTree.tsx:78-84` · function · ×2 files · ×2 uses

```tsx
export function ChangeSummary({ files }: { files: ChangedFile[] })
```

Pull-request style totals: changed files, then added and removed lines.

<a id="interface-ChangedFiles"></a>

**`ChangedFiles`** · `src/frontend/features/editor/diff/diffTree.tsx:70-75` · function · ×2 files · ×2 uses

```tsx
export function ChangedFiles({ files, activePath, onSelect, root, notesByPath }: {
  files: ChangedFile[]; activePath: string | null; onSelect: (path: string) => void; root: string; notesByPath: Map<string, ReviewNote[]>
})
```

<a id="interface-LineCountLabel"></a>

**`LineCountLabel`** · `src/frontend/features/editor/diff/diffTree.tsx:18-23` · function · ×1 files · ×1 uses

```tsx
export function LineCountLabel({ counts }: { counts: LineCounts })
```
