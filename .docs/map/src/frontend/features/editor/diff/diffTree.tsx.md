# `src/frontend/features/editor/diff/diffTree.tsx`

The changed-files tree of the diff views, with git status, line counts, note counts, a path filter and totals

Sidebar navigation of both the folder diff and the branch diff. Chains of folders that hold only one folder are shown as a single row.

Consumes:
- Changed files with status and line counts; null counts mark a file without a text diff

Provides:
- The `+added −removed` label used across the diff views
- A memoized tree that skips renders while its props keep their identity
- From 8 changed files on, a case-insensitive substring filter on the path; Enter opens the first match, Escape clears

Invariants:
- Folder ids are `dir:<path>` and a merged row keeps the deepest folder's id: the ids passed as initially expanded must follow the same scheme
- Callers keep the file list, the selection handler and the notes map stable across renders; one unstable prop makes every arriving patch render the whole tree again

Facts:
- Files without counts add zero to the totals but still count as files
- The tree is rebuilt on each render of the component, finding each folder by a scan of its siblings

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../../../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffSurface.tsx`](DiffSurface.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](FileSection.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChangeSummary`](#interface-ChangeSummary) | function | ×1 | ×1 | Pull-request style totals: changed files, added and removed lines, and a bar of their shares. | `src/frontend/features/editor/diff/diffTree.tsx:116-129` |
| [`ChangedFiles`](#interface-ChangedFiles) | constant | ×1 | ×1 | Memoized: renders again only when a prop changes, so arriving patches skip the tree. | `src/frontend/features/editor/diff/diffTree.tsx:83-113` |
| [`LineCountLabel`](#interface-LineCountLabel) | function | ×1 | ×1 |  | `src/frontend/features/editor/diff/diffTree.tsx:30-35` |

<a id="interface-ChangeSummary"></a>

**`ChangeSummary`** · `src/frontend/features/editor/diff/diffTree.tsx:116-129` · function · ×1 files · ×1 uses

```tsx
export function ChangeSummary({ files }: { files: ChangedFile[] })
```

Pull-request style totals: changed files, added and removed lines, and a bar of their shares.

<a id="interface-ChangedFiles"></a>

**`ChangedFiles`** · `src/frontend/features/editor/diff/diffTree.tsx:83-113` · constant · ×1 files · ×1 uses

```tsx
export const ChangedFiles
```

Memoized: renders again only when a prop changes, so arriving patches skip the tree.

<a id="interface-LineCountLabel"></a>

**`LineCountLabel`** · `src/frontend/features/editor/diff/diffTree.tsx:30-35` · function · ×1 files · ×1 uses

```tsx
export function LineCountLabel({ counts }: { counts: LineCounts })
```
