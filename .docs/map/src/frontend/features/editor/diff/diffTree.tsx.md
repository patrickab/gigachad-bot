# `src/frontend/features/editor/diff/diffTree.tsx`

The changed-files tree of the diff views, with git status, counts, a path filter and totals, following the current file

Sidebar navigation of both the folder diff and the branch diff. Chains of folders that hold only one folder are shown as a single row. While the current file of the diff changes, the list glides along so that its row stays in view.

Consumes:
- Changed files with status and line counts; null counts mark a file without a text diff
- The element that scrolls the list, inside a `nav`: the list is scrolled there and the user's input is listened for on the `nav`
- The shared file tree, which marks the active row `aria-current` and skips rows whose item object did not change

Provides:
- The `+added −removed` label used across the diff views
- A memoized tree that skips renders while its props keep their identity
- From 8 changed files on, a case-insensitive substring filter on the path; Enter opens the first match, Escape clears
- On each change of the current file, its row is kept a quarter of the list's height from the edges, as far as the list can scroll; not while a filter is typed, and without a glide under reduced motion
- A wheel, touch, press or key in the `nav` stops a running glide; the next change of the current file follows again

Invariants:
- Folder ids are `dir:<path>` and a merged row keeps the deepest folder's id: the ids passed as initially expanded must follow the same scheme
- Callers keep the file list, the selection handler and the notes map stable across renders; one unstable prop makes every arriving patch build and render the whole tree again

Facts:
- The active mark is laid over the memoized items, and only the current file's item and the folders above it are new objects: do not build `isActive` into the tree
- The glide is a spring on a motion value, not the browser's smooth scrolling, so a new destination keeps its speed
- Files without counts add zero to the totals but still count as files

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
| [`ChangeSummary`](#interface-ChangeSummary) | function | ×1 | ×1 |  | `src/frontend/features/editor/diff/diffTree.tsx:178-191` |
| [`ChangedFiles`](#interface-ChangedFiles) | constant | ×1 | ×1 | Memoized, the tree is costly to build: keep `files`, `onSelect` and `notesByPath` stable, else every arriving patch… | `src/frontend/features/editor/diff/diffTree.tsx:146-176` |
| [`LineCountLabel`](#interface-LineCountLabel) | function | ×1 | ×1 |  | `src/frontend/features/editor/diff/diffTree.tsx:33-38` |

<a id="interface-ChangeSummary"></a>

**`ChangeSummary`** · `src/frontend/features/editor/diff/diffTree.tsx:178-191` · function · ×1 files · ×1 uses

```tsx
export function ChangeSummary({ files }: { files: ChangedFile[] })
```

<a id="interface-ChangedFiles"></a>

**`ChangedFiles`** · `src/frontend/features/editor/diff/diffTree.tsx:146-176` · constant · ×1 files · ×1 uses

```tsx
export const ChangedFiles
```

Memoized, the tree is costly to build: keep `files`, `onSelect` and `notesByPath` stable, else every arriving patch
renders it again

<a id="interface-LineCountLabel"></a>

**`LineCountLabel`** · `src/frontend/features/editor/diff/diffTree.tsx:33-38` · function · ×1 files · ×1 uses

```tsx
export function LineCountLabel({ counts }: { counts: LineCounts })
```
