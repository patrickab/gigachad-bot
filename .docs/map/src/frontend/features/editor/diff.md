# `src/frontend/features/editor/diff`

?

## Parent

- [`src/frontend/features/editor/`](../editor.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`DiffViewer.tsx`](diff/DiffViewer.tsx.md)               | The workspace's folder diff: changed files, inline line notes and the review they form. |
| [`FileSection.tsx`](diff/FileSection.tsx.md)             | ? |
| [`LazyDiffViewer.ts`](diff/LazyDiffViewer.ts.md)         | ? |
| [`ReviewAnnotations.tsx`](diff/ReviewAnnotations.tsx.md) | ? |
| [`diffSelection.ts`](diff/diffSelection.ts.md)           | ? |
| [`diffTree.tsx`](diff/diffTree.tsx.md)                   | ? |
| [`review.ts`](diff/review.ts.md)                         | ? |
| [`useDiffLayout.ts`](diff/useDiffLayout.ts.md)           | ? |
| [`useDiffNeovim.ts`](diff/useDiffNeovim.ts.md)           | Opens one changed file of a root in Neovim against HEAD, from the diff view. |
| [`useDiffScroll.ts`](diff/useDiffScroll.ts.md)           | ? |
| [`useReviewSession.ts`](diff/useReviewSession.ts.md)     | A diff's review session: persisted line notes, the open draft, and delivery of the formatted review to a target or the… |
| [`useRootDiff.ts`](diff/useRootDiff.ts.md)               | Polls the changed files of a root and fetches each file's patch whenever its stamp changes. |

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../../components/ui/file-tree.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/settings/`](../../lib/settings.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/factory/`](../factory.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FilePatch`](diff/useRootDiff.ts.md#interface-FilePatch) | type | ×3 | ×3 |  | `src/frontend/features/editor/diff/useRootDiff.ts:9` |
| [`ReviewNote`](diff/review.ts.md#interface-ReviewNote) | interface | ×2 | ×2 |  | `src/frontend/features/editor/diff/review.ts:20-23` |
| [`Annotations`](diff/ReviewAnnotations.tsx.md#interface-Annotations) | function | ×1 | ×1 | Notes after one line, an open editor replaces the note it edits. | `src/frontend/features/editor/diff/ReviewAnnotations.tsx:64-74` |
| [`ChangeSummary`](diff/diffTree.tsx.md#interface-ChangeSummary) | function | ×1 | ×1 | Pull-request style totals: changed files, then added and removed lines. | `src/frontend/features/editor/diff/diffTree.tsx:78-84` |
| [`ChangedFiles`](diff/diffTree.tsx.md#interface-ChangedFiles) | function | ×1 | ×1 |  | `src/frontend/features/editor/diff/diffTree.tsx:70-75` |
| [`Draft`](diff/useReviewSession.ts.md#interface-Draft) | type | ×1 | ×2 | New note when noteId is null, otherwise an existing note. | `src/frontend/features/editor/diff/useReviewSession.ts:17` |
| [`FileSection`](diff/FileSection.tsx.md#interface-FileSection) | constant | ×1 | ×1 | One file of the diff, props are primitives or stable references so unchanged files skip re-rendering. | `src/frontend/features/editor/diff/FileSection.tsx:89-119` |
| [`LAYOUTS`](diff/useDiffLayout.ts.md#interface-LAYOUTS) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/useDiffLayout.ts:4` |
| [`LazyDiffViewer`](diff/LazyDiffViewer.ts.md#interface-LazyDiffViewer) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surface in the start page's… | `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` |
| [`NO_NOTES`](diff/useReviewSession.ts.md#interface-NO_NOTES) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/useReviewSession.ts:26` |
| [`ReviewActions`](diff/useReviewSession.ts.md#interface-ReviewActions) | type | ×1 | ×1 |  | `src/frontend/features/editor/diff/useReviewSession.ts:19-24` |
| [`ReviewTarget`](diff/useReviewSession.ts.md#interface-ReviewTarget) | type | ×1 | ×1 | Review delivery callback and receiver availability, `format` replaces `formatReview` as the sent text. | `src/frontend/features/editor/diff/useReviewSession.ts:14` |
| [`selectedComment`](diff/diffSelection.ts.md#interface-selectedComment) | function | ×1 | ×1 | Capture code only, excluding gutters and comments, within one file and split-view side. | `src/frontend/features/editor/diff/diffSelection.ts:7-42` |
| [`useDiffLayout`](diff/useDiffLayout.ts.md#interface-useDiffLayout) | function | ×1 | ×1 | The per-user `diff_layout` setting, with auto resolved from the pane's width. | `src/frontend/features/editor/diff/useDiffLayout.ts:9-20` |
| [`useDiffScroll`](diff/useDiffScroll.ts.md#interface-useDiffScroll) | function | ×1 | ×1 | Scroll-tracked file selection over the per-file sections inside `container`; `blocked` pauses tracking. | `src/frontend/features/editor/diff/useDiffScroll.ts:21-56` |
| [`useReviewSession`](diff/useReviewSession.ts.md#interface-useReviewSession) | function | ×1 | ×1 | Persisted notes of `root`, the open draft, and delivery to `review` or the clipboard. | `src/frontend/features/editor/diff/useReviewSession.ts:29-81` |

**`FilePatch`** · `src/frontend/features/editor/diff/useRootDiff.ts:9` · type · ×3 files · ×3 uses

```ts
export type FilePatch
```

**`ReviewNote`** · `src/frontend/features/editor/diff/review.ts:20-23` · interface · ×2 files · ×2 uses

```ts
export interface ReviewNote extends NoteAnchor
```

**`Annotations`** · `src/frontend/features/editor/diff/ReviewAnnotations.tsx:64-74` · function · ×1 files · ×1 uses

```tsx
export function Annotations({ notes, draft, showNewDraft, outdated, actions, className }: {
  notes: ReviewNote[]; draft: Draft | null; showNewDraft: boolean; outdated: boolean; actions: ReviewActions; className: string
})
```

Notes after one line, an open editor replaces the note it edits.

**`ChangeSummary`** · `src/frontend/features/editor/diff/diffTree.tsx:78-84` · function · ×1 files · ×1 uses

```tsx
export function ChangeSummary({ files }: { files: ChangedFile[] })
```

Pull-request style totals: changed files, then added and removed lines.

**`ChangedFiles`** · `src/frontend/features/editor/diff/diffTree.tsx:70-75` · function · ×1 files · ×1 uses

```tsx
export function ChangedFiles({ files, activePath, onSelect, root, notesByPath }: {
  files: ChangedFile[]; activePath: string | null; onSelect: (path: string) => void; root: string; notesByPath: Map<string, ReviewNote[]>
})
```

**`Draft`** · `src/frontend/features/editor/diff/useReviewSession.ts:17` · type · ×1 files · ×2 uses

```ts
export type Draft
```

New note when noteId is null, otherwise an existing note.

**`FileSection`** · `src/frontend/features/editor/diff/FileSection.tsx:89-119` · constant · ×1 files · ×1 uses

```tsx
export const FileSection
```

One file of the diff, props are primitives or stable references so unchanged files skip re-rendering.

**`LAYOUTS`** · `src/frontend/features/editor/diff/useDiffLayout.ts:4` · constant · ×1 files · ×1 uses

```ts
export const LAYOUTS
```

**`LazyDiffViewer`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyDiffViewer
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surface in the start page's bundle.

**`NO_NOTES`** · `src/frontend/features/editor/diff/useReviewSession.ts:26` · constant · ×1 files · ×1 uses

```ts
export const NO_NOTES: ReviewNote[]
```

**`ReviewActions`** · `src/frontend/features/editor/diff/useReviewSession.ts:19-24` · type · ×1 files · ×1 uses

```ts
export type ReviewActions
```

**`ReviewTarget`** · `src/frontend/features/editor/diff/useReviewSession.ts:14` · type · ×1 files · ×1 uses

```ts
export type ReviewTarget
```

Review delivery callback and receiver availability, `format` replaces `formatReview` as the sent text.

**`selectedComment`** · `src/frontend/features/editor/diff/diffSelection.ts:7-42` · function · ×1 files · ×1 uses

```ts
export function selectedComment(container: HTMLElement, patches: Record<string, FilePatch>): SelectedComment | null
```

Capture code only, excluding gutters and comments, within one file and split-view side.

**`useDiffLayout`** · `src/frontend/features/editor/diff/useDiffLayout.ts:9-20` · function · ×1 files · ×1 uses

```ts
export function useDiffLayout(container: RefObject<HTMLElement | null>)
```

The per-user `diff_layout` setting, with auto resolved from the pane's width.

**`useDiffScroll`** · `src/frontend/features/editor/diff/useDiffScroll.ts:21-56` · function · ×1 files · ×1 uses

```ts
export function useDiffScroll(container: RefObject<HTMLElement | null>, files: RootDiffFiles["files"], blocked: boolean)
```

Scroll-tracked file selection over the per-file sections inside `container`; `blocked` pauses tracking.

**`useReviewSession`** · `src/frontend/features/editor/diff/useReviewSession.ts:29-81` · function · ×1 files · ×1 uses

```ts
export function useReviewSession(root: string, review: ReviewTarget | undefined, files: RootDiffFiles["files"], patches: Record<string, FilePatch>)
```

Persisted notes of `root`, the open draft, and delivery to `review` or the clipboard.
