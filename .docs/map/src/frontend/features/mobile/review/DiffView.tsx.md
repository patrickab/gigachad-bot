# `src/frontend/features/mobile/review/DiffView.tsx`

A branch's changes at phone width: one card per file that opens to its unified diff, lines wrapped instead of scrolled…

## Directory

- [`src/frontend/features/mobile/review/`](../review.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/editor/diff/branchPatch.ts`](../../editor/diff/branchPatch.ts.md)
- [`src/frontend/features/editor/diff/review.ts`](../../editor/diff/review.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](../../editor/diff/useReviewSession.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/lib/diff.ts`](../../../lib/diff.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../thread/ThreadChanges.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiffView`](#interface-DiffView) | function | ×2 | ×2 | `files` undefined while loading. `canSend` false: comments wait until their receiver takes messages. | `src/frontend/features/mobile/review/DiffView.tsx:141-167` |
| [`LineCounts`](#interface-LineCounts) | function | ×0 | ×0 |  | `src/frontend/features/mobile/review/DiffView.tsx:34-41` |

<a id="interface-DiffView"></a>

**`DiffView`** · `src/frontend/features/mobile/review/DiffView.tsx:141-167` · function · ×2 files · ×2 uses

```tsx
export function DiffView({ files, review, canSend = true }: { files: BranchDiffFile[] | undefined; review: ReviewSession; canSend?: boolean })
```

`files` undefined while loading. `canSend` false: comments wait until their receiver takes messages.

<a id="interface-LineCounts"></a>

**`LineCounts`** · `src/frontend/features/mobile/review/DiffView.tsx:34-41` · function · ×0 files · ×0 uses

```tsx
export function LineCounts({ added, removed }: { added: number | null; removed: number | null })
```
