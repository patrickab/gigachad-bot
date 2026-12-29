# `src/frontend/features/mobile/review/DiffView.tsx`

Shows a branch's changes at phone width and takes line comments that are sent together as one review.

Consumes:
- The branch's changed files with their parsed patches
- The review session shared with the desktop: comments, the draft, their actions and sending

Provides:
- One collapsible card per file with a unified, wrapped diff, and a comment sheet on a tapped line
- Ends the `open_diff` interaction once the files are there
- The added and removed line counts as a small component

Facts:
- A file shows its first 300 lines until the user asks for the rest
- A card starts open only when it is the only file
- A comment is anchored to the old side on a removed line, else to the new side
- A comment whose line can no longer be located stands at the top of its file
- While the receiver takes no messages, comments can be written but not sent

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
| [`DiffView`](#interface-DiffView) | function | ×2 | ×2 | `files` is undefined while loading; `canSend` is false while the receiver takes no messages. | `src/frontend/features/mobile/review/DiffView.tsx:138-164` |
| [`LineCounts`](#interface-LineCounts) | function | ×0 | ×0 |  | `src/frontend/features/mobile/review/DiffView.tsx:31-38` |

<a id="interface-DiffView"></a>

**`DiffView`** · `src/frontend/features/mobile/review/DiffView.tsx:138-164` · function · ×2 files · ×2 uses

```tsx
export function DiffView({ files, review, canSend = true }: { files: BranchDiffFile[] | undefined; review: ReviewSession; canSend?: boolean })
```

`files` is undefined while loading; `canSend` is false while the receiver takes no messages.

<a id="interface-LineCounts"></a>

**`LineCounts`** · `src/frontend/features/mobile/review/DiffView.tsx:31-38` · function · ×0 files · ×0 uses

```tsx
export function LineCounts({ added, removed }: { added: number | null; removed: number | null })
```
