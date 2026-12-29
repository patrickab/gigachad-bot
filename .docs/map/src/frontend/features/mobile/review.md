# `src/frontend/features/mobile/review`

Shows a branch's changes at phone width, for reading and reviewing them file by file and line by line.

The phone's task and thread screens use it to show what a branch changed. Each file is a card that opens to its unified diff with wrapped lines. The caller passes in the review that taps on lines work with, and says whether its receiver takes messages at the moment.

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                     | Description |
| ---------------------------------------- | --- |
| [`DiffView.tsx`](review/DiffView.tsx.md) | Shows a branch's changes at phone width and takes line comments that are sent together as one review. |

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/editor/diff/`](../editor/diff.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)

## Imported by

- [`src/frontend/features/mobile/factory/`](factory.md)
- [`src/frontend/features/mobile/thread/`](thread.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiffView`](review/DiffView.tsx.md#interface-DiffView) | function | ×2 | ×2 | `files` is undefined while loading; `canSend` is false while the receiver takes no messages. | `src/frontend/features/mobile/review/DiffView.tsx:138-164` |

**`DiffView`** · `src/frontend/features/mobile/review/DiffView.tsx:138-164` · function · ×2 files · ×2 uses

```tsx
export function DiffView({ files, review, canSend = true }: { files: BranchDiffFile[] | undefined; review: ReviewSession; canSend?: boolean })
```

`files` is undefined while loading; `canSend` is false while the receiver takes no messages.
