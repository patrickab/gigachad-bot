# `src/frontend/features/mobile/review`

?

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                     | Description |
| ---------------------------------------- | --- |
| [`DiffView.tsx`](review/DiffView.tsx.md) | A branch's changes at phone width: one card per file that opens to its unified diff, lines wrapped. A tap on a line… |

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
