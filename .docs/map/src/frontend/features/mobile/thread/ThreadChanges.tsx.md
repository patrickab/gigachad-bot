# `src/frontend/features/mobile/thread/ThreadChanges.tsx`

The Changes view of a phone thread: the state of its workspace, the actions the factory accepts now (the desktop's…

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/editor/diff/branchPatch.ts`](../../editor/diff/branchPatch.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](../../editor/diff/useReviewSession.ts.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](../review/DiffView.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../../pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../threads/threadWorkspace.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](ThreadScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadChanges`](#interface-ThreadChanges) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadChanges.tsx:106-115` |

<a id="interface-ThreadChanges"></a>

**`ThreadChanges`** · `src/frontend/features/mobile/thread/ThreadChanges.tsx:106-115` · function · ×1 files · ×1 uses

```tsx
export function ThreadChanges({ threadId, isRunning, onPreview }: { threadId: string; isRunning: boolean; onPreview: () => void })
```
