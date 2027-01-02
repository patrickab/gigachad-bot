# `src/frontend/features/mobile/thread/ThreadChanges.tsx`

The phone view of an agent thread's worktree: its state, merge and review actions, preview and diff with comments.

Consumes:
- The thread's shared workspace state and its branch diff
- The workspace rules shared with the desktop (status, offered actions, action requests and labels) and its merge steps
- The editor's stored review notes, under `workspace-diff:<threadId>`
- The thread's shared follow-up sender, for review comments

Provides:
- Review and merge actions, a merge asking for confirmation first
- A diff reread when a turn ends, whose review comments are sent to the thread's agent: as steering while a turn runs, else as a new turn

Facts:
- A landed or released workspace shows only its card, without a diff or preview
- Comments the engine cannot take yet are held by the follow-up sender and go out later; this view does not show that

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/editor/diff/review.ts`](../../editor/diff/review.ts.md)
- [`src/frontend/features/editor/diff/useBranchDiff.ts`](../../editor/diff/useBranchDiff.ts.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](../review/DiffView.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](../../threads/WorkspaceSteps.tsx.md)
- [`src/frontend/features/threads/mergeSteps.ts`](../../threads/mergeSteps.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](../../threads/useThreadFollowUps.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](ThreadScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadChanges`](#interface-ThreadChanges) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadChanges.tsx:81-95` |

<a id="interface-ThreadChanges"></a>

**`ThreadChanges`** · `src/frontend/features/mobile/thread/ThreadChanges.tsx:81-95` · function · ×1 files · ×1 uses

```tsx
export function ThreadChanges({ threadId, isRunning, onPreview }: { threadId: string; isRunning: boolean; onPreview: () => void })
```
