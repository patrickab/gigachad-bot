# `src/frontend/features/mobile/thread/ThreadChanges.tsx`

The phone view of an agent thread's worktree: its state, merge and review actions, preview and diff with comments.

Consumes:
- The thread's shared workspace state and its branch diff
- The desktop workspace control's rules (status, offered actions, action requests and labels), imported from its component file

Provides:
- Review and merge actions, a merge asking for confirmation first
- A diff reread when a turn ends, whose review comments are sent to the thread's agent

Facts:
- A landed or released workspace shows only its card, without a diff or preview
- Importing from the desktop `ThreadWorkspaceControls.tsx` also bundles that component's popover and its animation library into the phone thread page

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/editor/diff/useBranchDiff.ts`](../../editor/diff/useBranchDiff.ts.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](../review/DiffView.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](../../threads/WorkspaceSteps.tsx.md)
- [`src/frontend/features/threads/mergeSteps.ts`](../../threads/mergeSteps.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../threads/threadWorkspace.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](ThreadScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadChanges`](#interface-ThreadChanges) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadChanges.tsx:87-101` |

<a id="interface-ThreadChanges"></a>

**`ThreadChanges`** · `src/frontend/features/mobile/thread/ThreadChanges.tsx:87-101` · function · ×1 files · ×1 uses

```tsx
export function ThreadChanges({ threadId, isRunning, onPreview }: { threadId: string; isRunning: boolean; onPreview: () => void })
```
