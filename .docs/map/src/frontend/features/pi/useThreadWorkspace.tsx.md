# `src/frontend/features/pi/useThreadWorkspace.tsx`

Adds a thread's workspace controls to the composer and a Diff tab for reviewing the agent's changes.

A thread can work in its own workspace, a separate checkout with its own branch. This shows that workspace beside the composer and lets the user read the changes, comment on them and send the comments to the agent as one message. Without an open worktree the tab shows the uncommitted changes of the checkout the session works in.

Consumes:
- The thread's shared workspace state and the repository the session lies in
- The backend's workspace diff: the checkout with uncommitted changes, against where the branch left its target or against the workspace's start commit
- Sending to the thread, through which review comments go
- The editor of the checkout diff, saved under an id of the thread before the Diff tab closes (`features/editor/openDocuments`)

Provides:
- The composer controls, and the Diff panel while it is open
- Review comments that steer a running turn, else go as a new prompt

Invariants:
- A landed or released workspace shows no branch diff: the tab falls back to the checkout's diff
- A checkout diff with a file open in the editor stays shown, also when a worktree opens meanwhile, as a switch would drop unsaved text
- Review comments are stored per thread, as other sessions show the same checkout

State:
- The Diff tab's open state is a counter: null is closed, each raise brings the tab to the front
- The checkout whose diff is being edited

Facts:
- The branch diff is live while it shows: it is read again when files or commits of the workspace change, and polled when the folder is unwatched or a read failed
- While a new diff loads, and when that fails, the files already shown stay
- Closing the Diff tab, from the composer button or from the panel, first saves a file edited in the checkout diff, and the tab stays open when that cannot be stored

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/diff/LazyDiffViewer.ts`](../editor/diff/LazyDiffViewer.ts.md)
- [`src/frontend/features/editor/diff/ReviewAnnotations.tsx`](../editor/diff/ReviewAnnotations.tsx.md)
- [`src/frontend/features/editor/diff/review.ts`](../editor/diff/review.ts.md)
- [`src/frontend/features/editor/diff/useBranchDiff.ts`](../editor/diff/useBranchDiff.ts.md)
- [`src/frontend/features/editor/openDocuments.ts`](../editor/openDocuments.ts.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](../threads/useThreadFollowUps.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadWorkspace`](#interface-useThreadWorkspace) | function | ×1 | ×1 |  | `src/frontend/features/pi/useThreadWorkspace.tsx:111-135` |
| [`ThreadWorkspace`](#interface-ThreadWorkspace) | interface | ×0 | ×0 |  | `src/frontend/features/pi/useThreadWorkspace.tsx:26-31` |

<a id="interface-useThreadWorkspace"></a>

**`useThreadWorkspace`** · `src/frontend/features/pi/useThreadWorkspace.tsx:111-135` · function · ×1 files · ×1 uses

```tsx
export function useThreadWorkspace(threadId: string): ThreadWorkspace
```

<a id="interface-ThreadWorkspace"></a>

**`ThreadWorkspace`** · `src/frontend/features/pi/useThreadWorkspace.tsx:26-31` · interface · ×0 files · ×0 uses

```tsx
export interface ThreadWorkspace
```
