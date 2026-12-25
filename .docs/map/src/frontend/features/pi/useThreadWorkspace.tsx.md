# `src/frontend/features/pi/useThreadWorkspace.tsx`

Adds a thread's workspace controls to the composer and a Diff tab for reviewing the agent's changes.

A thread can work in its own workspace, a separate checkout with its own branch. This shows that workspace beside the composer and lets the user read the branch's changes, comment on them and send the comments to the agent as one message.

Consumes:
- The thread's shared workspace state
- The backend's workspace diff: the checkout with uncommitted changes, against where the branch left its target

Provides:
- The composer controls and the Diff panel, both empty without a workspace
- Review comments sent as steering while the thread's status is `running`, else as a new prompt, also while a turn waits for the answer to a dialog

Invariants:
- The Diff tab shows nothing once the workspace has landed or was released

State:
- The Diff tab's open state is a read counter: null is closed, each click on Diff raises it, reads again and shows the tab

Facts:
- The diff does not follow the agent's work: it is read on opening and on reload only
- While a new diff loads, and when that fails, the files already shown stay
- Pending review comments are held here, not in the diff view, whose code loads when the tab first opens

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/diff/LazyDiffViewer.ts`](../editor/diff/LazyDiffViewer.ts.md)
- [`src/frontend/features/editor/diff/branchPatch.ts`](../editor/diff/branchPatch.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](../editor/diff/useReviewSession.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](../editor/diff/useRootDiff.ts.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadWorkspace`](#interface-useThreadWorkspace) | function | ×1 | ×1 |  | `src/frontend/features/pi/useThreadWorkspace.tsx:103-112` |
| [`ThreadWorkspace`](#interface-ThreadWorkspace) | interface | ×0 | ×0 |  | `src/frontend/features/pi/useThreadWorkspace.tsx:27-32` |

<a id="interface-useThreadWorkspace"></a>

**`useThreadWorkspace`** · `src/frontend/features/pi/useThreadWorkspace.tsx:103-112` · function · ×1 files · ×1 uses

```tsx
export function useThreadWorkspace(threadId: string): ThreadWorkspace
```

<a id="interface-ThreadWorkspace"></a>

**`ThreadWorkspace`** · `src/frontend/features/pi/useThreadWorkspace.tsx:27-32` · interface · ×0 files · ×0 uses

```tsx
export interface ThreadWorkspace
```
