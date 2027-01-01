# `src/frontend/features/pi/ThreadWorkspaceControls.tsx`

Branch button in a thread's composer row: shows where the session is and how its work gets to the target branch.

A thread can work in its own workspace, a git branch in a separate worktree that is later merged into a target branch. The popover shows how that branch stands, or the steps of its review and merge once there are any, and lets the user rename the branch or retry a failed merge. Reviews and merges themselves are asked for in the chat.

Consumes:
- The thread's shared workspace state, read by every view of it
- The live thread summary's read-only mark, the only source for where the session is
- The backend's workspace routes for renaming and retrying a merge, each answering with the whole new state
- The agent window host, to open the fix task of a failed full run; without a host no such action is passed to the steps

Provides:
- "Read-only" as visible text beside the icon while the session reads the main checkout
- The workspace's status and open work in the button's label, the icon red on an error status
- The key `d` for showing the workspace's diff, until the workspace landed or was released
- A rename of the branch by double-click, offered while the workspace is open and has no steps yet

Invariants:
- The session's place is never derived from the workspace's state: a session can read while its worktree is open again
- An action's answer is set on the shared workspace resource, so all readers change at once

State:
- The running retry and the last refusal are component state; a refusal opens the popover and shows only while the workspace stays in the state it was refused in

Facts:
- The phone's thread view shows its own "Read-only" mark from its own component; a rewording belongs in both
- The branch name is edited in a contentEditable span whose text React does not track, so the blur handler writes the branch name back into it
- Enter and Escape only blur the span: the blur handler is the one place that renames

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](../factory/panel/agentWindow.ts.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](../threads/WorkspaceSteps.tsx.md)
- [`src/frontend/features/threads/mergeSteps.ts`](../threads/mergeSteps.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/hooks/usePlainKeys.ts`](../../hooks/usePlainKeys.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/useThreadWorkspace.tsx`](useThreadWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadWorkspaceControls`](#interface-ThreadWorkspaceControls) | function | ×1 | ×1 | Only the diff's key while the thread has no workspace, nothing before its first read. | `src/frontend/features/pi/ThreadWorkspaceControls.tsx:53-111` |

<a id="interface-ThreadWorkspaceControls"></a>

**`ThreadWorkspaceControls`** · `src/frontend/features/pi/ThreadWorkspaceControls.tsx:53-111` · function · ×1 files · ×1 uses

```tsx
export function ThreadWorkspaceControls({ threadId, onToggleDiff }: ThreadWorkspaceControlsProps)
```

Only the diff's key while the thread has no workspace, nothing before its first read.
