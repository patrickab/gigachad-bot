# `src/frontend/features/pi/ThreadWorkspaceControls.tsx`

Branch button in a thread's composer row: shows where the session is, its workspace's state and review, merge, rename.

A thread can work in its own workspace, a git branch in a separate worktree that is later merged into a target branch. Beside the button stands whether the session works in that worktree or only reads the main checkout. The popover is where the owner sees how the branch stands, what the next message does, what a pending merge waits for, and starts its diff, review or merge. The review itself runs through the thread's agent, so the popover closes and the chat shows what follows.

Consumes:
- The thread's shared workspace state, polled once per thread and read by every view of it
- The live thread summary's read-only mark, the only source for where the session is
- The sessions at work in the worktree, named by the backend in the pending follow-up, the shown thread included
- The backend's workspace routes for review, landing and renaming, each answering with the whole new state
- The agent window host, to open the fix task of a failed full run; without a host the task is plain text

Provides:
- The session's place as visible text beside the icon, nothing until the summary is read
- The workspace's status in one label, with a red icon on a conflict, a failed merge or a failed full run
- What the next message does while merging, merged, parked, or reading beside an open worktree
- The names of the sessions a scheduled merge or the next try after a fix waits for, in the details only
- Only the actions the factory accepts in the current state: review while open, merge while open or in conflict

Invariants:
- The session's place is never derived from the workspace's state: a session can read while its worktree is open, as after a failed merge
- Review and merge are not offered while a follow-up (what the backend goes on with by itself) is pending, a review or landing runs, or the workspace has ended
- An action's answer is set on the shared workspace resource, so all readers change at once
- A pending follow-up takes precedence over the workspace's own state in the label
- An empty list of working sessions is never worded as no session working: it is also empty while the engine does not answer

State:
- The pending action and the last refusal are component state; a refusal shows only while the workspace stays in the state it was refused in

Facts:
- The phone's thread view shows the same two words from its own component; a rewording belongs in both
- "Merge now" skips review and gates
- The diff stays available until the workspace ended, and renaming depends only on the state open or conflict, not on a pending follow-up
- The branch name is edited in a contentEditable span that is remounted by a new key after each edit, because React does not track the typed text
- Finishing an edit is guarded by a ref: the remount can blur the span again after Enter
- The number of fix attempts shown is a constant here and must match the backend's limit
- A failed full run does not undo the merge: the workspace stays merged and only its status turns red

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/factory-panel/agentWindow.ts`](../factory-panel/agentWindow.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](useThreadWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ACTION_LABELS`](#interface-ACTION_LABELS) | constant | ×1 | ×1 |  | `src/frontend/features/pi/ThreadWorkspaceControls.tsx:49` |
| [`ACTION_REQUESTS`](#interface-ACTION_REQUESTS) | constant | ×1 | ×1 |  | `src/frontend/features/pi/ThreadWorkspaceControls.tsx:44-47` |
| [`LANDING_FAILURES`](#interface-LANDING_FAILURES) | constant | ×1 | ×1 | Why a landing failed, by the factory's `last_land.reason`. | `src/frontend/features/pi/ThreadWorkspaceControls.tsx:52-58` |
| [`ThreadWorkspaceControls`](#interface-ThreadWorkspaceControls) | function | ×1 | ×1 | The thread's workspace state and actions; nothing while it has no workspace or before its first read. | `src/frontend/features/pi/ThreadWorkspaceControls.tsx:137-200` |
| [`WorkspaceAction`](#interface-WorkspaceAction) | type | ×1 | ×2 |  | `src/frontend/features/pi/ThreadWorkspaceControls.tsx:39` |
| [`offeredActions`](#interface-offeredActions) | function | ×1 | ×2 | The actions the factory accepts in the workspace's state. | `src/frontend/features/pi/ThreadWorkspaceControls.tsx:111-116` |
| [`workspaceStatus`](#interface-workspaceStatus) | function | ×1 | ×1 | The one thing the owner must know first, as the bar's short label. | `src/frontend/features/pi/ThreadWorkspaceControls.tsx:90-100` |

<a id="interface-ACTION_LABELS"></a>

**`ACTION_LABELS`** · `src/frontend/features/pi/ThreadWorkspaceControls.tsx:49` · constant · ×1 files · ×1 uses

```tsx
export const ACTION_LABELS: Record<WorkspaceAction | "rename", string>
```

<a id="interface-ACTION_REQUESTS"></a>

**`ACTION_REQUESTS`** · `src/frontend/features/pi/ThreadWorkspaceControls.tsx:44-47` · constant · ×1 files · ×1 uses

```tsx
export const ACTION_REQUESTS: Record<WorkspaceAction, (threadId: string) => Promise<ThreadWorkspaceState>>
```

<a id="interface-LANDING_FAILURES"></a>

**`LANDING_FAILURES`** · `src/frontend/features/pi/ThreadWorkspaceControls.tsx:52-58` · constant · ×1 files · ×1 uses

```tsx
export const LANDING_FAILURES: Record<string, string>
```

Why a landing failed, by the factory's `last_land.reason`.

<a id="interface-ThreadWorkspaceControls"></a>

**`ThreadWorkspaceControls`** · `src/frontend/features/pi/ThreadWorkspaceControls.tsx:137-200` · function · ×1 files · ×1 uses

```tsx
export function ThreadWorkspaceControls({ threadId, onDiff }: ThreadWorkspaceControlsProps)
```

The thread's workspace state and actions; nothing while it has no workspace or before its first read.

<a id="interface-WorkspaceAction"></a>

**`WorkspaceAction`** · `src/frontend/features/pi/ThreadWorkspaceControls.tsx:39` · type · ×1 files · ×2 uses

```tsx
export type WorkspaceAction
```

<a id="interface-offeredActions"></a>

**`offeredActions`** · `src/frontend/features/pi/ThreadWorkspaceControls.tsx:111-116` · function · ×1 files · ×2 uses

```tsx
export function offeredActions(workspace: ThreadWorkspace): WorkspaceAction[]
```

The actions the factory accepts in the workspace's state.

<a id="interface-workspaceStatus"></a>

**`workspaceStatus`** · `src/frontend/features/pi/ThreadWorkspaceControls.tsx:90-100` · function · ×1 files · ×1 uses

```tsx
export function workspaceStatus(workspace: ThreadWorkspace): WorkspaceStatus
```

The one thing the owner must know first, as the bar's short label.
