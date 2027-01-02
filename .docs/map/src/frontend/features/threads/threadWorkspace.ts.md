# `src/frontend/features/threads/threadWorkspace.ts`

Gives components the state of an agent thread's workspace, its status label and actions, and the unmerged threads.

React binding of the shared client-side workspace state, used by the desktop tab, the sidebar inbox and the phone. It also holds the one set of rules for what a workspace state is called and which actions it accepts, and words the warning shown before a session with unmerged work is archived or deleted.

Consumes:
- The shared client-side workspace state of a thread, its poll and the fresh reads made before a removal
- Whether the page is visible and whether the enclosing app tab is in front

Provides:
- Watches on one or many threads' workspaces per component, which the data layer joins into one poll per thread; a changed list starts and stops only the watches that differ
- A read at once for every new watch, also when the page or the tab comes back into view
- The review or merge under way or due per thread, taken from what watchers already read
- The set of threads with unmerged work, read every 30 s while the page is visible
- The warning before archiving or deleting such a session: it names the branch and, outside a running merge, says that a pending review, scheduled merge or fix is called off
- The status label and offered actions of a workspace, and the words for why a merge failed

Invariants:
- An action on a workspace answers its whole state, and the caller must set it on `threadWorkspaceResource(threadId)` so that every view sees it at once

Facts:
- An app tab stays mounted once it was opened, so without the tab check each such thread with a workspace would be polled
- Outside a tab, as in the phone UI and the sidebar, only page visibility pauses the poll
- The state hook also reads once on mount, even in a tab that is not in front
- A merge that failed only because there was nothing to merge is not labelled `merge failed`
- The warning reads the workspace anew; after a failed or slow read it names the branch last held and says nothing about called-off work
- Archiving or deleting the thread a workspace was opened for releases it, which commits open files to its branch

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/sessions/SessionActions.tsx`](../mobile/sessions/SessionActions.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/pi/WorktreeNote.tsx`](../pi/WorktreeNote.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../pi/useThreadWorkspace.tsx.md)
- [`src/frontend/features/pi/useUnmergedConfirmation.tsx`](../pi/useUnmergedConfirmation.tsx.md)
- [`src/frontend/features/threads/inboxGroups.ts`](inboxGroups.ts.md)
- [`src/frontend/features/threads/mergeSteps.ts`](mergeSteps.ts.md)
- [`src/frontend/features/threads/sessionNews.ts`](sessionNews.ts.md)
- [`src/frontend/features/threads/sessionStandings.ts`](sessionStandings.ts.md)
- [`src/frontend/features/threads/useWorkspacePreview.ts`](useWorkspacePreview.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadWorkspaceState`](#interface-useThreadWorkspaceState) | function | ×7 | ×8 | The thread's workspace and preview, kept current while in view; null until read, `error` when the first read failed. | `src/frontend/features/threads/threadWorkspace.ts:12-16` |
| [`workspaceJob`](#interface-workspaceJob) | function | ×3 | ×3 | The review or merge of `workspace` under way or due; null for a fix, which is its agent's turn. | `src/frontend/features/threads/threadWorkspace.ts:78-82` |
| [`unmergedWarning`](#interface-unmergedWarning) | function | ×2 | ×3 | What to tell the user before the thread is archived or deleted, null without unmerged work. | `src/frontend/features/threads/threadWorkspace.ts:59-65` |
| [`useUnmergedThreads`](#interface-useUnmergedThreads) | function | ×2 | ×2 | The threads whose workspace holds work not merged yet, kept current while the page is visible. | `src/frontend/features/threads/threadWorkspace.ts:52-56` |
| [`useWatchedThreadWorkspaces`](#interface-useWatchedThreadWorkspaces) | function | ×2 | ×2 | Keeps the workspaces of `threadIds` current while the caller is mounted and in view. | `src/frontend/features/threads/threadWorkspace.ts:19-46` |
| [`workspaceStatus`](#interface-workspaceStatus) | function | ×2 | ×2 | The one thing the user must know first. | `src/frontend/features/threads/threadWorkspace.ts:126-136` |
| [`ACTION_LABELS`](#interface-ACTION_LABELS) | constant | ×1 | ×1 |  | `src/frontend/features/threads/threadWorkspace.ts:98` |
| [`ACTION_REQUESTS`](#interface-ACTION_REQUESTS) | constant | ×1 | ×2 |  | `src/frontend/features/threads/threadWorkspace.ts:93-96` |
| [`LANDING_FAILURES`](#interface-LANDING_FAILURES) | constant | ×1 | ×1 | Why a landing failed, by the factory's reason. | `src/frontend/features/threads/threadWorkspace.ts:101-108` |
| [`NOTHING_TO_MERGE`](#interface-NOTHING_TO_MERGE) | constant | ×1 | ×2 | The factory's reason for a landing without any work. | `src/frontend/features/threads/threadWorkspace.ts:111` |
| [`isWorkspaceEnded`](#interface-isWorkspaceEnded) | function | ×1 | ×1 | Landed or released: the session works in the repository's main checkout until its next change. | `src/frontend/features/threads/threadWorkspace.ts:73-75` |
| [`offeredActions`](#interface-offeredActions) | function | ×1 | ×2 | The actions the factory accepts now. | `src/frontend/features/threads/threadWorkspace.ts:147-152` |
| [`useHeldWorkspaces`](#interface-useHeldWorkspaces) | function | ×1 | ×1 | The workspaces of `threadIds` that `useWatchedThreadWorkspaces` holds, by thread; reads nothing itself. | `src/frontend/features/threads/threadWorkspace.ts:85-88` |
| [`WorkspaceAction`](#interface-WorkspaceAction) | type | ×0 | ×0 |  | `src/frontend/features/threads/threadWorkspace.ts:90` |

<a id="interface-useThreadWorkspaceState"></a>

**`useThreadWorkspaceState`** · `src/frontend/features/threads/threadWorkspace.ts:12-16` · function · ×7 files · ×8 uses

```ts
export function useThreadWorkspaceState(threadId: string): { state: ThreadWorkspaceState | null; error: string | null }
```

The thread's workspace and preview, kept current while in view; null until read, `error` when the first read failed.

<a id="interface-workspaceJob"></a>

**`workspaceJob`** · `src/frontend/features/threads/threadWorkspace.ts:78-82` · function · ×3 files · ×3 uses

```ts
export function workspaceJob({ state, follow_up: followUp }: ThreadWorkspace): WorkspaceJob | null
```

The review or merge of `workspace` under way or due; null for a fix, which is its agent's turn.

<a id="interface-unmergedWarning"></a>

**`unmergedWarning`** · `src/frontend/features/threads/threadWorkspace.ts:59-65` · function · ×2 files · ×3 uses

```ts
export async function unmergedWarning(threadId: string, title: string, action: "archive" | "delete"): Promise<string | null>
```

What to tell the user before the thread is archived or deleted, null without unmerged work.

<a id="interface-useUnmergedThreads"></a>

**`useUnmergedThreads`** · `src/frontend/features/threads/threadWorkspace.ts:52-56` · function · ×2 files · ×2 uses

```ts
export function useUnmergedThreads(): ReadonlySet<string>
```

The threads whose workspace holds work not merged yet, kept current while the page is visible.

<a id="interface-useWatchedThreadWorkspaces"></a>

**`useWatchedThreadWorkspaces`** · `src/frontend/features/threads/threadWorkspace.ts:19-46` · function · ×2 files · ×2 uses

```ts
export function useWatchedThreadWorkspaces(threadIds: readonly string[]): void
```

Keeps the workspaces of `threadIds` current while the caller is mounted and in view.

<a id="interface-workspaceStatus"></a>

**`workspaceStatus`** · `src/frontend/features/threads/threadWorkspace.ts:126-136` · function · ×2 files · ×2 uses

```ts
export function workspaceStatus(workspace: ThreadWorkspace): WorkspaceStatus
```

The one thing the user must know first.

<a id="interface-ACTION_LABELS"></a>

**`ACTION_LABELS`** · `src/frontend/features/threads/threadWorkspace.ts:98` · constant · ×1 files · ×1 uses

```ts
export const ACTION_LABELS: Record<WorkspaceAction, string>
```

<a id="interface-ACTION_REQUESTS"></a>

**`ACTION_REQUESTS`** · `src/frontend/features/threads/threadWorkspace.ts:93-96` · constant · ×1 files · ×2 uses

```ts
export const ACTION_REQUESTS: Record<WorkspaceAction, (threadId: string) => Promise<ThreadWorkspaceState>>
```

<a id="interface-LANDING_FAILURES"></a>

**`LANDING_FAILURES`** · `src/frontend/features/threads/threadWorkspace.ts:101-108` · constant · ×1 files · ×1 uses

```ts
export const LANDING_FAILURES: Record<string, string>
```

Why a landing failed, by the factory's reason.

<a id="interface-NOTHING_TO_MERGE"></a>

**`NOTHING_TO_MERGE`** · `src/frontend/features/threads/threadWorkspace.ts:111` · constant · ×1 files · ×2 uses

```ts
export const NOTHING_TO_MERGE
```

The factory's reason for a landing without any work.

<a id="interface-isWorkspaceEnded"></a>

**`isWorkspaceEnded`** · `src/frontend/features/threads/threadWorkspace.ts:73-75` · function · ×1 files · ×1 uses

```ts
export function isWorkspaceEnded({ state }: ThreadWorkspace): boolean
```

Landed or released: the session works in the repository's main checkout until its next change.

<a id="interface-offeredActions"></a>

**`offeredActions`** · `src/frontend/features/threads/threadWorkspace.ts:147-152` · function · ×1 files · ×2 uses

```ts
export function offeredActions(workspace: ThreadWorkspace): WorkspaceAction[]
```

The actions the factory accepts now.

<a id="interface-useHeldWorkspaces"></a>

**`useHeldWorkspaces`** · `src/frontend/features/threads/threadWorkspace.ts:85-88` · function · ×1 files · ×1 uses

```ts
export function useHeldWorkspaces(threadIds: readonly string[]): ReadonlyMap<string, ThreadWorkspace>
```

The workspaces of `threadIds` that `useWatchedThreadWorkspaces` holds, by thread; reads nothing itself.

<a id="interface-WorkspaceAction"></a>

**`WorkspaceAction`** · `src/frontend/features/threads/threadWorkspace.ts:90` · type · ×0 files · ×0 uses

```ts
export type WorkspaceAction
```
