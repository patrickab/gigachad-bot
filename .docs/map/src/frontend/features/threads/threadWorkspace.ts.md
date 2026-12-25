# `src/frontend/features/threads/threadWorkspace.ts`

Gives components the state of an agent thread's workspace and its preview, kept up to date by polling while in view.

Consumes:
- The shared client-side workspace state of a thread and its poll
- Whether the page is visible and whether the enclosing app tab is in front

Provides:
- One poll per thread, however many components watch it
- A read at once for every new watcher, also when the page or the tab comes back into view
- The review or merge under way or due per thread, taken from what watchers already read

Invariants:
- A change to the workspace answers the whole new state, and the caller must store it in the shared resource so that every reader sees it at once

Facts:
- An app tab stays mounted once it was opened, so without the tab check each such thread with a workspace would be polled
- Outside a tab, as in the phone UI, only page visibility pauses the poll
- The state hook also reads once on mount, even in a tab that is not in front

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../pi/useThreadWorkspace.tsx.md)
- [`src/frontend/features/pi/useWorkspacePreview.ts`](../pi/useWorkspacePreview.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadWorkspaceState`](#interface-useThreadWorkspaceState) | function | ×6 | ×6 | The thread's workspace and preview, null until read (`error` says why when the first read failed). | `src/frontend/features/threads/threadWorkspace.ts:13-17` |
| [`useWatchedThreadWorkspace`](#interface-useWatchedThreadWorkspace) | function | ×1 | ×1 | Keeps the thread's workspace read and polled while the caller is mounted and in view. | `src/frontend/features/threads/threadWorkspace.ts:20-29` |
| [`useWorkspaceJobs`](#interface-useWorkspaceJobs) | function | ×1 | ×1 | The review or merge of each of `threadIds` that has one, from what `useWatchedThreadWorkspace` read; reads nothing… | `src/frontend/features/threads/threadWorkspace.ts:39-45` |

<a id="interface-useThreadWorkspaceState"></a>

**`useThreadWorkspaceState`** · `src/frontend/features/threads/threadWorkspace.ts:13-17` · function · ×6 files · ×6 uses

```ts
export function useThreadWorkspaceState(threadId: string): { state: ThreadWorkspaceState | null; error: string | null }
```

The thread's workspace and preview, null until read (`error` says why when the first read failed).

<a id="interface-useWatchedThreadWorkspace"></a>

**`useWatchedThreadWorkspace`** · `src/frontend/features/threads/threadWorkspace.ts:20-29` · function · ×1 files · ×1 uses

```ts
export function useWatchedThreadWorkspace(threadId: string): void
```

Keeps the thread's workspace read and polled while the caller is mounted and in view.

<a id="interface-useWorkspaceJobs"></a>

**`useWorkspaceJobs`** · `src/frontend/features/threads/threadWorkspace.ts:39-45` · function · ×1 files · ×1 uses

```ts
export function useWorkspaceJobs(threadIds: readonly string[]): ReadonlyMap<string, WorkspaceJob>
```

The review or merge of each of `threadIds` that has one, from what `useWatchedThreadWorkspace` read; reads nothing itself.
