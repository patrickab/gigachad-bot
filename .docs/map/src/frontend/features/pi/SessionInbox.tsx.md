# `src/frontend/features/pi/SessionInbox.tsx`

The sidebar's inbox: agent sessions that need attention or are recent, grouped, with rename and archive.

Brings the sessions that need attention to the front of the sidebar without a search: waiting, unread, running, pinned, with factory work or unmerged work, or changed within the last hour. A click opens the session's thread.

Consumes:
- The shared session list and its live statuses
- Each listed session's workspace state, the unmerged threads and the factory work of supervising sessions
- The front tab, to mark its session and to leave it when that session is archived

Provides:
- An inbox section grouped into Needs you, Running, Pinned and Recent that renders nothing while no session is due and no error is shown

Invariants:
- A session being archived is hidden at once and released when the list reports it archived or the archiving fails, so one restored later shows again

State:
- The sessions being archived and the row being renamed, in the component

Facts:
- Every listed row watches its thread's workspace, so each row of a thread with a workspace polls the backend on its own while the page is visible
- Unmerged work keeps a session listed however old it is, until merged or archived
- Within a group the order is the session list's own
- Archiving a session with unmerged work asks first

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineText.tsx`](../../components/ui/InlineText.tsx.md)
- [`src/frontend/components/ui/SessionCard.tsx`](../../components/ui/SessionCard.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useUnmergedConfirmation.tsx`](useUnmergedConfirmation.tsx.md)
- [`src/frontend/features/threads/WorkspaceProgress.tsx`](../threads/WorkspaceProgress.tsx.md)
- [`src/frontend/features/threads/mergeSteps.ts`](../threads/mergeSteps.ts.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useSupervisedWork.ts`](../threads/useSupervisedWork.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/SidebarBody.tsx`](../navigation/SidebarBody.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionInbox`](#interface-SessionInbox) | function | ×1 | ×1 | Lists the sessions pinned, waiting for the user, unread, running, under review or merge, with a wave at work or… | `src/frontend/features/pi/SessionInbox.tsx:86-155` |
| [`inboxOrder`](#interface-inboxOrder) | function | ×1 | ×1 | The inbox's rows in the order the sidebar lists them, for keys that step through it. Computed when asked from what is… | `src/frontend/features/pi/SessionInbox.tsx:63-83` |

<a id="interface-SessionInbox"></a>

**`SessionInbox`** · `src/frontend/features/pi/SessionInbox.tsx:86-155` · function · ×1 files · ×1 uses

```tsx
export function SessionInbox({ onOpenItem }: { onOpenItem?: (item: WorkspaceItem) => void })
```

Lists the sessions pinned, waiting for the user, unread, running, under review or merge, with a wave at work or unmerged work, or changed within `INBOX_AGE_MS`, none archived, newest first in each group; nothing without one.

<a id="interface-inboxOrder"></a>

**`inboxOrder`** · `src/frontend/features/pi/SessionInbox.tsx:63-83` · function · ×1 files · ×1 uses

```tsx
export async function inboxOrder(): Promise<SessionRow[]>
```

The inbox's rows in the order the sidebar lists them, for keys that step through it.
Computed when asked from what is already held, so nothing polls for it; only a list never read yet is read once.
