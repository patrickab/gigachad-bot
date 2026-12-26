# `src/frontend/features/pi/SessionInbox.tsx`

The sidebar's inbox: sessions waiting for the user or changed within the last hour, each with an archive button.

Brings the sessions that need attention to the front of the sidebar without a search. A click opens the session's thread; archiving takes it off the list.

Consumes:
- The shared session list and its live statuses
- The front tab, to mark its session and to leave it when that session is archived

Provides:
- An inbox section that renders nothing while no session is due and no error is shown

Invariants:
- A session being archived is hidden at once and released when the list reports it archived or the archiving fails, so one restored later shows again

State:
- The sessions being archived are kept in the component until the list confirms them

Facts:
- The component does not sort: the order is the session list's own
- A session waiting for the user stays regardless of its age
- Archiving the session in the front tab drops that tab back to its chat: the start page, or the saved chat the session was opened over

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineText.tsx`](../../components/ui/InlineText.tsx.md)
- [`src/frontend/components/ui/SessionCard.tsx`](../../components/ui/SessionCard.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useUnmergedConfirmation.tsx`](useUnmergedConfirmation.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useSupervisedWork.ts`](../threads/useSupervisedWork.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/SidebarBody.tsx`](../navigation/SidebarBody.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionInbox`](#interface-SessionInbox) | function | ×1 | ×1 | Lists the sessions pinned, waiting for the user, unread, running, under review or merge, with a wave at work or… | `src/frontend/features/pi/SessionInbox.tsx:38-110` |

<a id="interface-SessionInbox"></a>

**`SessionInbox`** · `src/frontend/features/pi/SessionInbox.tsx:38-110` · function · ×1 files · ×1 uses

```tsx
export function SessionInbox({ onOpenItem }: { onOpenItem?: (item: WorkspaceItem) => void })
```

Lists the sessions pinned, waiting for the user, unread, running, under review or merge, with a wave at work or unmerged work, or changed within `INBOX_AGE_MS`, none archived, newest first in each group; nothing without one.
