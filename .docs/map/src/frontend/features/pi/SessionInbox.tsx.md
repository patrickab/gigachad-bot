# `src/frontend/features/pi/SessionInbox.tsx`

The sidebar's inbox: agent sessions that need attention or are recent, grouped, with log, rename and archive.

It brings the sessions that need attention to the front of the sidebar without a search. A click opens the session's thread, and the composer steps through sessions in the same order.

Consumes:
- The grouping rules and session statuses of `inboxGroups.ts`
- Each listed session's workspace state, the unmerged threads, briefings and the factory work of supervising sessions
- The front tab, to mark its session and to leave it when that session is archived

Provides:
- An inbox grouped into Needs you, Running, Pinned and Recent that renders only its confirm dialog while no session is due and no error is shown
- Per row: open the session's log, rename, archive
- The same rows in the same order, read from what is already held, for stepping to the next or previous session

Invariants:
- A session being archived is hidden at once and released when the list reports it archived or the archiving fails, so one restored later shows again

State:
- The sessions being archived and the row being renamed, in the component
- Which groups are shut, stored on the device

Facts:
- Every listed row watches its thread's workspace, so rows with a workspace poll on their own
- A row being renamed keeps its group, else its remount would lose the typed text
- Within a group the order is the session list's own
- Archiving a session with unmerged work asks first
- A supervisor session, one that started a wave, gets a larger dot

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/Collapse.tsx`](../../components/ui/Collapse.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineText.tsx`](../../components/ui/InlineText.tsx.md)
- [`src/frontend/components/ui/ListRow.tsx`](../../components/ui/ListRow.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/inboxGroups.ts`](inboxGroups.ts.md)
- [`src/frontend/features/pi/session-page/snapSessionLog.tsx`](session-page/snapSessionLog.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useUnmergedConfirmation.tsx`](useUnmergedConfirmation.tsx.md)
- [`src/frontend/features/threads/WorkspaceProgress.tsx`](../threads/WorkspaceProgress.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useSupervisedWork.ts`](../threads/useSupervisedWork.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/hooks/useStoredJson.ts`](../../hooks/useStoredJson.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../navigation/SidebarBody.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionInbox`](#interface-SessionInbox) | function | ×2 | ×2 | Unarchived sessions only, newest first in each group; nothing without one. A press on the session in front shows its… | `src/frontend/features/pi/SessionInbox.tsx:56-128` |
| [`inboxOrder`](#interface-inboxOrder) | function | ×1 | ×1 | The inbox's rows in the sidebar's order, from what is already held; a list never read is read once. | `src/frontend/features/pi/SessionInbox.tsx:33-53` |

<a id="interface-SessionInbox"></a>

**`SessionInbox`** · `src/frontend/features/pi/SessionInbox.tsx:56-128` · function · ×2 files · ×2 uses

```tsx
export function SessionInbox({ onOpenItem }: { onOpenItem?: (item: WorkspaceItem) => void })
```

Unarchived sessions only, newest first in each group; nothing without one. A press on the session in front shows its factory.

<a id="interface-inboxOrder"></a>

**`inboxOrder`** · `src/frontend/features/pi/SessionInbox.tsx:33-53` · function · ×1 files · ×1 uses

```tsx
export async function inboxOrder(): Promise<SessionRow[]>
```

The inbox's rows in the sidebar's order, from what is already held; a list never read is read once.
