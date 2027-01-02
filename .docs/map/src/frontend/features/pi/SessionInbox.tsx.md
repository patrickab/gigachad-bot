# `src/frontend/features/pi/SessionInbox.tsx`

The sidebar's inbox: agent sessions that need attention or are recent, grouped, with rename and archive.

It brings the sessions that need attention to the front of the sidebar without a search. A press opens the session's thread; a press on the session in front shows its chat, or for a factory session opens or leaves its factory view.

Consumes:
- The grouping rules and session standings of `inboxGroups.ts`
- The removal hook shared with the desktop's other session lists, for archiving with its confirmation
- Each listed session's workspace state and the unmerged threads
- The front tab, to mark its session

Provides:
- An inbox grouped into Needs you, Done, Running, Pinned and Recent that renders only its confirm dialog while no session is due and no error is shown
- Per row: open the session, rename, archive
- The same rows in the same order, read from what is already held, for stepping between sessions

Invariants:
- A session being archived is hidden while that runs, one with unmerged work only after the user confirmed

State:
- The row being renamed, in the component; sessions being archived in the shared removal hook
- Which groups are shut, stored on the device

Facts:
- Rows in open groups, and folded ones with a merge to follow, watch their threads' workspaces
- `inboxOrder` takes statuses from `heldSessionStanding`, the list from `useSessionStandings`: a new status input must reach both in `features/threads/sessionStandings`
- A row being renamed keeps its group, else its remount would lose the typed text

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/Collapse.tsx`](../../components/ui/Collapse.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineText.tsx`](../../components/ui/InlineText.tsx.md)
- [`src/frontend/components/ui/ListRow.tsx`](../../components/ui/ListRow.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/useHeldArrangement.ts`](useHeldArrangement.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/features/threads/WorkspaceProgress.tsx`](../threads/WorkspaceProgress.tsx.md)
- [`src/frontend/features/threads/inboxGroups.ts`](../threads/inboxGroups.ts.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/sessionStandings.ts`](../threads/sessionStandings.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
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
| [`SessionInbox`](#interface-SessionInbox) | function | ×2 | ×2 | Unarchived sessions only, newest first in each group; nothing without one. A press on the session in front shows its… | `src/frontend/features/pi/SessionInbox.tsx:47-106` |
| [`inboxOrder`](#interface-inboxOrder) | function | ×1 | ×1 | The inbox's rows in the sidebar's order, from what is already held; a list never read is read once. | `src/frontend/features/pi/SessionInbox.tsx:31-44` |

<a id="interface-SessionInbox"></a>

**`SessionInbox`** · `src/frontend/features/pi/SessionInbox.tsx:47-106` · function · ×2 files · ×2 uses

```tsx
export function SessionInbox({ onOpenItem }: { onOpenItem?: (item: WorkspaceItem, isSupervisor: boolean) => void })
```

Unarchived sessions only, newest first in each group; nothing without one. A press on the session in front shows its chat, for a factory session with its factory.

<a id="interface-inboxOrder"></a>

**`inboxOrder`** · `src/frontend/features/pi/SessionInbox.tsx:31-44` · function · ×1 files · ×1 uses

```tsx
export async function inboxOrder(): Promise<SessionRow[]>
```

The inbox's rows in the sidebar's order, from what is already held; a list never read is read once.
