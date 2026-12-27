# `src/frontend/features/mobile/sessions`

The phone's start list: agent sessions and chats in one list, newest first, searchable and with actions per row.

Agent sessions and chats come from separate sources, and this directory merges them into one kind of row that links to the phone's thread or chat page. Agent sessions arrive live, as on the desktop; the backend does not push chats, so they are read when the list opens and again when the app returns to the foreground. A search finds agent sessions by content, title and folder and chats through the chat search; archived sessions show only there. Above the list stand the decisions agents wait for, and each row's menu opens the session's actions.

## Where to change

- Change how search hits are matched to rows, merged or sorted: `src/frontend/features/mobile/sessions/sessionEntries.ts`
- Make new chats appear while the list stays open: `src/frontend/features/mobile/sessions/SessionsScreen.tsx`

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`OpenAsks.tsx`](sessions/OpenAsks.tsx.md)             | Shows the questions agents wait on at the top of the phone's session list, each answered in a bottom sheet. |
| [`SessionActions.tsx`](sessions/SessionActions.tsx.md) | The actions on one session as the rows of a bottom sheet: pin, archive and delete an agent session (sessions list and… |
| [`SessionsScreen.tsx`](sessions/SessionsScreen.tsx.md) | The phone's start screen: agent sessions and chats in one searchable, filterable list. |
| [`sessionEntries.ts`](sessions/sessionEntries.ts.md)   | Merges agent sessions, chats and search hits into the one list the phone shows. |

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/settings/`](../settings.md)
- [`src/frontend/features/threads/`](../threads.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)
- [`src/frontend/lib/platform/`](../../lib/platform.md)

## Imported by

- [`src/frontend/app/m/sessions/`](../../app/m/sessions.md)
- [`src/frontend/features/mobile/thread/`](thread.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionActions`](sessions/SessionActions.tsx.md#interface-SessionActions) | function | ×1 | ×1 |  | `src/frontend/features/mobile/sessions/SessionActions.tsx:25-86` |
| [`SessionsScreen`](sessions/SessionsScreen.tsx.md#interface-SessionsScreen) | function | ×1 | ×1 | Agent sessions and chats under their groups, newest first in each, searchable across both and narrowed by kind and… | `src/frontend/features/mobile/sessions/SessionsScreen.tsx:143-209` |

**`SessionActions`** · `src/frontend/features/mobile/sessions/SessionActions.tsx:25-86` · function · ×1 files · ×1 uses

```tsx
export function SessionActions({ row, onDone, onGone }: {
  row: SessionRow
  onDone: () => void
  /** The session left the list: archived or deleted. */
  onGone?: () => void
})
```

**`SessionsScreen`** · `src/frontend/features/mobile/sessions/SessionsScreen.tsx:143-209` · function · ×1 files · ×1 uses

```tsx
export function SessionsScreen()
```

Agent sessions and chats under their groups, newest first in each, searchable across both and narrowed by kind and project.
