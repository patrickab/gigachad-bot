# `src/frontend/features/mobile/sessions`

The phone's start list: agent sessions and chats in one list, newest first, searchable and with actions per row.

Agent sessions and chats come from separate sources, and this directory merges them into one kind of row. The list of agent sessions is live, while chats are read when the list opens and again when the app returns to the foreground. A search finds agent sessions by content, title and folder and chats through the chat search, and the list can be filtered by kind and project. The actions on a session are rows of a bottom sheet. A login without host access gets no kind filter and no error about agent sessions, and its search asks for chats only, since the backend's refusal of the thread search would fail the chat search with it.

## Where to change

- Change how search hits are matched to rows, merged or sorted, or which project a row belongs to: `src/frontend/features/mobile/sessions/sessionEntries.ts`
- Make new chats appear while the list stays open: `src/frontend/features/mobile/sessions/SessionsScreen.tsx`

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`SessionActions.tsx`](sessions/SessionActions.tsx.md) | The bottom-sheet actions on one session or chat on the phone: pin, archive, restore and delete. |
| [`SessionsScreen.tsx`](sessions/SessionsScreen.tsx.md) | The phone's start screen: agent sessions and chats in one searchable, filterable list. |
| [`sessionEntries.ts`](sessions/sessionEntries.ts.md)   | Merges agent sessions, chats and search hits into the one list the phone shows. |

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/chat/`](chat.md)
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
| [`SessionActions`](sessions/SessionActions.tsx.md#interface-SessionActions) | function | ×1 | ×1 |  | `src/frontend/features/mobile/sessions/SessionActions.tsx:30-87` |
| [`SessionsScreen`](sessions/SessionsScreen.tsx.md#interface-SessionsScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/sessions/SessionsScreen.tsx:132-202` |

**`SessionActions`** · `src/frontend/features/mobile/sessions/SessionActions.tsx:30-87` · function · ×1 files · ×1 uses

```tsx
export function SessionActions({ row, onDone, onGone }: {
  row: SessionRow
  onDone: () => void
  /** The session left the list: archived or deleted. */
  onGone?: () => void
})
```

**`SessionsScreen`** · `src/frontend/features/mobile/sessions/SessionsScreen.tsx:132-202` · function · ×1 files · ×1 uses

```tsx
export function SessionsScreen()
```
