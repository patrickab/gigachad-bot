# `src/frontend/features/mobile/sessions/SessionActions.tsx`

The bottom-sheet actions on one session or chat on the phone: pin, archive, restore and delete.

Consumes:
- The data layer's pin, archive and delete of sessions and cascade delete of chats, which answers with the history files it deleted
- The shared warning about a session's unmerged work
- The phone's draft store and the draft keys of threads and chats

Provides:
- Rows for an agent session (pin, archive or restore, delete), reporting when done and when the session left the list
- A delete row for a chat, reporting once the chat is gone

Facts:
- Delete always asks once more; archive asks only when there is unmerged work; restore does not ask
- A deleted session's unsent draft on this device is forgotten
- Deleting a chat takes its branches along and forgets the phone's unsent draft of every deleted file; a failed delete keeps the drafts

## Directory

- [`src/frontend/features/mobile/sessions/`](../sessions.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/mobile/chat/newChat.ts`](../chat/newChat.ts.md)
- [`src/frontend/features/mobile/drafts.ts`](../drafts.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../threads/threadWorkspace.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../thread/ThreadScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionActions`](#interface-SessionActions) | function | ×2 | ×2 |  | `src/frontend/features/mobile/sessions/SessionActions.tsx:30-87` |
| [`ChatActions`](#interface-ChatActions) | function | ×1 | ×1 | Deleting a chat takes its branches along, as on the desktop. | `src/frontend/features/mobile/sessions/SessionActions.tsx:16-28` |

<a id="interface-SessionActions"></a>

**`SessionActions`** · `src/frontend/features/mobile/sessions/SessionActions.tsx:30-87` · function · ×2 files · ×2 uses

```tsx
export function SessionActions({ row, onDone, onGone }: {
  row: SessionRow
  onDone: () => void
  /** The session left the list: archived or deleted. */
  onGone?: () => void
})
```

<a id="interface-ChatActions"></a>

**`ChatActions`** · `src/frontend/features/mobile/sessions/SessionActions.tsx:16-28` · function · ×1 files · ×1 uses

```tsx
export function ChatActions({ historyFile, onGone }: { historyFile: string; onGone: () => void })
```

Deleting a chat takes its branches along, as on the desktop.
