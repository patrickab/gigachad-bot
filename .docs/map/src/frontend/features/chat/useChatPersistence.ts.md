# `src/frontend/features/chat/useChatPersistence.ts`

Saves a tab's chat to its history file: save-as, quick save and the save after each turn.

A chat without a history file is unsaved, and all saves but save-as do nothing for it. Save-as names the chat and gives the tab its file; turns sent after that are saved automatically when their answer ends, a reply already streaming at that moment is not.

Consumes:
- The tab's history file and title, and the chat's current messages and usage
- The backend's 409 answer for a file that holds another chat

Provides:
- Saves that reject on failure, so the caller can tell the user
- A save-as that rejects with a message naming the wanted name

Invariants:
- Turn saves are chained, so an older write never lands after a newer one
- A failed save-as leaves the tab's file and title as they were: adopting another chat's file would make every later save fail

State:
- The chain of pending saves in a ref per tab

Facts:
- Quick save and save-as do not go through the chain
- A failed refresh of the chat lists does not count as a failed save

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/chatStore.ts`](chatStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/historyFile.ts`](../../lib/domain/historyFile.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useChatPersistence`](#interface-useChatPersistence) | function | ×1 | ×1 | Save a tab's chat: explicit save-as, quick save, and chained autosaves once it has a history file. | `src/frontend/features/chat/useChatPersistence.ts:16-81` |

<a id="interface-useChatPersistence"></a>

**`useChatPersistence`** · `src/frontend/features/chat/useChatPersistence.ts:16-81` · function · ×1 files · ×1 uses

```ts
export function useChatPersistence({
  tab,
  projectSlug,
  chat,
  chatId,
  refreshAll,
  setHistoryFile,
  setTitle,
}: {
  tab: Tab
  projectSlug: string | null
  chat: ChatStore
  chatId: string
  refreshAll: () => Promise<void>
  setHistoryFile: (historyFile: string) => void
  setTitle: (title: string) => void
})
```

Save a tab's chat: explicit save-as, quick save, and chained autosaves once it has a history file.
