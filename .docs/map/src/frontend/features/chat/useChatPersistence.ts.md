# `src/frontend/features/chat/useChatPersistence.ts`

Saves a tab's chat to its history file: save-as, quick save and the save after each turn.

A chat without a history file is unsaved, and all saves but save-as do nothing for it. Save-as names the chat and gives the tab its file; from then on every answer that ends is saved there, also one that was already streaming when the chat was named.

Consumes:
- The tab's chat id, history file and title, and the chat's current messages and usage
- The backend's 409 answer for a file that holds another chat

Provides:
- Saves that reject on failure, so the caller can tell the user
- A save for a stopped or failed answer that rejects when another device continued the chat
- A save-as that rejects with a message naming the wanted name

Invariants:
- All saves, save-as and quick save included, are chained, so an older write never lands after a newer one
- A save looks up the file when its turn in the chain comes, by the chat it was created for: never the file of another chat opened in the tab meanwhile
- A stopped or failed answer never replaces a stored chat that is longer, or as long with another last question; the save of a completed answer and the quick save have no such check
- A failed save-as leaves the tab's file and title as they were: adopting another chat's file would make every later save fail
- A save-as written after the tab opened another chat does not give that chat its file or title

State:
- The chain of pending saves, and the file and title per chat of the tab, in refs

Facts:
- A running turn keeps the save functions it was sent with, so they must not capture the history file
- Save-as records the new file inside the chain, because the next save there can run before the tab renders with it
- A failed refresh of the chat lists does not count as a failed save

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/chatStore.ts`](chatStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/historyFile.ts`](../../lib/domain/historyFile.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useChatPersistence`](#interface-useChatPersistence) | function | ×1 | ×1 | Save a tab's chat: explicit save-as, quick save, and autosaves once it has a history file. | `src/frontend/features/chat/useChatPersistence.ts:36-134` |

<a id="interface-useChatPersistence"></a>

**`useChatPersistence`** · `src/frontend/features/chat/useChatPersistence.ts:36-134` · function · ×1 files · ×1 uses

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

Save a tab's chat: explicit save-as, quick save, and autosaves once it has a history file.
