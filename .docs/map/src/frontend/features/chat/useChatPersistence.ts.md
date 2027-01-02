# `src/frontend/features/chat/useChatPersistence.ts`

Saves a tab's chat to its history file and takes in what other devices wrote to it.

A chat without a history file is unsaved, and all saves but save-as do nothing for it. Save-as names the chat and gives the tab its file; from then on the turns are saved there, also a reply that was already streaming when the chat was named. When another device continued the chat, a new turn is stored behind that device's turns and the tab shows both, while a changed earlier question is refused; the file can also be read without a save, to show those turns.

Consumes:
- The tab's id, chat id, history file and title, and the chat's current messages and usage
- The shared guarded save, which alone decides whether a chat was continued elsewhere and answers what the file holds now
- The read of a chat's history, for catching up
- The chat as the tab loaded it, as the first base
- The backend's 409 answer for a file that holds another chat

Provides:
- Saves that reject on failure, so the caller can tell the user
- A save of only those turns and attachment changes the file lacks as far as the tab knows, used before branching
- A catch-up that reads the file, shows another device's turns and takes it as the new base; nothing for an unsaved chat
- A save-as that rejects with a message naming the wanted name

Invariants:
- All saves and catch-ups, save-as and quick save included, are chained, so an older write never lands after a newer one
- A save looks up the file when its turn in the chain comes, by the chat it was created for: never the file of another chat opened in the tab meanwhile
- When a save or catch-up takes over another device's turns, the shown chat and every waiting save get them in the same step; a waiting save written without them would drop those turns, because the base is current again
- A waiting save that changed the turns those of the other device follow is refused as continued elsewhere
- A save has to be queued as soon as its messages are taken from the chat: only turns merged in after that are added to it
- A failed save keeps the old base
- A failed save-as leaves the tab's file and title as they were: adopting another chat's file would make every later save fail
- A save-as written after the tab opened another chat does not give that chat its file or title

State:
- The chain of pending saves, and per chat of the tab its file, title and base, in refs
- Each requested save that has not had its turn, with the merges made since the request, in a ref

Facts:
- The composer's draft is kept by the chat's file, so a save-as moves it to the new file's key before the tab takes that file; else text and comments are lost
- A merge keeps the tab's own message objects, as undo of a removed attachment, a running reply and branching find messages by identity; one that the other device changed and this user did not is replaced by the stored one, and the re-read text of a live reference does not count as this user's change
- A turn of the tab's own save that landed although its answer was lost is not added twice
- A save-as has no base and is unguarded; its answer becomes the first base
- A running turn keeps the save functions it was sent with, so they must not capture the history file
- Save-as records the new file inside the chain, because the next save there can run before the tab renders with it
- A failed refresh of the chat lists does not count as a failed save

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](attachments.ts.md)
- [`src/frontend/features/chat/chatStore.ts`](chatStore.ts.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/lib/chatTurn.ts`](../../lib/chatTurn.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/historyFile.ts`](../../lib/domain/historyFile.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useChatPersistence`](#interface-useChatPersistence) | function | ×1 | ×1 |  | `src/frontend/features/chat/useChatPersistence.ts:57-209` |

<a id="interface-useChatPersistence"></a>

**`useChatPersistence`** · `src/frontend/features/chat/useChatPersistence.ts:57-209` · function · ×1 files · ×1 uses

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
