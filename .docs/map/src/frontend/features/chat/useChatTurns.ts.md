# `src/frontend/features/chat/useChatTurns.ts`

Runs a chat's turns: sending a message, editing an earlier question, and changing its attachments.

It sits between the chat view and the chat store. Before a send it re-reads referenced files and extracts text from uploads; when the answer ends it autosaves the chat, after storing a completed answer's diagrams and plots as documents.

Consumes:
- The tab's configuration, prompts and enabled tools, which decide the request
- The tab's save function, which writes nothing for a chat without a file and rejects when a save fails
- Whether the chat's saved history has arrived
- The tab's busy counter, which covers a send while its attachments are read and extracted
- The app's undoable deletion

Provides:
- Send, resolving to whether the answer completed
- Edit of a question, which replaces it and every later turn
- Switching, removing and editing attachments of sent messages
- The reason the last edit was not carried out or the last autosave failed, which the tab also sets when a branch or another save fails; a send that is not refused clears it

Invariants:
- Nothing is sent while the chat's saved history is missing, or the reply would be saved over it; this is checked again after the attachments were read, as the tab can have moved to another chat meanwhile
- An edit saves the shortened history first and touches the chat only when that succeeded
- The save after an answer is queued at once and waits for the documents inside the queue, so a later turn or edit is saved after it
- A stopped or failed answer is saved with its question, because the draft is already cleared
- Removing an attachment changes the message at once; its upload is deleted after the undo window, and only when the open chat owns it
- An undo must not land in another chat loaded into the tab meanwhile

Facts:
- A send refused for a missing history, or because the tab left the chat while attachments were read, resolves to false without a message to the user
- An edit refused because another device continued the chat shows that reason; any other failed save of an edit shows a general one
- Reads finish later than they start, so results are patched into the chat as it is then, not as it was
- A question's attachments are all switched active again on send, also when an edit sends them again
- When extracting text fails, the answer slot shows the failure, the pair is saved and nothing is sent to the model
- Removing an attachment does not save the chat: the stored message keeps it until the next save
- A turn's documents are created as new ones: one whose name is taken is refused, and the failure is ignored

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](attachments.ts.md)
- [`src/frontend/features/chat/chatStore.ts`](chatStore.ts.md)
- [`src/frontend/features/chat/useEnabledTools.ts`](useEnabledTools.ts.md)
- [`src/frontend/features/conversation/attachments.ts`](../conversation/attachments.ts.md)
- [`src/frontend/lib/chatTurn.ts`](../../lib/chatTurn.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`chatUnsaved`](#interface-chatUnsaved) | constant | ×1 | ×1 | What the reader is told when saving the chat to its file failed. | `src/frontend/features/chat/useChatTurns.ts:63` |
| [`useChatTurns`](#interface-useChatTurns) | function | ×1 | ×1 | Send and edit chat turns: attachment intake, tool artifacts, autosave, pair edit, and undoable attachment removal. | `src/frontend/features/chat/useChatTurns.ts:76-290` |
| [`EDIT_UNSAVED`](#interface-EDIT_UNSAVED) | constant | ×0 | ×0 | What the reader is told when an edit's cut could not be saved: the pair stays. | `src/frontend/features/chat/useChatTurns.ts:60` |

<a id="interface-chatUnsaved"></a>

**`chatUnsaved`** · `src/frontend/features/chat/useChatTurns.ts:63` · constant · ×1 files · ×1 uses

```ts
export const chatUnsaved
```

What the reader is told when saving the chat to its file failed.

<a id="interface-useChatTurns"></a>

**`useChatTurns`** · `src/frontend/features/chat/useChatTurns.ts:76-290` · function · ×1 files · ×1 uses

```ts
export function useChatTurns({
  chat,
  chatId,
  projectSlug,
  config,
  reasoningEffort,
  prompts,
  historyLoading,
  track,
  save,
}: {
  chat: ChatStore
  chatId: string
  projectSlug: string | null
  config: TabConfig
  reasoningEffort: string
  prompts: Record<string, string>
  /** The chat's saved history has not arrived, also after a failed load. */
  historyLoading: boolean
  track: <T>(work: () => Promise<T>) => Promise<T>
  save: (messages: Message[], usage: Usage, ready?: Promise<unknown>) => Promise<void>
})
```

Send and edit chat turns: attachment intake, tool artifacts, autosave, pair edit, and undoable attachment removal.

- `track` counts a send as busy while its attachments are read and extracted
- `save` writes the file the chat has by then (a no-op without one), once `ready` is settled; it rejects when it fails
- `turnError`: why the last edit left its pair in place or the last autosave failed, null once a later edit or a send
  goes through. The tab reports a failed branch or save there too (`setTurnError`)

<a id="interface-EDIT_UNSAVED"></a>

**`EDIT_UNSAVED`** · `src/frontend/features/chat/useChatTurns.ts:60` · constant · ×0 files · ×0 uses

```ts
export const EDIT_UNSAVED
```

What the reader is told when an edit's cut could not be saved: the pair stays.
