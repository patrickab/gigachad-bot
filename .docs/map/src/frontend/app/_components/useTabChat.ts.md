# `src/frontend/app/_components/useTabChat.ts`

Runs one tab's chat: loads and saves its history, sends turns, handles attachments and keyboard shortcuts.

It is called whatever the tab shows, so a chat keeps running while the tab shows a canvas or a document. It joins the chat feature's separate parts and hands the result to the tab's content.

Consumes:
- The tab's history file, project and model settings from the tab context
- Saved chats from the data layer, and its word that another device changed one
- The user's last used model, as the start value for a new tab
- The backend's branching, which copies from the history file and not from the tab's messages

Provides:
- `chatProps`, the chat component's props except those the tab decides (send, reveal, composer lead and its own notice)
- The open chat takes in what another device wrote, once no reply streams and its history is loaded
- Seeds the tab's enabled tools once the user's settings are loaded
- Shortcuts for save and open file, only while the tab is active and shows its chat
- The reason a history load failed, with a retry that loads again
- One busy state for attaching a file and for a send that prepares its attachments
- An edited message that was not sent, or whose answer failed, is put back into the composer, ahead of any draft; its attachments too when they could not be read
- A branch at a turn, opened once created; a failure keeps the chat and is shown as the turn error
- A failed save-as or quick save shown as the turn error; the save-as dialog closes either way
- One composer notice that joins the turn error and the attach error, the latter also taking the file picker's failures

Invariants:
- While a saved chat's history is missing, also after a failed load, nothing is sent and quick save does nothing: either would replace a history nobody read
- A loaded chat is handed to the saves as their base, as the file held it
- Clearing the messages to load a chat also forgets which chat was held, so a return to the earlier chat loads it again instead of showing it empty
- A chat whose history has loaded, or that had none, keeps its messages when it is saved under a new name or moved; while its history is missing, a move reads it again
- A new tab's model comes from the last used one, never from a name written in the code
- Before branching, turns the file lacks as far as the tab knows are saved, because the opened branch replaces them in the tab
- Save-as clears the turn error before it writes, not after: a reply that ends meanwhile may have reported its own failed save

State:
- The messages and the streaming flag, in a chat store
- Which history file is loaded and why the last load failed, in component state

Facts:
- A history is read only once the change feed delivers later changes (`syncCursorReady`), else a change made during the read is missed
- A handed-back edit is written to the draft stores under the current draft key, as the composer may not be mounted and a save-as during the send moves the key
- No shortcut may clear the messages: the history file and chat id would stay, and the next save would overwrite the saved chat
- Alt+R belongs to the OCR panel, which opens over the chat; a handler for it here would run first, on window in the capture phase
- The save before a branch can put another device's turns before the chosen one, so its position is looked up again
- Branching a chat whose turns are all saved writes nothing first, also when another device continued it
- A failed load leaves the chat in its loading state, so its empty messages are not taken for an empty chat
- The shortcuts listen in the capture phase to win over focused editors, but leave alone keys typed into an element that owns every key (`data-owns-keys`)
- A history that arrives after the tab moved to another chat is dropped
- The project documents hook must run before the file picker, which reports through its attach error

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/components/ui/ArchitectureIcon.tsx`](../../components/ui/ArchitectureIcon.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](../../features/chat/attachments.ts.md)
- [`src/frontend/features/chat/chatStore.ts`](../../features/chat/chatStore.ts.md)
- [`src/frontend/features/chat/useChatChanges.ts`](../../features/chat/useChatChanges.ts.md)
- [`src/frontend/features/chat/useChatConfig.ts`](../../features/chat/useChatConfig.ts.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](../../features/chat/useChatPersistence.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/chat/useEnabledTools.ts`](../../features/chat/useEnabledTools.ts.md)
- [`src/frontend/features/chat/useFilePicker.ts`](../../features/chat/useFilePicker.ts.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/chat/useSeedModel.ts`](../../features/chat/useSeedModel.ts.md)
- [`src/frontend/features/conversation/attachments.ts`](../../features/conversation/attachments.ts.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../../features/conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../../features/conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/conversation/composer/useDraftAttachments.ts`](../../features/conversation/composer/useDraftAttachments.ts.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](../../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/settings/ReasoningSelector.tsx`](../../features/settings/ReasoningSelector.tsx.md)
- [`src/frontend/hooks/useBusyCount.ts`](../../hooks/useBusyCount.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/historyFile.ts`](../../lib/domain/historyFile.ts.md)
- [`src/frontend/lib/domain/pairs.ts`](../../lib/domain/pairs.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](TabContent.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTabChat`](#interface-useTabChat) | function | ×1 | ×1 |  | `src/frontend/app/_components/useTabChat.ts:33-209` |

<a id="interface-useTabChat"></a>

**`useTabChat`** · `src/frontend/app/_components/useTabChat.ts:33-209` · function · ×1 files · ×1 uses

```ts
export function useTabChat({ onOpenChat, onOpenItem }: { onOpenChat: (historyFile: string) => void; onOpenItem: (item: WorkspaceItem) => void })
```
