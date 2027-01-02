# `src/frontend/features/chat/useChatTurns.ts`

Runs a chat's turns: sending a message, editing an earlier question, and changing its attachments.

It sits between the chat view and the chat store. Before a send it re-reads referenced files and extracts text from uploads; it saves the chat when the question is sent, when the answer ends and after attachment changes.

Consumes:
- The tab's configuration, prompts and enabled tools, which decide the request
- The user's saved settings for image downscaling and for the search domain and instructions, which go into the request too
- The tab's save function, which writes nothing for a chat without a file and rejects when a save fails
- Whether the chat's saved history has arrived
- The tab's busy counter, which covers a send while its attachments are read and extracted
- The app's undoable deletion

Provides:
- Send, resolving to whether the answer completed and rejecting when the attachments cannot be read
- Edit of a question, which replaces it and every later turn and tells whether its text, and attachments, belong back in the composer
- Switching, removing and editing attachments of sent messages, each saved with the chat
- The reason the last edit was not carried out, the last question was not sent or the last save failed, which the tab also sets when a branch or another save fails; a send that is not refused clears it

Invariants:
- Nothing is sent while the chat's saved history is missing, or the reply would be saved over it; this is checked again after the attachments were read, as the tab can have moved to another chat meanwhile
- An edit saves the shortened history first and touches the chat only when that succeeded
- A question is saved as soon as it is sent and again with its answer, also a stopped or failed one, because the draft is already cleared
- A question whose attachments cannot be read leaves the chat again unsaved and nothing goes to the model, so the composer must take it back
- Removing an attachment changes and saves the chat at once; its upload is deleted after the undo window, and only if that save succeeded, else the stored chat would name a deleted file
- An undo must not land in another chat loaded into the tab meanwhile

Facts:
- The saves of a send are not awaited: the reply starts at once and the next message can be sent meanwhile
- A later successful autosave clears the notice of an earlier failed one, as it writes the whole chat
- An edit whose reply was stopped counts as sent: only a failed answer, or a question no longer last, hands the text back
- The performance record `send` is started by the chat view and dropped here when nothing goes to the model
- With attachments whose text is extracted, the question shows before the model's request: that request can miss the trace of `send`, as an earlier request of the same send took it
- A send refused for a missing history, or because the tab left the chat while attachments were read, resolves to false without a message to the user
- An edit refused because another device continued the chat shows that reason; any other failed save of an edit shows a general one
- An edit whose attachments cannot be read has already dropped and saved away the old question and later turns; it answers `unread`
- Reads finish later than they start, so results are patched into the chat as it is then, not as it was
- A question's attachments are all switched active again on send, also when an edit sends them again

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](attachments.ts.md)
- [`src/frontend/features/chat/chatStore.ts`](chatStore.ts.md)
- [`src/frontend/features/chat/useChatRequestSettings.ts`](useChatRequestSettings.ts.md)
- [`src/frontend/features/chat/useEnabledTools.ts`](useEnabledTools.ts.md)
- [`src/frontend/features/conversation/attachments.ts`](../conversation/attachments.ts.md)
- [`src/frontend/lib/chatTurn.ts`](../../lib/chatTurn.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`joinNotices`](#interface-joinNotices) | function | ×2 | ×2 | All standing notices as one text, so that an older one never hides a newer; undefined without any. | `src/frontend/features/chat/useChatTurns.ts:58-60` |
| [`NO_MODEL`](#interface-NO_MODEL) | constant | ×1 | ×1 |  | `src/frontend/features/chat/useChatTurns.ts:47` |
| [`chatUnsaved`](#interface-chatUnsaved) | constant | ×1 | ×1 |  | `src/frontend/features/chat/useChatTurns.ts:53` |
| [`useChatTurns`](#interface-useChatTurns) | function | ×1 | ×1 | Send and edit chat turns; a question is saved when it is sent, its answer once it ends, also a stopped or failed one. | `src/frontend/features/chat/useChatTurns.ts:78-285` |
| [`EDIT_UNSAVED`](#interface-EDIT_UNSAVED) | constant | ×0 | ×0 |  | `src/frontend/features/chat/useChatTurns.ts:49` |

<a id="interface-joinNotices"></a>

**`joinNotices`** · `src/frontend/features/chat/useChatTurns.ts:58-60` · function · ×2 files · ×2 uses

```ts
export function joinNotices(...notices: (string | null)[]): string | undefined
```

All standing notices as one text, so that an older one never hides a newer; undefined without any.

<a id="interface-NO_MODEL"></a>

**`NO_MODEL`** · `src/frontend/features/chat/useChatTurns.ts:47` · constant · ×1 files · ×1 uses

```ts
export const NO_MODEL
```

<a id="interface-chatUnsaved"></a>

**`chatUnsaved`** · `src/frontend/features/chat/useChatTurns.ts:53` · constant · ×1 files · ×1 uses

```ts
export const chatUnsaved
```

<a id="interface-useChatTurns"></a>

**`useChatTurns`** · `src/frontend/features/chat/useChatTurns.ts:78-285` · function · ×1 files · ×1 uses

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
  /** The chat's saved history has not arrived, also after a failed load: nothing is sent, the reply would be saved over it. */
  historyLoading: boolean
  track: <T>(work: () => Promise<T>) => Promise<T>
  save: (messages: Message[], usage: Usage) => Promise<void>
})
```

Send and edit chat turns; a question is saved when it is sent, its answer once it ends, also a stopped or failed one.

- `track` counts a send as busy while its attachments are read and extracted
- `save` writes the chat's file, a no-op without one, and rejects when it fails
- `turnError` says why the last send, edit or autosave did not go through, until a later one does

<a id="interface-EDIT_UNSAVED"></a>

**`EDIT_UNSAVED`** · `src/frontend/features/chat/useChatTurns.ts:49` · constant · ×0 files · ×0 uses

```ts
export const EDIT_UNSAVED
```
