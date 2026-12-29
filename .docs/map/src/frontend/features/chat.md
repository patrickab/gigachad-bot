# `src/frontend/features/chat`

The chat with a language model: conversation view, chat tools, what the model reads of attachments, saved chats.

Each tab of the app can hold one chat, with its own messages, enabled tools and history file. The message box, its drafts and the attachment previews are not here: agent sessions use them too, so they live in `src/frontend/features/conversation/`, and the chat adds its tools menu through one of the box's slots.

A message starts in the shared message box, which hands text and attachments to `useChatTurns.ts`. That step re-reads active attachments that refer to an app document or a file on disk, extracts text from uploads and passes the request to `chatStore.ts`, which keeps the tab's messages in memory and streams the reply into them at an even pace, while `ChatContainer.tsx` draws them as question and answer pairs. When the attachments of a question cannot be read, nothing is sent or saved: the pair leaves the chat, the text goes back into the message box and the reason shows beside it. When an answer ends, `useChatPersistence.ts` saves the chat, provided it has a history file by then; a stopped or failed answer is saved too. If another device continued the chat meanwhile, the new turn is stored behind that device's turns and the tab shows both, while an edit of an earlier question is refused. A failed or refused save, and a file that could not be attached, are told to the user beside the message box.

## Boundaries

- Scrolling, turn cards, tool call rows, the message box and attachment views come from `src/frontend/features/conversation/`, which agent sessions share; what only the chat has is drawn here
- Which kind of result a tool call carries is decided in `lib/toolCalls.ts`; `toolRenderers.tsx` picks the display of that result by that kind, while the call's row follows the tool name
- Whether another device continued a chat is decided in `lib/chatTurn.ts` alone
- The app shell (`src/frontend/app/_components/`) and the phone's chat session build on this directory; the agent session view does not import it

## Where to change

- Change how a chat tool's call looks, or whether it starts enabled (which tools exist is the server's answer): `src/frontend/features/chat/toolRenderers.tsx`, `src/frontend/features/chat/tools.ts`
- Change what the model reads of an attached file: `src/frontend/features/chat/attachments.ts`, `src/frontend/features/chat/useChatTurns.ts`
- Change what happens when an earlier question is edited: `src/frontend/features/chat/useChatTurns.ts`
- Change how a chat opens at a search hit: `src/frontend/features/chat/ChatContainer.tsx`, `src/frontend/features/chat/ChatPicker.tsx`
- Change how a tab takes in the turns another device added to its chat: `src/frontend/features/chat/useChatPersistence.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`messages/`](chat/messages.md)                            | Draws the messages of a chat: questions with their attachments, and answers with their reasoning. |
| [`ChatContainer.tsx`](chat/ChatContainer.tsx.md)           | The chat view: the conversation's question and answer pairs, the floating composer and attachment previews. |
| [`ChatPair.tsx`](chat/ChatPair.tsx.md)                     | Draws one question and answer of a chat, open as a full card or collapsed as a short preview. |
| [`ChatPicker.tsx`](chat/ChatPicker.tsx.md)                 | The Alt+C picker: finds saved chats by title or content, with a preview, and opens them in the active tab. |
| [`ChatPreview.tsx`](chat/ChatPreview.tsx.md)               | Shows the last turns of a saved chat read-only, as the preview inside the chat picker. |
| [`ContextUsage.tsx`](chat/ContextUsage.tsx.md)             | Shows in the top bar how much of the model's context window the chat's last turn used. |
| [`ToolsMenu.tsx`](chat/ToolsMenu.tsx.md)                   | The message box's menu that switches the tab's chat tools on and off; it stays open while toggling. |
| [`attachToComposer.ts`](chat/attachToComposer.ts.md)       | Attaches an existing file to the chat composer as a live reference to its source. |
| [`attachments.ts`](chat/attachments.ts.md)                 | The chat's side of attachments: what the model reads of them, their URLs, the request and deleting uploads. |
| [`chatStore.ts`](chat/chatStore.ts.md)                     | Holds one tab's chat messages and usage, and streams the model's reply into them. |
| [`tokenPacer.ts`](chat/tokenPacer.ts.md)                   | Smooths streamed reply text, so it appears at a steady pace instead of in bursts. |
| [`toolRenderers.tsx`](chat/toolRenderers.tsx.md)           | Draws a chat's tool call: its row and, below it, the result such as a plot, diagram or sources. |
| [`toolRun.tsx`](chat/toolRun.tsx.md)                       | Converts a chat's tool call into the form agent sessions use, so both share one tool row. |
| [`tools.ts`](chat/tools.ts.md)                             | Defines how chat tools look and start: their labels, icons and whether they are on by default. |
| [`useChatConfig.ts`](chat/useChatConfig.ts.md)             | Gives every tab the available models and system prompts, and saves changes to the model setup. |
| [`useChatPersistence.ts`](chat/useChatPersistence.ts.md)   | Saves a tab's chat to its history file: save-as, quick save and the save after each turn. |
| [`useChatPicker.ts`](chat/useChatPicker.ts.md)             | Loads the chat picker's data: the login's listed chats and search hits in their content. |
| [`useChatSkills.ts`](chat/useChatSkills.ts.md)             | The plain chat's own skills as the composer's `$&lt;name>` suggestions, not the skill library of agent sessions. |
| [`useChatTurns.ts`](chat/useChatTurns.ts.md)               | Runs a chat's turns: sending a message, editing an earlier question, and changing its attachments. |
| [`useEnabledTools.ts`](chat/useEnabledTools.ts.md)         | Keeps which tools the model may call in each tab's chat, starting new chats with the user's last choice. |
| [`useFilePicker.ts`](chat/useFilePicker.ts.md)             | Runs the chat's picker for files on the host: opens the file from an empty chat, attaches it to a started one. |
| [`useProjectDocuments.ts`](chat/useProjectDocuments.ts.md) | Runs the chat's document picker (Alt+X): attaches documents, canvases or the project's architecture to a message. |
| [`useSeedModel.ts`](chat/useSeedModel.ts.md)               | The model a tab's chat starts with: the user's last used one, none when the catalog does not serve it. Never fall back… |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/markdown/`](../components/content/markdown.md)
- [`src/frontend/components/content/passages/`](../components/content/passages.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/top-bar/`](../components/ui/top-bar.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/conversation/`](conversation.md)
- [`src/frontend/features/conversation/composer/`](conversation/composer.md)
- [`src/frontend/features/conversation/preview/`](conversation/preview.md)
- [`src/frontend/features/conversation/tools/`](conversation/tools.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/perf/`](../lib/perf.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/mobile/chat/`](mobile/chat.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatReveal`](chat/ChatContainer.tsx.md#interface-ChatReveal) | interface | ×4 | ×4 | Asks the chat of `historyFile` to scroll to a pair; a new `seq` asks again. With a `hit` it scrolls to the match and… | `src/frontend/features/chat/ChatContainer.tsx:38-43` |
| [`ChatRevealHit`](chat/ChatContainer.tsx.md#interface-ChatRevealHit) | interface | ×2 | ×2 | The `ordinal`-th match of `query` in a pair's question or answer, as the chat search counts it. | `src/frontend/features/chat/ChatContainer.tsx:28-32` |
| [`ChatStore`](chat/chatStore.ts.md#interface-ChatStore) | interface | ×2 | ×2 |  | `src/frontend/features/chat/chatStore.ts:23-29` |
| [`joinNotices`](chat/useChatTurns.ts.md#interface-joinNotices) | function | ×2 | ×2 | All standing notices as one text, so that an older one never hides a newer; undefined without any. | `src/frontend/features/chat/useChatTurns.ts:59-61` |
| [`ChatContainer`](chat/ChatContainer.tsx.md#interface-ChatContainer) | function | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:130-366` |
| [`ChatContainerProps`](chat/ChatContainer.tsx.md#interface-ChatContainerProps) | interface | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:66-92` |
| [`ChatContextUsage`](chat/ContextUsage.tsx.md#interface-ChatContextUsage) | function | ×1 | ×1 | Reads like `12.3k \| 1%`, tokens only when the context window is unknown; hidden before the first turn. | `src/frontend/features/chat/ContextUsage.tsx:13-32` |
| [`ChatPicker`](chat/ChatPicker.tsx.md#interface-ChatPicker) | function | ×1 | ×1 | Panel over every chat of the login, opened by Alt+C in the active tab. | `src/frontend/features/chat/ChatPicker.tsx:67-70` |
| [`NO_MODEL`](chat/useChatTurns.ts.md#interface-NO_MODEL) | constant | ×1 | ×1 |  | `src/frontend/features/chat/useChatTurns.ts:50` |
| [`PlotCallBody`](chat/toolRenderers.tsx.md#interface-PlotCallBody) | function | ×1 | ×1 | Nothing for calls that are no plot. | `src/frontend/features/chat/toolRenderers.tsx:35-57` |
| [`buildAttachedSend`](chat/attachments.ts.md#interface-buildAttachedSend) | function | ×1 | ×1 | Parse what is still unparsed and build the request with prior and new image paths; rejects when the parsing fails. | `src/frontend/features/chat/attachments.ts:150-178` |
| [`chatUnsaved`](chat/useChatTurns.ts.md#interface-chatUnsaved) | constant | ×1 | ×1 |  | `src/frontend/features/chat/useChatTurns.ts:54` |
| [`createChatStore`](chat/chatStore.ts.md#interface-createChatStore) | function | ×1 | ×1 |  | `src/frontend/features/chat/chatStore.ts:39-118` |
| [`deactivateSentImages`](chat/attachments.ts.md#interface-deactivateSentImages) | function | ×1 | ×1 | Switch off the images named in `sentPaths`. | `src/frontend/features/chat/attachments.ts:181-197` |
| [`normalizeMessageAttachments`](chat/attachments.ts.md#interface-normalizeMessageAttachments) | function | ×1 | ×1 |  | `src/frontend/features/chat/attachments.ts:33-36` |
| [`useChatConfig`](chat/useChatConfig.ts.md#interface-useChatConfig) | function | ×1 | ×1 |  | `src/frontend/features/chat/useChatConfig.ts:21-25` |
| [`useChatPersistence`](chat/useChatPersistence.ts.md#interface-useChatPersistence) | function | ×1 | ×1 |  | `src/frontend/features/chat/useChatPersistence.ts:42-173` |
| [`useChatTurns`](chat/useChatTurns.ts.md#interface-useChatTurns) | function | ×1 | ×1 | Send and edit chat turns; every answer that ends, also a stopped or failed one, is saved. | `src/frontend/features/chat/useChatTurns.ts:73-273` |
| [`useEnabledTools`](chat/useEnabledTools.ts.md#interface-useEnabledTools) | function | ×1 | ×1 | The enabled tools of the enclosing tab's chat; in the app's chrome, of the tab in front. | `src/frontend/features/chat/useEnabledTools.ts:63-86` |
| [`useFilePicker`](chat/useFilePicker.ts.md#interface-useFilePicker) | function | ×1 | ×1 | `tell` sets the composer's notice, an empty one clears it. | `src/frontend/features/chat/useFilePicker.ts:20-60` |
| [`useProjectDocuments`](chat/useProjectDocuments.ts.md#interface-useProjectDocuments) | function | ×1 | ×1 |  | `src/frontend/features/chat/useProjectDocuments.ts:20-112` |
| [`useSeedEnabledTools`](chat/useEnabledTools.ts.md#interface-useSeedEnabledTools) | function | ×1 | ×1 | Store in the enclosing tab the tools its chat starts with, once the saved choice is known. | `src/frontend/features/chat/useEnabledTools.ts:50-60` |
| [`useSeedModel`](chat/useSeedModel.ts.md#interface-useSeedModel) | function | ×1 | ×1 | Seed the enclosing tab's blank or gone model; `catalog` is null while it loads. | `src/frontend/features/chat/useSeedModel.ts:15-25` |
| [`withAttachments`](chat/attachments.ts.md#interface-withAttachments) | function | ×1 | ×1 | Replace a message's attachments and rebuild the model-facing `hiddenContent` from them. | `src/frontend/features/chat/attachments.ts:52-54` |

**`ChatReveal`** · `src/frontend/features/chat/ChatContainer.tsx:38-43` · interface · ×4 files · ×4 uses

```tsx
export interface ChatReveal
```

Asks the chat of `historyFile` to scroll to a pair; a new `seq` asks again.
With a `hit` it scrolls to the match and paints the query's matches until a reveal without one, or another chat.

**`ChatRevealHit`** · `src/frontend/features/chat/ChatContainer.tsx:28-32` · interface · ×2 files · ×2 uses

```tsx
export interface ChatRevealHit
```

The `ordinal`-th match of `query` in a pair's question or answer, as the chat search counts it.

**`ChatStore`** · `src/frontend/features/chat/chatStore.ts:23-29` · interface · ×2 files · ×2 uses

```ts
export interface ChatStore extends Pick<Store<ChatState>, "get" | "subscribe">
```

**`joinNotices`** · `src/frontend/features/chat/useChatTurns.ts:59-61` · function · ×2 files · ×2 uses

```ts
export function joinNotices(...notices: (string | null)[]): string | undefined
```

All standing notices as one text, so that an older one never hides a newer; undefined without any.

**`ChatContainer`** · `src/frontend/features/chat/ChatContainer.tsx:130-366` · function · ×1 files · ×1 uses

```tsx
export function ChatContainer({
  chatId,
  draftKey,
  historyFile = null,
  messages,
  historyLoading = false,
  loadFailure = null,
  isStreaming,
  onSend,
  onCancel,
  onEditPair,
  onBranch,
  reveal,
  branchMessageIdx,
  slug = null,
  extracting,
  chatInputRef,
  attachmentActions,
  attachMenuItems,
  composerLeading,
  composerNotice,
}: ChatContainerProps)
```

**`ChatContainerProps`** · `src/frontend/features/chat/ChatContainer.tsx:66-92` · interface · ×1 files · ×1 uses

```tsx
export interface ChatContainerProps
```

**`ChatContextUsage`** · `src/frontend/features/chat/ContextUsage.tsx:13-32` · function · ×1 files · ×1 uses

```tsx
export function ChatContextUsage({ chat, model }: { chat: ChatStore; model: string })
```

Reads like `12.3k | 1%`, tokens only when the context window is unknown; hidden before the first turn.

**`ChatPicker`** · `src/frontend/features/chat/ChatPicker.tsx:67-70` · function · ×1 files · ×1 uses

```tsx
export function ChatPicker({ onOpenChat }: { onOpenChat: OpenChat })
```

Panel over every chat of the login, opened by Alt+C in the active tab.

- Tab / Shift+Tab cycles the project filter
- A query lists the chats whose title holds every word, then the content hits of the others
- Picking a hit opens its chat at the match

**`NO_MODEL`** · `src/frontend/features/chat/useChatTurns.ts:50` · constant · ×1 files · ×1 uses

```ts
export const NO_MODEL
```

**`PlotCallBody`** · `src/frontend/features/chat/toolRenderers.tsx:35-57` · function · ×1 files · ×1 uses

```tsx
export function PlotCallBody({ record }: { record: ToolCallRecord })
```

Nothing for calls that are no plot.

**`buildAttachedSend`** · `src/frontend/features/chat/attachments.ts:150-178` · function · ×1 files · ×1 uses

```ts
export async function buildAttachedSend(
  opts: {
    text: string
    /** Already marked active. */
    attachments: Attachment[]
    priorMessages: Message[]
    chatId: string
    slug: string | null
    baseParams: Omit<ChatRequest, "chat_id" | "user_msg" | "img_paths" | "project_slug">
  },
  parse: ParseAttachments,
): Promise<{ enriched: Attachment[]; request: ChatRequest }>
```

Parse what is still unparsed and build the request with prior and new image paths; rejects when the parsing fails.

**`chatUnsaved`** · `src/frontend/features/chat/useChatTurns.ts:54` · constant · ×1 files · ×1 uses

```ts
export const chatUnsaved
```

**`createChatStore`** · `src/frontend/features/chat/chatStore.ts:39-118` · function · ×1 files · ×1 uses

```ts
export function createChatStore(): ChatStore
```

**`deactivateSentImages`** · `src/frontend/features/chat/attachments.ts:181-197` · function · ×1 files · ×1 uses

```ts
export function deactivateSentImages(messages: Message[], sentPaths: string[]): Message[]
```

Switch off the images named in `sentPaths`.

**`normalizeMessageAttachments`** · `src/frontend/features/chat/attachments.ts:33-36` · function · ×1 files · ×1 uses

```ts
export function normalizeMessageAttachments(msg: Message, chatId: string | null, slug: string | null): Message
```

**`useChatConfig`** · `src/frontend/features/chat/useChatConfig.ts:21-25` · function · ×1 files · ×1 uses

```ts
export function useChatConfig()
```

**`useChatPersistence`** · `src/frontend/features/chat/useChatPersistence.ts:42-173` · function · ×1 files · ×1 uses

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

**`useChatTurns`** · `src/frontend/features/chat/useChatTurns.ts:73-273` · function · ×1 files · ×1 uses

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

Send and edit chat turns; every answer that ends, also a stopped or failed one, is saved.

- `track` counts a send as busy while its attachments are read and extracted
- `save` writes the chat's file, a no-op without one, and rejects when it fails
- `turnError` says why the last send, edit or autosave did not go through, until a later one does

**`useEnabledTools`** · `src/frontend/features/chat/useEnabledTools.ts:63-86` · function · ×1 files · ×1 uses

```ts
export function useEnabledTools(): EnabledToolsState
```

The enabled tools of the enclosing tab's chat; in the app's chrome, of the tab in front.

**`useFilePicker`** · `src/frontend/features/chat/useFilePicker.ts:20-60` · function · ×1 files · ×1 uses

```ts
export function useFilePicker({ hasMessages, chatInputRef, track, tell, onOpenItem }: {
  hasMessages: boolean
  chatInputRef: RefObject<ChatInputHandle | null>
  track: <T>(work: () => Promise<T>) => Promise<T>
  tell: (notice: string) => void
  onOpenItem: (item: WorkspaceItem) => void
})
```

`tell` sets the composer's notice, an empty one clears it.

**`useProjectDocuments`** · `src/frontend/features/chat/useProjectDocuments.ts:20-112` · function · ×1 files · ×1 uses

```ts
export function useProjectDocuments({
  isActive,
  chatShown,
  projectSlug,
  chatId,
  chatInputRef,
  track,
}: {
  isActive: boolean
  chatShown: boolean
  projectSlug: string | null
  chatId: string
  chatInputRef: RefObject<ChatInputHandle | null>
  track: <T>(work: () => Promise<T>) => Promise<T>
})
```

**`useSeedEnabledTools`** · `src/frontend/features/chat/useEnabledTools.ts:50-60` · function · ×1 files · ×1 uses

```ts
export function useSeedEnabledTools(): void
```

Store in the enclosing tab the tools its chat starts with, once the saved choice is known.

**`useSeedModel`** · `src/frontend/features/chat/useSeedModel.ts:15-25` · function · ×1 files · ×1 uses

```ts
export function useSeedModel(catalog: ModelsResponse | null): void
```

Seed the enclosing tab's blank or gone model; `catalog` is null while it loads.

**`withAttachments`** · `src/frontend/features/chat/attachments.ts:52-54` · function · ×1 files · ×1 uses

```ts
export function withAttachments(msg: Message, attachments: Attachment[]): Message
```

Replace a message's attachments and rebuild the model-facing `hiddenContent` from them.
