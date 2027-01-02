# `src/frontend/features/chat`

The chat with a language model: conversation view, chat tools, what the model reads of attachments, saved chats.

Each tab of the app can hold one chat, with its own messages, enabled tools and history file. The message box, its drafts and the attachment previews are not here: agent sessions use them too, so they live in `src/frontend/features/conversation/`, and the chat adds its tools menu through one of the box's slots.

A message starts in the shared message box, which hands text and attachments to `useChatTurns.ts`. That step re-reads active attachments that refer to an app document or a file on disk, extracts text from uploads and passes the request to `chatStore.ts`, which keeps the tab's messages in memory and streams the reply into them at an even pace, while `ChatContainer.tsx` draws them as question and answer pairs. When the attachments of a question cannot be read, nothing is sent or saved: the pair leaves the chat, the text goes back into the message box and the reason shows beside it. `useChatPersistence.ts` saves the chat when the question is sent and again when the answer ends, also a stopped or failed one, and after a change to a sent attachment, provided the chat has a history file by then. When another device wrote the chat, `useChatChanges.ts` has the tab read it again once no reply runs; a save puts this tab's new turns behind the other device's, while an edit of an earlier question is refused. A failed or refused save, and a file that could not be attached, are told to the user beside the message box.

## Boundaries

- Scrolling, turn cards, tool call rows, the message box, attachment views and the search hit bar come from `src/frontend/features/conversation/`, which agent sessions share; what only the chat has is drawn here
- Which kind of result a tool call carries is decided in `lib/toolCalls.ts`; `toolRenderers.tsx` picks the display of that result by that kind, while the call's row follows the tool name
- How a stored chat compares with a tab's messages comes from the comparisons and the guarded save in `lib/chatTurn.ts`
- The app shell (`src/frontend/app/_components/`) and the phone's chat session build on this directory; the agent session view does not import it

## Where to change

- Change how a chat tool's call looks, or whether it starts enabled (which tools exist is the server's answer): `src/frontend/features/chat/toolRenderers.tsx`, `src/frontend/features/chat/tools.ts`
- Change what the model reads of an attached file: `src/frontend/features/chat/attachments.ts`, `src/frontend/features/chat/useChatTurns.ts`
- Change what happens when an earlier question is edited: `src/frontend/features/chat/useChatTurns.ts`
- Change how a chat opens at a search hit or steps through the hits: `src/frontend/features/chat/ChatContainer.tsx`, `src/frontend/features/chat/ChatPicker.tsx`
- Change when and how a tab takes in the turns another device added to its chat: `src/frontend/features/chat/useChatChanges.ts`, `src/frontend/features/chat/useChatPersistence.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                             | Description |
| ---------------------------------------------------------------- | --- |
| [`messages/`](chat/messages.md)                                  | Draws the messages of a chat: questions with their attachments, and answers with their reasoning. |
| [`ChatContainer.tsx`](chat/ChatContainer.tsx.md)                 | The chat view: the conversation's question and answer pairs, the floating composer and attachment previews. |
| [`ChatPair.tsx`](chat/ChatPair.tsx.md)                           | Draws one question and answer of a chat, open as a full card or collapsed as a short preview. |
| [`ChatPicker.tsx`](chat/ChatPicker.tsx.md)                       | The Alt+C picker: finds saved chats by title or content, with a preview, and opens them in the active tab. |
| [`ChatPreview.tsx`](chat/ChatPreview.tsx.md)                     | Shows the last turns of a saved chat read-only, as the preview inside the chat picker. |
| [`ContextUsage.tsx`](chat/ContextUsage.tsx.md)                   | Shows in the top bar how much of the model's context window the chat's last turn used. |
| [`ToolsMenu.tsx`](chat/ToolsMenu.tsx.md)                         | Menu of the chat's message box that switches the chat tools on and off. |
| [`attachToComposer.ts`](chat/attachToComposer.ts.md)             | Attaches an existing file to the chat composer as a live reference to its source. |
| [`attachments.ts`](chat/attachments.ts.md)                       | The chat's side of attachments: what the model reads of them, their URLs, the request and deleting uploads. |
| [`chatStore.ts`](chat/chatStore.ts.md)                           | Holds one tab's chat messages and usage, and streams the model's reply into them. |
| [`tokenPacer.ts`](chat/tokenPacer.ts.md)                         | Smooths streamed reply text, so it appears at a steady pace instead of in bursts. |
| [`toolRenderers.tsx`](chat/toolRenderers.tsx.md)                 | Draws a chat's tool call: its row and, below it, the result such as a plot, diagram or sources. |
| [`toolRun.tsx`](chat/toolRun.tsx.md)                             | Converts a chat's tool call into the form agent sessions use, so both share one tool row. |
| [`tools.ts`](chat/tools.ts.md)                                   | Defines how chat tools look and start: their labels, icons and whether they are on by default. |
| [`useChatChanges.ts`](chat/useChatChanges.ts.md)                 | Keeps an open chat current with other devices: reads it again once one of them wrote its file, never during a reply… |
| [`useChatConfig.ts`](chat/useChatConfig.ts.md)                   | Gives every tab the available models and system prompts, and saves changes to the model setup. |
| [`useChatPersistence.ts`](chat/useChatPersistence.ts.md)         | Saves a tab's chat to its history file and takes in what other devices wrote to it. |
| [`useChatPicker.ts`](chat/useChatPicker.ts.md)                   | Loads the chat picker's data: the login's listed chats and search hits in their content. |
| [`useChatRequestSettings.ts`](chat/useChatRequestSettings.ts.md) | The user's image and search settings as the fields every chat request carries, current whenever a setting changes. |
| [`useChatSkills.ts`](chat/useChatSkills.ts.md)                   | Offers the plain chat's skills as `$name` suggestions in the message box. |
| [`useChatTurns.ts`](chat/useChatTurns.ts.md)                     | Runs a chat's turns: sending a message, editing an earlier question, and changing its attachments. |
| [`useEnabledTools.ts`](chat/useEnabledTools.ts.md)               | Keeps which tools the model may call in each tab's chat, starting new chats with the user's last choice. |
| [`useFilePicker.ts`](chat/useFilePicker.ts.md)                   | Runs the chat's picker for files on the host: opens the file from an empty chat, attaches it to a started one. |
| [`useProjectDocuments.ts`](chat/useProjectDocuments.ts.md)       | Runs the chat's document picker (Alt+X): attaches documents, canvases or the project's architecture to a message. |
| [`useSeedModel.ts`](chat/useSeedModel.ts.md)                     | Gives a new chat tab the model the user used last, or none when the catalog does not serve it. |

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
| [`ChatReveal`](chat/ChatContainer.tsx.md#interface-ChatReveal) | interface | ×4 | ×4 | Asks the chat of `historyFile` to scroll to a pair; a new `seq` asks again. With a `hit` it scrolls to the match,… | `src/frontend/features/chat/ChatContainer.tsx:41-46` |
| [`ChatRevealHit`](chat/ChatContainer.tsx.md#interface-ChatRevealHit) | interface | ×2 | ×2 | The `ordinal`-th match of `query` in a pair's question or answer, as the chat search counts it. | `src/frontend/features/chat/ChatContainer.tsx:30-34` |
| [`ChatStore`](chat/chatStore.ts.md#interface-ChatStore) | interface | ×2 | ×2 |  | `src/frontend/features/chat/chatStore.ts:24-30` |
| [`joinNotices`](chat/useChatTurns.ts.md#interface-joinNotices) | function | ×2 | ×2 | All standing notices as one text, so that an older one never hides a newer; undefined without any. | `src/frontend/features/chat/useChatTurns.ts:58-60` |
| [`useChatChanges`](chat/useChatChanges.ts.md#interface-useChatChanges) | function | ×2 | ×2 | Call `catchUp` after another device changed the chat, once `isBusy` is over. One that rejects runs again after the next… | `src/frontend/features/chat/useChatChanges.ts:8-31` |
| [`ChatContainer`](chat/ChatContainer.tsx.md#interface-ChatContainer) | function | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:155-416` |
| [`ChatContainerProps`](chat/ChatContainer.tsx.md#interface-ChatContainerProps) | interface | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:91-117` |
| [`ChatContextUsage`](chat/ContextUsage.tsx.md#interface-ChatContextUsage) | function | ×1 | ×1 | Reads like `12.3k \| 1%`, tokens only when the context window is unknown; hidden before the first turn. | `src/frontend/features/chat/ContextUsage.tsx:13-32` |
| [`ChatPicker`](chat/ChatPicker.tsx.md#interface-ChatPicker) | function | ×1 | ×1 | Panel over every chat of the login, opened by Alt+C in the active tab. | `src/frontend/features/chat/ChatPicker.tsx:67-70` |
| [`NO_MODEL`](chat/useChatTurns.ts.md#interface-NO_MODEL) | constant | ×1 | ×1 |  | `src/frontend/features/chat/useChatTurns.ts:47` |
| [`PlotCallBody`](chat/toolRenderers.tsx.md#interface-PlotCallBody) | function | ×1 | ×1 | Nothing for calls that are no plot. | `src/frontend/features/chat/toolRenderers.tsx:36-58` |
| [`applyReferenceReads`](chat/attachments.ts.md#interface-applyReferenceReads) | function | ×1 | ×1 | Untouched messages keep their identity. | `src/frontend/features/chat/attachments.ts:107-112` |
| [`buildAttachedSend`](chat/attachments.ts.md#interface-buildAttachedSend) | function | ×1 | ×1 | Parse what is still unparsed and build the request with prior and new image paths; rejects when the parsing fails. | `src/frontend/features/chat/attachments.ts:138-166` |
| [`chatTools`](chat/tools.ts.md#interface-chatTools) | function | ×1 | ×1 | The offered tools, known ones first; while `offered` is undefined the known ones stand in. | `src/frontend/features/chat/tools.ts:37-44` |
| [`chatUnsaved`](chat/useChatTurns.ts.md#interface-chatUnsaved) | constant | ×1 | ×1 |  | `src/frontend/features/chat/useChatTurns.ts:53` |
| [`createChatStore`](chat/chatStore.ts.md#interface-createChatStore) | function | ×1 | ×1 |  | `src/frontend/features/chat/chatStore.ts:40-125` |
| [`deactivateSentImages`](chat/attachments.ts.md#interface-deactivateSentImages) | function | ×1 | ×1 | Switch off the images named in `sentPaths`. | `src/frontend/features/chat/attachments.ts:169-185` |
| [`normalizeMessageAttachments`](chat/attachments.ts.md#interface-normalizeMessageAttachments) | function | ×1 | ×1 |  | `src/frontend/features/chat/attachments.ts:34-37` |
| [`readLiveReferences`](chat/attachments.ts.md#interface-readLiveReferences) | function | ×1 | ×1 | What the live references of the chat and of `draft` hold now: every send reads them again. | `src/frontend/features/chat/attachments.ts:102-104` |
| [`startingTools`](chat/tools.ts.md#interface-startingTools) | function | ×1 | ×1 | The user's saved choice, else the defaults; a tool new to that choice starts by default, or as the tool it follows. | `src/frontend/features/chat/tools.ts:47-56` |
| [`useChatConfig`](chat/useChatConfig.ts.md#interface-useChatConfig) | function | ×1 | ×1 |  | `src/frontend/features/chat/useChatConfig.ts:21-25` |
| [`useChatPersistence`](chat/useChatPersistence.ts.md#interface-useChatPersistence) | function | ×1 | ×1 |  | `src/frontend/features/chat/useChatPersistence.ts:57-209` |
| [`useChatRequestSettings`](chat/useChatRequestSettings.ts.md#interface-useChatRequestSettings) | function | ×1 | ×1 |  | `src/frontend/features/chat/useChatRequestSettings.ts:8-16` |
| [`useChatTurns`](chat/useChatTurns.ts.md#interface-useChatTurns) | function | ×1 | ×1 | Send and edit chat turns; a question is saved when it is sent, its answer once it ends, also a stopped or failed one. | `src/frontend/features/chat/useChatTurns.ts:78-285` |
| [`useEnabledTools`](chat/useEnabledTools.ts.md#interface-useEnabledTools) | function | ×1 | ×1 | The enabled tools of the enclosing tab's chat; in the app's chrome, of the tab in front. | `src/frontend/features/chat/useEnabledTools.ts:45-68` |
| [`useFilePicker`](chat/useFilePicker.ts.md#interface-useFilePicker) | function | ×1 | ×1 | `tell` sets the composer's notice, an empty one clears it. | `src/frontend/features/chat/useFilePicker.ts:20-60` |
| [`useProjectDocuments`](chat/useProjectDocuments.ts.md#interface-useProjectDocuments) | function | ×1 | ×1 |  | `src/frontend/features/chat/useProjectDocuments.ts:20-112` |
| [`useSeedEnabledTools`](chat/useEnabledTools.ts.md#interface-useSeedEnabledTools) | function | ×1 | ×1 | Store in the enclosing tab the tools its chat starts with, once the saved choice is known. | `src/frontend/features/chat/useEnabledTools.ts:32-42` |
| [`useSeedModel`](chat/useSeedModel.ts.md#interface-useSeedModel) | function | ×1 | ×1 | Seed the enclosing tab's blank or gone model; `catalog` is null while it loads. | `src/frontend/features/chat/useSeedModel.ts:15-25` |
| [`withAttachments`](chat/attachments.ts.md#interface-withAttachments) | function | ×1 | ×1 | Replace a message's attachments and rebuild the model-facing `hiddenContent` from them. | `src/frontend/features/chat/attachments.ts:53-55` |

**`ChatReveal`** · `src/frontend/features/chat/ChatContainer.tsx:41-46` · interface · ×4 files · ×4 uses

```tsx
export interface ChatReveal
```

Asks the chat of `historyFile` to scroll to a pair; a new `seq` asks again.
With a `hit` it scrolls to the match, paints the query's matches and offers to step through them, until cleared,
a reveal without one, or another chat.

**`ChatRevealHit`** · `src/frontend/features/chat/ChatContainer.tsx:30-34` · interface · ×2 files · ×2 uses

```tsx
export interface ChatRevealHit
```

The `ordinal`-th match of `query` in a pair's question or answer, as the chat search counts it.

**`ChatStore`** · `src/frontend/features/chat/chatStore.ts:24-30` · interface · ×2 files · ×2 uses

```ts
export interface ChatStore extends Pick<Store<ChatState>, "get" | "subscribe">
```

**`joinNotices`** · `src/frontend/features/chat/useChatTurns.ts:58-60` · function · ×2 files · ×2 uses

```ts
export function joinNotices(...notices: (string | null)[]): string | undefined
```

All standing notices as one text, so that an older one never hides a newer; undefined without any.

**`useChatChanges`** · `src/frontend/features/chat/useChatChanges.ts:8-31` · function · ×2 files · ×2 uses

```ts
export function useChatChanges({ historyFile, isBusy, catchUp }: {
  historyFile: string | null
  isBusy: boolean
  catchUp: () => Promise<void>
})
```

Call `catchUp` after another device changed the chat, once `isBusy` is over. One that rejects runs again after the next change or busy time.

**`ChatContainer`** · `src/frontend/features/chat/ChatContainer.tsx:155-416` · function · ×1 files · ×1 uses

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

**`ChatContainerProps`** · `src/frontend/features/chat/ChatContainer.tsx:91-117` · interface · ×1 files · ×1 uses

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

**`NO_MODEL`** · `src/frontend/features/chat/useChatTurns.ts:47` · constant · ×1 files · ×1 uses

```ts
export const NO_MODEL
```

**`PlotCallBody`** · `src/frontend/features/chat/toolRenderers.tsx:36-58` · function · ×1 files · ×1 uses

```tsx
export function PlotCallBody({ record }: { record: ToolCallRecord })
```

Nothing for calls that are no plot.

**`applyReferenceReads`** · `src/frontend/features/chat/attachments.ts:107-112` · function · ×1 files · ×1 uses

```ts
export function applyReferenceReads(messages: Message[], reads: ReferenceReads): Message[]
```

Untouched messages keep their identity.

**`buildAttachedSend`** · `src/frontend/features/chat/attachments.ts:138-166` · function · ×1 files · ×1 uses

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

**`chatTools`** · `src/frontend/features/chat/tools.ts:37-44` · function · ×1 files · ×1 uses

```ts
export function chatTools(offered: readonly string[] | undefined): readonly ToolMeta[]
```

The offered tools, known ones first; while `offered` is undefined the known ones stand in.

**`chatUnsaved`** · `src/frontend/features/chat/useChatTurns.ts:53` · constant · ×1 files · ×1 uses

```ts
export const chatUnsaved
```

**`createChatStore`** · `src/frontend/features/chat/chatStore.ts:40-125` · function · ×1 files · ×1 uses

```ts
export function createChatStore(): ChatStore
```

**`deactivateSentImages`** · `src/frontend/features/chat/attachments.ts:169-185` · function · ×1 files · ×1 uses

```ts
export function deactivateSentImages(messages: Message[], sentPaths: string[]): Message[]
```

Switch off the images named in `sentPaths`.

**`normalizeMessageAttachments`** · `src/frontend/features/chat/attachments.ts:34-37` · function · ×1 files · ×1 uses

```ts
export function normalizeMessageAttachments(msg: Message, chatId: string | null, slug: string | null): Message
```

**`readLiveReferences`** · `src/frontend/features/chat/attachments.ts:102-104` · function · ×1 files · ×1 uses

```ts
export function readLiveReferences(messages: Message[], draft: Attachment[] = []): Promise<ReferenceReads>
```

What the live references of the chat and of `draft` hold now: every send reads them again.

**`startingTools`** · `src/frontend/features/chat/tools.ts:47-56` · function · ×1 files · ×1 uses

```ts
export function startingTools(tools: readonly ToolMeta[], saved: UserSettings["enabled_tools"]): string[]
```

The user's saved choice, else the defaults; a tool new to that choice starts by default, or as the tool it follows.

**`useChatConfig`** · `src/frontend/features/chat/useChatConfig.ts:21-25` · function · ×1 files · ×1 uses

```ts
export function useChatConfig()
```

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

**`useChatRequestSettings`** · `src/frontend/features/chat/useChatRequestSettings.ts:8-16` · function · ×1 files · ×1 uses

```ts
export function useChatRequestSettings(): Pick<ChatRequest, "downscale_images" | "tool_options">
```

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

**`useEnabledTools`** · `src/frontend/features/chat/useEnabledTools.ts:45-68` · function · ×1 files · ×1 uses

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

**`useSeedEnabledTools`** · `src/frontend/features/chat/useEnabledTools.ts:32-42` · function · ×1 files · ×1 uses

```ts
export function useSeedEnabledTools(): void
```

Store in the enclosing tab the tools its chat starts with, once the saved choice is known.

**`useSeedModel`** · `src/frontend/features/chat/useSeedModel.ts:15-25` · function · ×1 files · ×1 uses

```ts
export function useSeedModel(catalog: ModelsResponse | null): void
```

Seed the enclosing tab's blank or gone model; `catalog` is null while it loads.

**`withAttachments`** · `src/frontend/features/chat/attachments.ts:53-55` · function · ×1 files · ×1 uses

```ts
export function withAttachments(msg: Message, attachments: Attachment[]): Message
```

Replace a message's attachments and rebuild the model-facing `hiddenContent` from them.
