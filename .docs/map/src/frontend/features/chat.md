# `src/frontend/features/chat`

The chat with a language model: conversation view, message box, attachments, tools, saving and finding saved chats.

Each tab of the app can hold one chat, with its own messages, enabled tools and history file. The message box and its placement are also used by agent sessions, so a change to them shows in both.

A message starts in the message box (`composer/`), which, unless an empty chat has a folder picked to start an agent session in, hands text and attachments to `useChatTurns.ts`. That step re-reads active attachments that refer to an app document or a file on disk, extracts text from uploads and passes the request to `chatStore.ts`, which keeps the tab's messages in memory and streams the reply into them at an even pace, while `ChatContainer.tsx` draws them as question and answer pairs. When an answer completes, its diagrams and plots are stored as documents, then `useChatPersistence.ts` saves the chat, provided it has a history file by then; a stopped or failed answer is saved too. If another device continued the chat meanwhile, the new turn is stored behind that device's turns and the tab shows both, while an edit of an earlier question is refused. A failed or refused save is told to the user beside the message box.

## Boundaries

- Scrolling, turn cards and tool call rows come from `src/frontend/features/conversation/`, which agent sessions share; the chat's own content is drawn here, and so are the message box and attachment views that agent sessions also use
- Which kind of result a tool call carries is decided in `lib/toolCalls.ts`; `toolRenderers.tsx` picks the display of that result by that kind, while the call's row follows the tool name
- Whether another device continued a chat is decided in `lib/chatTurn.ts` alone
- The app shell (`src/frontend/app/_components/`) and the agent session view (`src/frontend/features/pi/`) build on this directory

## Where to change

- Offer the model a new tool in the chat, or change which tools are on by default: `src/frontend/features/chat/toolRenderers.tsx`, `src/frontend/features/chat/tools.ts`
- Change what the model reads of an attached file: `src/frontend/features/chat/attachments.ts`, `src/frontend/features/chat/useChatTurns.ts`
- Change what happens when an earlier question is edited: `src/frontend/features/chat/useChatTurns.ts`
- Change how a chat opens at a search hit: `src/frontend/features/chat/ChatContainer.tsx`, `src/frontend/features/chat/ChatPicker.tsx`
- Change how a tab takes in the turns another device added to its chat: `src/frontend/features/chat/useChatPersistence.ts`
- Change the greeting and position of the message box in an empty conversation: `src/frontend/features/chat/ComposerDock.tsx`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                         | Description |
| ------------------------------------------------------------ | --- |
| [`composer/`](chat/composer.md)                              | The message box of desktop chats and agents: draft text, attachments, drawings, staged text, suggestions and sending. |
| [`messages/`](chat/messages.md)                              | Draws the messages of a conversation: questions, answers with their reasoning, attachments and code results. |
| [`preview/`](chat/preview.md)                                | Shows a chat attachment without leaving the conversation: a peek on hover, a full view, or editing in Neovim. |
| [`ChatContainer.tsx`](chat/ChatContainer.tsx.md)             | The chat view: the conversation's question and answer pairs, the floating composer and attachment previews. |
| [`ChatPair.tsx`](chat/ChatPair.tsx.md)                       | Draws one question and answer of a chat, open as a full card or collapsed as a short preview. |
| [`ChatPicker.tsx`](chat/ChatPicker.tsx.md)                   | The Alt+C picker: finds saved chats by title or content, with a preview, and opens them in the active tab. |
| [`ChatPreview.tsx`](chat/ChatPreview.tsx.md)                 | Shows the last turns of a saved chat read-only, as the preview inside the chat picker. |
| [`ComposerDock.tsx`](chat/ComposerDock.tsx.md)               | Positions the floating message composer: at the bottom of a conversation, or lifted under a greeting when it is empty. |
| [`ContextUsage.tsx`](chat/ContextUsage.tsx.md)               | Shows in the top bar how much of the model's context window the chat's last turn used. |
| [`EnabledToolsContext.tsx`](chat/EnabledToolsContext.tsx.md) | Keeps which tools the model may call in each tab's chat, and remembers the last choice for new chats. |
| [`attachToComposer.ts`](chat/attachToComposer.ts.md)         | Attaches an existing file to the chat composer as a live reference to its source. |
| [`attachments.ts`](chat/attachments.ts.md)                   | The rules for chat attachments: what the model reads of them, their URLs, refreshing referenced files, deleting uploads. |
| [`chatStore.ts`](chat/chatStore.ts.md)                       | Holds one tab's chat messages and usage, and streams the model's reply into them. |
| [`tokenPacer.ts`](chat/tokenPacer.ts.md)                     | Smooths streamed reply text, so it appears at a steady pace instead of in bursts. |
| [`toolRenderers.tsx`](chat/toolRenderers.tsx.md)             | Draws a chat's tool call: its row and, below it, the result such as a plot, diagram, sources or files. |
| [`toolRun.tsx`](chat/toolRun.tsx.md)                         | Converts a chat's tool call into the form agent sessions use, so both share one tool row. |
| [`tools.ts`](chat/tools.ts.md)                               | The table of tools a chat can offer the model, with their labels, icons and which are on by default. |
| [`useAttachmentLabel.ts`](chat/useAttachmentLabel.ts.md)     | Decides the name shown for a chat attachment, preferring the display name its project gave the file. |
| [`useChatConfig.ts`](chat/useChatConfig.ts.md)               | Gives every tab the available models and system prompts, and saves changes to the model setup. |
| [`useChatPersistence.ts`](chat/useChatPersistence.ts.md)     | Saves a tab's chat to its history file: save-as, quick save and the save after each turn. |
| [`useChatPicker.ts`](chat/useChatPicker.ts.md)               | Loads the chat picker's data: the login's listed chats and search hits in their content. |
| [`useChatTurns.ts`](chat/useChatTurns.ts.md)                 | Runs a chat's turns: sending a message, editing an earlier question, and changing its attachments. |
| [`useFilePicker.ts`](chat/useFilePicker.ts.md)               | Runs the chat's picker for files on the host: opens the file from an empty chat, attaches it to a started one. |
| [`useProjectDocuments.ts`](chat/useProjectDocuments.ts.md)   | Runs the chat's document picker (Alt+X): attaches documents, canvases or the project's architecture to a message. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/markdown/`](../components/content/markdown.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/conversation/`](conversation.md)
- [`src/frontend/features/conversation/tools/`](conversation/tools.md)
- [`src/frontend/features/editor/`](editor.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/mobile/chat/`](mobile/chat.md)
- [`src/frontend/features/pi/`](pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`piDraftKey`](chat/composer/useComposerDraft.ts.md#interface-piDraftKey) | function | ×6 | ×8 | The draft key of Pi session `sessionKey`, also its chips' key. | `src/frontend/features/chat/composer/useComposerDraft.ts:45-47` |
| [`ChatReveal`](chat/ChatContainer.tsx.md#interface-ChatReveal) | interface | ×4 | ×4 | Asks the chat of `historyFile` to open and scroll to one question, the column's `reveal` by pair; a new `seq` re-fires… | `src/frontend/features/chat/ChatContainer.tsx:38-43` |
| [`ChatInputHandle`](chat/composer/ChatInput.tsx.md#interface-ChatInputHandle) | interface | ×3 | ×5 |  | `src/frontend/features/chat/composer/ChatInput.tsx:83-94` |
| [`ChatRevealHit`](chat/ChatContainer.tsx.md#interface-ChatRevealHit) | interface | ×2 | ×2 | A search hit in a pair: the `ordinal`-th match of `query` in its question or answer text, as the chat search counts it. | `src/frontend/features/chat/ChatContainer.tsx:28-32` |
| [`ChatStore`](chat/chatStore.ts.md#interface-ChatStore) | interface | ×2 | ×2 |  | `src/frontend/features/chat/chatStore.ts:13-26` |
| [`CompleteDraft`](chat/composer/CompletionMenu.tsx.md#interface-CompleteDraft) | type | ×2 | ×2 | Suggestions for `text` with the caret at `caret`, empty for none. | `src/frontend/features/chat/composer/CompletionMenu.tsx:29` |
| [`ComposerDock`](chat/ComposerDock.tsx.md#interface-ComposerDock) | function | ×2 | ×4 | The composer `children` floating at the bottom of `dock`'s column, with the greeting above it while lifted. The dock… | `src/frontend/features/chat/ComposerDock.tsx:66-85` |
| [`forgetComposerDraft`](chat/composer/useComposerDraft.ts.md#interface-forgetComposerDraft) | function | ×2 | ×2 | Drop the stored draft and chips of `draftKey`, e.g. a new chat's once its tab is closed. | `src/frontend/features/chat/composer/useComposerDraft.ts:50-53` |
| [`stageChip`](chat/composer/composerChips.ts.md#interface-stageChip) | function | ×2 | ×3 | Stage `chip` above the composer of `conversationKey`, after the chips already there. Returns the new chip's id. | `src/frontend/features/chat/composer/composerChips.ts:79-83` |
| [`useComposerDock`](chat/ComposerDock.tsx.md#interface-useComposerDock) | function | ×2 | ×2 | The layout of a conversation column's floating composer, shared by chats and Pi sessions. | `src/frontend/features/chat/ComposerDock.tsx:37-63` |
| [`useComposerDraft`](chat/composer/useComposerDraft.ts.md#interface-useComposerDraft) | function | ×2 | ×2 | The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading. | `src/frontend/features/chat/composer/useComposerDraft.ts:81-93` |
| [`AttachMenuItem`](chat/composer/ChatInput.tsx.md#interface-AttachMenuItem) | interface | ×1 | ×1 |  | `src/frontend/features/chat/composer/ChatInput.tsx:77-81` |
| [`AttachmentPreview`](chat/preview/AttachmentPreview.tsx.md#interface-AttachmentPreview) | function | ×1 | ×1 | Show `attachment`, nothing while it is null: an image in a floating window, anything else in the tab's file panel. | `src/frontend/features/chat/preview/AttachmentPreview.tsx:90-98` |
| [`ChatContainer`](chat/ChatContainer.tsx.md#interface-ChatContainer) | function | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:137-346` |
| [`ChatContainerProps`](chat/ChatContainer.tsx.md#interface-ChatContainerProps) | interface | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:69-102` |
| [`ChatContextUsage`](chat/ContextUsage.tsx.md#interface-ChatContextUsage) | function | ×1 | ×1 | A chat's readout, `12.3k \| 1%`: the last turn's tokens against the selected model's context window, tokens only when it… | `src/frontend/features/chat/ContextUsage.tsx:23-42` |
| [`ChatInput`](chat/composer/ChatInput.tsx.md#interface-ChatInput) | constant | ×1 | ×1 |  | `src/frontend/features/chat/composer/ChatInput.tsx:96-350` |
| [`ChatPicker`](chat/ChatPicker.tsx.md#interface-ChatPicker) | function | ×1 | ×1 | Panel over every chat of the login, opened by Alt+C in the active tab and docked under the top bar, the active tab's… | `src/frontend/features/chat/ChatPicker.tsx:68-71` |
| [`ComposerChip`](chat/composer/composerChips.ts.md#interface-ComposerChip) | interface | ×1 | ×1 |  | `src/frontend/features/chat/composer/composerChips.ts:22-26` |
| [`ComposerCompletion`](chat/composer/CompletionMenu.tsx.md#interface-ComposerCompletion) | interface | ×1 | ×3 | One suggestion for the draft. Applying it replaces `text.slice(from, to)` with `insert`, caret at `from + caretOffset`. | `src/frontend/features/chat/composer/CompletionMenu.tsx:21-26` |
| [`DraftPicker`](chat/composer/CompletionMenu.tsx.md#interface-DraftPicker) | interface | ×1 | ×1 | A choice the draft filters, shown in the menu instead of suggestions, e.g. a Pi extension's `select`. | `src/frontend/features/chat/composer/CompletionMenu.tsx:116-121` |
| [`EnabledToolsProvider`](chat/EnabledToolsContext.tsx.md#interface-EnabledToolsProvider) | function | ×1 | ×2 |  | `src/frontend/features/chat/EnabledToolsContext.tsx:70-111` |
| [`MessageAttachments`](chat/messages/MessageAttachments.tsx.md#interface-MessageAttachments) | constant | ×1 | ×1 |  | `src/frontend/features/chat/messages/MessageAttachments.tsx:90` |
| [`appendComposerDraft`](chat/composer/useComposerDraft.ts.md#interface-appendComposerDraft) | function | ×1 | ×1 | Put `text` behind the draft of `draftKey`. | `src/frontend/features/chat/composer/useComposerDraft.ts:56-59` |
| [`buildAttachedSend`](chat/attachments.ts.md#interface-buildAttachedSend) | function | ×1 | ×1 | Pure attachment-intake transform: parses unparsed non-image attachments (via injected `parse`), merges results back,… | `src/frontend/features/chat/attachments.ts:265-292` |
| [`chatUnsaved`](chat/useChatTurns.ts.md#interface-chatUnsaved) | constant | ×1 | ×1 | What the reader is told when saving the chat to its file failed. | `src/frontend/features/chat/useChatTurns.ts:67` |
| [`compactTokens`](chat/ContextUsage.tsx.md#interface-compactTokens) | function | ×1 | ×2 |  | `src/frontend/features/chat/ContextUsage.tsx:12-14` |
| [`composerDraftText`](chat/composer/useComposerDraft.ts.md#interface-composerDraftText) | function | ×1 | ×1 | The message `draftKey`'s composer would send now, without its attachments. | `src/frontend/features/chat/composer/useComposerDraft.ts:71-73` |
| [`contextTone`](chat/ContextUsage.tsx.md#interface-contextTone) | function | ×1 | ×1 | Context readout tone, by tokens not share: long contexts get slow, costly and forgetful whatever the window. Bold past… | `src/frontend/features/chat/ContextUsage.tsx:17-20` |
| [`createChatStore`](chat/chatStore.ts.md#interface-createChatStore) | function | ×1 | ×1 | A chat's messages and usage, and the one assistant reply streaming into them at a time. | `src/frontend/features/chat/chatStore.ts:37-104` |
| [`deactivateSentImages`](chat/attachments.ts.md#interface-deactivateSentImages) | function | ×1 | ×1 | Switch off the images a request named in its `img_paths`. | `src/frontend/features/chat/attachments.ts:295-311` |
| [`liveReferencePaths`](chat/attachments.ts.md#interface-liveReferencePaths) | function | ×1 | ×1 | Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its… | `src/frontend/features/chat/attachments.ts:167-169` |
| [`moveComposerDraft`](chat/composer/useComposerDraft.ts.md#interface-moveComposerDraft) | function | ×1 | ×1 | Move the unsent text and chips of `from` behind those of `to`, e.g. when a new chat gets its file. | `src/frontend/features/chat/composer/useComposerDraft.ts:62-68` |
| [`newChatDraftKey`](chat/composer/useComposerDraft.ts.md#interface-newChatDraftKey) | function | ×1 | ×2 | The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like… | `src/frontend/features/chat/composer/useComposerDraft.ts:35-37` |
| [`normalizeMessageAttachments`](chat/attachments.ts.md#interface-normalizeMessageAttachments) | function | ×1 | ×1 |  | `src/frontend/features/chat/attachments.ts:72-75` |
| [`tabDraftKey`](chat/composer/useComposerDraft.ts.md#interface-tabDraftKey) | function | ×1 | ×1 | The draft key of the chat a tab shows: by its history file once it has one. | `src/frontend/features/chat/composer/useComposerDraft.ts:40-42` |
| [`useChatConfig`](chat/useChatConfig.ts.md#interface-useChatConfig) | function | ×1 | ×1 | The model and prompt config every tab shares. | `src/frontend/features/chat/useChatConfig.ts:22-26` |
| [`useChatPersistence`](chat/useChatPersistence.ts.md#interface-useChatPersistence) | function | ×1 | ×1 | Save a tab's chat: explicit save-as, quick save, and autosaves once it has a history file. | `src/frontend/features/chat/useChatPersistence.ts:49-182` |
| [`useChatTurns`](chat/useChatTurns.ts.md#interface-useChatTurns) | function | ×1 | ×1 | Send and edit chat turns: attachment intake, tool artifacts, autosave, pair edit, and undoable attachment removal. | `src/frontend/features/chat/useChatTurns.ts:80-294` |
| [`useComposerChips`](chat/composer/composerChips.ts.md#interface-useComposerChips) | function | ×1 | ×1 | The chips of `conversationKey` and the key they live under; a null key gets a private in-memory one. | `src/frontend/features/chat/composer/composerChips.ts:126-143` |
| [`useEnabledTools`](chat/EnabledToolsContext.tsx.md#interface-useEnabledTools) | function | ×1 | ×1 | The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's: a toggle stays in its chat. | `src/frontend/features/chat/EnabledToolsContext.tsx:40-53` |
| [`useFilePicker`](chat/useFilePicker.ts.md#interface-useFilePicker) | function | ×1 | ×1 | Own the mounted-file picker: the root file listing, standalone opening in an empty chat, and staging on the composer… | `src/frontend/features/chat/useFilePicker.ts:21-71` |
| [`useProjectDocuments`](chat/useProjectDocuments.ts.md#interface-useProjectDocuments) | function | ×1 | ×1 | Own the document picker: project and global lists, selection into chat attachments, and the Alt+X shortcut. | `src/frontend/features/chat/useProjectDocuments.ts:22-111` |
| [`withAttachments`](chat/attachments.ts.md#interface-withAttachments) | function | ×1 | ×1 | Replace a message's attachments and rebuild the model-facing `hiddenContent` from them. | `src/frontend/features/chat/attachments.ts:91-93` |

**`piDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:45-47` · function · ×6 files · ×8 uses

```ts
export function piDraftKey(sessionKey: string): string
```

The draft key of Pi session `sessionKey`, also its chips' key.

**`ChatReveal`** · `src/frontend/features/chat/ChatContainer.tsx:38-43` · interface · ×4 files · ×4 uses

```tsx
export interface ChatReveal
```

Asks the chat of `historyFile` to open and scroll to one question, the column's `reveal` by pair; a new `seq` re-fires it for the same index.
With a `hit` it scrolls to the match and paints the query's matches until a reveal without one, or another chat.

**`ChatInputHandle`** · `src/frontend/features/chat/composer/ChatInput.tsx:83-94` · interface · ×3 files · ×5 uses

```tsx
export interface ChatInputHandle
```

**`ChatRevealHit`** · `src/frontend/features/chat/ChatContainer.tsx:28-32` · interface · ×2 files · ×2 uses

```tsx
export interface ChatRevealHit
```

A search hit in a pair: the `ordinal`-th match of `query` in its question or answer text, as the chat search counts it.

**`ChatStore`** · `src/frontend/features/chat/chatStore.ts:13-26` · interface · ×2 files · ×2 uses

```ts
export interface ChatStore extends Pick<Store<ChatState>, "get" | "subscribe">
```

**`CompleteDraft`** · `src/frontend/features/chat/composer/CompletionMenu.tsx:29` · type · ×2 files · ×2 uses

```tsx
export type CompleteDraft
```

Suggestions for `text` with the caret at `caret`, empty for none.

**`ComposerDock`** · `src/frontend/features/chat/ComposerDock.tsx:66-85` · function · ×2 files · ×4 uses

```tsx
export function ComposerDock({ dock, animate = false, children }: { dock: ComposerDockLayout; animate?: boolean; children: ReactNode })
```

The composer `children` floating at the bottom of `dock`'s column, with the greeting above it while lifted. The dock takes no pointer events itself: every box in it sets `pointer-events-auto`. `animate` eases its move to the bottom (a first send).

**`forgetComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:50-53` · function · ×2 files · ×2 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the stored draft and chips of `draftKey`, e.g. a new chat's once its tab is closed.

**`stageChip`** · `src/frontend/features/chat/composer/composerChips.ts:79-83` · function · ×2 files · ×3 uses

```ts
export function stageChip(conversationKey: string, chip: { label: string; text: string }): string
```

Stage `chip` above the composer of `conversationKey`, after the chips already there. Returns the new chip's id.

**`useComposerDock`** · `src/frontend/features/chat/ComposerDock.tsx:37-63` · function · ×2 files · ×2 uses

```tsx
export function useComposerDock(empty: boolean): ComposerDockLayout
```

The layout of a conversation column's floating composer, shared by chats and Pi sessions.

- The turns scroll on under the composer, `paddingBottom` keeps the last one clear of it, also while the composer is hidden
- A conversation known to be `empty` lifts the composer to just below the column's middle, under the greeting. A loading one keeps it at the bottom
- A lifted composer anchors the ambient backdrop's scene: the horizon just below its box, the light behind the box's middle

**`useComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:81-93` · function · ×2 files · ×2 uses

```ts
export function useComposerDraft(draftKey: string | null): [string, (update: SetStateAction<string>) => void]
```

The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading.

- `draftKey` names the conversation (a chat's history file, a Pi session), null keeps the text in memory only
- An empty draft removes its key

**`AttachMenuItem`** · `src/frontend/features/chat/composer/ChatInput.tsx:77-81` · interface · ×1 files · ×1 uses

```tsx
export interface AttachMenuItem
```

**`AttachmentPreview`** · `src/frontend/features/chat/preview/AttachmentPreview.tsx:90-98` · function · ×1 files · ×1 uses

```tsx
export function AttachmentPreview({ attachment, onClose, onContentChange }: {
  attachment: Attachment | null
  onClose: () => void
  onContentChange?: ContentChange
})
```

Show `attachment`, nothing while it is null: an image in a floating window, anything else in the tab's file panel.

- PDFs switch between the PDF and its rendered extraction, when MinerU produced one
- Text attachments switch between Neovim (setting on, the default then) and rendered markdown
- `onContentChange` stores edits of text attachments: Neovim `:w`, markdown task-list checkboxes

**`ChatContainer`** · `src/frontend/features/chat/ChatContainer.tsx:137-346` · function · ×1 files · ×1 uses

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
  onChatColumnChange,
}: ChatContainerProps)
```

**`ChatContainerProps`** · `src/frontend/features/chat/ChatContainer.tsx:69-102` · interface · ×1 files · ×1 uses

```tsx
export interface ChatContainerProps
```

**`ChatContextUsage`** · `src/frontend/features/chat/ContextUsage.tsx:23-42` · function · ×1 files · ×1 uses

```tsx
export function ChatContextUsage({ chat, model }: { chat: ChatStore; model: string })
```

A chat's readout, `12.3k | 1%`: the last turn's tokens against the selected model's context window, tokens only when it is unknown. Hidden before the first turn. Styled like the model chip's label.

**`ChatInput`** · `src/frontend/features/chat/composer/ChatInput.tsx:96-350` · constant · ×1 files · ×1 uses

```tsx
export const ChatInput
```

**`ChatPicker`** · `src/frontend/features/chat/ChatPicker.tsx:68-71` · function · ×1 files · ×1 uses

```tsx
export function ChatPicker({ onOpenChat }: { onOpenChat: OpenChat })
```

Panel over every chat of the login, opened by Alt+C in the active tab and docked under the top bar, the active tab's chat highlighted.

- Tab / Shift+Tab cycles the project filter: All, then projects by their newest chat
- No query: the chats grouped by project, the group with the newest chat first, chats newest first
- A query: chats whose title holds every word, each followed by its own content hits, then every content hit of the other chats, one row each
- Picking a chat opens it in the active tab, picking a hit reveals its pair and paints its match (`onOpenChat`)

**`ComposerChip`** · `src/frontend/features/chat/composer/composerChips.ts:22-26` · interface · ×1 files · ×1 uses

```ts
export interface ComposerChip
```

**`ComposerCompletion`** · `src/frontend/features/chat/composer/CompletionMenu.tsx:21-26` · interface · ×1 files · ×3 uses

```tsx
export interface ComposerCompletion extends MenuItem
```

One suggestion for the draft. Applying it replaces `text.slice(from, to)` with `insert`, caret at `from + caretOffset`.

**`DraftPicker`** · `src/frontend/features/chat/composer/CompletionMenu.tsx:116-121` · interface · ×1 files · ×1 uses

```tsx
export interface DraftPicker
```

A choice the draft filters, shown in the menu instead of suggestions, e.g. a Pi extension's `select`.

Attributes
----------
label : string
    Accessible name of the menu.
items : (query: string) => PickerItem[]
    Rows matching the draft, best first.

**`EnabledToolsProvider`** · `src/frontend/features/chat/EnabledToolsContext.tsx:70-111` · function · ×1 files · ×2 uses

```tsx
export function EnabledToolsProvider({ children }: { children: ReactNode })
```

**`MessageAttachments`** · `src/frontend/features/chat/messages/MessageAttachments.tsx:90` · constant · ×1 files · ×1 uses

```tsx
export const MessageAttachments
```

**`appendComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:56-59` · function · ×1 files · ×1 uses

```ts
export function appendComposerDraft(draftKey: string, text: string): void
```

Put `text` behind the draft of `draftKey`.

**`buildAttachedSend`** · `src/frontend/features/chat/attachments.ts:265-292` · function · ×1 files · ×1 uses

```ts
export async function buildAttachedSend(
  opts: {
    text: string
    attachments: Attachment[] // already marked active
    priorMessages: Message[]
    chatId: string
    slug: string | null
    baseParams: Omit<ChatRequest, "chat_id" | "user_msg" | "img_paths" | "project_slug">
  },
  parse: ParseAttachments,
): Promise<{ enriched: Attachment[]; request: ChatRequest }>
```

Pure attachment-intake transform: parses unparsed non-image attachments (via injected
`parse`), merges results back, and assembles the ChatRequest with prior + new image
paths. The optimistic placeholder and post-parse patch stay in the caller. Throws if
`parse` throws or an extraction failed, and the caller renders the failure.

**`chatUnsaved`** · `src/frontend/features/chat/useChatTurns.ts:67` · constant · ×1 files · ×1 uses

```ts
export const chatUnsaved
```

What the reader is told when saving the chat to its file failed.

**`compactTokens`** · `src/frontend/features/chat/ContextUsage.tsx:12-14` · function · ×1 files · ×2 uses

```tsx
export function compactTokens(tokens: number): string
```

**`composerDraftText`** · `src/frontend/features/chat/composer/useComposerDraft.ts:71-73` · function · ×1 files · ×1 uses

```ts
export function composerDraftText(draftKey: string): string
```

The message `draftKey`'s composer would send now, without its attachments.

**`contextTone`** · `src/frontend/features/chat/ContextUsage.tsx:17-20` · function · ×1 files · ×1 uses

```tsx
export function contextTone(tokens: number | null): string
```

Context readout tone, by tokens not share: long contexts get slow, costly and forgetful whatever the window. Bold past 200k, yellow past 400k.

**`createChatStore`** · `src/frontend/features/chat/chatStore.ts:37-104` · function · ×1 files · ×1 uses

```ts
export function createChatStore(): ChatStore
```

A chat's messages and usage, and the one assistant reply streaming into them at a time.

**`deactivateSentImages`** · `src/frontend/features/chat/attachments.ts:295-311` · function · ×1 files · ×1 uses

```ts
export function deactivateSentImages(messages: Message[], sentPaths: string[]): Message[]
```

Switch off the images a request named in its `img_paths`.

**`liveReferencePaths`** · `src/frontend/features/chat/attachments.ts:167-169` · function · ×1 files · ×1 uses

```ts
export function liveReferencePaths(attachments: Attachment[]): string[]
```

Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its last known text.

**`moveComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:62-68` · function · ×1 files · ×1 uses

```ts
export function moveComposerDraft(from: string, to: string): void
```

Move the unsent text and chips of `from` behind those of `to`, e.g. when a new chat gets its file.

**`newChatDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:35-37` · function · ×1 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like any other draft.

**`normalizeMessageAttachments`** · `src/frontend/features/chat/attachments.ts:72-75` · function · ×1 files · ×1 uses

```ts
export function normalizeMessageAttachments(msg: Message, chatId: string | null, slug: string | null): Message
```

**`tabDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:40-42` · function · ×1 files · ×1 uses

```ts
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string
```

The draft key of the chat a tab shows: by its history file once it has one.

**`useChatConfig`** · `src/frontend/features/chat/useChatConfig.ts:22-26` · function · ×1 files · ×1 uses

```ts
export function useChatConfig()
```

The model and prompt config every tab shares.

**`useChatPersistence`** · `src/frontend/features/chat/useChatPersistence.ts:49-182` · function · ×1 files · ×1 uses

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

**`useChatTurns`** · `src/frontend/features/chat/useChatTurns.ts:80-294` · function · ×1 files · ×1 uses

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

**`useComposerChips`** · `src/frontend/features/chat/composer/composerChips.ts:126-143` · function · ×1 files · ×1 uses

```ts
export function useComposerChips(conversationKey: string | null)
```

The chips of `conversationKey` and the key they live under; a null key gets a private in-memory one.

**`useEnabledTools`** · `src/frontend/features/chat/EnabledToolsContext.tsx:40-53` · function · ×1 files · ×1 uses

```tsx
export function useEnabledTools(): EnabledToolsState
```

The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's: a toggle stays in its chat.

**`useFilePicker`** · `src/frontend/features/chat/useFilePicker.ts:21-71` · function · ×1 files · ×1 uses

```ts
export function useFilePicker({ hasMessages, chatInputRef, track, onOpenItem }: {
  hasMessages: boolean
  chatInputRef: RefObject<ChatInputHandle | null>
  track: <T>(work: () => Promise<T>) => Promise<T>
  /** Opens a picked notebook in a tab, it has no overlay form. */
  onOpenItem: (item: WorkspaceItem) => void
})
```

Own the mounted-file picker: the root file listing, standalone opening in an empty chat, and staging on the composer otherwise.

**`useProjectDocuments`** · `src/frontend/features/chat/useProjectDocuments.ts:22-111` · function · ×1 files · ×1 uses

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

Own the document picker: project and global lists, selection into chat attachments, and the Alt+X shortcut.

**`withAttachments`** · `src/frontend/features/chat/attachments.ts:91-93` · function · ×1 files · ×1 uses

```ts
export function withAttachments(msg: Message, attachments: Attachment[]): Message
```

Replace a message's attachments and rebuild the model-facing `hiddenContent` from them.
