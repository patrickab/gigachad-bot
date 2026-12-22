# `src/frontend/features/chat`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                         | Description |
| ------------------------------------------------------------ | --- |
| [`composer/`](chat/composer.md)                              | ? |
| [`messages/`](chat/messages.md)                              | ? |
| [`preview/`](chat/preview.md)                                | ? |
| [`ChatContainer.tsx`](chat/ChatContainer.tsx.md)             | ? |
| [`ChatPair.tsx`](chat/ChatPair.tsx.md)                       | ? |
| [`ChatPicker.tsx`](chat/ChatPicker.tsx.md)                   | The Alt+C chat picker: every chat of the login grouped by project, searchable, with a preview of the highlighted one. |
| [`ChatPreview.tsx`](chat/ChatPreview.tsx.md)                 | Read-only preview of a chat in the picker: its last turns read from its history file, cached per file version. |
| [`ComposerDock.tsx`](chat/ComposerDock.tsx.md)               | ? |
| [`ContextUsage.tsx`](chat/ContextUsage.tsx.md)               | The chat's context readout in the top bar: the last turn's tokens against the selected model's context window. |
| [`EnabledToolsContext.tsx`](chat/EnabledToolsContext.tsx.md) | ? |
| [`attachToComposer.ts`](chat/attachToComposer.ts.md)         | Stages a file on the chat composer as a live reference; a failed read leaves the composer unchanged. |
| [`attachments.ts`](chat/attachments.ts.md)                   | Chat attachment handling: normalizing stored URLs, the model-facing hidden content, and live reference re-reads. |
| [`chatStore.ts`](chat/chatStore.ts.md)                       | A tab's chat state (messages, streaming flag, usage) and the one assistant reply streaming into it at a time. |
| [`tokenPacer.ts`](chat/tokenPacer.ts.md)                     | Jitter buffer for streamed text: chunks go in as they arrive, `emit` gets them at a steady pace. |
| [`toolRenderers.tsx`](chat/toolRenderers.tsx.md)             | Renders a tool call's card in a chat message, choosing the renderer by the family `toolPayload` returns. |
| [`toolRun.tsx`](chat/toolRun.tsx.md)                         | Adapts a chat tool call record to Pi's tool row (call, run and stage timeline), built once per record. |
| [`tools.ts`](chat/tools.ts.md)                               | The composer's tool table (labels, icons, defaults) and the label lookup for saved tool calls. Saved chats may hold… |
| [`useAttachmentLabel.ts`](chat/useAttachmentLabel.ts.md)     | ? |
| [`useChatConfig.ts`](chat/useChatConfig.ts.md)               | The model and prompt config every tab shares, read and saved through the shared backend resources. |
| [`useChatPersistence.ts`](chat/useChatPersistence.ts.md)     | Saving a tab's chat: explicit save-as, quick save and chained autosaves once it has a history file. |
| [`useChatPicker.ts`](chat/useChatPicker.ts.md)               | Data of the chat picker: every chat of the login, and debounced full-text search over them. |
| [`useChatTurns.ts`](chat/useChatTurns.ts.md)                 | A tab's chat turns: send, edit and delete pairs, building the request fields from the tab's config. |
| [`useFilePicker.ts`](chat/useFilePicker.ts.md)               | The mounted-file picker of a chat: listing the roots, opening a file standalone in an empty chat, else staging it. |
| [`useProjectDocuments.ts`](chat/useProjectDocuments.ts.md)   | The document picker of a chat: project and global document lists, selection into attachments, the Alt+X shortcut. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/conversation/`](conversation.md)
- [`src/frontend/features/conversation/tools/`](conversation/tools.md)
- [`src/frontend/features/editor/`](editor.md)
- [`src/frontend/features/learn/`](learn.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/pi/`](pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatReveal`](chat/ChatContainer.tsx.md#interface-ChatReveal) | interface | ×4 | ×4 | Asks the chat of `historyFile` to open and scroll to one question, the column's `reveal` by pair; a new `seq` re-fires… | `src/frontend/features/chat/ChatContainer.tsx:27-32` |
| [`ChatRevealHit`](chat/ChatContainer.tsx.md#interface-ChatRevealHit) | interface | ×3 | ×3 | A search hit in a pair: the `ordinal`-th match of `query` in its question or answer text, as the chat search counts it. | `src/frontend/features/chat/ChatContainer.tsx:17-21` |
| [`piDraftKey`](chat/composer/useComposerDraft.ts.md#interface-piDraftKey) | function | ×3 | ×3 | The draft key of Pi session `sessionKey`, also its chips' key. | `src/frontend/features/chat/composer/useComposerDraft.ts:40-42` |
| [`ChatInputHandle`](chat/composer/ChatInput.tsx.md#interface-ChatInputHandle) | interface | ×2 | ×3 |  | `src/frontend/features/chat/composer/ChatInput.tsx:79-86` |
| [`ChatStore`](chat/chatStore.ts.md#interface-ChatStore) | interface | ×2 | ×2 |  | `src/frontend/features/chat/chatStore.ts:13-24` |
| [`ComposerDock`](chat/ComposerDock.tsx.md#interface-ComposerDock) | function | ×2 | ×4 | The composer `children` floating at the bottom of `dock`'s column, with the greeting above it while lifted. The dock… | `src/frontend/features/chat/ComposerDock.tsx:66-85` |
| [`forgetComposerDraft`](chat/composer/useComposerDraft.ts.md#interface-forgetComposerDraft) | function | ×2 | ×2 | Drop the stored draft and chips of `draftKey`, e.g. a new chat's once its tab is closed. | `src/frontend/features/chat/composer/useComposerDraft.ts:45-48` |
| [`newChatDraftKey`](chat/composer/useComposerDraft.ts.md#interface-newChatDraftKey) | function | ×2 | ×2 | The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like… | `src/frontend/features/chat/composer/useComposerDraft.ts:35-37` |
| [`useComposerDock`](chat/ComposerDock.tsx.md#interface-useComposerDock) | function | ×2 | ×2 | The layout of a conversation column's floating composer, shared by chats and Pi sessions. | `src/frontend/features/chat/ComposerDock.tsx:37-63` |
| [`AttachMenuItem`](chat/composer/ChatInput.tsx.md#interface-AttachMenuItem) | interface | ×1 | ×1 |  | `src/frontend/features/chat/composer/ChatInput.tsx:73-77` |
| [`AttachmentPreview`](chat/preview/AttachmentPreview.tsx.md#interface-AttachmentPreview) | function | ×1 | ×1 | Show `attachment`, nothing while it is null: an image in a floating window, anything else in the tab's file panel. | `src/frontend/features/chat/preview/AttachmentPreview.tsx:88-96` |
| [`ChatContainer`](chat/ChatContainer.tsx.md#interface-ChatContainer) | function | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:123-312` |
| [`ChatContainerProps`](chat/ChatContainer.tsx.md#interface-ChatContainerProps) | interface | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:55-88` |
| [`ChatContextUsage`](chat/ContextUsage.tsx.md#interface-ChatContextUsage) | function | ×1 | ×1 | A chat's readout, `12.3k \| 1%`: the last turn's tokens against the selected model's context window, tokens only when it… | `src/frontend/features/chat/ContextUsage.tsx:23-42` |
| [`ChatInput`](chat/composer/ChatInput.tsx.md#interface-ChatInput) | constant | ×1 | ×1 |  | `src/frontend/features/chat/composer/ChatInput.tsx:88-337` |
| [`ChatPicker`](chat/ChatPicker.tsx.md#interface-ChatPicker) | function | ×1 | ×1 | Panel over every chat of the login, opened by Alt+C in the active tab and docked under the top bar, the active tab's… | `src/frontend/features/chat/ChatPicker.tsx:72-75` |
| [`CompleteDraft`](chat/composer/CompletionMenu.tsx.md#interface-CompleteDraft) | type | ×1 | ×1 | Suggestions for `text` with the caret at `caret`, empty for none. | `src/frontend/features/chat/composer/CompletionMenu.tsx:29` |
| [`ComposerCompletion`](chat/composer/CompletionMenu.tsx.md#interface-ComposerCompletion) | interface | ×1 | ×3 | One suggestion for the draft. Applying it replaces `text.slice(from, to)` with `insert`, caret at `from + caretOffset`. | `src/frontend/features/chat/composer/CompletionMenu.tsx:21-26` |
| [`DraftPicker`](chat/composer/CompletionMenu.tsx.md#interface-DraftPicker) | interface | ×1 | ×1 | A choice the draft filters, shown in the menu instead of suggestions, e.g. a Pi extension's `select`. | `src/frontend/features/chat/composer/CompletionMenu.tsx:113-118` |
| [`EnabledToolsProvider`](chat/EnabledToolsContext.tsx.md#interface-EnabledToolsProvider) | function | ×1 | ×2 |  | `src/frontend/features/chat/EnabledToolsContext.tsx:61-106` |
| [`MessageAttachments`](chat/messages/MessageAttachments.tsx.md#interface-MessageAttachments) | constant | ×1 | ×1 |  | `src/frontend/features/chat/messages/MessageAttachments.tsx:83` |
| [`compactTokens`](chat/ContextUsage.tsx.md#interface-compactTokens) | function | ×1 | ×2 |  | `src/frontend/features/chat/ContextUsage.tsx:12-14` |
| [`contextTone`](chat/ContextUsage.tsx.md#interface-contextTone) | function | ×1 | ×1 | Context readout tone, by tokens not share: long contexts get slow, costly and forgetful whatever the window. Bold past… | `src/frontend/features/chat/ContextUsage.tsx:17-20` |
| [`createChatStore`](chat/chatStore.ts.md#interface-createChatStore) | function | ×1 | ×1 | A chat's messages and usage, and the one assistant reply streaming into them at a time. | `src/frontend/features/chat/chatStore.ts:38-101` |
| [`liveReferencePaths`](chat/attachments.ts.md#interface-liveReferencePaths) | function | ×1 | ×1 | Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its… | `src/frontend/features/chat/attachments.ts:130-132` |
| [`normalizeMessageAttachments`](chat/attachments.ts.md#interface-normalizeMessageAttachments) | function | ×1 | ×1 |  | `src/frontend/features/chat/attachments.ts:63-66` |
| [`stageChip`](chat/composer/composerChips.ts.md#interface-stageChip) | function | ×1 | ×2 | Stage `chip` above the composer of `conversationKey`, after the chips already there. Returns the new chip's id. | `src/frontend/features/chat/composer/composerChips.ts:79-83` |
| [`useChatConfig`](chat/useChatConfig.ts.md#interface-useChatConfig) | function | ×1 | ×1 | The model and prompt config every tab shares. | `src/frontend/features/chat/useChatConfig.ts:22-26` |
| [`useChatPersistence`](chat/useChatPersistence.ts.md#interface-useChatPersistence) | function | ×1 | ×1 | Save a tab's chat: explicit save-as, quick save, and chained autosaves once it has a history file. | `src/frontend/features/chat/useChatPersistence.ts:16-81` |
| [`useChatTurns`](chat/useChatTurns.ts.md#interface-useChatTurns) | function | ×1 | ×1 | Send and edit chat turns: attachment intake, tool artifacts, autosave, pair delete and edit, and undoable attachment… | `src/frontend/features/chat/useChatTurns.ts:67-258` |
| [`useComposerChips`](chat/composer/composerChips.ts.md#interface-useComposerChips) | function | ×1 | ×1 | The chips of `conversationKey` and the key they live under; a null key gets a private in-memory one. | `src/frontend/features/chat/composer/composerChips.ts:113-130` |
| [`useComposerDraft`](chat/composer/useComposerDraft.ts.md#interface-useComposerDraft) | function | ×1 | ×1 | The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading. | `src/frontend/features/chat/composer/useComposerDraft.ts:56-68` |
| [`useEnabledTools`](chat/EnabledToolsContext.tsx.md#interface-useEnabledTools) | function | ×1 | ×1 | The enabled tools of the enclosing tab's chat, in the app's chrome of the tab in front's: a toggle stays in its chat. | `src/frontend/features/chat/EnabledToolsContext.tsx:36-44` |
| [`useFilePicker`](chat/useFilePicker.ts.md#interface-useFilePicker) | function | ×1 | ×1 | Own the mounted-file picker: the root file listing, standalone opening in an empty chat, and staging on the composer… | `src/frontend/features/chat/useFilePicker.ts:21-71` |
| [`useProjectDocuments`](chat/useProjectDocuments.ts.md#interface-useProjectDocuments) | function | ×1 | ×1 | Own the document picker: project and global lists, selection into chat attachments, and the Alt+X shortcut. | `src/frontend/features/chat/useProjectDocuments.ts:22-106` |

**`ChatReveal`** · `src/frontend/features/chat/ChatContainer.tsx:27-32` · interface · ×4 files · ×4 uses

```tsx
export interface ChatReveal
```

Asks the chat of `historyFile` to open and scroll to one question, the column's `reveal` by pair; a new `seq` re-fires it for the same index.
With a `hit` it scrolls to the match and paints the query's matches until a reveal without one, or another chat.

**`ChatRevealHit`** · `src/frontend/features/chat/ChatContainer.tsx:17-21` · interface · ×3 files · ×3 uses

```tsx
export interface ChatRevealHit
```

A search hit in a pair: the `ordinal`-th match of `query` in its question or answer text, as the chat search counts it.

**`piDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:40-42` · function · ×3 files · ×3 uses

```ts
export function piDraftKey(sessionKey: string): string
```

The draft key of Pi session `sessionKey`, also its chips' key.

**`ChatInputHandle`** · `src/frontend/features/chat/composer/ChatInput.tsx:79-86` · interface · ×2 files · ×3 uses

```tsx
export interface ChatInputHandle
```

**`ChatStore`** · `src/frontend/features/chat/chatStore.ts:13-24` · interface · ×2 files · ×2 uses

```ts
export interface ChatStore extends Pick<Store<ChatState>, "get" | "subscribe">
```

**`ComposerDock`** · `src/frontend/features/chat/ComposerDock.tsx:66-85` · function · ×2 files · ×4 uses

```tsx
export function ComposerDock({ dock, animate = false, children }: { dock: ComposerDockLayout; animate?: boolean; children: ReactNode })
```

The composer `children` floating at the bottom of `dock`'s column, with the greeting above it while lifted. The dock takes no pointer events itself: every box in it sets `pointer-events-auto`. `animate` eases its move to the bottom (a first send).

**`forgetComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:45-48` · function · ×2 files · ×2 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the stored draft and chips of `draftKey`, e.g. a new chat's once its tab is closed.

**`newChatDraftKey`** · `src/frontend/features/chat/composer/useComposerDraft.ts:35-37` · function · ×2 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like any other draft.

**`useComposerDock`** · `src/frontend/features/chat/ComposerDock.tsx:37-63` · function · ×2 files · ×2 uses

```tsx
export function useComposerDock(empty: boolean): ComposerDockLayout
```

The layout of a conversation column's floating composer, shared by chats and Pi sessions.

- The turns scroll on under the composer, `paddingBottom` keeps the last one clear of it, also while the composer is hidden
- A conversation known to be `empty` lifts the composer to just below the column's middle, under the greeting. A loading one keeps it at the bottom
- A lifted composer anchors the ambient backdrop's scene: the horizon just below its box, the light behind the box's middle

**`AttachMenuItem`** · `src/frontend/features/chat/composer/ChatInput.tsx:73-77` · interface · ×1 files · ×1 uses

```tsx
export interface AttachMenuItem
```

**`AttachmentPreview`** · `src/frontend/features/chat/preview/AttachmentPreview.tsx:88-96` · function · ×1 files · ×1 uses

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

**`ChatContainer`** · `src/frontend/features/chat/ChatContainer.tsx:123-312` · function · ×1 files · ×1 uses

```tsx
export function ChatContainer({
  chatId,
  draftKey,
  historyFile = null,
  messages,
  historyLoading = false,
  isStreaming,
  onSend,
  onCancel,
  onDeletePair,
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

**`ChatContainerProps`** · `src/frontend/features/chat/ChatContainer.tsx:55-88` · interface · ×1 files · ×1 uses

```tsx
export interface ChatContainerProps
```

**`ChatContextUsage`** · `src/frontend/features/chat/ContextUsage.tsx:23-42` · function · ×1 files · ×1 uses

```tsx
export function ChatContextUsage({ chat, model }: { chat: ChatStore; model: string })
```

A chat's readout, `12.3k | 1%`: the last turn's tokens against the selected model's context window, tokens only when it is unknown. Hidden before the first turn. Styled like the model chip's label.

**`ChatInput`** · `src/frontend/features/chat/composer/ChatInput.tsx:88-337` · constant · ×1 files · ×1 uses

```tsx
export const ChatInput
```

**`ChatPicker`** · `src/frontend/features/chat/ChatPicker.tsx:72-75` · function · ×1 files · ×1 uses

```tsx
export function ChatPicker({ onOpenChat }: { onOpenChat: OpenChat })
```

Panel over every chat of the login, opened by Alt+C in the active tab and docked under the top bar, the active tab's chat highlighted.

- Tab / Shift+Tab cycles the project filter: All, then projects by their newest chat
- No query: the chats grouped by project, the group with the newest chat first, chats newest first
- A query: chats whose title holds every word, each followed by its own content hits, then every content hit of the other chats, one row each
- Picking a chat opens it in the active tab, picking a hit reveals its pair and paints its match (`onOpenChat`)

**`CompleteDraft`** · `src/frontend/features/chat/composer/CompletionMenu.tsx:29` · type · ×1 files · ×1 uses

```tsx
export type CompleteDraft
```

Suggestions for `text` with the caret at `caret`, empty for none.

**`ComposerCompletion`** · `src/frontend/features/chat/composer/CompletionMenu.tsx:21-26` · interface · ×1 files · ×3 uses

```tsx
export interface ComposerCompletion extends MenuItem
```

One suggestion for the draft. Applying it replaces `text.slice(from, to)` with `insert`, caret at `from + caretOffset`.

**`DraftPicker`** · `src/frontend/features/chat/composer/CompletionMenu.tsx:113-118` · interface · ×1 files · ×1 uses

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

**`EnabledToolsProvider`** · `src/frontend/features/chat/EnabledToolsContext.tsx:61-106` · function · ×1 files · ×2 uses

```tsx
export function EnabledToolsProvider({ children }: { children: ReactNode })
```

**`MessageAttachments`** · `src/frontend/features/chat/messages/MessageAttachments.tsx:83` · constant · ×1 files · ×1 uses

```tsx
export const MessageAttachments
```

**`compactTokens`** · `src/frontend/features/chat/ContextUsage.tsx:12-14` · function · ×1 files · ×2 uses

```tsx
export function compactTokens(tokens: number): string
```

**`contextTone`** · `src/frontend/features/chat/ContextUsage.tsx:17-20` · function · ×1 files · ×1 uses

```tsx
export function contextTone(tokens: number | null): string
```

Context readout tone, by tokens not share: long contexts get slow, costly and forgetful whatever the window. Bold past 200k, yellow past 400k.

**`createChatStore`** · `src/frontend/features/chat/chatStore.ts:38-101` · function · ×1 files · ×1 uses

```ts
export function createChatStore(): ChatStore
```

A chat's messages and usage, and the one assistant reply streaming into them at a time.

**`liveReferencePaths`** · `src/frontend/features/chat/attachments.ts:130-132` · function · ×1 files · ×1 uses

```ts
export function liveReferencePaths(attachments: Attachment[]): string[]
```

Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its last known text.

**`normalizeMessageAttachments`** · `src/frontend/features/chat/attachments.ts:63-66` · function · ×1 files · ×1 uses

```ts
export function normalizeMessageAttachments(msg: Message, chatId: string | null, slug: string | null): Message
```

**`stageChip`** · `src/frontend/features/chat/composer/composerChips.ts:79-83` · function · ×1 files · ×2 uses

```ts
export function stageChip(conversationKey: string, chip: { label: string; text: string }): string
```

Stage `chip` above the composer of `conversationKey`, after the chips already there. Returns the new chip's id.

**`useChatConfig`** · `src/frontend/features/chat/useChatConfig.ts:22-26` · function · ×1 files · ×1 uses

```ts
export function useChatConfig()
```

The model and prompt config every tab shares.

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

**`useChatTurns`** · `src/frontend/features/chat/useChatTurns.ts:67-258` · function · ×1 files · ×1 uses

```ts
export function useChatTurns({
  chat,
  chatId,
  projectSlug,
  config,
  reasoningEffort,
  prompts,
  save,
  autosave,
}: {
  chat: ChatStore
  chatId: string
  projectSlug: string | null
  config: TabConfig
  reasoningEffort: string
  prompts: Record<string, string>
  save: (messages: Message[], usage: Usage) => Promise<void>
  autosave: (messages: Message[], usage: Usage) => Promise<void>
})
```

Send and edit chat turns: attachment intake, tool artifacts, autosave, pair delete and edit, and undoable attachment removal.

- `save` writes the history file (a no-op without one) and rejects when it fails; `autosave` swallows that
- `turnError`: why the last delete or edit left its pair in place, null once a later one (or a send) goes through

**`useComposerChips`** · `src/frontend/features/chat/composer/composerChips.ts:113-130` · function · ×1 files · ×1 uses

```ts
export function useComposerChips(conversationKey: string | null)
```

The chips of `conversationKey` and the key they live under; a null key gets a private in-memory one.

**`useComposerDraft`** · `src/frontend/features/chat/composer/useComposerDraft.ts:56-68` · function · ×1 files · ×1 uses

```ts
export function useComposerDraft(draftKey: string | null): [string, (update: SetStateAction<string>) => void]
```

The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading.

- `draftKey` names the conversation (a chat's history file, a Pi session), null keeps the text in memory only
- An empty draft removes its key

**`useEnabledTools`** · `src/frontend/features/chat/EnabledToolsContext.tsx:36-44` · function · ×1 files · ×1 uses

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

**`useProjectDocuments`** · `src/frontend/features/chat/useProjectDocuments.ts:22-106` · function · ×1 files · ×1 uses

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
