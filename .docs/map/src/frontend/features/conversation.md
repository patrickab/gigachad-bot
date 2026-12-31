# `src/frontend/features/conversation`

What chats and agent threads share: scrolling turns, tool calls, the message box and attachment views.

A turn is one question with its answer. Chats and agent threads (sessions of a coding agent) show their turns and take new messages through these parts, so that scrolling, turn actions, search marks, drafts and attachments work alike in both; what only one side has comes in from its caller.

The calling view hands its turns and drawing functions to `ConversationColumn.tsx`, which mounts only the newest turns, adds earlier ones on demand and follows the end while the reader stays near it, and `ComposerDock.tsx` floats the message box from `composer/` over it. A send goes to the caller's `onSend`, which answers which parts it leaves out and how the send went, and a refused send puts the draft back; edits and branches go back to the caller too. `tools/` draws the answer's tool calls, `preview/` shows an attachment, and `attachments.ts` re-reads a referenced file and saves edits to its source. Which turns are open lives in the column and is lost on remount, while unsent text and staged chips are kept in the browser per conversation.

## Boundaries

- Takes content and actions from the chat and agent thread views as turns, drawing functions, slots and callbacks, without importing those views
- The chat, the agent thread view (`features/pi`) and the app shell build on it; features give a tool its own display through `tools/renderers.ts`
- Imports `src/frontend/features/editor` for attachment previews and drawing OCR
- Settled turns must keep equal props on every streamed frame, or they are drawn again with each one (ConversationTurnCard.tsx, TurnQuestion.tsx)

## Where to change

- Change scrolling, loading of earlier turns or the keyboard movement between turns: `src/frontend/features/conversation/ConversationColumn.tsx`
- Add or change an action on a question or an answer, such as copy, edit or branch: `src/frontend/features/conversation/TurnQuestion.tsx`
- Give one tool's calls a display of their own: `src/frontend/features/conversation/tools/renderers.ts`
- Change sending, pasting or attaching in the message box: `src/frontend/features/conversation/composer/ChatInput.tsx`
- Change how search hits are marked and reached: `src/frontend/features/conversation/useTextHighlights.ts`
- Change what is measured between sending a message and its answer: `src/frontend/features/conversation/useConversationRecording.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                         | Description |
| ---------------------------------------------------------------------------- | --- |
| [`composer/`](conversation/composer.md)                                      | The message box of chats and agent threads: unsent drafts, attachments, chips, suggestions and drawings. |
| [`preview/`](conversation/preview.md)                                        | Shows what an attachment holds, in a card on hover or a full preview, and lets text attachments be edited. |
| [`tools/`](conversation/tools.md)                                            | Shows the tool calls of chats and agent threads: status rows, input, output, diffs, and tool-specific displays. |
| [`ComposerDock.tsx`](conversation/ComposerDock.tsx.md)                       | Floats the message box over its conversation, raised under a greeting while the conversation is empty. |
| [`ConversationColumn.tsx`](conversation/ConversationColumn.tsx.md)           | The scrolling column that shows a conversation's turns as open or collapsed cards, for the chat and agent threads. |
| [`ConversationTurnCard.tsx`](conversation/ConversationTurnCard.tsx.md)       | The card of one conversation turn, open or collapsed to a header with a preview. |
| [`MessageAttachments.tsx`](conversation/MessageAttachments.tsx.md)           | Draws the attachments of a message as small image tiles and file chips, each opening a preview. |
| [`TurnQuestion.tsx`](conversation/TurnQuestion.tsx.md)                       | The question and answer parts of a conversation turn, with their edit, copy and branch actions. |
| [`TurnRail.tsx`](conversation/TurnRail.tsx.md)                               | Tick marks at a conversation's right edge, one per turn, that preview a turn on hover and jump to it on click. |
| [`WideModeToggle.tsx`](conversation/WideModeToggle.tsx.md)                   | The top bar button that switches a conversation between its set column width and the full pane width. |
| [`answerPassage.ts`](conversation/answerPassage.ts.md)                       | Reads the text a user selected inside an agent's answer, to ask about it or comment on it. |
| [`attachments.ts`](conversation/attachments.ts.md)                           | Refreshes attachments that point at a source file and saves edits made to an attachment's text. |
| [`useAttachmentLabel.ts`](conversation/useAttachmentLabel.ts.md)             | Chooses the name an attachment is shown under on chips, message tiles and previews. |
| [`useConversationRecording.ts`](conversation/useConversationRecording.ts.md) | Reports the conversation in front to the performance records, including how long a sent message and its answer take. |
| [`useTextHighlights.ts`](conversation/useTextHighlights.ts.md)               | Highlights search hits in a conversation's rendered text and scrolls to the one being shown. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/passages/`](../components/content/passages.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/top-bar/`](../components/ui/top-bar.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/editor/`](editor.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/perf/`](../lib/perf.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/chat/`](chat.md)
- [`src/frontend/features/chat/messages/`](chat/messages.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/features/pi/findings/`](pi/findings.md)
- [`src/frontend/features/pi/session-page/`](pi/session-page.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatInputHandle`](conversation/composer/ChatInput.tsx.md#interface-ChatInputHandle) | interface | ×8 | ×10 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:107-117` |
| [`ToolRun`](conversation/tools/types.ts.md#interface-ToolRun) | interface | ×4 | ×4 | Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events. | `src/frontend/features/conversation/tools/types.ts:15-23` |
| [`registerToolRenderer`](conversation/tools/renderers.ts.md#interface-registerToolRenderer) | function | ×4 | ×3 | Render `toolName`'s calls with `render`, replacing an earlier registration. | `src/frontend/features/conversation/tools/renderers.ts:16-18` |
| [`CompleteDraft`](conversation/composer/CompletionMenu.tsx.md#interface-CompleteDraft) | type | ×3 | ×4 |  | `src/frontend/features/conversation/composer/CompletionMenu.tsx:26` |
| [`ComposerDock`](conversation/ComposerDock.tsx.md#interface-ComposerDock) | function | ×3 | ×6 | The composer `children` floating in `dock`'s column; every box in it must set `pointer-events-auto`. `animate` eases… | `src/frontend/features/conversation/ComposerDock.tsx:59-78` |
| [`ConversationColumn`](conversation/ConversationColumn.tsx.md#interface-ConversationColumn) | function | ×3 | ×3 | Every turn as a card, open or collapsed to its header over a preview. | `src/frontend/features/conversation/ConversationColumn.tsx:160-607` |
| [`ConversationTurn`](conversation/ConversationColumn.tsx.md#interface-ConversationTurn) | interface | ×3 | ×4 | One question and its answer. | `src/frontend/features/conversation/ConversationColumn.tsx:34-43` |
| [`MessageAttachments`](conversation/MessageAttachments.tsx.md#interface-MessageAttachments) | constant | ×3 | ×3 |  | `src/frontend/features/conversation/MessageAttachments.tsx:88` |
| [`SendOutcome`](conversation/composer/ChatInput.tsx.md#interface-SendOutcome) | type | ×3 | ×9 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:42` |
| [`ToolCall`](conversation/tools/types.ts.md#interface-ToolCall) | interface | ×3 | ×3 | `nestedCalls`: the calls the tool made while it ran. | `src/frontend/features/conversation/tools/types.ts:12` |
| [`forgetComposerDraft`](conversation/composer/useComposerDraft.ts.md#interface-forgetComposerDraft) | function | ×3 | ×3 | Drop the text, chips, attachments and comments of `draftKey`. | `src/frontend/features/conversation/composer/useComposerDraft.ts:31-36` |
| [`isImageAttachment`](conversation/attachments.ts.md#interface-isImageAttachment) | function | ×3 | ×6 |  | `src/frontend/features/conversation/attachments.ts:5-7` |
| [`renderToolCall`](conversation/tools/renderers.ts.md#interface-renderToolCall) | function | ×3 | ×2 | `call` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one. | `src/frontend/features/conversation/tools/renderers.ts:21-24` |
| [`tabDraftKey`](conversation/composer/useComposerDraft.ts.md#interface-tabDraftKey) | function | ×3 | ×4 | The draft key of the chat a tab shows: by its history file once it has one. | `src/frontend/features/conversation/composer/useComposerDraft.ts:26-28` |
| [`useComposerDock`](conversation/ComposerDock.tsx.md#interface-useComposerDock) | function | ×3 | ×3 | The layout of a conversation's floating composer; `empty` lifts it under the greeting and anchors the ambient backdrop… | `src/frontend/features/conversation/ComposerDock.tsx:31-56` |
| [`AttachMenuItem`](conversation/composer/ChatInput.tsx.md#interface-AttachMenuItem) | interface | ×2 | ×2 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:101-105` |
| [`AttachmentPreview`](conversation/preview/AttachmentPreview.tsx.md#interface-AttachmentPreview) | function | ×2 | ×2 | Shows `attachment`, nothing while it is null; `onContentChange` stores edits of a text attachment. | `src/frontend/features/conversation/preview/AttachmentPreview.tsx:118-128` |
| [`ChatInput`](conversation/composer/ChatInput.tsx.md#interface-ChatInput) | constant | ×2 | ×2 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:121-381` |
| [`ComposerMessage`](conversation/composer/ChatInput.tsx.md#interface-ComposerMessage) | interface | ×2 | ×2 | A submitted draft. | `src/frontend/features/conversation/composer/ChatInput.tsx:29-40` |
| [`ConversationReveal`](conversation/ConversationColumn.tsx.md#interface-ConversationReveal) | interface | ×2 | ×2 | A turn to mount, open, scroll to and hold in view, once per `seq`. | `src/frontend/features/conversation/ConversationColumn.tsx:46-51` |
| [`ImageContent`](conversation/tools/types.ts.md#interface-ImageContent) | interface | ×2 | ×2 |  | `src/frontend/features/conversation/tools/types.ts:5` |
| [`PairedResult`](conversation/tools/DiffView.tsx.md#interface-PairedResult) | function | ×2 | ×3 | A tool's text output; `isError`: all of it is the error message. | `src/frontend/features/conversation/tools/DiffView.tsx:163-175` |
| [`REPLY`](conversation/answerPassage.ts.md#interface-REPLY) | constant | ×2 | ×2 | Every answer is one document: the agent wrote them and finds the quote itself | `src/frontend/features/conversation/answerPassage.ts:8` |
| [`RowFigures`](conversation/tools/RowFigures.tsx.md#interface-RowFigures) | function | ×2 | ×2 | Both cells stand in every row, also empty, so the figures of all rows align | `src/frontend/features/conversation/tools/RowFigures.tsx:13-26` |
| [`SendAnswer`](conversation/composer/ChatInput.tsx.md#interface-SendAnswer) | interface | ×2 | ×3 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:44-49` |
| [`TextHighlight`](conversation/useTextHighlights.ts.md#interface-TextHighlight) | interface | ×2 | ×3 | A query painted in a conversation: every hit in the tagged texts, the shown one apart. | `src/frontend/features/conversation/useTextHighlights.ts:12-21` |
| [`ToolCallRow`](conversation/tools/ToolCallRow.tsx.md#interface-ToolCallRow) | constant | ×2 | ×2 |  | `src/frontend/features/conversation/tools/ToolCallRow.tsx:170-257` |
| [`ToolRowFrame`](conversation/tools/ToolRowFrame.tsx.md#interface-ToolRowFrame) | function | ×2 | ×4 |  | `src/frontend/features/conversation/tools/ToolRowFrame.tsx:37-101` |
| [`TurnAnswer`](conversation/TurnQuestion.tsx.md#interface-TurnAnswer) | function | ×2 | ×4 | A turn's answer with copy and, when given, branch and go-back actions; a `live` turn has none. | `src/frontend/features/conversation/TurnQuestion.tsx:127-150` |
| [`TurnQuestion`](conversation/TurnQuestion.tsx.md#interface-TurnQuestion) | function | ×2 | ×4 | A turn's question with its edit action, offered with `onEdit` while the turn is not `live`. An edit that removes later… | `src/frontend/features/conversation/TurnQuestion.tsx:43-97` |
| [`appendComposerDraft`](conversation/composer/useComposerDraft.ts.md#interface-appendComposerDraft) | function | ×2 | ×2 |  | `src/frontend/features/conversation/composer/useComposerDraft.ts:38-40` |
| [`composerDraftText`](conversation/composer/useComposerDraft.ts.md#interface-composerDraftText) | function | ×2 | ×2 | The message the composer of `draftKey` would send now, without its attachments. | `src/frontend/features/conversation/composer/useComposerDraft.ts:58-61` |
| [`currentRange`](conversation/useTextHighlights.ts.md#interface-currentRange) | function | ×2 | ×2 | The shown hit's range, null when its text is not rendered the way the store counted it. | `src/frontend/features/conversation/useTextHighlights.ts:57-62` |
| [`liveReferencePaths`](conversation/attachments.ts.md#interface-liveReferencePaths) | function | ×2 | ×2 | Paths a send re-reads: active references that were not missing last time. | `src/frontend/features/conversation/attachments.ts:15-17` |
| [`moveComposerDraft`](conversation/composer/useComposerDraft.ts.md#interface-moveComposerDraft) | function | ×2 | ×3 | Move the text, chips, attachments and comments of `from` behind those of `to`. Attachments `fitting` leaves out are… | `src/frontend/features/conversation/composer/useComposerDraft.ts:48-55` |
| [`readAnswerPassage`](conversation/answerPassage.ts.md#interface-readAnswerPassage) | function | ×2 | ×2 | `range`, the current selection, when it lies in one answer. | `src/frontend/features/conversation/answerPassage.ts:11-15` |
| [`scrollToRange`](conversation/useTextHighlights.ts.md#interface-scrollToRange) | function | ×2 | ×2 | Instant: a smooth scroll would race the sentinel that loads an earlier page | `src/frontend/features/conversation/useTextHighlights.ts:103-108` |
| [`scrollToTurn`](conversation/ConversationColumn.tsx.md#interface-scrollToTurn) | function | ×2 | ×2 | Scrolls the turn to the top of the view, false when it is not mounted. | `src/frontend/features/conversation/ConversationColumn.tsx:118-122` |
| [`stagedChips`](conversation/composer/composerChips.ts.md#interface-stagedChips) | function | ×2 | ×3 |  | `src/frontend/features/conversation/composer/composerChips.ts:45-47` |
| [`useConversationRecording`](conversation/useConversationRecording.ts.md#interface-useConversationRecording) | function | ×2 | ×2 | Report the conversation while the enclosing tab is in front, and the steps of the send `watch` waits for. | `src/frontend/features/conversation/useConversationRecording.ts:67-84` |
| [`useSendWatch`](conversation/useConversationRecording.ts.md#interface-useSendWatch) | function | ×2 | ×2 |  | `src/frontend/features/conversation/useConversationRecording.ts:62-64` |
| [`useTextHighlights`](conversation/useTextHighlights.ts.md#interface-useTextHighlights) | function | ×2 | ×2 | Paints every hit in the texts mounted in `container`, the shown one apart, repainted as they change; the DOM stays… | `src/frontend/features/conversation/useTextHighlights.ts:65-99` |
| [`withReferenceRead`](conversation/attachments.ts.md#interface-withReferenceRead) | function | ×2 | ×2 | `attachment` updated from the read of its source; a missing source keeps the last content and is marked `missing`. | `src/frontend/features/conversation/attachments.ts:27-35` |
| [`COMPOSER_MENU_CLASS`](conversation/composer/ComposerControls.tsx.md#interface-COMPOSER_MENU_CLASS) | constant | ×1 | ×1 |  | `src/frontend/features/conversation/composer/ComposerControls.tsx:11` |
| [`ChatContext`](conversation/composer/ChatInput.tsx.md#interface-ChatContext) | interface | ×1 | ×3 | Attachments already in the chat with their context actions. | `src/frontend/features/conversation/composer/ChatInput.tsx:94-99` |
| [`ComposerChip`](conversation/composer/composerChips.ts.md#interface-ComposerChip) | interface | ×1 | ×3 |  | `src/frontend/features/conversation/composer/composerChips.ts:6-10` |
| [`ComposerCompletion`](conversation/composer/CompletionMenu.tsx.md#interface-ComposerCompletion) | interface | ×1 | ×3 | Applying it replaces `from` to `to` of the draft with `insert`, caret at `from + caretOffset`. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:19-24` |
| [`ConversationColumnProps`](conversation/ConversationColumn.tsx.md#interface-ConversationColumnProps) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/ConversationColumn.tsx:53-84` |
| [`DraftPicker`](conversation/composer/CompletionMenu.tsx.md#interface-DraftPicker) | interface | ×1 | ×1 | A choice the draft filters, shown instead of suggestions. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:100-107` |
| [`ProcessDetails`](conversation/tools/ProcessDetails.tsx.md#interface-ProcessDetails) | function | ×1 | ×2 | `children` renders only while expanded, `folded` below the toggle only while not. | `src/frontend/features/conversation/tools/ProcessDetails.tsx:31-52` |
| [`ProcessSummary`](conversation/tools/ProcessDetails.tsx.md#interface-ProcessSummary) | function | ×1 | ×1 | A collapsed turn's counts alone, with nothing to open. | `src/frontend/features/conversation/tools/ProcessDetails.tsx:21-28` |
| [`ReferenceReads`](conversation/attachments.ts.md#interface-ReferenceReads) | type | ×1 | ×1 | Per path the fresh attachment, `"missing"` for a 404, null for any other failure. | `src/frontend/features/conversation/attachments.ts:12` |
| [`SendWatch`](conversation/useConversationRecording.ts.md#interface-SendWatch) | interface | ×1 | ×1 | A view's wait for the message it sends and for its answer. | `src/frontend/features/conversation/useConversationRecording.ts:29-36` |
| [`ShellCommand`](conversation/tools/DiffView.tsx.md#interface-ShellCommand) | function | ×1 | ×1 |  | `src/frontend/features/conversation/tools/DiffView.tsx:131-139` |
| [`TextContent`](conversation/tools/types.ts.md#interface-TextContent) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/tools/types.ts:4` |
| [`TextFinder`](conversation/useTextHighlights.ts.md#interface-TextFinder) | type | ×1 | ×2 | Where a query matches in one text: its spans in text order, never overlapping. | `src/frontend/features/conversation/useTextHighlights.ts:7` |
| [`TextMatcher`](conversation/useTextHighlights.ts.md#interface-TextMatcher) | type | ×1 | ×1 | Null for a query with nothing to find. Must be a module-level function: an effect keys on it. | `src/frontend/features/conversation/useTextHighlights.ts:9` |
| [`TurnEditsPaused`](conversation/TurnQuestion.tsx.md#interface-TurnEditsPaused) | constant | ×1 | ×2 | True while no turn may offer its edit, e.g. as a reply streams. A context: a settled turn's props stay as they are when… | `src/frontend/features/conversation/TurnQuestion.tsx:12` |
| [`attachmentText`](conversation/attachments.ts.md#interface-attachmentText) | function | ×1 | ×1 | The text an edit changes. | `src/frontend/features/conversation/attachments.ts:38-40` |
| [`newChatDraftKey`](conversation/composer/useComposerDraft.ts.md#interface-newChatDraftKey) | function | ×1 | ×2 | The draft key of a chat that has no history file yet, by its tab. | `src/frontend/features/conversation/composer/useComposerDraft.ts:21-23` |
| [`readReferences`](conversation/attachments.ts.md#interface-readReferences) | function | ×1 | ×2 |  | `src/frontend/features/conversation/attachments.ts:19-24` |
| [`runResultText`](conversation/tools/ToolRowFrame.tsx.md#interface-runResultText) | function | ×1 | ×3 | The result's text, null before there is one; a long one is shortened. | `src/frontend/features/conversation/tools/ToolRowFrame.tsx:12-15` |
| [`saveAttachmentEdit`](conversation/attachments.ts.md#interface-saveAttachmentEdit) | function | ×1 | ×1 | `attachment` holding `text`, or what its source stored for it when it is a reference. `base` is the text the edit was… | `src/frontend/features/conversation/attachments.ts:56-61` |
| [`stageChip`](conversation/composer/composerChips.ts.md#interface-stageChip) | function | ×1 | ×1 | Stage a chip after those already waiting in the composer of `draftKey`, which need not be open. | `src/frontend/features/conversation/composer/composerChips.ts:41-43` |
| [`toolBaseName`](conversation/tools/format.ts.md#interface-toolBaseName) | function | ×1 | ×1 | The tool's own name: an MCP tool's (`mcp__&lt;server>__&lt;tool>`) without its server. | `src/frontend/features/conversation/tools/format.ts:11-13` |
| [`updateComposerDraft`](conversation/composer/useComposerDraft.ts.md#interface-updateComposerDraft) | function | ×1 | ×1 | Change the text of `draftKey` without following it, as `useComposerDraft` does. | `src/frontend/features/conversation/composer/useComposerDraft.ts:43-45` |
| [`useComposerChips`](conversation/composer/composerChips.ts.md#interface-useComposerChips) | function | ×1 | ×1 | The chips of the composer of `draftKey`, null keeps them in memory only. | `src/frontend/features/conversation/composer/composerChips.ts:74-85` |
| [`useComposerDraft`](conversation/composer/useComposerDraft.ts.md#interface-useComposerDraft) | function | ×1 | ×1 | The unsent text of the composer of `draftKey`; null keeps it in memory until the composer unmounts. | `src/frontend/features/conversation/composer/useComposerDraft.ts:64-70` |

**`ChatInputHandle`** · `src/frontend/features/conversation/composer/ChatInput.tsx:107-117` · interface · ×8 files · ×10 uses

```tsx
export interface ChatInputHandle
```

**`ToolRun`** · `src/frontend/features/conversation/tools/types.ts:15-23` · interface · ×4 files · ×4 uses

```ts
export interface ToolRun
```

Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events.

**`registerToolRenderer`** · `src/frontend/features/conversation/tools/renderers.ts:16-18` · function · ×4 files · ×3 uses

```ts
export function registerToolRenderer(toolName: string, render: ToolRenderer): void
```

Render `toolName`'s calls with `render`, replacing an earlier registration.

**`CompleteDraft`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:26` · type · ×3 files · ×4 uses

```tsx
export type CompleteDraft
```

**`ComposerDock`** · `src/frontend/features/conversation/ComposerDock.tsx:59-78` · function · ×3 files · ×6 uses

```tsx
export function ComposerDock({ dock, animate = false, children }: { dock: ComposerDockLayout; animate?: boolean; children: ReactNode })
```

The composer `children` floating in `dock`'s column; every box in it must set `pointer-events-auto`. `animate` eases its move.

**`ConversationColumn`** · `src/frontend/features/conversation/ConversationColumn.tsx:160-607` · function · ×3 files · ×3 uses

```tsx
export function ConversationColumn<T extends ConversationTurn>({ turns, renderPreview, previewText, searchText, renderBody, renderAfter, renderBefore, header, footer, reveal = null, onLoadEarlier, followSeq = 0, paddingBottom, onColumnChange, scrollRef: outerScrollRef, wide: heldWide, onWideChange, readOnly = false }: ConversationColumnProps<T>)
```

Every turn as a card, open or collapsed to its header over a preview.

- The newest turn and a live one are open; a click opens or collapses the others
- Opens at the end and follows it while the reader is there; earlier turns mount on scrolling up
- Ctrl/Cmd+Up/Down moves a focus over the turns, Enter opens or collapses the focused one, Escape drops it

**`ConversationTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:34-43` · interface · ×3 files · ×4 uses

```tsx
export interface ConversationTurn
```

One question and its answer.

**`MessageAttachments`** · `src/frontend/features/conversation/MessageAttachments.tsx:88` · constant · ×3 files · ×3 uses

```tsx
export const MessageAttachments
```

**`SendOutcome`** · `src/frontend/features/conversation/composer/ChatInput.tsx:42` · type · ×3 files · ×9 uses

```tsx
export type SendOutcome
```

**`ToolCall`** · `src/frontend/features/conversation/tools/types.ts:12` · interface · ×3 files · ×3 uses

```ts
export interface ToolCall
```

`nestedCalls`: the calls the tool made while it ran.

**`forgetComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:31-36` · function · ×3 files · ×3 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the text, chips, attachments and comments of `draftKey`.

**`isImageAttachment`** · `src/frontend/features/conversation/attachments.ts:5-7` · function · ×3 files · ×6 uses

```ts
export function isImageAttachment(a: Attachment): boolean
```

**`renderToolCall`** · `src/frontend/features/conversation/tools/renderers.ts:21-24` · function · ×3 files · ×2 uses

```ts
export function renderToolCall(call: ToolCall, run: ToolRun | undefined, fallback: () => ReactNode): ReactNode
```

`call` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one.

**`tabDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:26-28` · function · ×3 files · ×4 uses

```ts
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string
```

The draft key of the chat a tab shows: by its history file once it has one.

**`useComposerDock`** · `src/frontend/features/conversation/ComposerDock.tsx:31-56` · function · ×3 files · ×3 uses

```tsx
export function useComposerDock(empty: boolean): ComposerDockLayout
```

The layout of a conversation's floating composer; `empty` lifts it under the greeting and anchors the ambient backdrop to it.
A conversation still loading must not count as `empty`.

**`AttachMenuItem`** · `src/frontend/features/conversation/composer/ChatInput.tsx:101-105` · interface · ×2 files · ×2 uses

```tsx
export interface AttachMenuItem
```

**`AttachmentPreview`** · `src/frontend/features/conversation/preview/AttachmentPreview.tsx:118-128` · function · ×2 files · ×2 uses

```tsx
export function AttachmentPreview({ attachment, onClose, onContentChange, browsing }: {
  attachment: Attachment | null
  onClose: () => void
  onContentChange?: ContentChange
  browsing?: ImageBrowsing
})
```

Shows `attachment`, nothing while it is null; `onContentChange` stores edits of a text attachment.

**`ChatInput`** · `src/frontend/features/conversation/composer/ChatInput.tsx:121-381` · constant · ×2 files · ×2 uses

```tsx
export const ChatInput
```

**`ComposerMessage`** · `src/frontend/features/conversation/composer/ChatInput.tsx:29-40` · interface · ×2 files · ×2 uses

```tsx
export interface ComposerMessage
```

A submitted draft.

**`ConversationReveal`** · `src/frontend/features/conversation/ConversationColumn.tsx:46-51` · interface · ×2 files · ×2 uses

```tsx
export interface ConversationReveal
```

A turn to mount, open, scroll to and hold in view, once per `seq`.

**`ImageContent`** · `src/frontend/features/conversation/tools/types.ts:5` · interface · ×2 files · ×2 uses

```ts
export interface ImageContent
```

**`PairedResult`** · `src/frontend/features/conversation/tools/DiffView.tsx:163-175` · function · ×2 files · ×3 uses

```tsx
export function PairedResult({ text, isEmpty, isError, keep = "end" }: { text: string; isEmpty: boolean; isError: boolean; keep?: "start" | "end" })
```

A tool's text output; `isError`: all of it is the error message.

**`REPLY`** · `src/frontend/features/conversation/answerPassage.ts:8` · constant · ×2 files · ×2 uses

```ts
export const REPLY
```

Every answer is one document: the agent wrote them and finds the quote itself

**`RowFigures`** · `src/frontend/features/conversation/tools/RowFigures.tsx:13-26` · function · ×2 files · ×2 uses

```tsx
export function RowFigures({ run }: { run: ToolRun | undefined })
```

Both cells stand in every row, also empty, so the figures of all rows align

**`SendAnswer`** · `src/frontend/features/conversation/composer/ChatInput.tsx:44-49` · interface · ×2 files · ×3 uses

```tsx
export interface SendAnswer
```

**`TextHighlight`** · `src/frontend/features/conversation/useTextHighlights.ts:12-21` · interface · ×2 files · ×3 uses

```ts
export interface TextHighlight
```

A query painted in a conversation: every hit in the tagged texts, the shown one apart.

**`ToolCallRow`** · `src/frontend/features/conversation/tools/ToolCallRow.tsx:170-257` · constant · ×2 files · ×2 uses

```tsx
export const ToolCallRow
```

**`ToolRowFrame`** · `src/frontend/features/conversation/tools/ToolRowFrame.tsx:37-101` · function · ×2 files · ×4 uses

```tsx
export function ToolRowFrame({ run, streaming = false, icon: Icon, category, name, preview, onPreviewClick, stages, trailing, open, onOpenChange, children }: ToolRowFrameProps)
```

**`TurnAnswer`** · `src/frontend/features/conversation/TurnQuestion.tsx:127-150` · function · ×2 files · ×4 uses

```tsx
export function TurnAnswer({ text, live = false, onBranch, branchLabel = "Branch from this point", onRemoveLater, laterTurns, tail, children }: {
  /** What copy copies. */
  text: string
  live?: boolean
  onBranch?: () => void
  /** The branch action's name. */
  branchLabel?: string
  /** Runs once the user confirmed to remove the `laterTurns()` turns after this one. */
  onRemoveLater?: () => void
  laterTurns?: () => number
  tail?: "text" | "activity"
  children: ReactNode
})
```

A turn's answer with copy and, when given, branch and go-back actions; a `live` turn has none.

**`TurnQuestion`** · `src/frontend/features/conversation/TurnQuestion.tsx:43-97` · function · ×2 files · ×4 uses

```tsx
export function TurnQuestion({ text, live = false, onEdit: edit, laterTurns, icon, onCollapse, children }: {
  /** The prompt the editor starts from. */
  text: string
  live?: boolean
  /** Runs once the edit is confirmed, with the new text. */
  onEdit?: (text: string) => void
  /** Counts the turns an edit removes. A getter: the count changes with every send, a settled turn's props must not. */
  laterTurns?: () => number
  icon?: ReactNode
  onCollapse?: () => void
  children: ReactNode
})
```

A turn's question with its edit action, offered with `onEdit` while the turn is not `live`.
An edit that removes later turns asks first; an unchanged or empty text cancels it.

**`appendComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:38-40` · function · ×2 files · ×2 uses

```ts
export function appendComposerDraft(draftKey: string, text: string): void
```

**`composerDraftText`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:58-61` · function · ×2 files · ×2 uses

```ts
export function composerDraftText(draftKey: string): string
```

The message the composer of `draftKey` would send now, without its attachments.

**`currentRange`** · `src/frontend/features/conversation/useTextHighlights.ts:57-62` · function · ×2 files · ×2 uses

```ts
export function currentRange(container: Element, highlight: TextHighlight): Range | null
```

The shown hit's range, null when its text is not rendered the way the store counted it.

**`liveReferencePaths`** · `src/frontend/features/conversation/attachments.ts:15-17` · function · ×2 files · ×2 uses

```ts
export function liveReferencePaths(attachments: Attachment[]): string[]
```

Paths a send re-reads: active references that were not missing last time.

**`moveComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:48-55` · function · ×2 files · ×3 uses

```ts
export function moveComposerDraft(from: string, to: string, fitting?: (attachments: Attachment[]) => Attachment[]): void
```

Move the text, chips, attachments and comments of `from` behind those of `to`. Attachments `fitting` leaves out are dropped: not every composer can send what another took.

**`readAnswerPassage`** · `src/frontend/features/conversation/answerPassage.ts:11-15` · function · ×2 files · ×2 uses

```ts
export function readAnswerPassage(range: Range): ReadPassage | null
```

`range`, the current selection, when it lies in one answer.

**`scrollToRange`** · `src/frontend/features/conversation/useTextHighlights.ts:103-108` · function · ×2 files · ×2 uses

```ts
export function scrollToRange(root: HTMLElement, range: Range): void
```

Instant: a smooth scroll would race the sentinel that loads an earlier page

**`scrollToTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:118-122` · function · ×2 files · ×2 uses

```tsx
export function scrollToTurn(root: HTMLElement, key: string): boolean
```

Scrolls the turn to the top of the view, false when it is not mounted.

**`stagedChips`** · `src/frontend/features/conversation/composer/composerChips.ts:45-47` · function · ×2 files · ×3 uses

```ts
export function stagedChips(draftKey: string): readonly ComposerChip[]
```

**`useConversationRecording`** · `src/frontend/features/conversation/useConversationRecording.ts:67-84` · function · ×2 files · ×2 uses

```ts
export function useConversationRecording(watch: SendWatch, {
  surface, messageCount, isStreaming, isTurnRunning, ownMessage, question, hasOutput,
}: ConversationRecording): void
```

Report the conversation while the enclosing tab is in front, and the steps of the send `watch` waits for.

**`useSendWatch`** · `src/frontend/features/conversation/useConversationRecording.ts:62-64` · function · ×2 files · ×2 uses

```ts
export function useSendWatch(): SendWatch
```

**`useTextHighlights`** · `src/frontend/features/conversation/useTextHighlights.ts:65-99` · function · ×2 files · ×2 uses

```ts
export function useTextHighlights(container: RefObject<HTMLElement | null>, highlight: TextHighlight | null): void
```

Paints every hit in the texts mounted in `container`, the shown one apart, repainted as they change; the DOM stays untouched.

**`withReferenceRead`** · `src/frontend/features/conversation/attachments.ts:27-35` · function · ×2 files · ×2 uses

```ts
export function withReferenceRead(attachment: Attachment, reads: ReferenceReads): Attachment
```

`attachment` updated from the read of its source; a missing source keeps the last content and is marked `missing`.

**`COMPOSER_MENU_CLASS`** · `src/frontend/features/conversation/composer/ComposerControls.tsx:11` · constant · ×1 files · ×1 uses

```tsx
export const COMPOSER_MENU_CLASS
```

**`ChatContext`** · `src/frontend/features/conversation/composer/ChatInput.tsx:94-99` · interface · ×1 files · ×3 uses

```tsx
export interface ChatContext
```

Attachments already in the chat with their context actions.

**`ComposerChip`** · `src/frontend/features/conversation/composer/composerChips.ts:6-10` · interface · ×1 files · ×3 uses

```ts
export interface ComposerChip
```

**`ComposerCompletion`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:19-24` · interface · ×1 files · ×3 uses

```tsx
export interface ComposerCompletion extends MenuItem
```

Applying it replaces `from` to `to` of the draft with `insert`, caret at `from + caretOffset`.

**`ConversationColumnProps`** · `src/frontend/features/conversation/ConversationColumn.tsx:53-84` · interface · ×1 files · ×1 uses

```tsx
export interface ConversationColumnProps<T extends ConversationTurn>
```

**`DraftPicker`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:100-107` · interface · ×1 files · ×1 uses

```tsx
export interface DraftPicker
```

A choice the draft filters, shown instead of suggestions.

**`ProcessDetails`** · `src/frontend/features/conversation/tools/ProcessDetails.tsx:31-52` · function · ×1 files · ×2 uses

```tsx
export function ProcessDetails({ messageCount, toolCallCount, folded, children }: { messageCount: number; toolCallCount: number; folded?: ReactNode; children: () => ReactNode }): JSX.Element
```

`children` renders only while expanded, `folded` below the toggle only while not.

**`ProcessSummary`** · `src/frontend/features/conversation/tools/ProcessDetails.tsx:21-28` · function · ×1 files · ×1 uses

```tsx
export function ProcessSummary({ messageCount, toolCallCount }: { messageCount: number; toolCallCount: number }): JSX.Element
```

A collapsed turn's counts alone, with nothing to open.

**`ReferenceReads`** · `src/frontend/features/conversation/attachments.ts:12` · type · ×1 files · ×1 uses

```ts
export type ReferenceReads
```

Per path the fresh attachment, `"missing"` for a 404, null for any other failure.

**`SendWatch`** · `src/frontend/features/conversation/useConversationRecording.ts:29-36` · interface · ×1 files · ×1 uses

```ts
export interface SendWatch
```

A view's wait for the message it sends and for its answer.

**`ShellCommand`** · `src/frontend/features/conversation/tools/DiffView.tsx:131-139` · function · ×1 files · ×1 uses

```tsx
export function ShellCommand({ command }: { command: string })
```

**`TextContent`** · `src/frontend/features/conversation/tools/types.ts:4` · interface · ×1 files · ×1 uses

```ts
export interface TextContent
```

**`TextFinder`** · `src/frontend/features/conversation/useTextHighlights.ts:7` · type · ×1 files · ×2 uses

```ts
export type TextFinder
```

Where a query matches in one text: its spans in text order, never overlapping.

**`TextMatcher`** · `src/frontend/features/conversation/useTextHighlights.ts:9` · type · ×1 files · ×1 uses

```ts
export type TextMatcher
```

Null for a query with nothing to find. Must be a module-level function: an effect keys on it.

**`TurnEditsPaused`** · `src/frontend/features/conversation/TurnQuestion.tsx:12` · constant · ×1 files · ×2 uses

```tsx
export const TurnEditsPaused
```

True while no turn may offer its edit, e.g. as a reply streams. A context: a settled turn's props stay as they are
when a send starts or ends

**`attachmentText`** · `src/frontend/features/conversation/attachments.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function attachmentText(attachment: Attachment): string | undefined
```

The text an edit changes.

**`newChatDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:21-23` · function · ×1 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab.

**`readReferences`** · `src/frontend/features/conversation/attachments.ts:19-24` · function · ×1 files · ×2 uses

```ts
export async function readReferences(paths: string[], attachReference: AttachReference): Promise<ReferenceReads>
```

**`runResultText`** · `src/frontend/features/conversation/tools/ToolRowFrame.tsx:12-15` · function · ×1 files · ×3 uses

```tsx
export function runResultText(run: ToolRun | undefined): string | null
```

The result's text, null before there is one; a long one is shortened.

**`saveAttachmentEdit`** · `src/frontend/features/conversation/attachments.ts:56-61` · function · ×1 files · ×1 uses

```ts
export async function saveAttachmentEdit(attachment: Attachment, text: string, base = attachmentText(attachment)): Promise<Attachment>
```

`attachment` holding `text`, or what its source stored for it when it is a reference.
`base` is the text the edit was made from, which can be older than the attachment's.

**`stageChip`** · `src/frontend/features/conversation/composer/composerChips.ts:41-43` · function · ×1 files · ×1 uses

```ts
export function stageChip(draftKey: string, { label, text }: { label: string; text: string }): void
```

Stage a chip after those already waiting in the composer of `draftKey`, which need not be open.

**`toolBaseName`** · `src/frontend/features/conversation/tools/format.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function toolBaseName(name: string): string
```

The tool's own name: an MCP tool's (`mcp__<server>__<tool>`) without its server.

**`updateComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function updateComposerDraft(draftKey: string, update: (draft: string) => string): void
```

Change the text of `draftKey` without following it, as `useComposerDraft` does.

**`useComposerChips`** · `src/frontend/features/conversation/composer/composerChips.ts:74-85` · function · ×1 files · ×1 uses

```ts
export function useComposerChips(draftKey: string | null)
```

The chips of the composer of `draftKey`, null keeps them in memory only.

**`useComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:64-70` · function · ×1 files · ×1 uses

```ts
export function useComposerDraft(draftKey: string | null): [string, (update: SetStateAction<string>) => void]
```

The unsent text of the composer of `draftKey`; null keeps it in memory until the composer unmounts.
