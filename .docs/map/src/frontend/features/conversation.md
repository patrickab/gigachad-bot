# `src/frontend/features/conversation`

What chats and agent threads share: scrolling turns, tool calls, the message box and attachment views.

A turn is one question with its answer. Chats and agent threads (sessions of a coding agent) both show their turns and take new messages through these parts, so scrolling, turn actions, search marks, drafts and attachments work alike in both. What only one side has comes in from its caller: the chat withholds editing while a reply streams and adds its tools menu to the message box.

The calling view hands its turns and drawing functions to `ConversationColumn.tsx`, which mounts only the newest turns, adds earlier ones on demand and follows a streaming reply as long as the reader is near the end; `ComposerDock.tsx` floats the message box from `composer/` over it. A send goes back to the caller with the text and attachments, and so do edits and branches. `preview/` shows an attachment, and `attachments.ts` re-reads a referenced file and saves edits to its source. Through `useConversationRecording.ts` the calling view reports to the performance records when a sent message and its first answer are painted. Which turns are open lives in the column; unsent text and staged chips are kept in the browser per conversation. Settled turns must keep equal props on every streamed frame, or they are drawn again with each one.

## Boundaries

- Does not import the chat or agent thread view: their content and actions come in as turns, drawing functions, slots and callbacks
- May import `src/frontend/features/editor` (attachment previews, drawing OCR), which must not import this directory
- The chat, agent thread (`pi/`, `threads/`) and factory features build on it
- The look of turn cards and turn regions belongs to `src/frontend/packages/chat-ui/`

## Where to change

- Change scrolling, loading of earlier turns or the keyboard shortcuts between turns: `src/frontend/features/conversation/ConversationColumn.tsx`
- Add or change an action on a question or an answer, such as copy, edit or branch: `src/frontend/features/conversation/TurnQuestion.tsx`
- Give one tool's calls a display of their own: `src/frontend/features/conversation/tools/renderers.ts`
- Change sending, pasting or attaching in the message box: `src/frontend/features/conversation/composer/ChatInput.tsx`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                         | Description |
| ---------------------------------------------------------------------------- | --- |
| [`composer/`](conversation/composer.md)                                      | ? |
| [`preview/`](conversation/preview.md)                                        | ? |
| [`tools/`](conversation/tools.md)                                            | Shows the tool calls of chats and agent threads: status rows, input, output, diffs, and tool-specific displays. |
| [`ComposerDock.tsx`](conversation/ComposerDock.tsx.md)                       | Floats the message box of a chat or agent thread over its conversation: at the bottom, or lifted under a greeting while… |
| [`ConversationColumn.tsx`](conversation/ConversationColumn.tsx.md)           | The scrolling column that shows a conversation's turns as open or collapsed cards, for the chat and agent threads. |
| [`ConversationTurnCard.tsx`](conversation/ConversationTurnCard.tsx.md)       | The card of one conversation turn, open or collapsed to a header with a preview. |
| [`MessageAttachments.tsx`](conversation/MessageAttachments.tsx.md)           | Draws the attachments of a message as small image tiles and file chips, each opening a preview. |
| [`TurnQuestion.tsx`](conversation/TurnQuestion.tsx.md)                       | The question and answer parts of a conversation turn, with their edit, copy and branch actions. |
| [`TurnRail.tsx`](conversation/TurnRail.tsx.md)                               | Tick marks at a conversation's right edge, one per turn, that preview a turn on hover and jump to it on click. |
| [`WideModeToggle.tsx`](conversation/WideModeToggle.tsx.md)                   | The top bar button that switches a conversation between its set column width and the full pane width. |
| [`answerPassage.ts`](conversation/answerPassage.ts.md)                       | The selected passage of an answer in a conversation, for `Passages`. |
| [`attachments.ts`](conversation/attachments.ts.md)                           | What the message box and message views do with an attachment: re-reading a live reference from its source and saving… |
| [`useAttachmentLabel.ts`](conversation/useAttachmentLabel.ts.md)             | The name an attachment is shown under, on chips, message tiles and previews. |
| [`useConversationRecording.ts`](conversation/useConversationRecording.ts.md) | What the performance records learn from a conversation in front (`@/lib/perf`): its surface, whether an answer streams,… |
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
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/features/pi/findings/`](pi/findings.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatInputHandle`](conversation/composer/ChatInput.tsx.md#interface-ChatInputHandle) | interface | ×7 | ×9 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:85-96` |
| [`ToolRun`](conversation/tools/types.ts.md#interface-ToolRun) | interface | ×4 | ×4 | Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events. | `src/frontend/features/conversation/tools/types.ts:15-23` |
| [`CompleteDraft`](conversation/composer/CompletionMenu.tsx.md#interface-CompleteDraft) | type | ×3 | ×4 | Suggestions for `text` with the caret at `caret`, empty for none. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:29` |
| [`ComposerDock`](conversation/ComposerDock.tsx.md#interface-ComposerDock) | function | ×3 | ×6 | The composer `children` floating at the bottom of `dock`'s column, with the greeting above it while lifted. The dock… | `src/frontend/features/conversation/ComposerDock.tsx:68-87` |
| [`ConversationColumn`](conversation/ConversationColumn.tsx.md#interface-ConversationColumn) | function | ×3 | ×3 | The column of a conversation's turns, shared by the chat and Pi: every turn a card, open or collapsed to its header… | `src/frontend/features/conversation/ConversationColumn.tsx:188-635` |
| [`ConversationReveal`](conversation/ConversationColumn.tsx.md#interface-ConversationReveal) | interface | ×3 | ×3 | A turn to mount, open and scroll to, once per `seq`. | `src/frontend/features/conversation/ConversationColumn.tsx:52-57` |
| [`ConversationTurn`](conversation/ConversationColumn.tsx.md#interface-ConversationTurn) | interface | ×3 | ×4 | One question and its answer as the column sees it. | `src/frontend/features/conversation/ConversationColumn.tsx:40-49` |
| [`MessageAttachments`](conversation/MessageAttachments.tsx.md#interface-MessageAttachments) | constant | ×3 | ×3 |  | `src/frontend/features/conversation/MessageAttachments.tsx:90` |
| [`ToolCall`](conversation/tools/types.ts.md#interface-ToolCall) | interface | ×3 | ×3 | `nestedCalls`: the calls the tool made while it ran (a codemode script's), as the thread transcript carries them. | `src/frontend/features/conversation/tools/types.ts:12` |
| [`registerToolRenderer`](conversation/tools/renderers.ts.md#interface-registerToolRenderer) | function | ×3 | ×2 | Render `toolName`'s calls with `render`, in place of an earlier registration of that name. | `src/frontend/features/conversation/tools/renderers.ts:23-25` |
| [`renderToolCall`](conversation/tools/renderers.ts.md#interface-renderToolCall) | function | ×3 | ×2 | `call` through its tool's renderer, which gets `fallback` (the default row) as `next`; `fallback()` without one. | `src/frontend/features/conversation/tools/renderers.ts:28-31` |
| [`useComposerDock`](conversation/ComposerDock.tsx.md#interface-useComposerDock) | function | ×3 | ×3 | The layout of a conversation column's floating composer, shared by chats and Pi sessions. | `src/frontend/features/conversation/ComposerDock.tsx:39-65` |
| [`AttachMenuItem`](conversation/composer/ChatInput.tsx.md#interface-AttachMenuItem) | interface | ×2 | ×2 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:79-83` |
| [`AttachmentPreview`](conversation/preview/AttachmentPreview.tsx.md#interface-AttachmentPreview) | function | ×2 | ×2 | Show `attachment`, nothing while it is null: an image in a floating window, anything else in the tab's file panel. | `src/frontend/features/conversation/preview/AttachmentPreview.tsx:86-94` |
| [`ChatInput`](conversation/composer/ChatInput.tsx.md#interface-ChatInput) | constant | ×2 | ×2 |  | `src/frontend/features/conversation/composer/ChatInput.tsx:98-358` |
| [`ImageContent`](conversation/tools/types.ts.md#interface-ImageContent) | interface | ×2 | ×2 |  | `src/frontend/features/conversation/tools/types.ts:5` |
| [`PairedResult`](conversation/tools/DiffView.tsx.md#interface-PairedResult) | function | ×2 | ×3 | A tool's text output; `isError`: all of it is the error message. A long one shows its `keep` end first. | `src/frontend/features/conversation/tools/DiffView.tsx:170-182` |
| [`REPLY`](conversation/answerPassage.ts.md#interface-REPLY) | constant | ×2 | ×2 | Every answer of a conversation is one document: the agent wrote them and finds the quote. | `src/frontend/features/conversation/answerPassage.ts:7` |
| [`RowFigures`](conversation/tools/RowFigures.tsx.md#interface-RowFigures) | function | ×2 | ×2 | Both cells stand in every row, also empty, so the figures of all rows align. | `src/frontend/features/conversation/tools/RowFigures.tsx:13-26` |
| [`TextHighlight`](conversation/useTextHighlights.ts.md#interface-TextHighlight) | interface | ×2 | ×3 | A query painted in a conversation: every hit in the tagged texts, the shown one apart. | `src/frontend/features/conversation/useTextHighlights.ts:11-20` |
| [`ToolCallRow`](conversation/tools/ToolCallRow.tsx.md#interface-ToolCallRow) | constant | ×2 | ×2 | One collapsible activity row for a Pi tool call: status, tool, preview, outcome, result size, run time; expanded shows… | `src/frontend/features/conversation/tools/ToolCallRow.tsx:195-281` |
| [`ToolRowFrame`](conversation/tools/ToolRowFrame.tsx.md#interface-ToolRowFrame) | function | ×2 | ×4 |  | `src/frontend/features/conversation/tools/ToolRowFrame.tsx:42-106` |
| [`TurnAnswer`](conversation/TurnQuestion.tsx.md#interface-TurnAnswer) | function | ×2 | ×4 | A turn's answer region with its actions while the turn is settled: copy (when there is `text`) and branch with… | `src/frontend/features/conversation/TurnQuestion.tsx:114-133` |
| [`TurnQuestion`](conversation/TurnQuestion.tsx.md#interface-TurnQuestion) | function | ×2 | ×4 | A turn's question, the same in the chat and in Pi: its content, and its actions while the turn is settled. | `src/frontend/features/conversation/TurnQuestion.tsx:53-108` |
| [`currentRange`](conversation/useTextHighlights.ts.md#interface-currentRange) | function | ×2 | ×2 | The shown hit's range, else null (its text is not rendered the way the store counted it). | `src/frontend/features/conversation/useTextHighlights.ts:56-61` |
| [`forgetComposerDraft`](conversation/composer/useComposerDraft.ts.md#interface-forgetComposerDraft) | function | ×2 | ×2 | Drop the stored draft, chips, attachments and comments of `draftKey`, e.g. a new chat's once its tab is closed. | `src/frontend/features/conversation/composer/useComposerDraft.ts:49-54` |
| [`isImageAttachment`](conversation/attachments.ts.md#interface-isImageAttachment) | function | ×2 | ×5 |  | `src/frontend/features/conversation/attachments.ts:6-8` |
| [`liveReferencePaths`](conversation/attachments.ts.md#interface-liveReferencePaths) | function | ×2 | ×2 | Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its… | `src/frontend/features/conversation/attachments.ts:17-19` |
| [`moveComposerDraft`](conversation/composer/useComposerDraft.ts.md#interface-moveComposerDraft) | function | ×2 | ×3 | Move the unsent text, chips, attachments and comments of `from` behind those of `to`, e.g. when a new chat gets its… | `src/frontend/features/conversation/composer/useComposerDraft.ts:63-71` |
| [`readAnswerPassage`](conversation/answerPassage.ts.md#interface-readAnswerPassage) | function | ×2 | ×2 | `range`, the current selection, when it lies in one answer. | `src/frontend/features/conversation/answerPassage.ts:10-14` |
| [`scrollToRange`](conversation/useTextHighlights.ts.md#interface-scrollToRange) | function | ×2 | ×2 | Scrolls `root` so `range` sits in its middle. Instant: a smooth scroll would race the sentinel that loads an earlier… | `src/frontend/features/conversation/useTextHighlights.ts:104-109` |
| [`scrollToTurn`](conversation/ConversationColumn.tsx.md#interface-scrollToTurn) | function | ×2 | ×2 | Scrolls the turn `key` to the top of the view, true when it is mounted. | `src/frontend/features/conversation/ConversationColumn.tsx:128-132` |
| [`tabDraftKey`](conversation/composer/useComposerDraft.ts.md#interface-tabDraftKey) | function | ×2 | ×3 | The draft key of the chat a tab shows: by its history file once it has one. | `src/frontend/features/conversation/composer/useComposerDraft.ts:44-46` |
| [`useComposerDraft`](conversation/composer/useComposerDraft.ts.md#interface-useComposerDraft) | function | ×2 | ×2 | The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading. | `src/frontend/features/conversation/composer/useComposerDraft.ts:85-97` |
| [`useConversationRecording`](conversation/useConversationRecording.ts.md#interface-useConversationRecording) | function | ×2 | ×2 | Report the conversation while the enclosing tab is in front, and the steps of the send `watch` waits for. | `src/frontend/features/conversation/useConversationRecording.ts:72-89` |
| [`useSendWatch`](conversation/useConversationRecording.ts.md#interface-useSendWatch) | function | ×2 | ×2 |  | `src/frontend/features/conversation/useConversationRecording.ts:67-69` |
| [`useTextHighlights`](conversation/useTextHighlights.ts.md#interface-useTextHighlights) | function | ×2 | ×2 | Paints every hit of `highlight` in the texts mounted in `container` and the shown one apart, with the CSS Custom… | `src/frontend/features/conversation/useTextHighlights.ts:67-101` |
| [`withReferenceRead`](conversation/attachments.ts.md#interface-withReferenceRead) | function | ×2 | ×2 | `attachment` updated from the read of its source, itself when it was not read or the read failed. | `src/frontend/features/conversation/attachments.ts:37-45` |
| [`COMPOSER_MENU_CLASS`](conversation/composer/ComposerControls.tsx.md#interface-COMPOSER_MENU_CLASS) | constant | ×1 | ×1 | The panel of a menu in the composer's action row. | `src/frontend/features/conversation/composer/ComposerControls.tsx:12` |
| [`ChatContext`](conversation/composer/ChatInput.tsx.md#interface-ChatContext) | interface | ×1 | ×3 | Attachments already in the chat with their context actions. | `src/frontend/features/conversation/composer/ChatInput.tsx:72-77` |
| [`ComposerChip`](conversation/composer/composerChips.ts.md#interface-ComposerChip) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/composer/composerChips.ts:22-26` |
| [`ComposerCompletion`](conversation/composer/CompletionMenu.tsx.md#interface-ComposerCompletion) | interface | ×1 | ×3 | One suggestion for the draft. Applying it replaces `text.slice(from, to)` with `insert`, caret at `from + caretOffset`. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:21-26` |
| [`ConversationColumnProps`](conversation/ConversationColumn.tsx.md#interface-ConversationColumnProps) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/ConversationColumn.tsx:59-93` |
| [`DraftPicker`](conversation/composer/CompletionMenu.tsx.md#interface-DraftPicker) | interface | ×1 | ×1 | A choice the draft filters, shown in the menu instead of suggestions, e.g. a Pi extension's `select`. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:116-121` |
| [`ProcessDetails`](conversation/tools/ProcessDetails.tsx.md#interface-ProcessDetails) | function | ×1 | ×2 | Folded "Process details · N messages · M tool calls" toggle; `children` renders only while expanded, `folded` below the… | `src/frontend/features/conversation/tools/ProcessDetails.tsx:30-52` |
| [`ProcessSummary`](conversation/tools/ProcessDetails.tsx.md#interface-ProcessSummary) | function | ×1 | ×1 | One quiet line for all the activity of a collapsed turn: the counts alone, the rows are in the open turn. | `src/frontend/features/conversation/tools/ProcessDetails.tsx:20-27` |
| [`ReferenceReads`](conversation/attachments.ts.md#interface-ReferenceReads) | type | ×1 | ×1 | Result per re-read path: the fresh attachment, `"missing"` for a 404, null for any other failure (kept as is, retried… | `src/frontend/features/conversation/attachments.ts:14` |
| [`SendWatch`](conversation/useConversationRecording.ts.md#interface-SendWatch) | interface | ×1 | ×1 | A view's wait for the message it sent and for its answer, on behalf of the running `send`. | `src/frontend/features/conversation/useConversationRecording.ts:35-42` |
| [`ShellCommand`](conversation/tools/DiffView.tsx.md#interface-ShellCommand) | function | ×1 | ×1 | A shell command behind its prompt, in full. | `src/frontend/features/conversation/tools/DiffView.tsx:137-145` |
| [`TextContent`](conversation/tools/types.ts.md#interface-TextContent) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/tools/types.ts:4` |
| [`TextFinder`](conversation/useTextHighlights.ts.md#interface-TextFinder) | type | ×1 | ×2 | Where a query matches in one text: its spans in text order, never overlapping. | `src/frontend/features/conversation/useTextHighlights.ts:6` |
| [`TextMatcher`](conversation/useTextHighlights.ts.md#interface-TextMatcher) | type | ×1 | ×1 | Compiles a query into its finder, null for a query without anything to find. A module-level function: an effect keys on… | `src/frontend/features/conversation/useTextHighlights.ts:8` |
| [`TurnEditsPaused`](conversation/TurnQuestion.tsx.md#interface-TurnEditsPaused) | constant | ×1 | ×2 | True while a reply streams in the conversation: no turn offers its edit then, in the chat as in Pi. A context, not… | `src/frontend/features/conversation/TurnQuestion.tsx:16` |
| [`appendComposerDraft`](conversation/composer/useComposerDraft.ts.md#interface-appendComposerDraft) | function | ×1 | ×1 | Put `text` behind the draft of `draftKey`. | `src/frontend/features/conversation/composer/useComposerDraft.ts:57-60` |
| [`attachmentText`](conversation/attachments.ts.md#interface-attachmentText) | function | ×1 | ×1 | The text of `attachment` that an edit changes: `parsedMd` wins over `content`. | `src/frontend/features/conversation/attachments.ts:48-50` |
| [`composerDraftText`](conversation/composer/useComposerDraft.ts.md#interface-composerDraftText) | function | ×1 | ×1 | The message `draftKey`'s composer would send now, without its attachments. | `src/frontend/features/conversation/composer/useComposerDraft.ts:74-77` |
| [`newChatDraftKey`](conversation/composer/useComposerDraft.ts.md#interface-newChatDraftKey) | function | ×1 | ×2 | The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like… | `src/frontend/features/conversation/composer/useComposerDraft.ts:39-41` |
| [`readReferences`](conversation/attachments.ts.md#interface-readReferences) | function | ×1 | ×2 | Read each distinct path in `paths` once. | `src/frontend/features/conversation/attachments.ts:22-27` |
| [`runResultText`](conversation/tools/ToolRowFrame.tsx.md#interface-runResultText) | function | ×1 | ×3 | The text blocks of a run's result joined, null before it has one; a long one shortened (`WholeOutput` reads the rest). | `src/frontend/features/conversation/tools/ToolRowFrame.tsx:16-19` |
| [`saveAttachmentEdit`](conversation/attachments.ts.md#interface-saveAttachmentEdit) | function | ×1 | ×1 | `attachment` with `text` as its edited text, saved to its source first when it is a reference, then holding what was… | `src/frontend/features/conversation/attachments.ts:68-72` |
| [`stageChip`](conversation/composer/composerChips.ts.md#interface-stageChip) | function | ×1 | ×2 | Stage `chip` above the composer of `conversationKey`, after the chips already there. Returns the new chip's id. | `src/frontend/features/conversation/composer/composerChips.ts:79-83` |
| [`toolBaseName`](conversation/tools/format.ts.md#interface-toolBaseName) | function | ×1 | ×1 | The tool's own name: an MCP tool's (`mcp__&lt;server>__&lt;tool>`) without its server. | `src/frontend/features/conversation/tools/format.ts:12-14` |
| [`useComposerChips`](conversation/composer/composerChips.ts.md#interface-useComposerChips) | function | ×1 | ×1 | The chips of `conversationKey` and the key they live under; a null key gets a private in-memory one. | `src/frontend/features/conversation/composer/composerChips.ts:126-143` |

**`ChatInputHandle`** · `src/frontend/features/conversation/composer/ChatInput.tsx:85-96` · interface · ×7 files · ×9 uses

```tsx
export interface ChatInputHandle
```

**`ToolRun`** · `src/frontend/features/conversation/tools/types.ts:15-23` · interface · ×4 files · ×4 uses

```ts
export interface ToolRun
```

Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events.

**`CompleteDraft`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:29` · type · ×3 files · ×4 uses

```tsx
export type CompleteDraft
```

Suggestions for `text` with the caret at `caret`, empty for none.

**`ComposerDock`** · `src/frontend/features/conversation/ComposerDock.tsx:68-87` · function · ×3 files · ×6 uses

```tsx
export function ComposerDock({ dock, animate = false, children }: { dock: ComposerDockLayout; animate?: boolean; children: ReactNode })
```

The composer `children` floating at the bottom of `dock`'s column, with the greeting above it while lifted. The dock takes no pointer events itself: every box in it sets `pointer-events-auto`. `animate` eases its move to the bottom (a first send).

**`ConversationColumn`** · `src/frontend/features/conversation/ConversationColumn.tsx:188-635` · function · ×3 files · ×3 uses

```tsx
export function ConversationColumn<T extends ConversationTurn>({ turns, renderPreview, previewText, searchText, renderBody, renderAfter, renderBefore, header, footer, reveal = null, onLoadEarlier, followSeq = 0, paddingBottom, onColumnChange, scrollRef: outerScrollRef, wide: heldWide, onWideChange, readOnly = false }: ConversationColumnProps<T>)
```

The column of a conversation's turns, shared by the chat and Pi: every turn a card, open or collapsed to its header over a preview.

- The newest turn is open, a live one always, and stays open when a new one arrives while the reader is away from the end; others open and collapse on click, kept by `turn.key`
- Opens at the end and follows it while the reader is there, `paddingBottom` keeps the last turn clear of the floating composer.
  Until the reader first scrolls, clicks or types in it, late layout (diagrams, plots, the composer) keeps it at the end.
  Only a new turn glides into view, a streamed frame or an opened history jumps
- Mounts the newest `TURN_PAGE_SIZE` turns, earlier pages on scrolling up (or "Show earlier turns"); while the reader is away
  from the end the window's top stays put, so appended turns do not push the read ones out
- A collapsed turn renders its preview near the viewport only
- Ctrl/Cmd+Up/Down moves a keyboard focus over the turns, Enter opens or collapses the focused one, Escape drops the focus.
  A key from inside a column's surface (its composer too) reaches that column only, one from elsewhere in the active tab the
  first column that takes it, a text field outside every column keeps its keys. A `readOnly` column takes none
- `reveal` mounts and opens its turn, then scrolls to it (or where its `scroll` says) and holds the view there
- The find bar searches collapsed and unmounted turns by their `searchText` and opens one while it shows a hit there. A turn the
  reader clicks into meanwhile, or that is in view when the bar closes, stays open
- `TurnRail` beside it stands in for the hidden scrollbar
- Column width (drag a card edge, shared app-wide) and wide mode (the top bar's toggle)

**`ConversationReveal`** · `src/frontend/features/conversation/ConversationColumn.tsx:52-57` · interface · ×3 files · ×3 uses

```tsx
export interface ConversationReveal
```

A turn to mount, open and scroll to, once per `seq`.

**`ConversationTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:40-49` · interface · ×3 files · ×4 uses

```tsx
export interface ConversationTurn
```

One question and its answer as the column sees it.

**`MessageAttachments`** · `src/frontend/features/conversation/MessageAttachments.tsx:90` · constant · ×3 files · ×3 uses

```tsx
export const MessageAttachments
```

**`ToolCall`** · `src/frontend/features/conversation/tools/types.ts:12` · interface · ×3 files · ×3 uses

```ts
export interface ToolCall
```

`nestedCalls`: the calls the tool made while it ran (a codemode script's), as the thread transcript carries them.

**`registerToolRenderer`** · `src/frontend/features/conversation/tools/renderers.ts:23-25` · function · ×3 files · ×2 uses

```ts
export function registerToolRenderer(toolName: string, render: ToolRenderer): void
```

Render `toolName`'s calls with `render`, in place of an earlier registration of that name.

**`renderToolCall`** · `src/frontend/features/conversation/tools/renderers.ts:28-31` · function · ×3 files · ×2 uses

```ts
export function renderToolCall(call: ToolCall, run: ToolRun | undefined, fallback: () => ReactNode): ReactNode
```

`call` through its tool's renderer, which gets `fallback` (the default row) as `next`; `fallback()` without one.

**`useComposerDock`** · `src/frontend/features/conversation/ComposerDock.tsx:39-65` · function · ×3 files · ×3 uses

```tsx
export function useComposerDock(empty: boolean): ComposerDockLayout
```

The layout of a conversation column's floating composer, shared by chats and Pi sessions.

- The turns scroll on under the composer, `paddingBottom` keeps the last one clear of it, also while the composer is hidden
- A conversation known to be `empty` lifts the composer to just below the column's middle, under the greeting. A loading one keeps it at the bottom
- A lifted composer anchors the ambient backdrop's scene: the horizon just below its box, the light behind the box's middle

**`AttachMenuItem`** · `src/frontend/features/conversation/composer/ChatInput.tsx:79-83` · interface · ×2 files · ×2 uses

```tsx
export interface AttachMenuItem
```

**`AttachmentPreview`** · `src/frontend/features/conversation/preview/AttachmentPreview.tsx:86-94` · function · ×2 files · ×2 uses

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

**`ChatInput`** · `src/frontend/features/conversation/composer/ChatInput.tsx:98-358` · constant · ×2 files · ×2 uses

```tsx
export const ChatInput
```

**`ImageContent`** · `src/frontend/features/conversation/tools/types.ts:5` · interface · ×2 files · ×2 uses

```ts
export interface ImageContent
```

**`PairedResult`** · `src/frontend/features/conversation/tools/DiffView.tsx:170-182` · function · ×2 files · ×3 uses

```tsx
export function PairedResult({ text, isEmpty, isError, keep = "end" }: { text: string; isEmpty: boolean; isError: boolean; keep?: "start" | "end" })
```

A tool's text output; `isError`: all of it is the error message. A long one shows its `keep` end first.

**`REPLY`** · `src/frontend/features/conversation/answerPassage.ts:7` · constant · ×2 files · ×2 uses

```ts
export const REPLY
```

Every answer of a conversation is one document: the agent wrote them and finds the quote.

**`RowFigures`** · `src/frontend/features/conversation/tools/RowFigures.tsx:13-26` · function · ×2 files · ×2 uses

```tsx
export function RowFigures({ run }: { run: ToolRun | undefined })
```

Both cells stand in every row, also empty, so the figures of all rows align.

**`TextHighlight`** · `src/frontend/features/conversation/useTextHighlights.ts:11-20` · interface · ×2 files · ×3 uses

```ts
export interface TextHighlight
```

A query painted in a conversation: every hit in the tagged texts, the shown one apart.

**`ToolCallRow`** · `src/frontend/features/conversation/tools/ToolCallRow.tsx:195-281` · constant · ×2 files · ×2 uses

```tsx
export const ToolCallRow
```

One collapsible activity row for a Pi tool call: status, tool, preview, outcome, result size, run time; expanded shows input, output and nested calls.

**`ToolRowFrame`** · `src/frontend/features/conversation/tools/ToolRowFrame.tsx:42-106` · function · ×2 files · ×4 uses

```tsx
export function ToolRowFrame({ run, streaming = false, icon: Icon, category, name, preview, onPreviewClick, stages, trailing, open, onOpenChange, children }: ToolRowFrameProps)
```

**`TurnAnswer`** · `src/frontend/features/conversation/TurnQuestion.tsx:114-133` · function · ×2 files · ×4 uses

```tsx
export function TurnAnswer({ text, live = false, onBranch, branchLabel, tail, children }: {
  /** What copy copies. */
  text: string
  live?: boolean
  onBranch?: () => void
  /** The branch action's name, e.g. "Branch session from this point". */
  branchLabel: string
  tail?: "text" | "activity"
  children: ReactNode
})
```

A turn's answer region with its actions while the turn is settled: copy (when there is `text`) and branch with `onBranch`.
A live turn has none.

**`TurnQuestion`** · `src/frontend/features/conversation/TurnQuestion.tsx:53-108` · function · ×2 files · ×4 uses

```tsx
export function TurnQuestion({ text, live = false, onEdit: edit, laterTurns, icon, onCollapse, children }: {
  /** The prompt the editor starts from. */
  text: string
  live?: boolean
  /** Runs once the edit is confirmed, with the new text. */
  onEdit?: (text: string) => void
  /** Counts the turns after this one, removed by an edit; called when the edit is submitted. A getter: the count changes with
   *  every send, a settled turn's props must not. */
  laterTurns?: () => number
  icon?: ReactNode
  onCollapse?: () => void
  children: ReactNode
})
```

A turn's question, the same in the chat and in Pi: its content, and its actions while the turn is settled.

- Its one action is edit, with `onEdit`: a `live` turn and a read-only column have none
- Edit turns the question into a textarea holding `text`, focused. Enter confirms, Escape cancels, Shift+Enter is a newline;
  an unchanged or empty text cancels. When `laterTurns` counts any, the edit asks first, naming how many later turns go
- Inside `TurnEditsPaused` no edit is offered, and an open editor or confirmation closes
- The editor's draft lives in this component, which the column keys by the turn's key: a removed turn's draft goes with it

**`currentRange`** · `src/frontend/features/conversation/useTextHighlights.ts:56-61` · function · ×2 files · ×2 uses

```ts
export function currentRange(container: Element, highlight: TextHighlight): Range | null
```

The shown hit's range, else null (its text is not rendered the way the store counted it).

**`forgetComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:49-54` · function · ×2 files · ×2 uses

```ts
export function forgetComposerDraft(draftKey: string): void
```

Drop the stored draft, chips, attachments and comments of `draftKey`, e.g. a new chat's once its tab is closed.

**`isImageAttachment`** · `src/frontend/features/conversation/attachments.ts:6-8` · function · ×2 files · ×5 uses

```ts
export function isImageAttachment(a: Attachment): boolean
```

**`liveReferencePaths`** · `src/frontend/features/conversation/attachments.ts:17-19` · function · ×2 files · ×2 uses

```ts
export function liveReferencePaths(attachments: Attachment[]): string[]
```

Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its last known text.

**`moveComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:63-71` · function · ×2 files · ×3 uses

```ts
export function moveComposerDraft(from: string, to: string, fitting?: (attachments: Attachment[]) => Attachment[]): void
```

Move the unsent text, chips, attachments and comments of `from` behind those of `to`, e.g. when a new chat gets its file. Attachments `fitting` leaves out are dropped: not every composer can send what another took.

**`readAnswerPassage`** · `src/frontend/features/conversation/answerPassage.ts:10-14` · function · ×2 files · ×2 uses

```ts
export function readAnswerPassage(range: Range): ReadPassage | null
```

`range`, the current selection, when it lies in one answer.

**`scrollToRange`** · `src/frontend/features/conversation/useTextHighlights.ts:104-109` · function · ×2 files · ×2 uses

```ts
export function scrollToRange(root: HTMLElement, range: Range): void
```

Scrolls `root` so `range` sits in its middle. Instant: a smooth scroll would race the sentinel that loads an earlier page.

**`scrollToTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:128-132` · function · ×2 files · ×2 uses

```tsx
export function scrollToTurn(root: HTMLElement, key: string): boolean
```

Scrolls the turn `key` to the top of the view, true when it is mounted.

**`tabDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:44-46` · function · ×2 files · ×3 uses

```ts
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string
```

The draft key of the chat a tab shows: by its history file once it has one.

**`useComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:85-97` · function · ×2 files · ×2 uses

```ts
export function useComposerDraft(draftKey: string | null): [string, (update: SetStateAction<string>) => void]
```

The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading.

- `draftKey` names the conversation (a chat's history file, an agent session), null keeps the text in memory only
- An empty draft removes its key

**`useConversationRecording`** · `src/frontend/features/conversation/useConversationRecording.ts:72-89` · function · ×2 files · ×2 uses

```ts
export function useConversationRecording(watch: SendWatch, {
  surface, messageCount, isStreaming, isTurnRunning, ownMessage, question, hasOutput,
}: ConversationRecording): void
```

Report the conversation while the enclosing tab is in front, and the steps of the send `watch` waits for.

**`useSendWatch`** · `src/frontend/features/conversation/useConversationRecording.ts:67-69` · function · ×2 files · ×2 uses

```ts
export function useSendWatch(): SendWatch
```

**`useTextHighlights`** · `src/frontend/features/conversation/useTextHighlights.ts:67-101` · function · ×2 files · ×2 uses

```ts
export function useTextHighlights(container: RefObject<HTMLElement | null>, highlight: TextHighlight | null): void
```

Paints every hit of `highlight` in the texts mounted in `container` and the shown one apart, with the CSS Custom
Highlight API (the DOM stays untouched), repainted as the texts change. Cleared with the highlight.

**`withReferenceRead`** · `src/frontend/features/conversation/attachments.ts:37-45` · function · ×2 files · ×2 uses

```ts
export function withReferenceRead(attachment: Attachment, reads: ReferenceReads): Attachment
```

`attachment` updated from the read of its source, itself when it was not read or the read failed.

- Follows a moved file: the fresh `vaultPath` and `url` replace the old ones
- A missing source keeps the last known content and is marked `missing`. A PDF then shows its PDF-library copy
- A PDF whose extraction is still running keeps its previous extraction
- `extractionFailed` is the read's: an extraction can fail after the attach, or succeed on a later try

**`COMPOSER_MENU_CLASS`** · `src/frontend/features/conversation/composer/ComposerControls.tsx:12` · constant · ×1 files · ×1 uses

```tsx
export const COMPOSER_MENU_CLASS
```

The panel of a menu in the composer's action row.

**`ChatContext`** · `src/frontend/features/conversation/composer/ChatInput.tsx:72-77` · interface · ×1 files · ×3 uses

```tsx
export interface ChatContext
```

Attachments already in the chat with their context actions.

**`ComposerChip`** · `src/frontend/features/conversation/composer/composerChips.ts:22-26` · interface · ×1 files · ×1 uses

```ts
export interface ComposerChip
```

**`ComposerCompletion`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:21-26` · interface · ×1 files · ×3 uses

```tsx
export interface ComposerCompletion extends MenuItem
```

One suggestion for the draft. Applying it replaces `text.slice(from, to)` with `insert`, caret at `from + caretOffset`.

**`ConversationColumnProps`** · `src/frontend/features/conversation/ConversationColumn.tsx:59-93` · interface · ×1 files · ×1 uses

```tsx
export interface ConversationColumnProps<T extends ConversationTurn>
```

**`DraftPicker`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:116-121` · interface · ×1 files · ×1 uses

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

**`ProcessDetails`** · `src/frontend/features/conversation/tools/ProcessDetails.tsx:30-52` · function · ×1 files · ×2 uses

```tsx
export function ProcessDetails({ messageCount, toolCallCount, forceOpen = false, folded, children }: { messageCount: number; toolCallCount: number; forceOpen?: boolean; folded?: ReactNode; children: () => ReactNode }): JSX.Element
```

Folded "Process details · N messages · M tool calls" toggle; `children` renders only while expanded, `folded` below the toggle only while not. `forceOpen` holds it open.

**`ProcessSummary`** · `src/frontend/features/conversation/tools/ProcessDetails.tsx:20-27` · function · ×1 files · ×1 uses

```tsx
export function ProcessSummary({ messageCount, toolCallCount }: { messageCount: number; toolCallCount: number }): JSX.Element
```

One quiet line for all the activity of a collapsed turn: the counts alone, the rows are in the open turn.

**`ReferenceReads`** · `src/frontend/features/conversation/attachments.ts:14` · type · ×1 files · ×1 uses

```ts
export type ReferenceReads
```

Result per re-read path: the fresh attachment, `"missing"` for a 404, null for any other failure (kept as is, retried next time).

**`SendWatch`** · `src/frontend/features/conversation/useConversationRecording.ts:35-42` · interface · ×1 files · ×1 uses

```ts
export interface SendWatch
```

A view's wait for the message it sent and for its answer, on behalf of the running `send`.

**`ShellCommand`** · `src/frontend/features/conversation/tools/DiffView.tsx:137-145` · function · ×1 files · ×1 uses

```tsx
export function ShellCommand({ command }: { command: string })
```

A shell command behind its prompt, in full.

**`TextContent`** · `src/frontend/features/conversation/tools/types.ts:4` · interface · ×1 files · ×1 uses

```ts
export interface TextContent
```

**`TextFinder`** · `src/frontend/features/conversation/useTextHighlights.ts:6` · type · ×1 files · ×2 uses

```ts
export type TextFinder
```

Where a query matches in one text: its spans in text order, never overlapping.

**`TextMatcher`** · `src/frontend/features/conversation/useTextHighlights.ts:8` · type · ×1 files · ×1 uses

```ts
export type TextMatcher
```

Compiles a query into its finder, null for a query without anything to find. A module-level function: an effect keys on it.

**`TurnEditsPaused`** · `src/frontend/features/conversation/TurnQuestion.tsx:16` · constant · ×1 files · ×2 uses

```tsx
export const TurnEditsPaused
```

True while a reply streams in the conversation: no turn offers its edit then, in the chat as in Pi. A context, not
props: a settled turn's props stay as they were when a send starts or ends, only its actions change.

**`appendComposerDraft`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:57-60` · function · ×1 files · ×1 uses

```ts
export function appendComposerDraft(draftKey: string, text: string): void
```

Put `text` behind the draft of `draftKey`.

**`attachmentText`** · `src/frontend/features/conversation/attachments.ts:48-50` · function · ×1 files · ×1 uses

```ts
export function attachmentText(attachment: Attachment): string | undefined
```

The text of `attachment` that an edit changes: `parsedMd` wins over `content`.

**`composerDraftText`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:74-77` · function · ×1 files · ×1 uses

```ts
export function composerDraftText(draftKey: string): string
```

The message `draftKey`'s composer would send now, without its attachments.

**`newChatDraftKey`** · `src/frontend/features/conversation/composer/useComposerDraft.ts:39-41` · function · ×1 files · ×2 uses

```ts
export function newChatDraftKey(tabId: string): string
```

The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like any other draft.

**`readReferences`** · `src/frontend/features/conversation/attachments.ts:22-27` · function · ×1 files · ×2 uses

```ts
export async function readReferences(paths: string[], attachReference: AttachReference): Promise<ReferenceReads>
```

Read each distinct path in `paths` once.

**`runResultText`** · `src/frontend/features/conversation/tools/ToolRowFrame.tsx:16-19` · function · ×1 files · ×3 uses

```tsx
export function runResultText(run: ToolRun | undefined): string | null
```

The text blocks of a run's result joined, null before it has one; a long one shortened (`WholeOutput` reads the rest).

**`saveAttachmentEdit`** · `src/frontend/features/conversation/attachments.ts:68-72` · function · ×1 files · ×1 uses

```ts
export async function saveAttachmentEdit(attachment: Attachment, text: string, base = attachmentText(attachment)): Promise<Attachment>
```

`attachment` with `text` as its edited text, saved to its source first when it is a reference, then holding what was stored.

- `base` is the text the edit was made from, given by an editor whose text can be older than the attachment's
- A missing reference is a read-only snapshot: saving it would recreate the deleted file

**`stageChip`** · `src/frontend/features/conversation/composer/composerChips.ts:79-83` · function · ×1 files · ×2 uses

```ts
export function stageChip(conversationKey: string, chip: { label: string; text: string }): string
```

Stage `chip` above the composer of `conversationKey`, after the chips already there. Returns the new chip's id.

**`toolBaseName`** · `src/frontend/features/conversation/tools/format.ts:12-14` · function · ×1 files · ×1 uses

```ts
export function toolBaseName(name: string): string
```

The tool's own name: an MCP tool's (`mcp__<server>__<tool>`) without its server.

**`useComposerChips`** · `src/frontend/features/conversation/composer/composerChips.ts:126-143` · function · ×1 files · ×1 uses

```ts
export function useComposerChips(conversationKey: string | null)
```

The chips of `conversationKey` and the key they live under; a null key gets a private in-memory one.
