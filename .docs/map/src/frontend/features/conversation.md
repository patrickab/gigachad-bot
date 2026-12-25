# `src/frontend/features/conversation`

Desktop display of a conversation, shared by chats and agent threads: scrolling turns, their actions and tool calls.

A turn is one question with its answer. On the desktop, chats and agent threads (sessions of the Pi coding agent) both show their turns through these parts, so scrolling, keyboard movement, turn actions and search marks work alike in both. One difference is set by the caller: the chat withholds editing while a reply streams, the agent thread view does not.

The calling view hands its turns and drawing functions to `ConversationColumn.tsx`, which mounts only the newest turns, adds earlier ones on demand and follows a streaming reply as long as the reader is near the end. It wraps each turn in a card, open or collapsed to a preview, and the tick marks at the edge ask it to jump to a turn. Edits and branches are only reported back to the calling view, which carries them out. A passage the reader selects in one answer is read back as markdown for commenting on it (`answerPassage.ts`). Which turns are open lives in the column and is lost when it is removed from the page. Settled turns must keep equal props on every streamed frame, or they are drawn again with each one.

## Boundaries

- Does not import the chat or agent thread view: their content and actions come in as turns, drawing functions and callbacks
- The chat, agent thread (`pi/`, `threads/`) and factory features build on it
- The look of turn cards and turn regions belongs to `src/frontend/packages/chat-ui/`

## Where to change

- Change scrolling, loading of earlier turns or the keyboard shortcuts between turns: `src/frontend/features/conversation/ConversationColumn.tsx`
- Add or change an action on a question or an answer, such as copy, edit or branch: `src/frontend/features/conversation/TurnQuestion.tsx`
- Give one tool's calls a display of their own: `src/frontend/features/conversation/tools/renderers.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                   | Description |
| ---------------------------------------------------------------------- | --- |
| [`tools/`](conversation/tools.md)                                      | Shows the tool calls of chats and agent threads: status rows, input, output, diffs, and tool-specific displays. |
| [`ConversationColumn.tsx`](conversation/ConversationColumn.tsx.md)     | The scrolling column that shows a conversation's turns as open or collapsed cards, for the chat and agent threads. |
| [`ConversationTurnCard.tsx`](conversation/ConversationTurnCard.tsx.md) | The card of one conversation turn, open or collapsed to a header with a preview. |
| [`TurnQuestion.tsx`](conversation/TurnQuestion.tsx.md)                 | The question and answer parts of a conversation turn, with their edit, copy and branch actions. |
| [`TurnRail.tsx`](conversation/TurnRail.tsx.md)                         | Tick marks at a conversation's right edge, one per turn, that preview a turn on hover and jump to it on click. |
| [`WideModeToggle.tsx`](conversation/WideModeToggle.tsx.md)             | The top bar button that switches a conversation between its set column width and the full pane width. |
| [`answerPassage.ts`](conversation/answerPassage.ts.md)                 | The selected passage of an answer in a conversation, for `PassageComments`: Markdown, with formulas and code as their… |
| [`useTextHighlights.ts`](conversation/useTextHighlights.ts.md)         | Highlights search hits in a conversation's rendered text and scrolls to the one being shown. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/features/chat/`](chat.md)
- [`src/frontend/features/chat/messages/`](chat/messages.md)
- [`src/frontend/features/factory/`](factory.md)
- [`src/frontend/features/pi/`](pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolRun`](conversation/tools/types.ts.md#interface-ToolRun) | interface | ×4 | ×6 | Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events. | `src/frontend/features/conversation/tools/types.ts:15-23` |
| [`formatDuration`](conversation/tools/format.ts.md#interface-formatDuration) | function | ×4 | ×4 | Label for a run duration (`0.4s`, `12s`, `20m 5s`, `1h 5m`). | `src/frontend/features/conversation/tools/format.ts:168-175` |
| [`ConversationColumn`](conversation/ConversationColumn.tsx.md#interface-ConversationColumn) | function | ×3 | ×3 | The column of a conversation's turns, shared by the chat and Pi: every turn a card, open or collapsed to its header… | `src/frontend/features/conversation/ConversationColumn.tsx:172-493` |
| [`ConversationReveal`](conversation/ConversationColumn.tsx.md#interface-ConversationReveal) | interface | ×3 | ×3 | A turn to mount, open and scroll to, once per `seq`. | `src/frontend/features/conversation/ConversationColumn.tsx:49-54` |
| [`ConversationTurn`](conversation/ConversationColumn.tsx.md#interface-ConversationTurn) | interface | ×3 | ×4 | One question and its answer as the column sees it. | `src/frontend/features/conversation/ConversationColumn.tsx:37-46` |
| [`ToolCall`](conversation/tools/types.ts.md#interface-ToolCall) | interface | ×3 | ×3 | `nestedCalls`: the calls the tool made while it ran (a codemode script's), as the thread transcript carries them. | `src/frontend/features/conversation/tools/types.ts:12` |
| [`registerToolRenderer`](conversation/tools/renderers.ts.md#interface-registerToolRenderer) | function | ×3 | ×2 | Render `toolName`'s calls with `render`, in place of an earlier registration of that name. | `src/frontend/features/conversation/tools/renderers.ts:23-25` |
| [`renderToolCall`](conversation/tools/renderers.ts.md#interface-renderToolCall) | function | ×3 | ×2 | `call` through its tool's renderer, which gets `fallback` (the default row) as `next`; `fallback()` without one. | `src/frontend/features/conversation/tools/renderers.ts:28-31` |
| [`ImageContent`](conversation/tools/types.ts.md#interface-ImageContent) | interface | ×2 | ×2 |  | `src/frontend/features/conversation/tools/types.ts:5` |
| [`TextContent`](conversation/tools/types.ts.md#interface-TextContent) | interface | ×2 | ×2 |  | `src/frontend/features/conversation/tools/types.ts:4` |
| [`TextHighlight`](conversation/useTextHighlights.ts.md#interface-TextHighlight) | interface | ×2 | ×3 | A query painted in a conversation: every hit in the tagged texts, the shown one apart. | `src/frontend/features/conversation/useTextHighlights.ts:11-20` |
| [`ToolCallRow`](conversation/tools/ToolCallRow.tsx.md#interface-ToolCallRow) | constant | ×2 | ×2 | One collapsible activity row for a Pi tool call: status, tool, preview, outcome, result size, run time; expanded shows… | `src/frontend/features/conversation/tools/ToolCallRow.tsx:194-308` |
| [`TurnAnswer`](conversation/TurnQuestion.tsx.md#interface-TurnAnswer) | function | ×2 | ×4 | A turn's answer region with its actions while the turn is settled: copy (when there is `text`) and branch with… | `src/frontend/features/conversation/TurnQuestion.tsx:154-173` |
| [`TurnQuestion`](conversation/TurnQuestion.tsx.md#interface-TurnQuestion) | function | ×2 | ×4 | A turn's question, the same in the chat and in Pi: its content, and its actions while the turn is settled. | `src/frontend/features/conversation/TurnQuestion.tsx:93-148` |
| [`commentLabel`](conversation/answerPassage.ts.md#interface-commentLabel) | function | ×2 | ×2 | A comment's name on its composer chip. | `src/frontend/features/conversation/answerPassage.ts:41-44` |
| [`currentRange`](conversation/useTextHighlights.ts.md#interface-currentRange) | function | ×2 | ×2 | The shown hit's range, else null (its text is not rendered the way the store counted it). | `src/frontend/features/conversation/useTextHighlights.ts:56-61` |
| [`readAnswerPassage`](conversation/answerPassage.ts.md#interface-readAnswerPassage) | function | ×2 | ×2 | The selection when it lies in one answer; a triple click's range may end at the start of whatever follows it. | `src/frontend/features/conversation/answerPassage.ts:25-38` |
| [`scrollToRange`](conversation/useTextHighlights.ts.md#interface-scrollToRange) | function | ×2 | ×2 | Scrolls `root` so `range` sits in its middle. Instant: a smooth scroll would race the sentinel that loads an earlier… | `src/frontend/features/conversation/useTextHighlights.ts:104-109` |
| [`scrollToTurn`](conversation/ConversationColumn.tsx.md#interface-scrollToTurn) | function | ×2 | ×2 | Scrolls the turn `key` to the top of the view, true when it is mounted. | `src/frontend/features/conversation/ConversationColumn.tsx:114-118` |
| [`useTextHighlights`](conversation/useTextHighlights.ts.md#interface-useTextHighlights) | function | ×2 | ×2 | Paints every hit of `highlight` in the texts mounted in `container` and the shown one apart, with the CSS Custom… | `src/frontend/features/conversation/useTextHighlights.ts:67-101` |
| [`ConversationColumnProps`](conversation/ConversationColumn.tsx.md#interface-ConversationColumnProps) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/ConversationColumn.tsx:56-86` |
| [`PairedResult`](conversation/tools/DiffView.tsx.md#interface-PairedResult) | function | ×1 | ×1 | A tool's text output; `isError`: all of it is the error message. A long one shows its `keep` end first. | `src/frontend/features/conversation/tools/DiffView.tsx:170-182` |
| [`ProcessDetails`](conversation/tools/ProcessDetails.tsx.md#interface-ProcessDetails) | function | ×1 | ×2 | Folded "Process details · N messages · M tool calls" toggle; `children` renders only while expanded, `folded` below the… | `src/frontend/features/conversation/tools/ProcessDetails.tsx:30-52` |
| [`ProcessSummary`](conversation/tools/ProcessDetails.tsx.md#interface-ProcessSummary) | function | ×1 | ×1 | One quiet line for all the activity of a collapsed turn: the counts alone, the rows are in the open turn. | `src/frontend/features/conversation/tools/ProcessDetails.tsx:20-27` |
| [`RowFigures`](conversation/tools/RowFigures.tsx.md#interface-RowFigures) | function | ×1 | ×1 | Both cells stand in every row, also empty, so the figures of all rows align. `resultText`: null before a result. | `src/frontend/features/conversation/tools/RowFigures.tsx:12-24` |
| [`TextFinder`](conversation/useTextHighlights.ts.md#interface-TextFinder) | type | ×1 | ×2 | Where a query matches in one text: its spans in text order, never overlapping. | `src/frontend/features/conversation/useTextHighlights.ts:6` |
| [`TextMatcher`](conversation/useTextHighlights.ts.md#interface-TextMatcher) | type | ×1 | ×1 | Compiles a query into its finder, null for a query without anything to find. A module-level function: an effect keys on… | `src/frontend/features/conversation/useTextHighlights.ts:8` |
| [`TurnEditsPaused`](conversation/TurnQuestion.tsx.md#interface-TurnEditsPaused) | constant | ×1 | ×2 | True while a reply streams in the conversation: no turn offers its edit then, in the chat as in Pi. A context, not… | `src/frontend/features/conversation/TurnQuestion.tsx:20` |

**`ToolRun`** · `src/frontend/features/conversation/tools/types.ts:15-23` · interface · ×4 files · ×6 uses

```ts
export interface ToolRun
```

Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events.

**`formatDuration`** · `src/frontend/features/conversation/tools/format.ts:168-175` · function · ×4 files · ×4 uses

```ts
export function formatDuration(durationMs: number): string
```

Label for a run duration (`0.4s`, `12s`, `20m 5s`, `1h 5m`).

**`ConversationColumn`** · `src/frontend/features/conversation/ConversationColumn.tsx:172-493` · function · ×3 files · ×3 uses

```tsx
export function ConversationColumn<T extends ConversationTurn>({ turns, renderPreview, previewText, renderBody, renderAfter, renderBefore, header, footer, reveal = null, followSeq = 0, paddingBottom, onColumnChange, scrollRef: outerScrollRef, wide: heldWide, onWideChange, readOnly = false }: ConversationColumnProps<T>)
```

The column of a conversation's turns, shared by the chat and Pi: every turn a card, open or collapsed to its header over a preview.

- The newest turn is open, a live one always; others open and collapse on click, kept by `turn.key`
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
- `TurnRail` beside it stands in for the hidden scrollbar
- Column width (drag a card edge, shared app-wide) and wide mode (the top bar's toggle)

**`ConversationReveal`** · `src/frontend/features/conversation/ConversationColumn.tsx:49-54` · interface · ×3 files · ×3 uses

```tsx
export interface ConversationReveal
```

A turn to mount, open and scroll to, once per `seq`.

**`ConversationTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:37-46` · interface · ×3 files · ×4 uses

```tsx
export interface ConversationTurn
```

One question and its answer as the column sees it.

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

**`ImageContent`** · `src/frontend/features/conversation/tools/types.ts:5` · interface · ×2 files · ×2 uses

```ts
export interface ImageContent
```

**`TextContent`** · `src/frontend/features/conversation/tools/types.ts:4` · interface · ×2 files · ×2 uses

```ts
export interface TextContent
```

**`TextHighlight`** · `src/frontend/features/conversation/useTextHighlights.ts:11-20` · interface · ×2 files · ×3 uses

```ts
export interface TextHighlight
```

A query painted in a conversation: every hit in the tagged texts, the shown one apart.

**`ToolCallRow`** · `src/frontend/features/conversation/tools/ToolCallRow.tsx:194-308` · constant · ×2 files · ×2 uses

```tsx
export const ToolCallRow
```

One collapsible activity row for a Pi tool call: status, tool, preview, outcome, result size, run time; expanded shows input, output and nested calls.

**`TurnAnswer`** · `src/frontend/features/conversation/TurnQuestion.tsx:154-173` · function · ×2 files · ×4 uses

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

**`TurnQuestion`** · `src/frontend/features/conversation/TurnQuestion.tsx:93-148` · function · ×2 files · ×4 uses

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

**`commentLabel`** · `src/frontend/features/conversation/answerPassage.ts:41-44` · function · ×2 files · ×2 uses

```ts
export function commentLabel(note: string): string
```

A comment's name on its composer chip.

**`currentRange`** · `src/frontend/features/conversation/useTextHighlights.ts:56-61` · function · ×2 files · ×2 uses

```ts
export function currentRange(container: Element, highlight: TextHighlight): Range | null
```

The shown hit's range, else null (its text is not rendered the way the store counted it).

**`readAnswerPassage`** · `src/frontend/features/conversation/answerPassage.ts:25-38` · function · ×2 files · ×2 uses

```ts
export function readAnswerPassage(root: HTMLElement): Passage | null
```

The selection when it lies in one answer; a triple click's range may end at the start of whatever follows it.

**`scrollToRange`** · `src/frontend/features/conversation/useTextHighlights.ts:104-109` · function · ×2 files · ×2 uses

```ts
export function scrollToRange(root: HTMLElement, range: Range): void
```

Scrolls `root` so `range` sits in its middle. Instant: a smooth scroll would race the sentinel that loads an earlier page.

**`scrollToTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:114-118` · function · ×2 files · ×2 uses

```tsx
export function scrollToTurn(root: HTMLElement, key: string): boolean
```

Scrolls the turn `key` to the top of the view, true when it is mounted.

**`useTextHighlights`** · `src/frontend/features/conversation/useTextHighlights.ts:67-101` · function · ×2 files · ×2 uses

```ts
export function useTextHighlights(container: RefObject<HTMLElement | null>, highlight: TextHighlight | null): void
```

Paints every hit of `highlight` in the texts mounted in `container` and the shown one apart, with the CSS Custom
Highlight API (the DOM stays untouched), repainted as the texts change. Cleared with the highlight.

**`ConversationColumnProps`** · `src/frontend/features/conversation/ConversationColumn.tsx:56-86` · interface · ×1 files · ×1 uses

```tsx
export interface ConversationColumnProps<T extends ConversationTurn>
```

**`PairedResult`** · `src/frontend/features/conversation/tools/DiffView.tsx:170-182` · function · ×1 files · ×1 uses

```tsx
export function PairedResult({ text, isEmpty, isError, keep = "end" }: { text: string; isEmpty: boolean; isError: boolean; keep?: "start" | "end" })
```

A tool's text output; `isError`: all of it is the error message. A long one shows its `keep` end first.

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

**`RowFigures`** · `src/frontend/features/conversation/tools/RowFigures.tsx:12-24` · function · ×1 files · ×1 uses

```tsx
export function RowFigures({ run, resultText }: { run: ToolRun | undefined; resultText: string | null })
```

Both cells stand in every row, also empty, so the figures of all rows align. `resultText`: null before a result.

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

**`TurnEditsPaused`** · `src/frontend/features/conversation/TurnQuestion.tsx:20` · constant · ×1 files · ×2 uses

```tsx
export const TurnEditsPaused
```

True while a reply streams in the conversation: no turn offers its edit then, in the chat as in Pi. A context, not
props: a settled turn's props stay as they were when a send starts or ends, only its actions change.
