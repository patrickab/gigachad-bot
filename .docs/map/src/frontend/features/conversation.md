# `src/frontend/features/conversation`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                               | Description |
| ------------------------------------------------------------------ | --- |
| [`tools/`](conversation/tools.md)                                  | ? |
| [`ConversationColumn.tsx`](conversation/ConversationColumn.tsx.md) | The scrolling column of a conversation's turn cards, shared by the chat and Pi (windowing, follow-the-end, keyboard… |
| [`TurnQuestion.tsx`](conversation/TurnQuestion.tsx.md)             | A conversation turn's question card and answer region with the shared copy, edit, delete and branch actions. |
| [`WideModeToggle.tsx`](conversation/WideModeToggle.tsx.md)         | ? |
| [`useTextHighlights.ts`](conversation/useTextHighlights.ts.md)     | ? |

## Imports from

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
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/features/pi/tools/`](pi/tools.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConversationColumn`](conversation/ConversationColumn.tsx.md#interface-ConversationColumn) | function | ×4 | ×4 | The column of a conversation's turns, shared by the chat and Pi: every turn a card, open or collapsed to its header… | `src/frontend/features/conversation/ConversationColumn.tsx:243-528` |
| [`ToolRun`](conversation/tools/types.ts.md#interface-ToolRun) | interface | ×4 | ×5 | Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events. | `src/frontend/features/conversation/tools/types.ts:15-21` |
| [`formatDuration`](conversation/tools/format.ts.md#interface-formatDuration) | function | ×4 | ×4 | Seconds label for a run duration (`0.4s`, `12s`). | `src/frontend/features/conversation/tools/format.ts:123-126` |
| [`ConversationReveal`](conversation/ConversationColumn.tsx.md#interface-ConversationReveal) | interface | ×3 | ×3 | A turn to mount, open and scroll to, once per `seq`. | `src/frontend/features/conversation/ConversationColumn.tsx:47-52` |
| [`ConversationTurn`](conversation/ConversationColumn.tsx.md#interface-ConversationTurn) | interface | ×3 | ×4 | One question and its answer as the column sees it. | `src/frontend/features/conversation/ConversationColumn.tsx:35-44` |
| [`ToolCall`](conversation/tools/types.ts.md#interface-ToolCall) | interface | ×3 | ×4 | `nestedCalls`: the calls the tool made while it ran (a codemode script's), as the thread transcript carries them. | `src/frontend/features/conversation/tools/types.ts:12` |
| [`TurnQuestion`](conversation/TurnQuestion.tsx.md#interface-TurnQuestion) | function | ×3 | ×6 | A turn's question, the same in the chat and in Pi: its content, and its actions while the turn is settled. | `src/frontend/features/conversation/TurnQuestion.tsx:97-185` |
| [`registerToolRenderer`](conversation/tools/renderers.ts.md#interface-registerToolRenderer) | function | ×3 | ×2 | Render `toolName`'s calls with `render`, in place of an earlier registration of that name. | `src/frontend/features/conversation/tools/renderers.ts:26-28` |
| [`renderToolCall`](conversation/tools/renderers.ts.md#interface-renderToolCall) | function | ×3 | ×2 | `call` through its tool's renderer, which gets `fallback` (the default row) as `next`; `fallback()` without one. | `src/frontend/features/conversation/tools/renderers.ts:31-34` |
| [`ImageContent`](conversation/tools/types.ts.md#interface-ImageContent) | interface | ×2 | ×4 |  | `src/frontend/features/conversation/tools/types.ts:5` |
| [`TextContent`](conversation/tools/types.ts.md#interface-TextContent) | interface | ×2 | ×5 |  | `src/frontend/features/conversation/tools/types.ts:4` |
| [`TextHighlight`](conversation/useTextHighlights.ts.md#interface-TextHighlight) | interface | ×2 | ×3 | A query painted in a conversation: every hit in the tagged texts, the shown one apart. | `src/frontend/features/conversation/useTextHighlights.ts:11-20` |
| [`ToolCallRow`](conversation/tools/ToolCallRow.tsx.md#interface-ToolCallRow) | constant | ×2 | ×2 | One collapsible activity row for a Pi tool call: status, tool, preview, duration; expanded shows input, output and… | `src/frontend/features/conversation/tools/ToolCallRow.tsx:140-271` |
| [`TurnAnswer`](conversation/TurnQuestion.tsx.md#interface-TurnAnswer) | function | ×2 | ×4 | A turn's answer region with its actions while the turn is settled: copy (when there is `text`) and branch with… | `src/frontend/features/conversation/TurnQuestion.tsx:191-210` |
| [`currentRange`](conversation/useTextHighlights.ts.md#interface-currentRange) | function | ×2 | ×2 | The shown hit's range, else null (its text is not rendered the way the store counted it). | `src/frontend/features/conversation/useTextHighlights.ts:56-61` |
| [`scrollToRange`](conversation/useTextHighlights.ts.md#interface-scrollToRange) | function | ×2 | ×2 | Scrolls `root` so `range` sits in its middle. Instant: a smooth scroll would race the sentinel that loads an earlier… | `src/frontend/features/conversation/useTextHighlights.ts:104-109` |
| [`useTextHighlights`](conversation/useTextHighlights.ts.md#interface-useTextHighlights) | function | ×2 | ×2 | Paints every hit of `highlight` in the texts mounted in `container` and the shown one apart, with the CSS Custom… | `src/frontend/features/conversation/useTextHighlights.ts:67-101` |
| [`ConversationColumnProps`](conversation/ConversationColumn.tsx.md#interface-ConversationColumnProps) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/ConversationColumn.tsx:54-84` |
| [`MediaImage`](conversation/tools/types.ts.md#interface-MediaImage) | interface | ×1 | ×0 | A tool-result image stored under the sha256 of its bytes. | `src/frontend/features/conversation/tools/types.ts:7` |
| [`PairedResult`](conversation/tools/DiffView.tsx.md#interface-PairedResult) | function | ×1 | ×1 | Plain tool output text, red when the tool failed. | `src/frontend/features/conversation/tools/DiffView.tsx:81-87` |
| [`ProcessDetails`](conversation/tools/ProcessDetails.tsx.md#interface-ProcessDetails) | function | ×1 | ×2 | Folded "Process details · N messages · M tool calls" toggle; `children` renders only while expanded. `forceOpen` holds… | `src/frontend/features/conversation/tools/ProcessDetails.tsx:30-51` |
| [`ProcessSummary`](conversation/tools/ProcessDetails.tsx.md#interface-ProcessSummary) | function | ×1 | ×1 | One quiet line for all the activity of a collapsed turn: the counts alone, the rows are in the open turn. | `src/frontend/features/conversation/tools/ProcessDetails.tsx:20-27` |
| [`TextFinder`](conversation/useTextHighlights.ts.md#interface-TextFinder) | type | ×1 | ×1 | Where a query matches in one text: its spans in text order, never overlapping. | `src/frontend/features/conversation/useTextHighlights.ts:6` |
| [`TextMatcher`](conversation/useTextHighlights.ts.md#interface-TextMatcher) | type | ×1 | ×1 | Compiles a query into its finder, null for a query without anything to find. A module-level function: an effect keys on… | `src/frontend/features/conversation/useTextHighlights.ts:8` |
| [`ToolImage`](conversation/tools/types.ts.md#interface-ToolImage) | type | ×1 | ×1 | An image block of a tool result: a stored one, or inline base64 when pi-host could not store it. | `src/frontend/features/conversation/tools/types.ts:9` |
| [`TurnEditsPaused`](conversation/TurnQuestion.tsx.md#interface-TurnEditsPaused) | constant | ×1 | ×2 | True while a reply streams in the conversation: no turn offers edit or delete then, in the chat as in Pi. A context,… | `src/frontend/features/conversation/TurnQuestion.tsx:22` |
| [`scrollToTurn`](conversation/ConversationColumn.tsx.md#interface-scrollToTurn) | function | ×1 | ×1 | Scrolls the turn `key` to the top of the view, true when it is mounted. | `src/frontend/features/conversation/ConversationColumn.tsx:215-219` |

**`ConversationColumn`** · `src/frontend/features/conversation/ConversationColumn.tsx:243-528` · function · ×4 files · ×4 uses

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
- Column width (drag a card edge, shared app-wide) and wide mode (the top bar's toggle)

**`ToolRun`** · `src/frontend/features/conversation/tools/types.ts:15-21` · interface · ×4 files · ×5 uses

```ts
export interface ToolRun
```

Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events.

**`formatDuration`** · `src/frontend/features/conversation/tools/format.ts:123-126` · function · ×4 files · ×4 uses

```ts
export function formatDuration(durationMs: number): string
```

Seconds label for a run duration (`0.4s`, `12s`).

**`ConversationReveal`** · `src/frontend/features/conversation/ConversationColumn.tsx:47-52` · interface · ×3 files · ×3 uses

```tsx
export interface ConversationReveal
```

A turn to mount, open and scroll to, once per `seq`.

**`ConversationTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:35-44` · interface · ×3 files · ×4 uses

```tsx
export interface ConversationTurn
```

One question and its answer as the column sees it.

**`ToolCall`** · `src/frontend/features/conversation/tools/types.ts:12` · interface · ×3 files · ×4 uses

```ts
export interface ToolCall
```

`nestedCalls`: the calls the tool made while it ran (a codemode script's), as the thread transcript carries them.

**`TurnQuestion`** · `src/frontend/features/conversation/TurnQuestion.tsx:97-185` · function · ×3 files · ×6 uses

```tsx
export function TurnQuestion({ text, live = false, onEdit: edit, onDelete: remove, laterTurns, deleteDropsLaterTurns = false, icon, onCollapse, children }: {
  /** The prompt: what copy copies and the editor starts from. */
  text: string
  live?: boolean
  /** Runs once the edit is confirmed, with the new text. */
  onEdit?: (text: string) => void
  /** Runs once the delete is confirmed. */
  onDelete?: () => void
  /** Counts the turns after this one, removed by an edit; called when the edit is submitted. A getter: the count changes with
   *  every send and delete, a settled turn's props must not. */
  laterTurns?: () => number
  /** The delete drops the later turns too (a thread), not only this turn's question and answer (the chat). */
  deleteDropsLaterTurns?: boolean
  icon?: ReactNode
  onCollapse?: () => void
  children: ReactNode
})
```

A turn's question, the same in the chat and in Pi: its content, and its actions while the turn is settled.

- `live`: no actions. Otherwise copy (when there is `text`), edit with `onEdit`, delete with `onDelete`: a read-only column
  passes neither and gets copy only
- Edit turns the question into a textarea holding `text`, focused. Enter confirms, Escape cancels, Shift+Enter is a newline;
  an unchanged or empty text cancels. When `laterTurns` counts any, the edit asks first, naming how many later turns go
- Delete asks first; with `deleteDropsLaterTurns` it names the later turns `laterTurns` counts when Delete is clicked
- Inside `TurnEditsPaused` neither edit nor delete is offered, and an open editor or confirmation closes
- The editor's draft lives in this component, which the column keys by the turn's key: a deleted turn's draft goes with it

**`registerToolRenderer`** · `src/frontend/features/conversation/tools/renderers.ts:26-28` · function · ×3 files · ×2 uses

```ts
export function registerToolRenderer(toolName: string, render: ToolRenderer): void
```

Render `toolName`'s calls with `render`, in place of an earlier registration of that name.

**`renderToolCall`** · `src/frontend/features/conversation/tools/renderers.ts:31-34` · function · ×3 files · ×2 uses

```ts
export function renderToolCall(call: ToolCall, run: ToolRun | undefined, fallback: () => ReactNode): ReactNode
```

`call` through its tool's renderer, which gets `fallback` (the default row) as `next`; `fallback()` without one.

**`ImageContent`** · `src/frontend/features/conversation/tools/types.ts:5` · interface · ×2 files · ×4 uses

```ts
export interface ImageContent
```

**`TextContent`** · `src/frontend/features/conversation/tools/types.ts:4` · interface · ×2 files · ×5 uses

```ts
export interface TextContent
```

**`TextHighlight`** · `src/frontend/features/conversation/useTextHighlights.ts:11-20` · interface · ×2 files · ×3 uses

```ts
export interface TextHighlight
```

A query painted in a conversation: every hit in the tagged texts, the shown one apart.

**`ToolCallRow`** · `src/frontend/features/conversation/tools/ToolCallRow.tsx:140-271` · constant · ×2 files · ×2 uses

```tsx
export const ToolCallRow
```

One collapsible activity row for a Pi tool call: status, tool, preview, duration; expanded shows input, output and nested calls.

**`TurnAnswer`** · `src/frontend/features/conversation/TurnQuestion.tsx:191-210` · function · ×2 files · ×4 uses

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

**`currentRange`** · `src/frontend/features/conversation/useTextHighlights.ts:56-61` · function · ×2 files · ×2 uses

```ts
export function currentRange(container: Element, highlight: TextHighlight): Range | null
```

The shown hit's range, else null (its text is not rendered the way the store counted it).

**`scrollToRange`** · `src/frontend/features/conversation/useTextHighlights.ts:104-109` · function · ×2 files · ×2 uses

```ts
export function scrollToRange(root: HTMLElement, range: Range): void
```

Scrolls `root` so `range` sits in its middle. Instant: a smooth scroll would race the sentinel that loads an earlier page.

**`useTextHighlights`** · `src/frontend/features/conversation/useTextHighlights.ts:67-101` · function · ×2 files · ×2 uses

```ts
export function useTextHighlights(container: RefObject<HTMLElement | null>, highlight: TextHighlight | null): void
```

Paints every hit of `highlight` in the texts mounted in `container` and the shown one apart, with the CSS Custom
Highlight API (the DOM stays untouched), repainted as the texts change. Cleared with the highlight.

**`ConversationColumnProps`** · `src/frontend/features/conversation/ConversationColumn.tsx:54-84` · interface · ×1 files · ×1 uses

```tsx
export interface ConversationColumnProps<T extends ConversationTurn>
```

**`MediaImage`** · `src/frontend/features/conversation/tools/types.ts:7` · interface · ×1 files · ×0 uses

```ts
export interface MediaImage
```

A tool-result image stored under the sha256 of its bytes.

**`PairedResult`** · `src/frontend/features/conversation/tools/DiffView.tsx:81-87` · function · ×1 files · ×1 uses

```tsx
export function PairedResult({ text, isEmpty, isError }: { text: string; isEmpty: boolean; isError: boolean })
```

Plain tool output text, red when the tool failed.

**`ProcessDetails`** · `src/frontend/features/conversation/tools/ProcessDetails.tsx:30-51` · function · ×1 files · ×2 uses

```tsx
export function ProcessDetails({ messageCount, toolCallCount, forceOpen = false, children }: { messageCount: number; toolCallCount: number; forceOpen?: boolean; children: () => ReactNode }): JSX.Element
```

Folded "Process details · N messages · M tool calls" toggle; `children` renders only while expanded. `forceOpen` holds it open.

**`ProcessSummary`** · `src/frontend/features/conversation/tools/ProcessDetails.tsx:20-27` · function · ×1 files · ×1 uses

```tsx
export function ProcessSummary({ messageCount, toolCallCount }: { messageCount: number; toolCallCount: number }): JSX.Element
```

One quiet line for all the activity of a collapsed turn: the counts alone, the rows are in the open turn.

**`TextFinder`** · `src/frontend/features/conversation/useTextHighlights.ts:6` · type · ×1 files · ×1 uses

```ts
export type TextFinder
```

Where a query matches in one text: its spans in text order, never overlapping.

**`TextMatcher`** · `src/frontend/features/conversation/useTextHighlights.ts:8` · type · ×1 files · ×1 uses

```ts
export type TextMatcher
```

Compiles a query into its finder, null for a query without anything to find. A module-level function: an effect keys on it.

**`ToolImage`** · `src/frontend/features/conversation/tools/types.ts:9` · type · ×1 files · ×1 uses

```ts
export type ToolImage
```

An image block of a tool result: a stored one, or inline base64 when pi-host could not store it.

**`TurnEditsPaused`** · `src/frontend/features/conversation/TurnQuestion.tsx:22` · constant · ×1 files · ×2 uses

```tsx
export const TurnEditsPaused
```

True while a reply streams in the conversation: no turn offers edit or delete then, in the chat as in Pi. A context, not
props: a settled turn's props stay as they were when a send starts or ends, only its actions change.

**`scrollToTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:215-219` · function · ×1 files · ×1 uses

```tsx
export function scrollToTurn(root: HTMLElement, key: string): boolean
```

Scrolls the turn `key` to the top of the view, true when it is mounted.
