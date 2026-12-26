# `src/frontend/features/pi/ThreadTranscript.tsx`

Draws an agent thread's conversation as turn cards: prompts, answers, tool calls and notices, for every harness.

The desktop app's rendering of a thread's items (the phone UI has its own), used for live threads, the session picker's previews and read-only session files such as the factory's; a harness is the agent program that runs a thread. It groups items into turns, folds reasoning and tool work away behind the answer, and shows where context was folded, pruned or injected. The features that draw single item types plug in through registries.

Consumes:
- The harness-neutral transcript: items, the item being streamed and the thread's status
- Item identity: an item object that did not change must stay the same object, or its settled turn renders again; a changed item must be a new object, or its finished tool row keeps the old result
- The registries of item, UI-part and tool-call renderers
- The active tab, for the factory events' Alt+V switch

Provides:
- The whole conversation column with search reveal, fork and edit of settled turns
- Registration of the Pi item, shell, widget, memory, factory and codemode renderers by importing this module

Invariants:
- Only the newest turn receives the streamed item
- A turn whose prompt, items and live flag are unchanged stays the same object across transcripts, whether or not the items array is a new one
- A settled turn's body is skipped only while its turn object and every other prop keep their identity
- A finished call's run object is the same for as long as its item object is, so the tool row's memo, which compares runs by identity, can skip it
- Fork and edit are offered on settled turns only; fork also needs a checkpoint on one of the turn's items
- Jumps use negative sequence numbers, so they never collide with a search hit's, which count up from 1

State:
- Open folds, the pruned-context store, the current jump, the attachment preview and the previous turn objects are kept per mounted transcript, in memory only
- The runs of finished calls are kept in a module-level WeakMap keyed by item, shared by all transcripts

Facts:
- What a settled turn shows from outside its own items must come from a context or a subscribed store: an event elsewhere does not render it
- The fold index, the pruned index and the notice keys are recomputed from the whole transcript on each new items array
- A call without a result gets a new run object on every render of its live turn, so its row renders again on each streamed update
- Thread items carry no message id: which reasoning belongs to a pruned call is inferred from the order of the items
- A tool result's patch and card reach the tool renderers as `details.diff` and `details.card` of the run's result
- A read call is never folded into the process details
- An unregistered harness item shows nothing, except a Pi custom message not marked as hidden, which shows its text
- A fold the user closes again stays closed under a search: its reveal opens folds only when it moves to another turn; a jump to a pruned call or a factory notice opens the folds over its turn each time
- Answer and prompt text sit in a wrapper element that the chat-ui turn styles match on to place the turn's actions
- Editing a prompt that loaded a skill sends the skill block again before the new text

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Collapse.tsx`](../../components/ui/Collapse.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/MessageAttachments.tsx`](../conversation/MessageAttachments.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](../conversation/TurnQuestion.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/conversation/tools/CodemodeTool.tsx`](../conversation/tools/CodemodeTool.tsx.md)
- [`src/frontend/features/conversation/tools/ProcessDetails.tsx`](../conversation/tools/ProcessDetails.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](../conversation/tools/ToolCallRow.tsx.md)
- [`src/frontend/features/conversation/tools/renderers.ts`](../conversation/tools/renderers.ts.md)
- [`src/frontend/features/pi/BrainstormDiffNotice.tsx`](BrainstormDiffNotice.tsx.md)
- [`src/frontend/features/pi/FactoryNoticeRows.tsx`](FactoryNoticeRows.tsx.md)
- [`src/frontend/features/pi/FactoryNotices.tsx`](FactoryNotices.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](FactoryTool.tsx.md)
- [`src/frontend/features/pi/FoldedContext.tsx`](FoldedContext.tsx.md)
- [`src/frontend/features/pi/InjectedContext.tsx`](InjectedContext.tsx.md)
- [`src/frontend/features/pi/MemoryTool.tsx`](MemoryTool.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)
- [`src/frontend/features/pi/ShellNotices.tsx`](ShellNotices.tsx.md)
- [`src/frontend/features/pi/ShellOutput.tsx`](ShellOutput.tsx.md)
- [`src/frontend/features/pi/SubagentMessages.tsx`](SubagentMessages.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/VideoPreview.tsx`](VideoPreview.tsx.md)
- [`src/frontend/features/pi/factoryCard.ts`](factoryCard.ts.md)
- [`src/frontend/features/pi/factoryView.tsx`](factoryView.tsx.md)
- [`src/frontend/features/pi/openFile.tsx`](openFile.tsx.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/features/threads/renderers.ts`](../threads/renderers.ts.md)
- [`src/frontend/features/threads/skillText.ts`](../threads/skillText.ts.md)
- [`src/frontend/hooks/useSmoothText.ts`](../../hooks/useSmoothText.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factoryNotices.ts`](../../lib/domain/factoryNotices.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/fileLinks.ts`](../../lib/fileLinks.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)
- [`src/frontend/packages/chat-ui/src/turn.css`](../../packages/chat-ui/src/turn.css.md)

## Imported by

- [`src/frontend/features/factory/TaskSession.tsx`](../factory/TaskSession.tsx.md)
- [`src/frontend/features/factory/useTaskSession.ts`](../factory/useTaskSession.ts.md)
- [`src/frontend/features/pi/LegacySessionTab.tsx`](LegacySessionTab.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](searchFocus.ts.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](useThreadTurnActions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadTranscript`](#interface-ThreadTranscript) | function | ×4 | ×5 | A transcript as turn cards; the last turn is live while the thread runs or streams. | `src/frontend/features/pi/ThreadTranscript.tsx:613-666` |
| [`ThreadTranscriptSearch`](#interface-ThreadTranscriptSearch) | type | ×2 | ×2 | Where a search points the column: the hit's turn to reveal, the scroll root its highlights paint in and its bar above… | `src/frontend/features/pi/ThreadTranscript.tsx:93` |
| [`ThreadTurnActions`](#interface-ThreadTurnActions) | interface | ×2 | ×4 | What a settled turn offers besides reading it; an absent action shows no button. | `src/frontend/features/pi/ThreadTranscript.tsx:85-90` |
| [`Transcript`](../../lib/client/state/threadTypes.ts.md#interface-Transcript) | re-export | ×2 | ×4 | from src/frontend/lib/client/state/threadTypes.ts | `src/frontend/features/pi/ThreadTranscript.tsx:75` |
| [`UserItem`](#interface-UserItem) | type | ×1 | ×1 |  | `src/frontend/features/pi/ThreadTranscript.tsx:77` |

<a id="interface-ThreadTranscript"></a>

**`ThreadTranscript`** · `src/frontend/features/pi/ThreadTranscript.tsx:613-666` · function · ×4 files · ×5 uses

```tsx
export function ThreadTranscript({ transcript, fileLinks, paddingBottom, onColumnChange, turnActions, search, onLoadEarlier, interactive = false }: {
  transcript: Transcript
  fileLinks: FileLinks
  paddingBottom?: number
  /** Receives the turn column, e.g. for passage comments on the answers in it. */
  onColumnChange?: (column: HTMLDivElement | null) => void
  turnActions?: ThreadTurnActions
  search?: ThreadTranscriptSearch
  /** Loads the items before the transcript's first one; unset when it is whole. */
  onLoadEarlier?: () => void
  /** A live thread's view (not a read-only session file): only then does Alt+V switch the tab's factory events. */
  interactive?: boolean
})
```

A transcript as turn cards; the last turn is live while the thread runs or streams.

<a id="interface-ThreadTranscriptSearch"></a>

**`ThreadTranscriptSearch`** · `src/frontend/features/pi/ThreadTranscript.tsx:93` · type · ×2 files · ×2 uses

```tsx
export type ThreadTranscriptSearch
```

Where a search points the column: the hit's turn to reveal, the scroll root its highlights paint in and its bar above the turns.

<a id="interface-ThreadTurnActions"></a>

**`ThreadTurnActions`** · `src/frontend/features/pi/ThreadTranscript.tsx:85-90` · interface · ×2 files · ×4 uses

```tsx
export interface ThreadTurnActions
```

What a settled turn offers besides reading it; an absent action shows no button.

<a id="interface-Transcript"></a>

**`Transcript`** · `src/frontend/features/pi/ThreadTranscript.tsx:75` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/client/state/threadTypes.ts`](../../lib/client/state/threadTypes.ts.md#interface-Transcript)

<a id="interface-UserItem"></a>

**`UserItem`** · `src/frontend/features/pi/ThreadTranscript.tsx:77` · type · ×1 files · ×1 uses

```tsx
export type UserItem
```
