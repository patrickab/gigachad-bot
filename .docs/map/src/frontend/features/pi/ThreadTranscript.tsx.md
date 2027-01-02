# `src/frontend/features/pi/ThreadTranscript.tsx`

Draws an agent thread's conversation as turn cards: prompts, answers, tool calls and notices, for every harness.

The desktop app's rendering of a thread's items (the phone UI has its own), used for live threads, the session picker's previews and read-only session files. It groups items into turns, folds reasoning and tool work away behind the answer, and shows where context was folded, pruned or injected. The features that draw single item types plug in through registries.

Consumes:
- The harness-neutral transcript: items, the streamed item and the thread's status
- Item identity: thread items are replaced, never mutated; turn identity and the tool rows' memo rely on it
- The registries of item, UI-part and tool-call renderers
- The enclosing tab's id, under which the factory events' Alt+V switch is kept

Provides:
- The whole conversation column with search reveal, and for settled turns editing the prompt and removing the later turns
- Registration, on import, of the renderers it draws with, such as shell, widget, factory, zettelkasten, memory and codemode
- Images a tool call returned stay visible when its details are closed, its turn is collapsed or the call is pruned
- Prompts shown, labelled and searched without the agent notices the app added to them

Invariants:
- Only the newest turn receives the streamed item
- A turn whose prompt, items and live flag are unchanged stays the same object across transcripts
- A finished call's run object is the same for as long as its item object is
- Editing and removing later turns are offered on settled turns only; removal only where the next card belongs to another turn of the harness, which is removed as a whole

State:
- Open folds, attachment preview and previous turn objects per mounted transcript
- Runs of finished calls in a module-level WeakMap keyed by item

Facts:
- What a settled turn shows from outside its own items must come from a context or a subscribed store
- The fold index is recomputed from the whole transcript on each new items array
- A pruned call and the reasoning of its message are hidden until their summary is opened, then shown in a dashed box
- A call without a result gets a new run object on every render of its live turn
- A read call is never folded into the process details
- Neighbouring factory notices share one row
- A merged wave's summary, taken from an injected factory notice, shows without a click also in a collapsed turn's preview, above the answer; a closed context fold still hides it with its turns
- An unregistered harness item shows nothing, except a displayed Pi custom message
- A fold the user closes again stays closed under a search
- Editing a prompt sends its skill block and agent notices again, before the new text

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/PlotDraft.tsx`](../../components/content/PlotDraft.tsx.md)
- [`src/frontend/components/ui/Collapse.tsx`](../../components/ui/Collapse.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/MessageAttachments.tsx`](../conversation/MessageAttachments.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](../conversation/TurnQuestion.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/conversation/tools/CodemodeTool.tsx`](../conversation/tools/CodemodeTool.tsx.md)
- [`src/frontend/features/conversation/tools/MemoryTool.tsx`](../conversation/tools/MemoryTool.tsx.md)
- [`src/frontend/features/conversation/tools/ProcessDetails.tsx`](../conversation/tools/ProcessDetails.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](../conversation/tools/ToolCallRow.tsx.md)
- [`src/frontend/features/conversation/tools/format.ts`](../conversation/tools/format.ts.md)
- [`src/frontend/features/conversation/tools/renderers.ts`](../conversation/tools/renderers.ts.md)
- [`src/frontend/features/pi/BrainstormDiffNotice.tsx`](BrainstormDiffNotice.tsx.md)
- [`src/frontend/features/pi/FactoryNotices.tsx`](FactoryNotices.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](FactoryTool.tsx.md)
- [`src/frontend/features/pi/FoldedContext.tsx`](FoldedContext.tsx.md)
- [`src/frontend/features/pi/InjectedContext.tsx`](InjectedContext.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)
- [`src/frontend/features/pi/ShellOutput.tsx`](ShellOutput.tsx.md)
- [`src/frontend/features/pi/SubagentMessages.tsx`](SubagentMessages.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/VideoPreview.tsx`](VideoPreview.tsx.md)
- [`src/frontend/features/pi/ZettelkastenEdit.tsx`](ZettelkastenEdit.tsx.md)
- [`src/frontend/features/pi/factoryView.tsx`](factoryView.tsx.md)
- [`src/frontend/features/pi/openFile.tsx`](openFile.tsx.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/features/threads/FactoryNoticeRows.tsx`](../threads/FactoryNoticeRows.tsx.md)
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
- [`src/frontend/features/pi/LegacySessionTab.tsx`](LegacySessionTab.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](searchFocus.ts.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](useThreadTurnActions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadTranscript`](#interface-ThreadTranscript) | function | ×4 | ×5 | The last turn is live while the thread runs or streams. | `src/frontend/features/pi/ThreadTranscript.tsx:580-634` |
| [`ThreadTranscriptSearch`](#interface-ThreadTranscriptSearch) | type | ×2 | ×2 | A search in the transcript: the hit to reveal, the scroll root it is painted in and the bar above the turns. | `src/frontend/features/pi/ThreadTranscript.tsx:67` |
| [`ThreadTurnActions`](#interface-ThreadTurnActions) | interface | ×2 | ×4 | Actions of a settled turn; an absent one shows no button. | `src/frontend/features/pi/ThreadTranscript.tsx:59-64` |
| [`UserItem`](#interface-UserItem) | type | ×1 | ×1 |  | `src/frontend/features/pi/ThreadTranscript.tsx:51` |

<a id="interface-ThreadTranscript"></a>

**`ThreadTranscript`** · `src/frontend/features/pi/ThreadTranscript.tsx:580-634` · function · ×4 files · ×5 uses

```tsx
export function ThreadTranscript({ transcript, fileLinks, paddingBottom, onColumnChange, turnActions, search, onLoadEarlier, interactive = false }: {
  transcript: Transcript
  fileLinks: FileLinks
  paddingBottom?: number
  onColumnChange?: (column: HTMLDivElement | null) => void
  turnActions?: ThreadTurnActions
  search?: ThreadTranscriptSearch
  /** Loads the items before the transcript's first one; unset when it is whole. */
  onLoadEarlier?: () => void
  /** Unset for a read-only session file: Alt+V then switches nothing. */
  interactive?: boolean
})
```

The last turn is live while the thread runs or streams.

<a id="interface-ThreadTranscriptSearch"></a>

**`ThreadTranscriptSearch`** · `src/frontend/features/pi/ThreadTranscript.tsx:67` · type · ×2 files · ×2 uses

```tsx
export type ThreadTranscriptSearch
```

A search in the transcript: the hit to reveal, the scroll root it is painted in and the bar above the turns.

<a id="interface-ThreadTurnActions"></a>

**`ThreadTurnActions`** · `src/frontend/features/pi/ThreadTranscript.tsx:59-64` · interface · ×2 files · ×4 uses

```tsx
export interface ThreadTurnActions
```

Actions of a settled turn; an absent one shows no button.

<a id="interface-UserItem"></a>

**`UserItem`** · `src/frontend/features/pi/ThreadTranscript.tsx:51` · type · ×1 files · ×1 uses

```tsx
export type UserItem
```
