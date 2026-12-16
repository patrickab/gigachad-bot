# `src/frontend/features/pi/PiTranscript.tsx`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Collapse.tsx`](../../components/ui/Collapse.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/messages/MessageAttachments.tsx`](../chat/messages/MessageAttachments.tsx.md)
- [`src/frontend/features/chat/preview/AttachmentPreview.tsx`](../chat/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](../conversation/TurnQuestion.tsx.md)
- [`src/frontend/features/conversation/tools/ProcessDetails.tsx`](../conversation/tools/ProcessDetails.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](../conversation/tools/ToolCallRow.tsx.md)
- [`src/frontend/features/conversation/useTextHighlights.ts`](../conversation/useTextHighlights.ts.md)
- [`src/frontend/features/pi/BrainstormDiffNotice.tsx`](BrainstormDiffNotice.tsx.md)
- [`src/frontend/features/pi/FactoryNotices.tsx`](FactoryNotices.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](FactoryTool.tsx.md)
- [`src/frontend/features/pi/FoldedContext.tsx`](FoldedContext.tsx.md)
- [`src/frontend/features/pi/HeldMessages.tsx`](HeldMessages.tsx.md)
- [`src/frontend/features/pi/MemoryTool.tsx`](MemoryTool.tsx.md)
- [`src/frontend/features/pi/PiSearchBar.tsx`](PiSearchBar.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)
- [`src/frontend/features/pi/ShellNotices.tsx`](ShellNotices.tsx.md)
- [`src/frontend/features/pi/SubagentMessages.tsx`](SubagentMessages.tsx.md)
- [`src/frontend/features/pi/VideoPreview.tsx`](VideoPreview.tsx.md)
- [`src/frontend/features/pi/factoryCard.ts`](factoryCard.ts.md)
- [`src/frontend/features/pi/factoryView.tsx`](factoryView.tsx.md)
- [`src/frontend/features/pi/outbox.ts`](outbox.ts.md)
- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)
- [`src/frontend/features/pi/searchFocus.ts`](searchFocus.ts.md)
- [`src/frontend/features/pi/toolImages.ts`](toolImages.ts.md)
- [`src/frontend/features/pi/transcript.ts`](transcript.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/features/pi/useSearchHighlights.ts`](useSearchHighlights.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/fileLinks.ts`](../../lib/fileLinks.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)
- [`src/frontend/packages/chat-ui/src/turn.css`](../../packages/chat-ui/src/turn.css.md)

## Imported by

- [`src/frontend/features/factory/TaskSession.tsx`](../factory/TaskSession.tsx.md)
- [`src/frontend/features/pi/HeldSession.tsx`](HeldSession.tsx.md)
- [`src/frontend/features/pi/PiSessionPreview.tsx`](PiSessionPreview.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiTranscript`](#interface-PiTranscript) | function | ×4 | ×5 | Every turn as the regular chat's Q&A card in the shared `ConversationColumn` (paging, following the end, open state,… | `src/frontend/features/pi/PiTranscript.tsx:549-770` |

<a id="interface-PiTranscript"></a>

**`PiTranscript`** · `src/frontend/features/pi/PiTranscript.tsx:549-770` · function · ×4 files · ×5 uses

```tsx
export function PiTranscript({ transcript, held = [], onRetryHeld, onDeleteHeld, fileLinks, search = null, onBranch, onDeleteTurn, onEditTurn, paddingBottom, onColumnChange, readOnly, revealNoticeRef, charsPerToken }: {
  transcript: Transcript
  /** Sent but unconfirmed messages, shown below the turns. */
  held?: readonly HeldMessage[]
  onRetryHeld?: (id: string) => void
  onDeleteHeld?: (id: string) => void
  fileLinks: FileLinks
  /** The session search hit to show: its turn is mounted and opened, the view scrolls to it and every hit is painted (CSS Custom Highlight API). */
  search?: PiSearchFocus | null
  onBranch?: (entryId: string) => void
  onDeleteTurn?: (entryId: string) => void
  onEditTurn?: (entryId: string, text: string, images: ImageContent[]) => void
  paddingBottom?: number
  onColumnChange?: (column: HTMLDivElement | null) => void
  readOnly?: boolean
  /** Receives the jump to a factory notice's card (by its key), for the tab's waves strip: it reveals the notice's turn, mounted or not. */
  revealNoticeRef?: Ref<NoticeJump | null>
  /** The session model's characters per token, for the token counts of pruned context. */
  charsPerToken?: number
})
```

Every turn as the regular chat's Q&A card in the shared `ConversationColumn` (paging, following the end, open state, width,
wide mode): the question and the answer with the shared turn actions (`TurnQuestion`, `TurnAnswer`), activity folded into
"Process details". File links open through `fileLinks`.

- A turn's key is its prompt's entry id, a pending prompt's its position until its entry arrives
- A search hit (`search`) reveals its turn, scrolls to the hit, centred, and holds the view there; Enter and Shift+Enter
  (outside text fields) step through the session's hits, Escape clears
- `onBranch` adds "Branch session from this point" to settled turns, with the entry id of the turn's last persisted message
- `onDeleteTurn` and `onEditTurn` add delete and edit to the question of each turn with a persisted prompt, compactions
  aside, and to none while a run is live (`TurnEditsPaused`). Both get the prompt's entry id; the transcript follows the host's resync
- A settled turn's props hold through streamed deltas, sends, deletes and tool runs of other turns (`useTurnViews`)
- `onColumnChange` gets the turn column, for the top bar's model name to make way for it like a chat's
- `readOnly` (a session preview): keys never reach its column
