# `src/frontend/features/conversation/TurnQuestion.tsx`

A conversation turn's question card and answer region with the shared copy, edit, delete and branch actions.

Shared by the chat and the Pi thread transcript. Actions show on settled turns only; edit and delete confirm in a dialog, an edit names how many later turns it removes when the caller supplies a count, and a delete names them only when the caller says its delete drops them.

Consumes:
- @gigachad/chat-ui turn primitives (CopyAction, ForkAction, TurnAction, TurnRegion)
- Dialog and useEscapeLayer for the confirm dialogs

Provides:
- TurnQuestion: copy, edit (onEdit), delete (onDelete), laterTurns getter for the confirmations, deleteDropsLaterTurns opt-in for the delete's count
- TurnAnswer: copy and branch (onBranch) with a tail marker that places the actions
- TurnEditsPaused context: while true no turn offers edit or delete

Invariants:
- No actions while a turn is live
- Inside TurnEditsPaused neither edit nor delete shows and an open editor or confirmation closes
- laterTurns is read when the edit is submitted or Delete is clicked, never at render
- Without deleteDropsLaterTurns the delete dialog never names later turns: a chat delete removes only its own question-and-answer pair

Facts:
- ThreadTranscript passes onEdit, onDelete, laterTurns and deleteDropsLaterTurns and does not provide TurnEditsPaused; ChatContainer provides it and passes laterTurns without deleteDropsLaterTurns

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/components/ui/Dialog.tsx`](../../components/ui/Dialog.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](../chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/messages/ChatMessage.tsx`](../chat/messages/ChatMessage.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TurnQuestion`](#interface-TurnQuestion) | function | ×3 | ×6 | A turn's question, the same in the chat and in Pi: its content, and its actions while the turn is settled. | `src/frontend/features/conversation/TurnQuestion.tsx:97-185` |
| [`TurnAnswer`](#interface-TurnAnswer) | function | ×2 | ×4 | A turn's answer region with its actions while the turn is settled: copy (when there is `text`) and branch with… | `src/frontend/features/conversation/TurnQuestion.tsx:191-210` |
| [`TurnEditsPaused`](#interface-TurnEditsPaused) | constant | ×1 | ×2 | True while a reply streams in the conversation: no turn offers edit or delete then, in the chat as in Pi. A context,… | `src/frontend/features/conversation/TurnQuestion.tsx:22` |

<a id="interface-TurnQuestion"></a>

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

<a id="interface-TurnAnswer"></a>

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

<a id="interface-TurnEditsPaused"></a>

**`TurnEditsPaused`** · `src/frontend/features/conversation/TurnQuestion.tsx:22` · constant · ×1 files · ×2 uses

```tsx
export const TurnEditsPaused
```

True while a reply streams in the conversation: no turn offers edit or delete then, in the chat as in Pi. A context, not
props: a settled turn's props stay as they were when a send starts or ends, only its actions change.
