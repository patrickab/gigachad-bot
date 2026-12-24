# `src/frontend/features/conversation/TurnQuestion.tsx`

The question and answer parts of a conversation turn, with their edit, copy and branch actions.

Shared by the chat and the agent thread view so both offer the same actions on a settled turn. Editing a question swaps it for a text area; when later turns would be removed by the edit, it asks for confirmation first and names how many.

Consumes:
- The turn regions and action buttons of the chat-ui package
- The caller's edit and branch callbacks: without one, that action is not shown

Provides:
- A context flag that withholds editing in all turns below it; the chat sets it while a reply streams, the agent thread view does not
- An edit callback that runs only with a changed, non-empty text

Invariants:
- A live turn offers no actions
- When editing is paused, an open editor or confirmation closes and its draft is dropped
- The count of later turns is passed as a getter and read on submit: as a value it would change a settled turn's props with every send

State:
- The edit draft and the pending confirmation live in the component and go when its turn is removed

Facts:
- The confirmation renders in a portal on the document body, because a turn card's backdrop filter would trap a fixed overlay inside the card
- The editor gives up its Escape handling while the confirmation is open, so Escape closes only the confirmation
- Pausing is a context instead of a prop so that settled turns keep their props when a send starts or ends

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/components/ui/Dialog.tsx`](../../components/ui/Dialog.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](../chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/messages/ChatMessage.tsx`](../chat/messages/ChatMessage.tsx.md)
- [`src/frontend/features/conversation/TurnRail.tsx`](TurnRail.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TurnQuestion`](#interface-TurnQuestion) | function | ×3 | ×6 | A turn's question, the same in the chat and in Pi: its content, and its actions while the turn is settled. | `src/frontend/features/conversation/TurnQuestion.tsx:93-148` |
| [`TurnAnswer`](#interface-TurnAnswer) | function | ×2 | ×4 | A turn's answer region with its actions while the turn is settled: copy (when there is `text`) and branch with… | `src/frontend/features/conversation/TurnQuestion.tsx:154-173` |
| [`TurnEditsPaused`](#interface-TurnEditsPaused) | constant | ×2 | ×4 | True while a reply streams in the conversation: no turn offers its edit then, in the chat as in Pi. A context, not… | `src/frontend/features/conversation/TurnQuestion.tsx:20` |

<a id="interface-TurnQuestion"></a>

**`TurnQuestion`** · `src/frontend/features/conversation/TurnQuestion.tsx:93-148` · function · ×3 files · ×6 uses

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

<a id="interface-TurnAnswer"></a>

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

<a id="interface-TurnEditsPaused"></a>

**`TurnEditsPaused`** · `src/frontend/features/conversation/TurnQuestion.tsx:20` · constant · ×2 files · ×4 uses

```tsx
export const TurnEditsPaused
```

True while a reply streams in the conversation: no turn offers its edit then, in the chat as in Pi. A context, not
props: a settled turn's props stay as they were when a send starts or ends, only its actions change.
