# `src/frontend/features/conversation/TurnQuestion.tsx`

The question and answer parts of a conversation turn, with their edit, copy and branch actions.

Shared by the chat and the agent thread view so both offer the same actions on a settled turn. Editing a question swaps it for a text area; when later turns would be removed by the edit, it asks for confirmation first and names how many.

Consumes:
- The turn regions and action buttons of the chat-ui package
- The caller's edit, branch and go-back callbacks: without one, that action is not shown
- The column's hold that keeps the turn's card open while its question is edited

Provides:
- A context flag that withholds editing and going back in all turns below it; the chat sets it while a reply streams or attachments are prepared, the turn rail's preview always
- An edit callback that runs only with a changed, non-empty text

Invariants:
- A live turn offers no actions
- When editing is paused, an open editor or confirmation closes and its draft is dropped
- The count of later turns is passed as a getter and read on submit: as a value it would change a settled turn's props with every send
- An edit confirmation counts the later turns again and asks anew when there are more than it named, e.g. added by another device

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
- [`src/frontend/features/conversation/ConversationColumn.tsx`](ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/TurnRail.tsx`](TurnRail.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TurnAnswer`](#interface-TurnAnswer) | function | ×2 | ×4 | A turn's answer with copy and, when given, branch and go-back actions; a `live` turn has none. | `src/frontend/features/conversation/TurnQuestion.tsx:135-158` |
| [`TurnEditsPaused`](#interface-TurnEditsPaused) | constant | ×2 | ×4 | True while no turn may offer its edit, e.g. as a reply streams. A context: a settled turn's props stay as they are when… | `src/frontend/features/conversation/TurnQuestion.tsx:12` |
| [`TurnQuestion`](#interface-TurnQuestion) | function | ×2 | ×4 | A turn's question with its edit action, offered with `onEdit` while the turn is not `live`. An edit that removes later… | `src/frontend/features/conversation/TurnQuestion.tsx:48-105` |
| [`HoldTurnOpen`](#interface-HoldTurnOpen) | constant | ×1 | ×2 | Keeps the card of the turn around it open until the returned release, so that a new turn does not collapse a question… | `src/frontend/features/conversation/TurnQuestion.tsx:15` |

<a id="interface-TurnAnswer"></a>

**`TurnAnswer`** · `src/frontend/features/conversation/TurnQuestion.tsx:135-158` · function · ×2 files · ×4 uses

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

<a id="interface-TurnEditsPaused"></a>

**`TurnEditsPaused`** · `src/frontend/features/conversation/TurnQuestion.tsx:12` · constant · ×2 files · ×4 uses

```tsx
export const TurnEditsPaused
```

True while no turn may offer its edit, e.g. as a reply streams. A context: a settled turn's props stay as they are
when a send starts or ends

<a id="interface-TurnQuestion"></a>

**`TurnQuestion`** · `src/frontend/features/conversation/TurnQuestion.tsx:48-105` · function · ×2 files · ×4 uses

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

<a id="interface-HoldTurnOpen"></a>

**`HoldTurnOpen`** · `src/frontend/features/conversation/TurnQuestion.tsx:15` · constant · ×1 files · ×2 uses

```tsx
export const HoldTurnOpen
```

Keeps the card of the turn around it open until the returned release, so that a new turn does not collapse a question being edited.
