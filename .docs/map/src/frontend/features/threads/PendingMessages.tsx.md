# `src/frontend/features/threads/PendingMessages.tsx`

The list of messages an agent has not read yet, shown above the message box, each to edit, remove or send now.

A user can write to an agent while it still works. A steer is read after the agent's current step, a follow-up once the turn ends; this list shows both groups, on the desktop and on the phone. Editing takes a message off the queue and hands its content to the message box, so it cannot go out while it is being changed.

Consumes:
- The pending messages in the thread's live state
- The thread actions that take a message back or steer it; they answer null or false when the agent already has it
- `held`: texts the browser still keeps because the engine could not take them

Provides:
- A taken-back message, handed to the composer through `onEdit`
- A notice when the agent was faster than the user's change, or when the change failed

Invariants:
- `onEdit` runs only with content that was really taken off the queue

State:
- The message being changed and the last refusal, in component state

Facts:
- Held texts have no buttons: they are shown only
- While one change runs, the buttons of all rows are disabled
- The refusal line removes itself after 6 s, because the rows it concerned are often gone and nothing else would clear it
- Only follow-ups offer sending now; a steer already goes into the running turn

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/skillText.ts`](skillText.ts.md)
- [`src/frontend/features/threads/useThread.ts`](useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PendingMessages`](#interface-PendingMessages) | function | ×2 | ×2 |  | `src/frontend/features/threads/PendingMessages.tsx:29-93` |

<a id="interface-PendingMessages"></a>

**`PendingMessages`** · `src/frontend/features/threads/PendingMessages.tsx:29-93` · function · ×2 files · ×2 uses

```tsx
export function PendingMessages({ threadId, held = [], onEdit, touch = false }: PendingMessagesProps)
```
