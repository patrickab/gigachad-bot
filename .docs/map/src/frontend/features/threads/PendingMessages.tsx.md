# `src/frontend/features/threads/PendingMessages.tsx`

The messages an agent has not read yet, above a composer: the steers it takes next as one block, then the follow-ups in…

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
