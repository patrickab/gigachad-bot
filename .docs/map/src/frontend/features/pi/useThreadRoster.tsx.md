# `src/frontend/features/pi/useThreadRoster.tsx`

Shows the subagents an agent thread started and fetches the details of the one the user inspects.

The roster lists a thread's child agents. Depending on how a child was started, its details come from the child's own thread or from a command sent to the subagent extension, whose reply is looked for among the items of the parent thread; the Pi engine makes no item of such a reply.

Consumes:
- The thread's live transcript for the rows and for inspect replies
- The thread command `/subagents-inspect-rpc` of the subagent extension
- A child thread's items, for children the harness started

Provides:
- The roster, undefined while there is no subagent to show
- Inspect answers that carry an error text instead of failing

Invariants:
- The thread must be held live while a background child is inspected: the reply comes only through its transcript, matched by request id

Facts:
- An inspect command without an answer gives up after 15 seconds
- Foreground children cannot be inspected: they have neither an inspect target nor a thread of their own

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/SubagentRoster.tsx`](SubagentRoster.tsx.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/features/pi/useThreadSubagents.ts`](useThreadSubagents.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadRoster`](#interface-useThreadRoster) | function | ×1 | ×1 | Hold `threadId` live and answer its subagent roster, undefined while it shows no subagent. | `src/frontend/features/pi/useThreadRoster.tsx:60-76` |

<a id="interface-useThreadRoster"></a>

**`useThreadRoster`** · `src/frontend/features/pi/useThreadRoster.tsx:60-76` · function · ×1 files · ×1 uses

```tsx
export function useThreadRoster(threadId: string): ReactNode | undefined
```

Hold `threadId` live and answer its subagent roster, undefined while it shows no subagent.
