# `src/frontend/features/pi/useThreadRoster.tsx`

The Pi tab's subagent roster on a thread (contracts thread-tab-parts, pi-tab-threads): rows of `useThreadSubagents.ts`,…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/SubagentRoster.tsx`](SubagentRoster.tsx.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/features/pi/useThreadSubagents.ts`](useThreadSubagents.ts.md)
- [`src/frontend/features/threads/liveThread.ts`](../threads/liveThread.ts.md)
- [`src/frontend/features/threads/transcript.ts`](../threads/transcript.ts.md)
- [`src/frontend/features/threads/types.ts`](../threads/types.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadRoster`](#interface-useThreadRoster) | function | ×1 | ×1 | Hold `threadId` live and answer its subagent roster, undefined while it shows no subagent. | `src/frontend/features/pi/useThreadRoster.tsx:64-80` |

<a id="interface-useThreadRoster"></a>

**`useThreadRoster`** · `src/frontend/features/pi/useThreadRoster.tsx:64-80` · function · ×1 files · ×1 uses

```tsx
export function useThreadRoster(threadId: string): ReactNode | undefined
```

Hold `threadId` live and answer its subagent roster, undefined while it shows no subagent.
