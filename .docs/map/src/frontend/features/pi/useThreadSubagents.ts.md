# `src/frontend/features/pi/useThreadSubagents.ts`

Gives the current list of subagents of one live agent thread.

Consumes:
- The live transcript's items and whether a turn is in progress

Provides:
- The subagent rows, recomputed when an item changes or a turn starts or ends; the thread is held live while a component uses them

Facts:
- Streamed text does not re-render the component that uses it, as long as the transcript keeps its items array
- Factory agents are not in this list: they are no part of the thread's data

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/useThreadRoster.tsx`](useThreadRoster.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadSubagents`](#interface-useThreadSubagents) | function | ×2 | ×2 | Hold `threadId` live while mounted and answer its current subagent rows. | `src/frontend/features/pi/useThreadSubagents.ts:14-18` |

<a id="interface-useThreadSubagents"></a>

**`useThreadSubagents`** · `src/frontend/features/pi/useThreadSubagents.ts:14-18` · function · ×2 files · ×2 uses

```ts
export function useThreadSubagents(threadId: string): SubagentRow[]
```

Hold `threadId` live while mounted and answer its current subagent rows.
