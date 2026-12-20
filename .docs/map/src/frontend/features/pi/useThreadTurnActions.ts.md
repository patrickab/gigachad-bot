# `src/frontend/features/pi/useThreadTurnActions.ts`

The Pi tab's turn actions on a thread (contracts thread-tab-parts, pi-tab-threads, thread-features-seams): fork, edit,…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadTurnActions`](#interface-useThreadTurnActions) | function | ×1 | ×1 | Fork, edit and delete for `threadId`'s settled turns; `openThread` opens a thread in the current tab's place. | `src/frontend/features/pi/useThreadTurnActions.ts:70-74` |

<a id="interface-useThreadTurnActions"></a>

**`useThreadTurnActions`** · `src/frontend/features/pi/useThreadTurnActions.ts:70-74` · function · ×1 files · ×1 uses

```ts
export function useThreadTurnActions(threadId: string, openThread: (threadId: string) => void): ThreadTurnActions
```

Fork, edit and delete for `threadId`'s settled turns; `openThread` opens a thread in the current tab's place.
