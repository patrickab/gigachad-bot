# `src/frontend/features/pi/useThreadTurnActions.ts`

The Pi tab's turn actions on a thread (contracts thread-tab-parts, pi-tab-threads "Edit turn"): fork and edit.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/threads/liveThread.ts`](../threads/liveThread.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](../threads/threadLists.ts.md)
- [`src/frontend/features/threads/types.ts`](../threads/types.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadTurnActions`](#interface-useThreadTurnActions) | function | ×1 | ×1 | Fork and edit for `threadId`'s settled turns; `openThread` opens a thread in the current tab's place. | `src/frontend/features/pi/useThreadTurnActions.ts:77-80` |
| [`checkpointBefore`](#interface-checkpointBefore) | function | ×0 | ×0 | The checkpoint of the last item before `prompt`: rewinding to it drops `prompt`'s turn and every later one. | `src/frontend/features/pi/useThreadTurnActions.ts:43-47` |

<a id="interface-useThreadTurnActions"></a>

**`useThreadTurnActions`** · `src/frontend/features/pi/useThreadTurnActions.ts:77-80` · function · ×1 files · ×1 uses

```ts
export function useThreadTurnActions(threadId: string, openThread: (threadId: string) => void): ThreadTurnActions
```

Fork and edit for `threadId`'s settled turns; `openThread` opens a thread in the current tab's place.

<a id="interface-checkpointBefore"></a>

**`checkpointBefore`** · `src/frontend/features/pi/useThreadTurnActions.ts:43-47` · function · ×0 files · ×0 uses

```ts
export function checkpointBefore(items: ThreadItem[], prompt: UserItem): CheckpointId | null
```

The checkpoint of the last item before `prompt`: rewinding to it drops `prompt`'s turn and every later one.
