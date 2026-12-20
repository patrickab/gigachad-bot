# `src/frontend/features/threads/useThread.ts`

A view's hold on one agent thread: its live summary and transcript (`liveThread.ts`) plus the actions the user takes on…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/liveThread.ts`](liveThread.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](threadLists.ts.md)
- [`src/frontend/features/threads/types.ts`](types.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](../pi/searchFocus.ts.md)
- [`src/frontend/features/pi/useThreadContextBreakdown.ts`](../pi/useThreadContextBreakdown.ts.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](../pi/useThreadFactory.tsx.md)
- [`src/frontend/features/pi/useThreadRoster.tsx`](../pi/useThreadRoster.tsx.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](../pi/useThreadSideQuestion.tsx.md)
- [`src/frontend/features/pi/useThreadSubagents.ts`](../pi/useThreadSubagents.ts.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](../pi/useThreadTurnActions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadSelector`](#interface-useThreadSelector) | function | ×7 | ×18 | Hold `threadId` live while mounted and read what `select` picks of its state; re-renders only when the pick changes… | `src/frontend/features/threads/useThread.ts:54-59` |
| [`useThreadActions`](#interface-useThreadActions) | function | ×3 | ×3 | The actions on `threadId`, stable for the thread. | `src/frontend/features/threads/useThread.ts:62-65` |
| [`ThreadActions`](#interface-ThreadActions) | interface | ×1 | ×1 |  | `src/frontend/features/threads/useThread.ts:15-29` |
| [`useThread`](#interface-useThread) | function | ×1 | ×1 | Hold `threadId` live while mounted. `summary` is null until the first read answers. Re-renders on every change of the… | `src/frontend/features/threads/useThread.ts:70-82` |

<a id="interface-useThreadSelector"></a>

**`useThreadSelector`** · `src/frontend/features/threads/useThread.ts:54-59` · function · ×7 files · ×18 uses

```ts
export function useThreadSelector<T>(threadId: string, select: (state: LiveThreadState) => T): T
```

Hold `threadId` live while mounted and read what `select` picks of its state; re-renders only when the pick changes (`Object.is`).

`select` must answer the same value for an unchanged state: a field of it, or a primitive derived from it, never a new object.

<a id="interface-useThreadActions"></a>

**`useThreadActions`** · `src/frontend/features/threads/useThread.ts:62-65` · function · ×3 files · ×3 uses

```ts
export function useThreadActions(threadId: string): ThreadActions
```

The actions on `threadId`, stable for the thread.

<a id="interface-ThreadActions"></a>

**`ThreadActions`** · `src/frontend/features/threads/useThread.ts:15-29` · interface · ×1 files · ×1 uses

```ts
export interface ThreadActions
```

<a id="interface-useThread"></a>

**`useThread`** · `src/frontend/features/threads/useThread.ts:70-82` · function · ×1 files · ×1 uses

```ts
export function useThread(threadId: string)
```

Hold `threadId` live while mounted. `summary` is null until the first read answers. Re-renders on every change of the thread.
