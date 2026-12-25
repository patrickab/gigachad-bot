# `src/frontend/features/pi/useThreadWork.ts`

The factory work of an agent thread, for the Pi tab's factory part (./useThreadFactory) and the phone's thread screen.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/useSessionWaves.ts`](useSessionWaves.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadFactory.tsx`](../mobile/thread/ThreadFactory.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](useThreadFactory.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadWork`](#interface-useThreadWork) | function | ×2 | ×2 | The factory work recorded under any id of thread `threadId`; empty for a thread that supervises none. | `src/frontend/features/pi/useThreadWork.ts:57-79` |
| [`ThreadWork`](#interface-ThreadWork) | interface | ×1 | ×1 |  | `src/frontend/features/pi/useThreadWork.ts:14-28` |

<a id="interface-useThreadWork"></a>

**`useThreadWork`** · `src/frontend/features/pi/useThreadWork.ts:57-79` · function · ×2 files · ×2 uses

```ts
export function useThreadWork(threadId: string): ThreadWork
```

The factory work recorded under any id of thread `threadId`; empty for a thread that supervises none.

<a id="interface-ThreadWork"></a>

**`ThreadWork`** · `src/frontend/features/pi/useThreadWork.ts:14-28` · interface · ×1 files · ×1 uses

```ts
export interface ThreadWork
```
