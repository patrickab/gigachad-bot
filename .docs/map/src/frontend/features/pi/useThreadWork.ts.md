# `src/frontend/features/pi/useThreadWork.ts`

The factory work of an agent thread, for the Pi tab, the sidebar's factory overview and its analytics (./factory/) and…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/factory/panel/useSessionWaves.ts`](../factory/panel/useSessionWaves.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadFactory.tsx`](../mobile/thread/ThreadFactory.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/ThreadAnalytics.tsx`](factory/ThreadAnalytics.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](factory/ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](findings/FindingsOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadWork`](#interface-useThreadWork) | function | ×4 | ×4 | The factory work recorded under any id of thread `threadId`; empty for a thread that supervises none. | `src/frontend/features/pi/useThreadWork.ts:75-91` |
| [`ThreadWork`](#interface-ThreadWork) | interface | ×2 | ×2 |  | `src/frontend/features/pi/useThreadWork.ts:14-28` |
| [`useThreadSessionIds`](#interface-useThreadSessionIds) | function | ×2 | ×2 | Every id under which thread `threadId`'s work may be recorded, the harness's own first. | `src/frontend/features/pi/useThreadWork.ts:69-72` |

<a id="interface-useThreadWork"></a>

**`useThreadWork`** · `src/frontend/features/pi/useThreadWork.ts:75-91` · function · ×4 files · ×4 uses

```ts
export function useThreadWork(threadId: string): ThreadWork
```

The factory work recorded under any id of thread `threadId`; empty for a thread that supervises none.

<a id="interface-ThreadWork"></a>

**`ThreadWork`** · `src/frontend/features/pi/useThreadWork.ts:14-28` · interface · ×2 files · ×2 uses

```ts
export interface ThreadWork
```

<a id="interface-useThreadSessionIds"></a>

**`useThreadSessionIds`** · `src/frontend/features/pi/useThreadWork.ts:69-72` · function · ×2 files · ×2 uses

```ts
export function useThreadSessionIds(threadId: string): string[]
```

Every id under which thread `threadId`'s work may be recorded, the harness's own first.
