# `src/frontend/features/threads/useThreadWork.ts`

The factory work of an agent thread, merged over every id it may be recorded under.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/factory/panel/useSessionWaves.ts`](../factory/panel/useSessionWaves.ts.md)
- [`src/frontend/features/threads/useThread.ts`](useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadFactory.tsx`](../mobile/thread/ThreadFactory.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/factory/FactoryAnalyticsPage.tsx`](../pi/factory/FactoryAnalyticsPage.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](../pi/factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/FactoryPage.tsx`](../pi/factory/FactoryPage.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](../pi/factory/ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../pi/findings/FindingsOverview.tsx.md)
- [`src/frontend/features/threads/ThreadAgents.tsx`](ThreadAgents.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadWork`](#interface-useThreadWork) | function | ×6 | ×6 |  | `src/frontend/features/threads/useThreadWork.ts:80-108` |
| [`ThreadWork`](#interface-ThreadWork) | interface | ×2 | ×2 |  | `src/frontend/features/threads/useThreadWork.ts:10-28` |
| [`useThreadSessionIds`](#interface-useThreadSessionIds) | function | ×2 | ×2 | The harness's own id first. | `src/frontend/features/threads/useThreadWork.ts:75-78` |

<a id="interface-useThreadWork"></a>

**`useThreadWork`** · `src/frontend/features/threads/useThreadWork.ts:80-108` · function · ×6 files · ×6 uses

```ts
export function useThreadWork(threadId: string): ThreadWork
```

<a id="interface-ThreadWork"></a>

**`ThreadWork`** · `src/frontend/features/threads/useThreadWork.ts:10-28` · interface · ×2 files · ×2 uses

```ts
export interface ThreadWork
```

<a id="interface-useThreadSessionIds"></a>

**`useThreadSessionIds`** · `src/frontend/features/threads/useThreadWork.ts:75-78` · function · ×2 files · ×2 uses

```ts
export function useThreadSessionIds(threadId: string): string[]
```

The harness's own id first.
