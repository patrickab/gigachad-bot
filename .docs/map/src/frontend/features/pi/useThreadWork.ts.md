# `src/frontend/features/pi/useThreadWork.ts`

Merges an agent thread's factory work over every id it may be recorded under.

Consumes:
- The thread's live summary (harness session id, import source) and the factory work recorded per session id

Provides:
- The thread's waves, brainstorm, active agents and cost, with the origin id to act as
- The list of the thread's session ids, the harness's own first

Facts:
- The origin is the harness's session id, else the thread id
- The thread id is read too, for a brainstorm opened before the harness started, and an imported thread's Pi session id from its file name, for old waves
- `isRead` holds only when every id was read without error; only then is a missing brainstorm known to be missing
- Refresh reads only the origin's work again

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
- [`src/frontend/features/pi/factory/FactoryCompanion.tsx`](factory/FactoryCompanion.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/ThreadAnalytics.tsx`](factory/ThreadAnalytics.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](factory/ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](findings/FindingsOverview.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](session-page/SessionLog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadWork`](#interface-useThreadWork) | function | ×6 | ×6 |  | `src/frontend/features/pi/useThreadWork.ts:74-97` |
| [`useThreadSessionIds`](#interface-useThreadSessionIds) | function | ×2 | ×2 | The harness's own id first. | `src/frontend/features/pi/useThreadWork.ts:69-72` |
| [`ThreadWork`](#interface-ThreadWork) | interface | ×1 | ×1 |  | `src/frontend/features/pi/useThreadWork.ts:10-26` |

<a id="interface-useThreadWork"></a>

**`useThreadWork`** · `src/frontend/features/pi/useThreadWork.ts:74-97` · function · ×6 files · ×6 uses

```ts
export function useThreadWork(threadId: string): ThreadWork
```

<a id="interface-useThreadSessionIds"></a>

**`useThreadSessionIds`** · `src/frontend/features/pi/useThreadWork.ts:69-72` · function · ×2 files · ×2 uses

```ts
export function useThreadSessionIds(threadId: string): string[]
```

The harness's own id first.

<a id="interface-ThreadWork"></a>

**`ThreadWork`** · `src/frontend/features/pi/useThreadWork.ts:10-26` · interface · ×1 files · ×1 uses

```ts
export interface ThreadWork
```
