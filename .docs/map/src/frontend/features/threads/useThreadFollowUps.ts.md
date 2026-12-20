# `src/frontend/features/threads/useThreadFollowUps.ts`

Follow-ups held while an agent thread runs (contract pi-tab-threads, "Queued (follow-up) messages"): the browser holds…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/liveThread.ts`](liveThread.ts.md)
- [`src/frontend/features/threads/types.ts`](types.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadFollowUps`](#interface-useThreadFollowUps) | function | ×1 | ×1 | The thread's held follow-ups for `ThreadView`, shared by every view of the thread. | `src/frontend/features/threads/useThreadFollowUps.ts:106-111` |
| [`HeldFollowUps`](#interface-HeldFollowUps) | interface | ×0 | ×0 | The shape `ThreadView` takes as `followUps` (`features/pi` may not be imported from here). | `src/frontend/features/threads/useThreadFollowUps.ts:17-23` |

<a id="interface-useThreadFollowUps"></a>

**`useThreadFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:106-111` · function · ×1 files · ×1 uses

```ts
export function useThreadFollowUps(threadId: string): HeldFollowUps
```

The thread's held follow-ups for `ThreadView`, shared by every view of the thread.

<a id="interface-HeldFollowUps"></a>

**`HeldFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:17-23` · interface · ×0 files · ×0 uses

```ts
export interface HeldFollowUps
```

The shape `ThreadView` takes as `followUps` (`features/pi` may not be imported from here).
