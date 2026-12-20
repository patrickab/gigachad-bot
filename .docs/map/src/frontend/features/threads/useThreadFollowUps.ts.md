# `src/frontend/features/threads/useThreadFollowUps.ts`

Follow-ups held while an agent thread runs (contract pi-tab-threads, "Queued (follow-up) messages"): the browser holds…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadFollowUps`](#interface-useThreadFollowUps) | function | ×2 | ×2 | The thread's held follow-ups for `ThreadView`, shared by every view of the thread. | `src/frontend/features/threads/useThreadFollowUps.ts:104-109` |
| [`HeldFollowUps`](#interface-HeldFollowUps) | interface | ×0 | ×0 | The shape `ThreadView` takes as `followUps` (`features/pi` may not be imported from here). | `src/frontend/features/threads/useThreadFollowUps.ts:15-21` |

<a id="interface-useThreadFollowUps"></a>

**`useThreadFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:104-109` · function · ×2 files · ×2 uses

```ts
export function useThreadFollowUps(threadId: string): HeldFollowUps
```

The thread's held follow-ups for `ThreadView`, shared by every view of the thread.

<a id="interface-HeldFollowUps"></a>

**`HeldFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:15-21` · interface · ×0 files · ×0 uses

```ts
export interface HeldFollowUps
```

The shape `ThreadView` takes as `followUps` (`features/pi` may not be imported from here).
