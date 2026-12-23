# `src/frontend/features/threads/useThreadFollowUps.ts`

Follow-ups held while an agent thread runs (contract pi-tab-threads, "Queued (follow-up) messages"): the browser holds…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isEngineOutdated`](#interface-isEngineOutdated) | function | ×2 | ×2 | Whether a send failed only because the engine must be replaced first: hold the message, it goes out afterwards. | `src/frontend/features/threads/useThreadFollowUps.ts:24-26` |
| [`useThreadFollowUps`](#interface-useThreadFollowUps) | function | ×2 | ×2 | The thread's held follow-ups for `ThreadView`, shared by every view of the thread. | `src/frontend/features/threads/useThreadFollowUps.ts:184-191` |
| [`HeldFollowUps`](#interface-HeldFollowUps) | interface | ×0 | ×0 | The shape `ThreadView` takes as `followUps` (`features/pi` may not be imported from here). | `src/frontend/features/threads/useThreadFollowUps.ts:35-45` |

<a id="interface-isEngineOutdated"></a>

**`isEngineOutdated`** · `src/frontend/features/threads/useThreadFollowUps.ts:24-26` · function · ×2 files · ×2 uses

```ts
export function isEngineOutdated(reason: unknown): reason is ApiError
```

Whether a send failed only because the engine must be replaced first: hold the message, it goes out afterwards.

<a id="interface-useThreadFollowUps"></a>

**`useThreadFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:184-191` · function · ×2 files · ×2 uses

```ts
export function useThreadFollowUps(threadId: string): HeldFollowUps
```

The thread's held follow-ups for `ThreadView`, shared by every view of the thread.

<a id="interface-HeldFollowUps"></a>

**`HeldFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:35-45` · interface · ×0 files · ×0 uses

```ts
export interface HeldFollowUps
```

The shape `ThreadView` takes as `followUps` (`features/pi` may not be imported from here).
