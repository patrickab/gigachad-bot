# `src/frontend/features/threads/useThreadFollowUps.ts`

Holds messages the agent engine could not take in the browser and sends them one by one as the agent's turns end.

The engine normally queues waiting messages itself. This queue is for a message the engine refused because it must be replaced first, and for those sent while such a message still waits. It belongs to the thread rather than to a view, so held messages still go out after the user switches tabs, as long as the page stays open.

Consumes:
- The live thread's status and revision, which show when a turn has ended
- The thread's items on the backend, to check whether an unanswered send arrived after all
- The backend's error code `engine_outdated` and the statuses 502, 503 and 504

Provides:
- One held message per ended turn, oldest first, never while the thread runs or waits for an answer
- The reason a message did not go out and whether it is sent again
- Unsent messages can be taken back, for example into the composer after an interrupt

Invariants:
- A send that got no answer is repeated only once the thread's items show it did not arrive, otherwise the agent would get it twice
- The revision of the last send is forgotten when the thread is released, since its revisions then restart

State:
- One queue per thread in a module-level map, lost on a page reload

Facts:
- Automatic repeats, every 10 s, happen only when the engine must be replaced first or a service was unreachable; after any other failure the message waits for the next turn end or to be taken back
- A turn's end is recognised by a changed revision, not by a status change, so a turn that ends within one batch of events still counts
- A message held on an idle, loaded thread is sent at once, unless an earlier one is still queued or was sent since the last turn ended
- The arrival check compares message text, so another new user message containing the same text counts as arrived
- A message whose send is in flight cannot be taken back
- Taking back returns text and images of every held message; what a view cannot show it has to drop itself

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
| [`isEngineOutdated`](#interface-isEngineOutdated) | function | ×2 | ×2 | Whether a send failed only because the engine must be replaced first: hold the message, it goes out afterwards. | `src/frontend/features/threads/useThreadFollowUps.ts:25-27` |
| [`useThreadFollowUps`](#interface-useThreadFollowUps) | function | ×2 | ×2 | The thread's held follow-ups for `ThreadView`, shared by every view of the thread. | `src/frontend/features/threads/useThreadFollowUps.ts:185-192` |
| [`HeldFollowUps`](#interface-HeldFollowUps) | interface | ×0 | ×0 | The shape `ThreadView` takes as `followUps` (`features/pi` may not be imported from here). | `src/frontend/features/threads/useThreadFollowUps.ts:36-46` |

<a id="interface-isEngineOutdated"></a>

**`isEngineOutdated`** · `src/frontend/features/threads/useThreadFollowUps.ts:25-27` · function · ×2 files · ×2 uses

```ts
export function isEngineOutdated(reason: unknown): reason is ApiError
```

Whether a send failed only because the engine must be replaced first: hold the message, it goes out afterwards.

<a id="interface-useThreadFollowUps"></a>

**`useThreadFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:185-192` · function · ×2 files · ×2 uses

```ts
export function useThreadFollowUps(threadId: string): HeldFollowUps
```

The thread's held follow-ups for `ThreadView`, shared by every view of the thread.

<a id="interface-HeldFollowUps"></a>

**`HeldFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:36-46` · interface · ×0 files · ×0 uses

```ts
export interface HeldFollowUps
```

The shape `ThreadView` takes as `followUps` (`features/pi` may not be imported from here).
