# `src/frontend/features/threads/useThreadFollowUps.ts`

Sends a view's message or holds it in the browser, and sends held ones one by one as the agent's turns end.

The engine normally queues waiting messages itself. This queue is for a message the engine refused because it must be replaced first, and for those sent while such a message still waits. It belongs to the thread rather than to a view, so held messages still go out after the user switches tabs, as long as the page stays open; a `/compact` asked for during a turn is held the same way.

Consumes:
- The live thread's status and revision, which show when a turn has ended
- The thread's items on the backend, to check whether an unanswered send arrived after all
- The backend's error code `engine_outdated` and the statuses 502, 503 and 504

Provides:
- One send for the desktop and phone views that applies the send-or-hold rule; any failure other than an outdated engine rejects
- One held message per ended turn, oldest first, never while the thread runs or waits for an answer
- The reason a message did not go out and whether it is sent again
- Unsent messages can be taken back, for example into the composer after an interrupt
- A compaction that runs once no turn is in progress, with its failure kept for the next view

Invariants:
- While a held message's send has failed, `send` holds every new message so none overtakes it
- A send that got no answer is repeated only once the thread's items show it did not arrive
- The revision of the last send is forgotten when the thread is released, since its revisions then restart

State:
- One follow-up queue per thread in a module-level map, lost on a page reload
- One pending compaction per thread and the failed ones, at module level

Facts:
- Automatic repeats, every 10 s, happen only when the engine must be replaced first or a service was unreachable; after any other failure the message waits for the next turn end or to be taken back
- A turn's end is recognised by a changed revision, not by a status change, so a turn that ends within one batch of events still counts
- The arrival check is a substring match on message text: another new user message containing it counts as arrived, and an empty text (images only) matches any new user message with a text part
- `send` checks whether a send failed, not whether anything is held: a message held but not yet tried does not hold back the next
- A message whose send is in flight cannot be taken back
- A later `compactAfterTurn` replaces a compaction still waiting

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadFollowUps`](#interface-useThreadFollowUps) | function | ×2 | ×2 | The thread's held follow-ups, shared by every view of the thread. | `src/frontend/features/threads/useThreadFollowUps.ts:248-255` |
| [`compactAfterTurn`](#interface-compactAfterTurn) | function | ×1 | ×1 | Compact the thread once its turn ended: at once it would abort the turn. A later call replaces one still waiting. | `src/frontend/features/threads/useThreadFollowUps.ts:221-239` |
| [`useFailedCompaction`](#interface-useFailedCompaction) | function | ×1 | ×1 | Why the thread's held compaction failed, undefined when none did, and what forgets it once shown. | `src/frontend/features/threads/useThreadFollowUps.ts:242-245` |

<a id="interface-useThreadFollowUps"></a>

**`useThreadFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:248-255` · function · ×2 files · ×2 uses

```ts
export function useThreadFollowUps(threadId: string): HeldFollowUps
```

The thread's held follow-ups, shared by every view of the thread.

<a id="interface-compactAfterTurn"></a>

**`compactAfterTurn`** · `src/frontend/features/threads/useThreadFollowUps.ts:221-239` · function · ×1 files · ×1 uses

```ts
export function compactAfterTurn(threadId: string, instructions: string): void
```

Compact the thread once its turn ended: at once it would abort the turn. A later call replaces one still waiting.

<a id="interface-useFailedCompaction"></a>

**`useFailedCompaction`** · `src/frontend/features/threads/useThreadFollowUps.ts:242-245` · function · ×1 files · ×1 uses

```ts
export function useFailedCompaction(threadId: string): [reason: unknown, forget: () => void]
```

Why the thread's held compaction failed, undefined when none did, and what forgets it once shown.
