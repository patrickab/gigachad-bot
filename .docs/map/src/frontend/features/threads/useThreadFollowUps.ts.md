# `src/frontend/features/threads/useThreadFollowUps.ts`

Sends a view's message or holds it in the browser, and sends held ones one by one as the agent's turns end.

One send for the views of a thread: it starts a turn while none runs, else steers the running one or queues behind it. The engine normally queues waiting messages itself; the browser queue here is for messages the engine could not take and those that must not overtake them. It belongs to the thread rather than to a view, so held messages still go out after the user switches tabs, and their texts are stored on the device so that a page reload does not lose them; a `/compact` asked for during a turn waits here too, in memory only.

Consumes:
- The live thread's status and revision, which show whether a turn runs and when one has ended
- The backend's promise that a repeat of a message key the thread holds succeeds and changes nothing, so an unanswered prompt can simply be repeated
- The backend's error codes `engine_outdated` and `running` and the statuses 502, 503 and 504; a `TypeError` from fetch also counts as no answer
- The device's storage, with a copy in memory for what the browser refuses to store

Provides:
- The send-or-hold rule for a message: held are one an outdated engine refused, a prompt that got no answer, and any that would overtake a held one
- A prompt refused because a turn is already running is sent again in the caller's queue mode
- Held messages sent as prompts, oldest first, one per ended turn
- Held messages and a prompt on its way outlive a page reload, without their images; `onStored` tells the sender to drop its own copy of a prompt
- `onArrived` tells the sender once the engine has the message, for a held one possibly long after `send` resolved; never after a reload
- The reason a message did not go out and whether it is sent again
- Unsent messages can be taken back, for example into the composer after an interrupt
- A compaction that runs once no turn is in progress, with its failure kept for the next view

Invariants:
- While a held message's send has failed every new message is held, and while any is held every new prompt is, so none overtakes it
- Every attempt to send a message as a prompt carries the key it got in `send`, so it cannot arrive twice
- A message that may have arrived goes out only through its timed repeat, not on a turn end, because an interrupt ends the turn before it takes messages back
- The revision of the last send is forgotten when the thread is released, since its revisions then restart

State:
- One follow-up queue per thread in a module-level map, its unsent texts also on the device under `held-follow-ups:<threadId>`
- One pending compaction per thread and the failed ones, at module level, lost on a page reload

Facts:
- A message without text is never stored, so a reload loses it
- After a reload every restored message counts as one that may have arrived; sending starts only once `useThreadFollowUps` mounts, by the retry timer
- `resume` does nothing once the queue already watches the thread: a message held through `followUpSender` before the hook mounted would leave restored messages without a retry timer
- A held message with text that is gone from the device's storage, sent or taken back by another browser tab, is dropped instead of sent
- A message the user stopped while it was on its way is stored as stopped: after a reload it is listed, not sent
- A steer or queued message that got no answer rejects to the caller instead of being held: it is sent without the key
- A direct send that fails after `takeBack` was called during it rejects and holds nothing
- Automatic repeats, every 10 s, follow an outdated engine or an unreachable service; after any other failure a held message waits for the next turn end or to be taken back
- A held message refused for good is not sent when the thread's status is `failed`: a refused prompt starts and fails a turn of its own, which would send it again without end
- A held message is not sent while the thread runs or waits on a dialog, except to repeat one that may have arrived
- A turn's end is recognised by a changed revision, not by a status change, so a turn that ends within one batch of events still counts
- A message in flight at `takeBack` cannot be returned; if its send then fails, it stays listed until taken back, is not sent again and nothing waits behind it
- A later `compactAfterTurn` replaces a compaction still waiting

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/storage.ts`](../../lib/storage.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](../pi/useThreadTurnActions.ts.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../pi/useThreadWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadFollowUps`](#interface-useThreadFollowUps) | function | ×4 | ×4 | The thread's held follow-ups, shared by every view of the thread. | `src/frontend/features/threads/useThreadFollowUps.ts:370-379` |
| [`compactAfterTurn`](#interface-compactAfterTurn) | function | ×2 | ×2 | Compact the thread once no turn is in progress, as compacting aborts one. A later call replaces one still waiting. | `src/frontend/features/threads/useThreadFollowUps.ts:343-361` |
| [`useFailedCompaction`](#interface-useFailedCompaction) | function | ×2 | ×2 | Why the last `compactAfterTurn` of the thread failed, undefined when it did not. | `src/frontend/features/threads/useThreadFollowUps.ts:364-367` |
| [`followUpSender`](#interface-followUpSender) | function | ×1 | ×1 | The thread's `send`, for a caller that shows nothing of what is held. | `src/frontend/features/threads/useThreadFollowUps.ts:327-329` |

<a id="interface-useThreadFollowUps"></a>

**`useThreadFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:370-379` · function · ×4 files · ×4 uses

```ts
export function useThreadFollowUps(threadId: string): HeldFollowUps
```

The thread's held follow-ups, shared by every view of the thread.

<a id="interface-compactAfterTurn"></a>

**`compactAfterTurn`** · `src/frontend/features/threads/useThreadFollowUps.ts:343-361` · function · ×2 files · ×2 uses

```ts
export function compactAfterTurn(threadId: string, instructions: string): void
```

Compact the thread once no turn is in progress, as compacting aborts one. A later call replaces one still waiting.

<a id="interface-useFailedCompaction"></a>

**`useFailedCompaction`** · `src/frontend/features/threads/useThreadFollowUps.ts:364-367` · function · ×2 files · ×2 uses

```ts
export function useFailedCompaction(threadId: string): [reason: unknown, forget: () => void]
```

Why the last `compactAfterTurn` of the thread failed, undefined when it did not.

<a id="interface-followUpSender"></a>

**`followUpSender`** · `src/frontend/features/threads/useThreadFollowUps.ts:327-329` · function · ×1 files · ×1 uses

```ts
export function followUpSender(threadId: string): HeldFollowUps["send"]
```

The thread's `send`, for a caller that shows nothing of what is held.
