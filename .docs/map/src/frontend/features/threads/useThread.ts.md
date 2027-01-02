# `src/frontend/features/threads/useThread.ts`

Connects a view to one agent thread: its live transcript and status, and the actions a user can take on it.

Views of an agent thread read and control it through this file, apart from sending messages, which goes through `useThreadFollowUps.ts`. Actions such as stopping a turn or changing the model are requests to the backend; their effect comes back as live events on the thread.

Consumes:
- The shared live state of a thread, fed by the backend's events
- The harness catalog, for what the thread's harness can do
- The backend's 404 and 409 on a waiting message: gone, or just being taken by the agent
- The backend's interrupt, which takes the waiting messages off the queue itself and answers them with why the stop failed, if it did

Provides:
- The thread stays live while a component that reads its state through this file is mounted; taking the actions alone does not hold it
- Reading a single part of the state, so that a header or composer does not re-render on every streamed piece of text
- The capabilities of the thread's harness, empty until both the catalog and the thread's summary are read
- An interrupt that returns the waiting messages for the composer; after a request that failed it also promises those the stop dropped, without their images, and gives the notice to show with them
- Background loading of the earlier part of a long transcript while the caller is shown
- The thread's configuration with its agent's issues, read on mount and again on request, since no event announces a change of it

Invariants:
- A selector must return the same value for unchanged state: a field or a primitive, never a new object
- Features decide on optional controls by capability, never by harness name

Facts:
- An interrupt is noted as the user's own before and after the request, so that the session list does not take the stopped run for a finished one
- A turn removal re-reads the thread itself, because the engine announces no removed items
- Removing turns answers the dropped ones
- After a failed interrupt request with messages waiting, the thread is read again, however long that takes: a message counts as lost when it neither waits nor stands in the transcript as a prompt of the same typed text, no older than it
- Taking back or steering a message the agent already has answers null or false instead of throwing
- Reading the configuration does not hold the thread live, and while it is read again its value is undefined

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/ownInterrupts.ts`](ownInterrupts.ts.md)
- [`src/frontend/features/threads/skillText.ts`](skillText.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](threadLists.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ShownView.tsx`](../mobile/thread/ShownView.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadRequests.tsx`](../mobile/thread/ThreadRequests.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](../mobile/thread/TranscriptList.tsx.md)
- [`src/frontend/features/pi/AgentPicker.tsx`](../pi/AgentPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](../pi/searchFocus.ts.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](../pi/useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useThreadContextBreakdown.ts`](../pi/useThreadContextBreakdown.ts.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](../pi/useThreadSideQuestion.tsx.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](../pi/useThreadTurnActions.ts.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../pi/useThreadWorkspace.tsx.md)
- [`src/frontend/features/threads/PendingMessages.tsx`](PendingMessages.tsx.md)
- [`src/frontend/features/threads/useThreadSubagents.ts`](useThreadSubagents.ts.md)
- [`src/frontend/features/threads/useThreadWork.ts`](useThreadWork.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadSelector`](#interface-useThreadSelector) | function | ×18 | ×71 | Hold `threadId` live while mounted and re-render only when what `select` picks of its state changes. | `src/frontend/features/threads/useThread.ts:111-116` |
| [`useThreadActions`](#interface-useThreadActions) | function | ×5 | ×5 |  | `src/frontend/features/threads/useThread.ts:127-130` |
| [`LOST_IMAGES_NOTICE`](#interface-LOST_IMAGES_NOTICE) | constant | ×2 | ×2 | Shown with the messages of `lost`: the browser's copy of a waiting message does not tell whether it had images. | `src/frontend/features/threads/useThread.ts:51` |
| [`useThreadCapabilities`](#interface-useThreadCapabilities) | function | ×2 | ×2 | What the thread's harness can do, empty until known. Features gate on it, never on a harness name. | `src/frontend/features/threads/useThread.ts:136-143` |
| [`useThreadConfiguration`](#interface-useThreadConfiguration) | function | ×2 | ×2 | The thread's configuration, not kept live: read on mount and by `readAgain`, undefined until read. | `src/frontend/features/threads/useThread.ts:16-19` |
| [`useWholeTranscript`](#interface-useWholeTranscript) | function | ×2 | ×2 | Load the rest of the transcript in the background while `isShown`; answers whether some of it is still missing. | `src/frontend/features/threads/useThread.ts:121-125` |
| [`ThreadActions`](#interface-ThreadActions) | interface | ×1 | ×1 |  | `src/frontend/features/threads/useThread.ts:21-36` |

<a id="interface-useThreadSelector"></a>

**`useThreadSelector`** · `src/frontend/features/threads/useThread.ts:111-116` · function · ×18 files · ×71 uses

```ts
export function useThreadSelector<T>(threadId: string, select: (state: LiveThreadState) => T): T
```

Hold `threadId` live while mounted and re-render only when what `select` picks of its state changes.

`select` answers a field of the state or a primitive derived from it, never a new object.

<a id="interface-useThreadActions"></a>

**`useThreadActions`** · `src/frontend/features/threads/useThread.ts:127-130` · function · ×5 files · ×5 uses

```ts
export function useThreadActions(threadId: string): ThreadActions
```

<a id="interface-LOST_IMAGES_NOTICE"></a>

**`LOST_IMAGES_NOTICE`** · `src/frontend/features/threads/useThread.ts:51` · constant · ×2 files · ×2 uses

```ts
export const LOST_IMAGES_NOTICE
```

Shown with the messages of `lost`: the browser's copy of a waiting message does not tell whether it had images.

<a id="interface-useThreadCapabilities"></a>

**`useThreadCapabilities`** · `src/frontend/features/threads/useThread.ts:136-143` · function · ×2 files · ×2 uses

```ts
export function useThreadCapabilities(threadId: string): ReadonlySet<Capability>
```

What the thread's harness can do, empty until known. Features gate on it, never on a harness name.

<a id="interface-useThreadConfiguration"></a>

**`useThreadConfiguration`** · `src/frontend/features/threads/useThread.ts:16-19` · function · ×2 files · ×2 uses

```ts
export function useThreadConfiguration(threadId: ThreadId | null)
```

The thread's configuration, not kept live: read on mount and by `readAgain`, undefined until read.

<a id="interface-useWholeTranscript"></a>

**`useWholeTranscript`** · `src/frontend/features/threads/useThread.ts:121-125` · function · ×2 files · ×2 uses

```ts
export function useWholeTranscript(threadId: string, isShown = true): boolean
```

Load the rest of the transcript in the background while `isShown`; answers whether some of it is still missing.

<a id="interface-ThreadActions"></a>

**`ThreadActions`** · `src/frontend/features/threads/useThread.ts:21-36` · interface · ×1 files · ×1 uses

```ts
export interface ThreadActions
```
