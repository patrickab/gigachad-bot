# `src/frontend/features/threads/useThread.ts`

Connects a view to one agent thread: its live transcript and status, and the actions a user can take on it.

Views of an agent thread read and control it through this file. Actions such as sending or changing the model are requests to the backend; their effect comes back as live events on the thread, not as return values.

Consumes:
- The shared live state of a thread, fed by the backend's events
- The harness catalog, for what the thread's harness can do
- The backend's 404 and 409 on a waiting message: gone, or just being taken by the agent

Provides:
- The thread stays live while a component that reads its state through this file is mounted; taking the actions alone does not hold it
- Reading a single part of the state, so that a header or composer does not re-render on every streamed piece of text
- The capabilities of the thread's harness, empty until both the catalog and the thread's summary are read
- An interrupt that returns the waiting messages for the composer, also when the interrupt itself failed
- The thread's configuration with its agent's issues, read on mount and again on request, since no event announces a change of it

Invariants:
- A selector must return the same value for unchanged state: a field or a primitive, never a new object
- Features decide on optional controls by capability, never by harness name
- Waiting messages are taken off the queue before the interrupt, because the interrupt drops them

Facts:
- A real turn removal re-reads the thread itself, because the engine announces no removed items
- Forking answers the new thread; removing turns answers the dropped ones, and a dry run changes nothing
- When a waiting message could not be taken back before a successful interrupt, only its text is returned and its images are lost; after a 404 the agent has it and nothing is returned
- Such a returned text can be a duplicate if the agent read the message just before the stop
- Taking back or steering a message the agent already has answers null or false instead of throwing
- Reading the configuration does not hold the thread live, and while it is read again its value is undefined

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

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
- [`src/frontend/features/pi/useThreadWork.ts`](../pi/useThreadWork.ts.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../pi/useThreadWorkspace.tsx.md)
- [`src/frontend/features/threads/PendingMessages.tsx`](PendingMessages.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadSelector`](#interface-useThreadSelector) | function | ×17 | ×64 | Hold `threadId` live while mounted and re-render only when what `select` picks of its state changes. | `src/frontend/features/threads/useThread.ts:94-99` |
| [`useThreadActions`](#interface-useThreadActions) | function | ×5 | ×5 |  | `src/frontend/features/threads/useThread.ts:110-113` |
| [`useThreadCapabilities`](#interface-useThreadCapabilities) | function | ×2 | ×2 | What the thread's harness can do, empty until known. Features gate on it, never on a harness name. | `src/frontend/features/threads/useThread.ts:119-126` |
| [`useThreadConfiguration`](#interface-useThreadConfiguration) | function | ×2 | ×2 | The thread's configuration, not kept live: read on mount and by `readAgain`, undefined until read. | `src/frontend/features/threads/useThread.ts:14-17` |
| [`useWholeTranscript`](#interface-useWholeTranscript) | function | ×2 | ×2 | Load the rest of the transcript in the background while `isShown`; answers whether some of it is still missing. | `src/frontend/features/threads/useThread.ts:104-108` |
| [`ThreadActions`](#interface-ThreadActions) | interface | ×1 | ×1 |  | `src/frontend/features/threads/useThread.ts:19-36` |
| [`useThread`](#interface-useThread) | function | ×0 | ×0 | Hold `threadId` live while mounted; re-renders on every change of the thread. `summary` is null until first read. | `src/frontend/features/threads/useThread.ts:131-143` |

<a id="interface-useThreadSelector"></a>

**`useThreadSelector`** · `src/frontend/features/threads/useThread.ts:94-99` · function · ×17 files · ×64 uses

```ts
export function useThreadSelector<T>(threadId: string, select: (state: LiveThreadState) => T): T
```

Hold `threadId` live while mounted and re-render only when what `select` picks of its state changes.

`select` answers a field of the state or a primitive derived from it, never a new object.

<a id="interface-useThreadActions"></a>

**`useThreadActions`** · `src/frontend/features/threads/useThread.ts:110-113` · function · ×5 files · ×5 uses

```ts
export function useThreadActions(threadId: string): ThreadActions
```

<a id="interface-useThreadCapabilities"></a>

**`useThreadCapabilities`** · `src/frontend/features/threads/useThread.ts:119-126` · function · ×2 files · ×2 uses

```ts
export function useThreadCapabilities(threadId: string): ReadonlySet<Capability>
```

What the thread's harness can do, empty until known. Features gate on it, never on a harness name.

<a id="interface-useThreadConfiguration"></a>

**`useThreadConfiguration`** · `src/frontend/features/threads/useThread.ts:14-17` · function · ×2 files · ×2 uses

```ts
export function useThreadConfiguration(threadId: ThreadId | null)
```

The thread's configuration, not kept live: read on mount and by `readAgain`, undefined until read.

<a id="interface-useWholeTranscript"></a>

**`useWholeTranscript`** · `src/frontend/features/threads/useThread.ts:104-108` · function · ×2 files · ×2 uses

```ts
export function useWholeTranscript(threadId: string, isShown = true): boolean
```

Load the rest of the transcript in the background while `isShown`; answers whether some of it is still missing.

<a id="interface-ThreadActions"></a>

**`ThreadActions`** · `src/frontend/features/threads/useThread.ts:19-36` · interface · ×1 files · ×1 uses

```ts
export interface ThreadActions
```

<a id="interface-useThread"></a>

**`useThread`** · `src/frontend/features/threads/useThread.ts:131-143` · function · ×0 files · ×0 uses

```ts
export function useThread(threadId: string)
```

Hold `threadId` live while mounted; re-renders on every change of the thread. `summary` is null until first read.
