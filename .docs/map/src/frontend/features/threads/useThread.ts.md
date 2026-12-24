# `src/frontend/features/threads/useThread.ts`

Connects a view to one agent thread: its live transcript and status, and every action a user can take on it.

Views of an agent thread read and control it through this file. Actions such as sending, interrupting or rewinding are requests to the backend; their effect comes back as live events on the thread, not as return values.

Consumes:
- The shared live state of a thread, fed by the backend's events
- The harness catalog, for what the thread's harness can do

Provides:
- The thread stays live while a component using it is mounted
- Reading a single part of the state, so that a header or composer does not re-render on every streamed piece of text
- The capabilities of the thread's harness, empty until both the catalog and the thread are read

Invariants:
- A selector must return the same value for unchanged state: a field or a primitive, never a new object
- Features decide on optional controls by capability, never by harness name

Facts:
- Rewinding and removing turns re-read the thread themselves, because the engine announces no removed items
- Forking answers the new thread; removing turns answers the dropped ones, and a dry run changes nothing

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/threadLists.ts`](threadLists.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/app/m/thread/page.tsx`](../../app/m/thread/page.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadRequests.tsx`](../mobile/thread/ThreadRequests.tsx.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](../mobile/thread/TranscriptList.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](../pi/searchFocus.ts.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](../pi/useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useThreadContextBreakdown.ts`](../pi/useThreadContextBreakdown.ts.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](../pi/useThreadFactory.tsx.md)
- [`src/frontend/features/pi/useThreadRoster.tsx`](../pi/useThreadRoster.tsx.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](../pi/useThreadSideQuestion.tsx.md)
- [`src/frontend/features/pi/useThreadSubagents.ts`](../pi/useThreadSubagents.ts.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](../pi/useThreadTurnActions.ts.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../pi/useThreadWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadSelector`](#interface-useThreadSelector) | function | ×15 | ×36 | Hold `threadId` live while mounted and read what `select` picks of its state; re-renders only when the pick changes… | `src/frontend/features/threads/useThread.ts:60-65` |
| [`useThreadActions`](#interface-useThreadActions) | function | ×5 | ×5 | The actions on `threadId`, stable for the thread. | `src/frontend/features/threads/useThread.ts:68-71` |
| [`useThreadCapabilities`](#interface-useThreadCapabilities) | function | ×2 | ×2 | The capabilities of the thread's harness; empty until both the harness catalog and the thread's summary are read. | `src/frontend/features/threads/useThread.ts:77-84` |
| [`ThreadActions`](#interface-ThreadActions) | interface | ×1 | ×1 |  | `src/frontend/features/threads/useThread.ts:17-31` |
| [`useThread`](#interface-useThread) | function | ×0 | ×0 | Hold `threadId` live while mounted. `summary` is null until the first read answers. Re-renders on every change of the… | `src/frontend/features/threads/useThread.ts:89-101` |

<a id="interface-useThreadSelector"></a>

**`useThreadSelector`** · `src/frontend/features/threads/useThread.ts:60-65` · function · ×15 files · ×36 uses

```ts
export function useThreadSelector<T>(threadId: string, select: (state: LiveThreadState) => T): T
```

Hold `threadId` live while mounted and read what `select` picks of its state; re-renders only when the pick changes (`Object.is`).

`select` must answer the same value for an unchanged state: a field of it, or a primitive derived from it, never a new object.

<a id="interface-useThreadActions"></a>

**`useThreadActions`** · `src/frontend/features/threads/useThread.ts:68-71` · function · ×5 files · ×5 uses

```ts
export function useThreadActions(threadId: string): ThreadActions
```

The actions on `threadId`, stable for the thread.

<a id="interface-useThreadCapabilities"></a>

**`useThreadCapabilities`** · `src/frontend/features/threads/useThread.ts:77-84` · function · ×2 files · ×2 uses

```ts
export function useThreadCapabilities(threadId: string): ReadonlySet<Capability>
```

The capabilities of the thread's harness; empty until both the harness catalog and the thread's summary are read.

<a id="interface-ThreadActions"></a>

**`ThreadActions`** · `src/frontend/features/threads/useThread.ts:17-31` · interface · ×1 files · ×1 uses

```ts
export interface ThreadActions
```

<a id="interface-useThread"></a>

**`useThread`** · `src/frontend/features/threads/useThread.ts:89-101` · function · ×0 files · ×0 uses

```ts
export function useThread(threadId: string)
```

Hold `threadId` live while mounted. `summary` is null until the first read answers. Re-renders on every change of the thread.
