# `src/frontend/lib/client/streams/threadSocket.ts`

The page's one WebSocket for agent threads, carrying live events of every open thread and change signals.

All watched threads share one connection. A thread is read only once the backend answers its subscribe with `subscribed`, so no event falls between the read and the stream. Each thread resumes from its own last event after a drop, so it reloads its transcript only when it has no cursor yet or the server refuses the cursor.

Consumes:
- The backend's `/api/threads/ws` frames (`subscribed` among them, contract thread-subscribed-frame) and the engine's event cursors

Provides:
- Per thread its events, change signals, errors and connection state
- On `subscribed` with `resumed: false` the reload request; with `resumed: true` the signals to read summary, UI parts and tool status lines again
- For observers the signals that thread lists, secret requests, decision asks or decided entries changed, that a thread's subscription stands and that the socket opened
- Whether the socket is open now, so list changes are being announced

Invariants:
- A thread has one subscriber: a second subscription replaces the first, so views share a thread through `liveThread.ts`
- Sending `subscribe` triggers no read; reads follow the `subscribed` frame
- The frame's `resumed`, not the cursor held when it arrives, decides between reload and re-read
- Events move a thread's cursor only after its reload was requested, reset on `resync`: otherwise a late frame of an earlier subscription could make a never-read thread resume
- A cursor the server refused is forgotten and never retried

State:
- The open socket, the watched threads with their cursors, reload flags and retry timers, and the observers, in module memory

Facts:
- A thread's cursor is the last received event's: events missing before it are never asked for again, only a reload from items brings them back
- Unsubscribing a thread forgets its cursor, so the next subscription reloads
- UI parts, status lines and secret requests are outside the engine's events and are not replayed from a cursor, so each standing subscription has them read again
- A thread's cursor lives here and not in the shared reconnect core, which knows only one cursor per stream
- An error frame resubscribes only that thread with backoff, except 404, which is not retried until the socket reopens
- `asks_changed` and `decided_changed` carry no thread and reach observers only
- Observers do not keep the socket open unless they ask to hold it
- After a reopen observers have to re-read their lists, because signals sent while it was down are lost
- The socket closes 2 s after its last holder, so a remount reuses it

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/streams/connection.ts`](connection.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](../state/liveThread.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](../state/sessionRows.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`observeThreadSocket`](#interface-observeThreadSocket) | function | ×2 | ×2 | Watch the socket's traffic. With `hold` the socket also stays connected while no thread is subscribed. Returns the… | `src/frontend/lib/client/streams/threadSocket.ts:240-250` |
| [`isThreadSocketOpen`](#interface-isThreadSocketOpen) | function | ×1 | ×2 | Whether `threads_changed` frames arrive now: a change made while the socket is not open is announced to nobody here. | `src/frontend/lib/client/streams/threadSocket.ts:216-218` |
| [`subscribeThread`](#interface-subscribeThread) | function | ×1 | ×1 | Watch one thread: subscribes it now or once connected. Returns the unsubscribe, which also forgets its cursor. | `src/frontend/lib/client/streams/threadSocket.ts:221-237` |
| [`SocketObserver`](#interface-SocketObserver) | interface | ×0 | ×0 | Sees the socket's traffic without subscribing a thread. | `src/frontend/lib/client/streams/threadSocket.ts:42-50` |
| [`ThreadSubscriber`](#interface-ThreadSubscriber) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/threadSocket.ts:24-39` |

<a id="interface-observeThreadSocket"></a>

**`observeThreadSocket`** · `src/frontend/lib/client/streams/threadSocket.ts:240-250` · function · ×2 files · ×2 uses

```ts
export function observeThreadSocket(observer: SocketObserver, { hold = false }: { hold?: boolean } = {}): () => void
```

Watch the socket's traffic. With `hold` the socket also stays connected while no thread is subscribed. Returns the unobserve.

<a id="interface-isThreadSocketOpen"></a>

**`isThreadSocketOpen`** · `src/frontend/lib/client/streams/threadSocket.ts:216-218` · function · ×1 files · ×2 uses

```ts
export function isThreadSocketOpen(): boolean
```

Whether `threads_changed` frames arrive now: a change made while the socket is not open is announced to nobody here.

<a id="interface-subscribeThread"></a>

**`subscribeThread`** · `src/frontend/lib/client/streams/threadSocket.ts:221-237` · function · ×1 files · ×1 uses

```ts
export function subscribeThread(threadId: ThreadId, subscriber: ThreadSubscriber): () => void
```

Watch one thread: subscribes it now or once connected. Returns the unsubscribe, which also forgets its cursor.

<a id="interface-SocketObserver"></a>

**`SocketObserver`** · `src/frontend/lib/client/streams/threadSocket.ts:42-50` · interface · ×0 files · ×0 uses

```ts
export interface SocketObserver
```

Sees the socket's traffic without subscribing a thread.

<a id="interface-ThreadSubscriber"></a>

**`ThreadSubscriber`** · `src/frontend/lib/client/streams/threadSocket.ts:24-39` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSubscriber
```
