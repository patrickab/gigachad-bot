# `src/frontend/lib/client/streams/threadSocket.ts`

The page's one WebSocket for agent threads, carrying live events of watched threads and change signals.

All watched threads share one connection, and each resumes from its own last event after a drop. A thread is read only once the backend answers its subscribe with `subscribed`, so no event falls between the read and the stream.

Consumes:
- The thread socket's client and server frames, and the engine's event cursors
- The shared reconnecting stream core for reconnection and the idle close

Provides:
- Per thread its events, change signals, tool notices, errors and connection state
- On `subscribed` without resume the request to reload the transcript; on resume the signals to read summary, UI parts and tool status lines again
- For observers the signals that thread lists, secret requests or the decided list changed, that a subscription stands and that the socket opened
- Whether the socket is open now, so changes are being announced

Invariants:
- A thread has one subscriber: a second `subscribeThread` replaces the first
- Sending `subscribe` triggers no read; reads follow the `subscribed` frame, whose `resumed` decides between reload and re-read
- Events move a thread's cursor only after its reload was requested: otherwise a late frame of an earlier subscription could make a never-read thread resume
- A `resync` frame drops the cursor and the reload flag and subscribes again

State:
- The open socket, the watched threads with cursors, reload flags and retry timers, the observers and the socket's holders, in module memory

Facts:
- Unsubscribing forgets the thread's cursor, so the next watch reloads it
- A thread's cursor lives here and not in the reconnect core, which the file uses without one
- An error frame retries only that thread with backoff, except 404, which is not retried until the socket reopens
- Observers do not keep the socket open unless they pass `hold`
- Signals sent while the socket was down are lost, so observers re-read in `onOpen`
- The stream is created with a 2 s idle close

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/streams/connection.ts`](connection.ts.md)
- [`src/frontend/lib/client/streams/transports.ts`](transports.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](../state/liveThread.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](../state/sessionRows.ts.md)
- [`src/frontend/lib/client/state/threadChanges.ts`](../state/threadChanges.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isThreadSocketOpen`](#interface-isThreadSocketOpen) | function | ×3 | ×3 | Whether changes are heard now: one made while the socket is not open is announced to nobody here. | `src/frontend/lib/client/streams/threadSocket.ts:190-192` |
| [`observeThreadSocket`](#interface-observeThreadSocket) | function | ×3 | ×3 | Hear of changes in any thread while a thread is watched, with `hold` also otherwise. Returns the unobserve. | `src/frontend/lib/client/streams/threadSocket.ts:214-224` |
| [`SocketObserver`](#interface-SocketObserver) | interface | ×1 | ×1 | Hears what changes in any thread. | `src/frontend/lib/client/streams/threadSocket.ts:25-34` |
| [`subscribeThread`](#interface-subscribeThread) | function | ×1 | ×1 | Watch one thread, in place of its earlier subscriber. Returns the unsubscribe, after which a new watch reloads it. | `src/frontend/lib/client/streams/threadSocket.ts:195-211` |
| [`ThreadSubscriber`](#interface-ThreadSubscriber) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/threadSocket.ts:8-22` |

<a id="interface-isThreadSocketOpen"></a>

**`isThreadSocketOpen`** · `src/frontend/lib/client/streams/threadSocket.ts:190-192` · function · ×3 files · ×3 uses

```ts
export function isThreadSocketOpen(): boolean
```

Whether changes are heard now: one made while the socket is not open is announced to nobody here.

<a id="interface-observeThreadSocket"></a>

**`observeThreadSocket`** · `src/frontend/lib/client/streams/threadSocket.ts:214-224` · function · ×3 files · ×3 uses

```ts
export function observeThreadSocket(observer: SocketObserver, { hold = false }: { hold?: boolean } = {}): () => void
```

Hear of changes in any thread while a thread is watched, with `hold` also otherwise. Returns the unobserve.

<a id="interface-SocketObserver"></a>

**`SocketObserver`** · `src/frontend/lib/client/streams/threadSocket.ts:25-34` · interface · ×1 files · ×1 uses

```ts
export interface SocketObserver
```

Hears what changes in any thread.

<a id="interface-subscribeThread"></a>

**`subscribeThread`** · `src/frontend/lib/client/streams/threadSocket.ts:195-211` · function · ×1 files · ×1 uses

```ts
export function subscribeThread(threadId: ThreadId, subscriber: ThreadSubscriber): () => void
```

Watch one thread, in place of its earlier subscriber. Returns the unsubscribe, after which a new watch reloads it.

<a id="interface-ThreadSubscriber"></a>

**`ThreadSubscriber`** · `src/frontend/lib/client/streams/threadSocket.ts:8-22` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSubscriber
```
