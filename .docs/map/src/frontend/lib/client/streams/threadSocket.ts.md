# `src/frontend/lib/client/streams/threadSocket.ts`

The page's one WebSocket for agent threads (`WS /api/threads/ws`, contract threads-http-api), shared by every watched…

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
- [`src/frontend/lib/client/state/threadLists.ts`](../state/threadLists.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`observeThreadSocket`](#interface-observeThreadSocket) | function | ×3 | ×3 | Watch the socket's traffic. With `hold` the socket also stays connected while no thread is subscribed. Returns the… | `src/frontend/lib/client/streams/threadSocket.ts:217-227` |
| [`subscribeThread`](#interface-subscribeThread) | function | ×1 | ×1 | Watch one thread: subscribes it now or once connected. Returns the unsubscribe, which also forgets its cursor. | `src/frontend/lib/client/streams/threadSocket.ts:198-214` |
| [`SocketObserver`](#interface-SocketObserver) | interface | ×0 | ×0 | Sees the socket's traffic without subscribing a thread. | `src/frontend/lib/client/streams/threadSocket.ts:37-45` |
| [`ThreadSubscriber`](#interface-ThreadSubscriber) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/threadSocket.ts:19-34` |

<a id="interface-observeThreadSocket"></a>

**`observeThreadSocket`** · `src/frontend/lib/client/streams/threadSocket.ts:217-227` · function · ×3 files · ×3 uses

```ts
export function observeThreadSocket(observer: SocketObserver, { hold = false }: { hold?: boolean } = {}): () => void
```

Watch the socket's traffic. With `hold` the socket also stays connected while no thread is subscribed. Returns the unobserve.

<a id="interface-subscribeThread"></a>

**`subscribeThread`** · `src/frontend/lib/client/streams/threadSocket.ts:198-214` · function · ×1 files · ×1 uses

```ts
export function subscribeThread(threadId: ThreadId, subscriber: ThreadSubscriber): () => void
```

Watch one thread: subscribes it now or once connected. Returns the unsubscribe, which also forgets its cursor.

<a id="interface-SocketObserver"></a>

**`SocketObserver`** · `src/frontend/lib/client/streams/threadSocket.ts:37-45` · interface · ×0 files · ×0 uses

```ts
export interface SocketObserver
```

Sees the socket's traffic without subscribing a thread.

<a id="interface-ThreadSubscriber"></a>

**`ThreadSubscriber`** · `src/frontend/lib/client/streams/threadSocket.ts:19-34` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSubscriber
```
