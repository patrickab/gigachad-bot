# `src/frontend/features/threads/threadSocket.ts`

The page's one WebSocket for agent threads (`WS /api/threads/ws`, contract threads-http-api), shared by every watched…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/backend/urls.ts`](../../lib/backend/urls.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/threads/liveThread.ts`](liveThread.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](threadLists.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](threadSessions.ts.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](useThreadSecrets.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`observeThreadSocket`](#interface-observeThreadSocket) | function | ×3 | ×3 | Watch the socket's traffic. With `hold` the socket also stays connected while no thread is subscribed. Returns the… | `src/frontend/features/threads/threadSocket.ts:170-185` |
| [`SocketStatus`](#interface-SocketStatus) | type | ×1 | ×1 |  | `src/frontend/features/threads/threadSocket.ts:11` |
| [`subscribeThread`](#interface-subscribeThread) | function | ×1 | ×1 | Watch one thread: subscribes it now or once connected. Returns the unsubscribe, which also forgets its cursor. | `src/frontend/features/threads/threadSocket.ts:154-167` |
| [`SocketObserver`](#interface-SocketObserver) | interface | ×0 | ×0 | Sees the socket's traffic without subscribing a thread. | `src/frontend/features/threads/threadSocket.ts:27-35` |
| [`ThreadSubscriber`](#interface-ThreadSubscriber) | interface | ×0 | ×0 |  | `src/frontend/features/threads/threadSocket.ts:13-24` |

<a id="interface-observeThreadSocket"></a>

**`observeThreadSocket`** · `src/frontend/features/threads/threadSocket.ts:170-185` · function · ×3 files · ×3 uses

```ts
export function observeThreadSocket(observer: SocketObserver, { hold = false }: { hold?: boolean } = {}): () => void
```

Watch the socket's traffic. With `hold` the socket also stays connected while no thread is subscribed. Returns the unobserve.

<a id="interface-SocketStatus"></a>

**`SocketStatus`** · `src/frontend/features/threads/threadSocket.ts:11` · type · ×1 files · ×1 uses

```ts
export type SocketStatus
```

<a id="interface-subscribeThread"></a>

**`subscribeThread`** · `src/frontend/features/threads/threadSocket.ts:154-167` · function · ×1 files · ×1 uses

```ts
export function subscribeThread(threadId: ThreadId, subscriber: ThreadSubscriber): () => void
```

Watch one thread: subscribes it now or once connected. Returns the unsubscribe, which also forgets its cursor.

<a id="interface-SocketObserver"></a>

**`SocketObserver`** · `src/frontend/features/threads/threadSocket.ts:27-35` · interface · ×0 files · ×0 uses

```ts
export interface SocketObserver
```

Sees the socket's traffic without subscribing a thread.

<a id="interface-ThreadSubscriber"></a>

**`ThreadSubscriber`** · `src/frontend/features/threads/threadSocket.ts:13-24` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSubscriber
```
