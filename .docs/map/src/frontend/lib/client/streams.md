# `src/frontend/lib/client/streams`

?

## Parent

- [`src/frontend/lib/client/`](../client.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`canvas.ts`](streams/canvas.ts.md)                 | The canvas mutation stream (SSE `&lt;canvas endpoint>/stream`): accepted mutation batches after a known revision. |
| [`changes.ts`](streams/changes.ts.md)               | The change feed (SSE `/sync/stream`): every change to the user's documents and assets, resumed from the last applied… |
| [`connection.ts`](streams/connection.ts.md)         | The shared core of every stream client (contract client-data-layer, "Streams" and "Connection state"): reconnect with… |
| [`factoryChanges.ts`](streams/factoryChanges.ts.md) | The page's one WebSocket to the backend's factory change notices (`WS /api/factory/changes`,… |
| [`fileWatch.ts`](streams/fileWatch.ts.md)           | The file watch socket (`WS /api/files/watch`): disk files the open views follow, announced through… |
| [`threadSocket.ts`](streams/threadSocket.ts.md)     | The page's one WebSocket for agent threads (`WS /api/threads/ws`, contract threads-http-api), shared by every watched… |

## Imports from

- [`src/frontend/lib/client/`](../client.md)
- [`src/frontend/lib/client/api/`](api.md)
- [`src/frontend/lib/client/http/`](http.md)
- [`src/frontend/lib/client/state/`](state.md)
- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/lib/client/`](../client.md)
- [`src/frontend/lib/client/state/`](state.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`syncCursorReady`](streams/changes.ts.md#interface-syncCursorReady) | function | ×5 | ×5 | Resolve once the change feed knows the head it starts from, opening the feed if needed. | `src/frontend/lib/client/streams/changes.ts:111-117` |
| [`ConnectionState`](streams/connection.ts.md#interface-ConnectionState) | type | ×4 | ×6 |  | `src/frontend/lib/client/streams/connection.ts:11` |
| [`observeFactoryChanges`](streams/factoryChanges.ts.md#interface-observeFactoryChanges) | function | ×4 | ×4 | Run `listener` on every factory change notice and once on each reopen after a drop. Returns the unobserve. | `src/frontend/lib/client/streams/factoryChanges.ts:53-55` |
| [`subscribeToChanges`](streams/changes.ts.md#interface-subscribeToChanges) | function | ×4 | ×6 | Subscribe to this user's change feed, to other devices' changes only unless `ownDevice`. Returns an unsubscribe… | `src/frontend/lib/client/streams/changes.ts:120-130` |
| [`observeThreadSocket`](streams/threadSocket.ts.md#interface-observeThreadSocket) | function | ×3 | ×3 | Watch the socket's traffic. With `hold` the socket also stays connected while no thread is subscribed. Returns the… | `src/frontend/lib/client/streams/threadSocket.ts:207-217` |
| [`subscribeToCanvasMutationBatches`](streams/canvas.ts.md#interface-subscribeToCanvasMutationBatches) | function | ×2 | ×2 | Subscribe to one canvas's gapless batch feed after `sinceRevision` (the snapshot's revision). `onConnectionState`… | `src/frontend/lib/client/streams/canvas.ts:32-53` |
| [`ChangeEvent`](streams/changes.ts.md#interface-ChangeEvent) | interface | ×1 | ×1 |  | `src/frontend/lib/client/streams/changes.ts:12-22` |
| [`connectionState`](streams/connection.ts.md#interface-connectionState) | function | ×1 | ×1 | The worst state among streams with subscribers, `open` when none has any. | `src/frontend/lib/client/streams/connection.ts:72-76` |
| [`subscribeConnectionState`](streams/connection.ts.md#interface-subscribeConnectionState) | function | ×1 | ×1 | Call `listener` whenever the aggregate `connectionState()` changes. Returns the unsubscribe. | `src/frontend/lib/client/streams/connection.ts:79-84` |
| [`subscribeThread`](streams/threadSocket.ts.md#interface-subscribeThread) | function | ×1 | ×1 | Watch one thread: subscribes it now or once connected. Returns the unsubscribe, which also forgets its cursor. | `src/frontend/lib/client/streams/threadSocket.ts:188-204` |
| [`watchFiles`](streams/fileWatch.ts.md#interface-watchFiles) | function | ×1 | ×1 | Follow the disk changes of absolute files and folders until the returned function is called. | `src/frontend/lib/client/streams/fileWatch.ts:126-140` |

**`syncCursorReady`** · `src/frontend/lib/client/streams/changes.ts:111-117` · function · ×5 files · ×5 uses

```ts
export function syncCursorReady(): Promise<void>
```

Resolve once the change feed knows the head it starts from, opening the feed if needed.

- Await it before reading state that change events refresh: every change after the read then arrives as an event
- Resolves at once without EventSource (tests, server rendering), and after a failed or slow first connection

**`ConnectionState`** · `src/frontend/lib/client/streams/connection.ts:11` · type · ×4 files · ×6 uses

```ts
export type ConnectionState
```

**`observeFactoryChanges`** · `src/frontend/lib/client/streams/factoryChanges.ts:53-55` · function · ×4 files · ×4 uses

```ts
export function observeFactoryChanges(listener: () => void): () => void
```

Run `listener` on every factory change notice and once on each reopen after a drop. Returns the unobserve.

**`subscribeToChanges`** · `src/frontend/lib/client/streams/changes.ts:120-130` · function · ×4 files · ×6 uses

```ts
export function subscribeToChanges(listener: Listener, { ownDevice = false }: { ownDevice?: boolean } = {}): () => void
```

Subscribe to this user's change feed, to other devices' changes only unless `ownDevice`. Returns an unsubscribe function.

**`observeThreadSocket`** · `src/frontend/lib/client/streams/threadSocket.ts:207-217` · function · ×3 files · ×3 uses

```ts
export function observeThreadSocket(observer: SocketObserver, { hold = false }: { hold?: boolean } = {}): () => void
```

Watch the socket's traffic. With `hold` the socket also stays connected while no thread is subscribed. Returns the unobserve.

**`subscribeToCanvasMutationBatches`** · `src/frontend/lib/client/streams/canvas.ts:32-53` · function · ×2 files · ×2 uses

```ts
export function subscribeToCanvasMutationBatches(
  endpoint: CanvasEndpoint,
  sinceRevision: number,
  onBatch: (batch: CanvasAcceptedBatch) => void,
  onConnectionState: (state: ConnectionState) => void,
): () => void
```

Subscribe to one canvas's gapless batch feed after `sinceRevision` (the snapshot's revision).
`onConnectionState` receives every change of this stream's connection state. Returns the unsubscribe.

**`ChangeEvent`** · `src/frontend/lib/client/streams/changes.ts:12-22` · interface · ×1 files · ×1 uses

```ts
export interface ChangeEvent
```

**`connectionState`** · `src/frontend/lib/client/streams/connection.ts:72-76` · function · ×1 files · ×1 uses

```ts
export function connectionState(): ConnectionState
```

The worst state among streams with subscribers, `open` when none has any.

**`subscribeConnectionState`** · `src/frontend/lib/client/streams/connection.ts:79-84` · function · ×1 files · ×1 uses

```ts
export function subscribeConnectionState(listener: (state: ConnectionState) => void): () => void
```

Call `listener` whenever the aggregate `connectionState()` changes. Returns the unsubscribe.

**`subscribeThread`** · `src/frontend/lib/client/streams/threadSocket.ts:188-204` · function · ×1 files · ×1 uses

```ts
export function subscribeThread(threadId: ThreadId, subscriber: ThreadSubscriber): () => void
```

Watch one thread: subscribes it now or once connected. Returns the unsubscribe, which also forgets its cursor.

**`watchFiles`** · `src/frontend/lib/client/streams/fileWatch.ts:126-140` · function · ×1 files · ×1 uses

```ts
export function watchFiles({ files, folders }: WatchTargets): () => void
```

Follow the disk changes of absolute files and folders until the returned function is called.

- One lazy WebSocket per browser tab serves every registration. It opens on the first and closes after the last leaves
- A path held by several registrations is sent once and unwatched only when the last one leaves
- Each change goes to the `onFileChange` listeners, a folder watch reports the changed file inside it
- After a reconnect every watched path is reported once more, since writes during the outage were missed; not on the first open
