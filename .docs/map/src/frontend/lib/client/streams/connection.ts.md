# `src/frontend/lib/client/streams/connection.ts`

The shared reconnect logic of the frontend's live streams, and the app-wide connection state.

A stream supplies how to open its connection, and optionally the order of its cursors, its backoff and how long to stay open after the last subscriber. This core decides when to retry, where to resume, when to close and what connection state the user sees.

Consumes:
- A transport per stream that opens one connection and reports through a link
- The platform's online, offline and foreground signals

Provides:
- Connections that open on the first subscriber and close after the last
- A resync signal when frames were lost and cannot be replayed
- The worst state among the streams in use, as one aggregate

Invariants:
- A transport reports a broken connection through `dropped` and never reconnects by itself
- A transport opens its WebSocket or EventSource through `transports.ts`, else its messages are missing from the performance records
- Reports from the link of a closed connection are ignored
- A subscriber of a stream without a cursor has to re-read its state on resync

State:
- The states of all streams with subscribers, in module memory; each stream holds its cursor, timers and transport

Facts:
- Three failed attempts in a row read as offline, while retries go on
- The network or the app coming back retries at once instead of waiting out the backoff
- Dropping already delivered frames needs the stream to define an order of cursors; without it every frame is delivered
- The cursor survives closing, so a later subscriber resumes from it
- The first open never signals resync, only a reopen after a drop without a cursor

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](../state/liveThread.ts.md)
- [`src/frontend/lib/client/streams/canvas.ts`](canvas.ts.md)
- [`src/frontend/lib/client/streams/changes.ts`](changes.ts.md)
- [`src/frontend/lib/client/streams/factoryChanges.ts`](factoryChanges.ts.md)
- [`src/frontend/lib/client/streams/fileWatch.ts`](fileWatch.ts.md)
- [`src/frontend/lib/client/streams/pluginLive.ts`](pluginLive.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](threadSocket.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectionState`](#interface-ConnectionState) | type | ×7 | ×10 |  | `src/frontend/lib/client/streams/connection.ts:12` |
| [`createReconnectingStream`](#interface-createReconnectingStream) | function | ×6 | ×6 | Build one stream client on the shared core; nothing connects before the first `subscribe`. | `src/frontend/lib/client/streams/connection.ts:99-278` |
| [`StreamLink`](#interface-StreamLink) | interface | ×5 | ×5 | How a transport reports one connection to the core. | `src/frontend/lib/client/streams/connection.ts:21-32` |
| [`StreamTransport`](#interface-StreamTransport) | interface | ×5 | ×7 |  | `src/frontend/lib/client/streams/connection.ts:34-36` |
| [`ConnectionStateSource`](#interface-ConnectionStateSource) | interface | ×2 | ×2 | A connection state, readable now and subscribable. | `src/frontend/lib/client/streams/connection.ts:56-59` |
| [`connectionState`](#interface-connectionState) | function | ×1 | ×1 | The worst state among streams with subscribers, `open` when none has any. | `src/frontend/lib/client/streams/connection.ts:74-78` |
| [`subscribeConnectionState`](#interface-subscribeConnectionState) | function | ×1 | ×1 | Call `listener` whenever the aggregate `connectionState()` changes. Returns the unsubscribe. | `src/frontend/lib/client/streams/connection.ts:81-86` |
| [`MAX_FAILED_ATTEMPTS`](#interface-MAX_FAILED_ATTEMPTS) | constant | ×0 | ×0 | Consecutive failed attempts after which a stream reads `offline`, one bound for every stream. | `src/frontend/lib/client/streams/connection.ts:15` |
| [`ReconnectingStream`](#interface-ReconnectingStream) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/connection.ts:61-66` |
| [`StreamDefinition`](#interface-StreamDefinition) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/connection.ts:38-47` |
| [`StreamSubscriber`](#interface-StreamSubscriber) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/connection.ts:49-53` |

<a id="interface-ConnectionState"></a>

**`ConnectionState`** · `src/frontend/lib/client/streams/connection.ts:12` · type · ×7 files · ×10 uses

```ts
export type ConnectionState
```

<a id="interface-createReconnectingStream"></a>

**`createReconnectingStream`** · `src/frontend/lib/client/streams/connection.ts:99-278` · function · ×6 files · ×6 uses

```ts
export function createReconnectingStream<Frame, Cursor = never>(
  definition: StreamDefinition<Frame, Cursor>,
): ReconnectingStream<Frame, Cursor>
```

Build one stream client on the shared core; nothing connects before the first `subscribe`.

<a id="interface-StreamLink"></a>

**`StreamLink`** · `src/frontend/lib/client/streams/connection.ts:21-32` · interface · ×5 files · ×5 uses

```ts
export interface StreamLink<Frame, Cursor>
```

How a transport reports one connection to the core.

<a id="interface-StreamTransport"></a>

**`StreamTransport`** · `src/frontend/lib/client/streams/connection.ts:34-36` · interface · ×5 files · ×7 uses

```ts
export interface StreamTransport
```

<a id="interface-ConnectionStateSource"></a>

**`ConnectionStateSource`** · `src/frontend/lib/client/streams/connection.ts:56-59` · interface · ×2 files · ×2 uses

```ts
export interface ConnectionStateSource
```

A connection state, readable now and subscribable.

<a id="interface-connectionState"></a>

**`connectionState`** · `src/frontend/lib/client/streams/connection.ts:74-78` · function · ×1 files · ×1 uses

```ts
export function connectionState(): ConnectionState
```

The worst state among streams with subscribers, `open` when none has any.

<a id="interface-subscribeConnectionState"></a>

**`subscribeConnectionState`** · `src/frontend/lib/client/streams/connection.ts:81-86` · function · ×1 files · ×1 uses

```ts
export function subscribeConnectionState(listener: (state: ConnectionState) => void): () => void
```

Call `listener` whenever the aggregate `connectionState()` changes. Returns the unsubscribe.

<a id="interface-MAX_FAILED_ATTEMPTS"></a>

**`MAX_FAILED_ATTEMPTS`** · `src/frontend/lib/client/streams/connection.ts:15` · constant · ×0 files · ×0 uses

```ts
export const MAX_FAILED_ATTEMPTS
```

Consecutive failed attempts after which a stream reads `offline`, one bound for every stream.

<a id="interface-ReconnectingStream"></a>

**`ReconnectingStream`** · `src/frontend/lib/client/streams/connection.ts:61-66` · interface · ×0 files · ×0 uses

```ts
export interface ReconnectingStream<Frame, Cursor> extends ConnectionStateSource
```

<a id="interface-StreamDefinition"></a>

**`StreamDefinition`** · `src/frontend/lib/client/streams/connection.ts:38-47` · interface · ×0 files · ×0 uses

```ts
export interface StreamDefinition<Frame, Cursor>
```

<a id="interface-StreamSubscriber"></a>

**`StreamSubscriber`** · `src/frontend/lib/client/streams/connection.ts:49-53` · interface · ×0 files · ×0 uses

```ts
export interface StreamSubscriber<Frame>
```
