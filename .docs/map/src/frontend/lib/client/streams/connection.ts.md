# `src/frontend/lib/client/streams/connection.ts`

The shared core of every stream client (contract client-data-layer, "Streams" and "Connection state"): reconnect with…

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
- [`src/frontend/lib/client/streams/threadSocket.ts`](threadSocket.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StreamLink`](#interface-StreamLink) | interface | ×5 | ×5 | How a transport reports one connection to the core. | `src/frontend/lib/client/streams/connection.ts:19-30` |
| [`StreamTransport`](#interface-StreamTransport) | interface | ×5 | ×5 |  | `src/frontend/lib/client/streams/connection.ts:32-34` |
| [`createReconnectingStream`](#interface-createReconnectingStream) | function | ×5 | ×5 | Build one stream client on the shared core; nothing connects before the first `subscribe`. | `src/frontend/lib/client/streams/connection.ts:97-273` |
| [`ConnectionState`](#interface-ConnectionState) | type | ×4 | ×6 |  | `src/frontend/lib/client/streams/connection.ts:11` |
| [`ConnectionStateSource`](#interface-ConnectionStateSource) | interface | ×3 | ×3 | A connection state, readable now and subscribable. | `src/frontend/lib/client/streams/connection.ts:54-57` |
| [`MAX_FAILED_ATTEMPTS`](#interface-MAX_FAILED_ATTEMPTS) | constant | ×0 | ×0 | Consecutive failed attempts after which a stream reads `offline`, one bound for every stream. | `src/frontend/lib/client/streams/connection.ts:14` |
| [`ReconnectingStream`](#interface-ReconnectingStream) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/connection.ts:59-64` |
| [`StreamDefinition`](#interface-StreamDefinition) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/connection.ts:36-45` |
| [`StreamSubscriber`](#interface-StreamSubscriber) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/connection.ts:47-51` |
| [`connectionState`](#interface-connectionState) | function | ×0 | ×0 | The worst state among streams with subscribers, `open` when none has any. | `src/frontend/lib/client/streams/connection.ts:72-76` |
| [`subscribeConnectionState`](#interface-subscribeConnectionState) | function | ×0 | ×0 | Call `listener` whenever the aggregate `connectionState()` changes. Returns the unsubscribe. | `src/frontend/lib/client/streams/connection.ts:79-84` |

<a id="interface-StreamLink"></a>

**`StreamLink`** · `src/frontend/lib/client/streams/connection.ts:19-30` · interface · ×5 files · ×5 uses

```ts
export interface StreamLink<Frame, Cursor>
```

How a transport reports one connection to the core.

<a id="interface-StreamTransport"></a>

**`StreamTransport`** · `src/frontend/lib/client/streams/connection.ts:32-34` · interface · ×5 files · ×5 uses

```ts
export interface StreamTransport
```

<a id="interface-createReconnectingStream"></a>

**`createReconnectingStream`** · `src/frontend/lib/client/streams/connection.ts:97-273` · function · ×5 files · ×5 uses

```ts
export function createReconnectingStream<Frame, Cursor = never>(
  definition: StreamDefinition<Frame, Cursor>,
): ReconnectingStream<Frame, Cursor>
```

Build one stream client on the shared core; nothing connects before the first `subscribe`.

<a id="interface-ConnectionState"></a>

**`ConnectionState`** · `src/frontend/lib/client/streams/connection.ts:11` · type · ×4 files · ×6 uses

```ts
export type ConnectionState
```

<a id="interface-ConnectionStateSource"></a>

**`ConnectionStateSource`** · `src/frontend/lib/client/streams/connection.ts:54-57` · interface · ×3 files · ×3 uses

```ts
export interface ConnectionStateSource
```

A connection state, readable now and subscribable.

<a id="interface-MAX_FAILED_ATTEMPTS"></a>

**`MAX_FAILED_ATTEMPTS`** · `src/frontend/lib/client/streams/connection.ts:14` · constant · ×0 files · ×0 uses

```ts
export const MAX_FAILED_ATTEMPTS
```

Consecutive failed attempts after which a stream reads `offline`, one bound for every stream.

<a id="interface-ReconnectingStream"></a>

**`ReconnectingStream`** · `src/frontend/lib/client/streams/connection.ts:59-64` · interface · ×0 files · ×0 uses

```ts
export interface ReconnectingStream<Frame, Cursor> extends ConnectionStateSource
```

<a id="interface-StreamDefinition"></a>

**`StreamDefinition`** · `src/frontend/lib/client/streams/connection.ts:36-45` · interface · ×0 files · ×0 uses

```ts
export interface StreamDefinition<Frame, Cursor>
```

<a id="interface-StreamSubscriber"></a>

**`StreamSubscriber`** · `src/frontend/lib/client/streams/connection.ts:47-51` · interface · ×0 files · ×0 uses

```ts
export interface StreamSubscriber<Frame>
```

<a id="interface-connectionState"></a>

**`connectionState`** · `src/frontend/lib/client/streams/connection.ts:72-76` · function · ×0 files · ×0 uses

```ts
export function connectionState(): ConnectionState
```

The worst state among streams with subscribers, `open` when none has any.

<a id="interface-subscribeConnectionState"></a>

**`subscribeConnectionState`** · `src/frontend/lib/client/streams/connection.ts:79-84` · function · ×0 files · ×0 uses

```ts
export function subscribeConnectionState(listener: (state: ConnectionState) => void): () => void
```

Call `listener` whenever the aggregate `connectionState()` changes. Returns the unsubscribe.
