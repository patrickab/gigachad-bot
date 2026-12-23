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
- [`src/frontend/lib/client/streams/pluginLive.ts`](pluginLive.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](threadSocket.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectionState`](#interface-ConnectionState) | type | ×7 | ×10 |  | `src/frontend/lib/client/streams/connection.ts:11` |
| [`createReconnectingStream`](#interface-createReconnectingStream) | function | ×6 | ×6 | Build one stream client on the shared core; nothing connects before the first `subscribe`. | `src/frontend/lib/client/streams/connection.ts:98-277` |
| [`StreamLink`](#interface-StreamLink) | interface | ×5 | ×5 | How a transport reports one connection to the core. | `src/frontend/lib/client/streams/connection.ts:20-31` |
| [`StreamTransport`](#interface-StreamTransport) | interface | ×5 | ×5 |  | `src/frontend/lib/client/streams/connection.ts:33-35` |
| [`ConnectionStateSource`](#interface-ConnectionStateSource) | interface | ×2 | ×2 | A connection state, readable now and subscribable. | `src/frontend/lib/client/streams/connection.ts:55-58` |
| [`connectionState`](#interface-connectionState) | function | ×1 | ×1 | The worst state among streams with subscribers, `open` when none has any. | `src/frontend/lib/client/streams/connection.ts:73-77` |
| [`subscribeConnectionState`](#interface-subscribeConnectionState) | function | ×1 | ×1 | Call `listener` whenever the aggregate `connectionState()` changes. Returns the unsubscribe. | `src/frontend/lib/client/streams/connection.ts:80-85` |
| [`MAX_FAILED_ATTEMPTS`](#interface-MAX_FAILED_ATTEMPTS) | constant | ×0 | ×0 | Consecutive failed attempts after which a stream reads `offline`, one bound for every stream. | `src/frontend/lib/client/streams/connection.ts:14` |
| [`ReconnectingStream`](#interface-ReconnectingStream) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/connection.ts:60-65` |
| [`StreamDefinition`](#interface-StreamDefinition) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/connection.ts:37-46` |
| [`StreamSubscriber`](#interface-StreamSubscriber) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/connection.ts:48-52` |

<a id="interface-ConnectionState"></a>

**`ConnectionState`** · `src/frontend/lib/client/streams/connection.ts:11` · type · ×7 files · ×10 uses

```ts
export type ConnectionState
```

<a id="interface-createReconnectingStream"></a>

**`createReconnectingStream`** · `src/frontend/lib/client/streams/connection.ts:98-277` · function · ×6 files · ×6 uses

```ts
export function createReconnectingStream<Frame, Cursor = never>(
  definition: StreamDefinition<Frame, Cursor>,
): ReconnectingStream<Frame, Cursor>
```

Build one stream client on the shared core; nothing connects before the first `subscribe`.

<a id="interface-StreamLink"></a>

**`StreamLink`** · `src/frontend/lib/client/streams/connection.ts:20-31` · interface · ×5 files · ×5 uses

```ts
export interface StreamLink<Frame, Cursor>
```

How a transport reports one connection to the core.

<a id="interface-StreamTransport"></a>

**`StreamTransport`** · `src/frontend/lib/client/streams/connection.ts:33-35` · interface · ×5 files · ×5 uses

```ts
export interface StreamTransport
```

<a id="interface-ConnectionStateSource"></a>

**`ConnectionStateSource`** · `src/frontend/lib/client/streams/connection.ts:55-58` · interface · ×2 files · ×2 uses

```ts
export interface ConnectionStateSource
```

A connection state, readable now and subscribable.

<a id="interface-connectionState"></a>

**`connectionState`** · `src/frontend/lib/client/streams/connection.ts:73-77` · function · ×1 files · ×1 uses

```ts
export function connectionState(): ConnectionState
```

The worst state among streams with subscribers, `open` when none has any.

<a id="interface-subscribeConnectionState"></a>

**`subscribeConnectionState`** · `src/frontend/lib/client/streams/connection.ts:80-85` · function · ×1 files · ×1 uses

```ts
export function subscribeConnectionState(listener: (state: ConnectionState) => void): () => void
```

Call `listener` whenever the aggregate `connectionState()` changes. Returns the unsubscribe.

<a id="interface-MAX_FAILED_ATTEMPTS"></a>

**`MAX_FAILED_ATTEMPTS`** · `src/frontend/lib/client/streams/connection.ts:14` · constant · ×0 files · ×0 uses

```ts
export const MAX_FAILED_ATTEMPTS
```

Consecutive failed attempts after which a stream reads `offline`, one bound for every stream.

<a id="interface-ReconnectingStream"></a>

**`ReconnectingStream`** · `src/frontend/lib/client/streams/connection.ts:60-65` · interface · ×0 files · ×0 uses

```ts
export interface ReconnectingStream<Frame, Cursor> extends ConnectionStateSource
```

<a id="interface-StreamDefinition"></a>

**`StreamDefinition`** · `src/frontend/lib/client/streams/connection.ts:37-46` · interface · ×0 files · ×0 uses

```ts
export interface StreamDefinition<Frame, Cursor>
```

<a id="interface-StreamSubscriber"></a>

**`StreamSubscriber`** · `src/frontend/lib/client/streams/connection.ts:48-52` · interface · ×0 files · ×0 uses

```ts
export interface StreamSubscriber<Frame>
```
