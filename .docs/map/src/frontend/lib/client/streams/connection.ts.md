# `src/frontend/lib/client/streams/connection.ts`

The shared reconnect logic of the frontend's live streams, and the app-wide connection state.

A stream supplies how to open its connection, and optionally the order of its cursors, its backoff and how long to stay open after the last subscriber. This core decides when to retry, where to resume, when to close, when a silent connection counts as dead and what connection state the user sees.

Consumes:
- A transport per stream that opens one connection and reports through a link
- The platform's online, offline and foreground signals
- The backend's `ping` heartbeat, sent every 15 s per the source comment

Provides:
- Connections that open on the first subscriber and close after the last
- A connection that fell silent is dropped and opened again
- A resync signal when frames were lost and cannot be replayed
- The worst state among the streams in use, as one aggregate

Invariants:
- A transport reports a broken connection through `dropped` and never reconnects by itself
- A transport reports incoming messages through `heard`, or the silence rule cannot see that its connection lives
- A transport opens its WebSocket or EventSource through `transports.ts`, else its messages are missing from the performance records
- Reports from the link of a closed connection are ignored
- A subscriber of a stream without a cursor has to re-read its state on resync

State:
- The states of all streams with subscribers, in module memory; each stream holds its cursor, timers and transport

Facts:
- A connection is suspected after 25 s of silence and dropped if 20 s more stay silent: the second wait exceeds the heartbeat interval, so one that only looks silent after a sleep or frozen tab survives
- An open connection is dropped for silence only once it has sent a heartbeat, as an older backend sends none; one that has not opened yet is dropped without it
- Dropping for silence uses the transport's `breakOff` where it has one, which can also give up what the connection shares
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
- [`src/frontend/lib/client/streams/threadBrowser.ts`](threadBrowser.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](threadSocket.ts.md)
- [`src/frontend/lib/client/streams/transports.ts`](transports.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectionState`](#interface-ConnectionState) | type | ×7 | ×10 |  | `src/frontend/lib/client/streams/connection.ts:6` |
| [`createReconnectingStream`](#interface-createReconnectingStream) | function | ×6 | ×6 | A stream that connects on its first `subscribe`. | `src/frontend/lib/client/streams/connection.ts:119-330` |
| [`StreamLink`](#interface-StreamLink) | interface | ×5 | ×6 | How a transport reports on its connection; ignored once that connection is closed. | `src/frontend/lib/client/streams/connection.ts:39-52` |
| [`StreamTransport`](#interface-StreamTransport) | interface | ×5 | ×8 |  | `src/frontend/lib/client/streams/connection.ts:54-58` |
| [`HEARTBEAT_TYPE`](#interface-HEARTBEAT_TYPE) | constant | ×2 | ×4 | The type of the message by which the backend shows every 15 s that a connection lives. | `src/frontend/lib/client/streams/connection.ts:26` |
| [`retryDelayMs`](#interface-retryDelayMs) | function | ×2 | ×2 | The wait before the next attempt after `failedAttempts` (from 1) in a row. | `src/frontend/lib/client/streams/connection.ts:21-23` |
| [`connectionState`](#interface-connectionState) | function | ×1 | ×1 | The worst state among streams with subscribers, `open` when none has any. | `src/frontend/lib/client/streams/connection.ts:94-98` |
| [`subscribeConnectionState`](#interface-subscribeConnectionState) | function | ×1 | ×1 | Call `listener` whenever `connectionState()` changes. Returns the unsubscribe. | `src/frontend/lib/client/streams/connection.ts:101-106` |
| [`Backoff`](#interface-Backoff) | interface | ×0 | ×0 | Delay before the first retry, doubled per failed attempt up to `maxMs`. | `src/frontend/lib/client/streams/connection.ts:12-15` |
| [`ConnectionStateSource`](#interface-ConnectionStateSource) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/connection.ts:76-79` |
| [`MAX_FAILED_ATTEMPTS`](#interface-MAX_FAILED_ATTEMPTS) | constant | ×0 | ×0 | Consecutive failed attempts after which a stream reads `offline`. | `src/frontend/lib/client/streams/connection.ts:9` |
| [`ReconnectingStream`](#interface-ReconnectingStream) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/connection.ts:81-86` |
| [`StreamDefinition`](#interface-StreamDefinition) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/connection.ts:60-68` |
| [`StreamSubscriber`](#interface-StreamSubscriber) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/connection.ts:70-74` |

<a id="interface-ConnectionState"></a>

**`ConnectionState`** · `src/frontend/lib/client/streams/connection.ts:6` · type · ×7 files · ×10 uses

```ts
export type ConnectionState
```

<a id="interface-createReconnectingStream"></a>

**`createReconnectingStream`** · `src/frontend/lib/client/streams/connection.ts:119-330` · function · ×6 files · ×6 uses

```ts
export function createReconnectingStream<Frame, Cursor = never>(
  definition: StreamDefinition<Frame, Cursor>,
): ReconnectingStream<Frame, Cursor>
```

A stream that connects on its first `subscribe`.

<a id="interface-StreamLink"></a>

**`StreamLink`** · `src/frontend/lib/client/streams/connection.ts:39-52` · interface · ×5 files · ×6 uses

```ts
export interface StreamLink<Frame, Cursor>
```

How a transport reports on its connection; ignored once that connection is closed.

<a id="interface-StreamTransport"></a>

**`StreamTransport`** · `src/frontend/lib/client/streams/connection.ts:54-58` · interface · ×5 files · ×8 uses

```ts
export interface StreamTransport
```

<a id="interface-HEARTBEAT_TYPE"></a>

**`HEARTBEAT_TYPE`** · `src/frontend/lib/client/streams/connection.ts:26` · constant · ×2 files · ×4 uses

```ts
export const HEARTBEAT_TYPE
```

The type of the message by which the backend shows every 15 s that a connection lives.

<a id="interface-retryDelayMs"></a>

**`retryDelayMs`** · `src/frontend/lib/client/streams/connection.ts:21-23` · function · ×2 files · ×2 uses

```ts
export function retryDelayMs(failedAttempts: number, { initialMs, maxMs }: Backoff = DEFAULT_BACKOFF): number
```

The wait before the next attempt after `failedAttempts` (from 1) in a row.

<a id="interface-connectionState"></a>

**`connectionState`** · `src/frontend/lib/client/streams/connection.ts:94-98` · function · ×1 files · ×1 uses

```ts
export function connectionState(): ConnectionState
```

The worst state among streams with subscribers, `open` when none has any.

<a id="interface-subscribeConnectionState"></a>

**`subscribeConnectionState`** · `src/frontend/lib/client/streams/connection.ts:101-106` · function · ×1 files · ×1 uses

```ts
export function subscribeConnectionState(listener: (state: ConnectionState) => void): () => void
```

Call `listener` whenever `connectionState()` changes. Returns the unsubscribe.

<a id="interface-Backoff"></a>

**`Backoff`** · `src/frontend/lib/client/streams/connection.ts:12-15` · interface · ×0 files · ×0 uses

```ts
export interface Backoff
```

Delay before the first retry, doubled per failed attempt up to `maxMs`.

<a id="interface-ConnectionStateSource"></a>

**`ConnectionStateSource`** · `src/frontend/lib/client/streams/connection.ts:76-79` · interface · ×0 files · ×0 uses

```ts
export interface ConnectionStateSource
```

<a id="interface-MAX_FAILED_ATTEMPTS"></a>

**`MAX_FAILED_ATTEMPTS`** · `src/frontend/lib/client/streams/connection.ts:9` · constant · ×0 files · ×0 uses

```ts
export const MAX_FAILED_ATTEMPTS
```

Consecutive failed attempts after which a stream reads `offline`.

<a id="interface-ReconnectingStream"></a>

**`ReconnectingStream`** · `src/frontend/lib/client/streams/connection.ts:81-86` · interface · ×0 files · ×0 uses

```ts
export interface ReconnectingStream<Frame, Cursor> extends ConnectionStateSource
```

<a id="interface-StreamDefinition"></a>

**`StreamDefinition`** · `src/frontend/lib/client/streams/connection.ts:60-68` · interface · ×0 files · ×0 uses

```ts
export interface StreamDefinition<Frame, Cursor>
```

<a id="interface-StreamSubscriber"></a>

**`StreamSubscriber`** · `src/frontend/lib/client/streams/connection.ts:70-74` · interface · ×0 files · ×0 uses

```ts
export interface StreamSubscriber<Frame>
```
