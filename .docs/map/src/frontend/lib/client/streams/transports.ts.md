# `src/frontend/lib/client/streams/transports.ts`

Opens the WebSockets and server-sent event streams of the frontend's live connections and parses their JSON.

Stream clients open their connections here so that every incoming message is reported to the performance records and, for a stream's connection, counted as a sign of life.

Consumes:
- The stream link of the reconnecting core (deliver, heard, opened, dropped)
- The client setup's hook that records stream messages
- The request connection pool, which an EventSource shares

Provides:
- A WebSocket that hands on text and `ArrayBuffer` messages
- A JSON socket as one connection of a reconnecting stream, which does not deliver heartbeats as frames
- An EventSource as one connection of a stream, with listeners by event name
- Parsing that answers null and logs for a message that is no JSON, leaving the connection up

Invariants:
- Closing a JSON socket removes its handlers first, so a deliberate close is not reported as a drop

Facts:
- An EventSource takes the credentials mode of the current request pool; when it errors or is broken off the pool is left, so the next connection and later requests take a fresh one
- The performance records see only messages of connections opened here
- A listener added to an EventSource after it was opened here is missing from the records and does not count as a sign of life

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/http/connectionPool.ts`](../http/connectionPool.ts.md)
- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)
- [`src/frontend/lib/client/streams/connection.ts`](connection.ts.md)

## Imported by

- [`src/frontend/lib/client/streams/canvas.ts`](canvas.ts.md)
- [`src/frontend/lib/client/streams/changes.ts`](changes.ts.md)
- [`src/frontend/lib/client/streams/factoryChanges.ts`](factoryChanges.ts.md)
- [`src/frontend/lib/client/streams/fileWatch.ts`](fileWatch.ts.md)
- [`src/frontend/lib/client/streams/pluginLive.ts`](pluginLive.ts.md)
- [`src/frontend/lib/client/streams/threadBrowser.ts`](threadBrowser.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](threadSocket.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`openJsonSocket`](#interface-openJsonSocket) | function | ×4 | ×4 | One connection of a stream over a WebSocket of JSON messages; `readFrame` answers null for a message to ignore. | `src/frontend/lib/client/streams/transports.ts:36-62` |
| [`openEventSource`](#interface-openEventSource) | function | ×2 | ×2 | One connection of a stream over server-sent events, which go to `listeners` by their name. It shares its connection… | `src/frontend/lib/client/streams/transports.ts:68-92` |
| [`openWebSocket`](#interface-openWebSocket) | function | ×2 | ×2 | A WebSocket whose messages go to `onMessage`; binary ones arrive as `ArrayBuffer`. | `src/frontend/lib/client/streams/transports.ts:8-16` |
| [`parseMessage`](#interface-parseMessage) | function | ×2 | ×2 | The JSON of a backend message. One that is no JSON is reported on the console and answers null: the connection goes on. | `src/frontend/lib/client/streams/transports.ts:19-26` |

<a id="interface-openJsonSocket"></a>

**`openJsonSocket`** · `src/frontend/lib/client/streams/transports.ts:36-62` · function · ×4 files · ×4 uses

```ts
export function openJsonSocket<Frame, Message extends { type?: unknown }>(
  url: string,
  link: StreamLink<Frame, never>,
  readFrame: (message: Message) => Frame | null,
  { onOpen, onClosed }: JsonSocketHooks = {},
): StreamTransport
```

One connection of a stream over a WebSocket of JSON messages; `readFrame` answers null for a message to ignore.

<a id="interface-openEventSource"></a>

**`openEventSource`** · `src/frontend/lib/client/streams/transports.ts:68-92` · function · ×2 files · ×2 uses

```ts
export function openEventSource<Frame, Cursor>(
  url: string,
  link: StreamLink<Frame, Cursor>,
  listeners: Record<string, (event: Event) => void>,
  onDropped: () => void = link.dropped,
): Required<StreamTransport>
```

One connection of a stream over server-sent events, which go to `listeners` by their name. It shares its connection with
requests: after a drop, which `onDropped` reports, the next one and later requests take a fresh one.

<a id="interface-openWebSocket"></a>

**`openWebSocket`** · `src/frontend/lib/client/streams/transports.ts:8-16` · function · ×2 files · ×2 uses

```ts
export function openWebSocket(url: string, onMessage: (data: string | ArrayBuffer) => void): WebSocket
```

A WebSocket whose messages go to `onMessage`; binary ones arrive as `ArrayBuffer`.

<a id="interface-parseMessage"></a>

**`parseMessage`** · `src/frontend/lib/client/streams/transports.ts:19-26` · function · ×2 files · ×2 uses

```ts
export function parseMessage<Message>(data: unknown): Message | null
```

The JSON of a backend message. One that is no JSON is reported on the console and answers null: the connection goes on.
