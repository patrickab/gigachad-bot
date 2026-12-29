# `src/frontend/lib/client/streams/transports.ts`

Opens the WebSockets and server-sent event streams of the frontend's live connections and parses their JSON.

Stream clients open their connections here so that every incoming message is also reported to the performance records.

Consumes:
- The stream link of the reconnecting core (deliver, opened, dropped)
- The client setup's hook that records stream messages

Provides:
- A WebSocket that hands on text and `ArrayBuffer` messages
- A JSON socket as one connection of a reconnecting stream
- An EventSource with listeners by event name
- Parsing that answers null and logs for a message that is no JSON, leaving the connection up

Invariants:
- Closing a JSON socket removes its handlers first, so a deliberate close is not reported as a drop

Facts:
- The performance records see only messages of connections opened here
- A listener added to an EventSource after it was opened here is missing from the records

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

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
| [`openJsonSocket`](#interface-openJsonSocket) | function | ×4 | ×4 | One connection of a stream over a WebSocket of JSON messages; `readFrame` answers null for a message to ignore. | `src/frontend/lib/client/streams/transports.ts:35-59` |
| [`openEventSource`](#interface-openEventSource) | function | ×2 | ×2 | An EventSource whose events go to `listeners` by their name. One added to it later is missing from the performance… | `src/frontend/lib/client/streams/transports.ts:66-73` |
| [`openWebSocket`](#interface-openWebSocket) | function | ×2 | ×2 | A WebSocket whose messages go to `onMessage`; binary ones arrive as `ArrayBuffer`. | `src/frontend/lib/client/streams/transports.ts:7-15` |
| [`parseMessage`](#interface-parseMessage) | function | ×2 | ×2 | The JSON of a backend message. One that is no JSON is reported on the console and answers null: the connection goes on. | `src/frontend/lib/client/streams/transports.ts:18-25` |

<a id="interface-openJsonSocket"></a>

**`openJsonSocket`** · `src/frontend/lib/client/streams/transports.ts:35-59` · function · ×4 files · ×4 uses

```ts
export function openJsonSocket<Frame, Message>(
  url: string,
  link: StreamLink<Frame, never>,
  readFrame: (message: Message) => Frame | null,
  { onOpen, onClosed }: JsonSocketHooks = {},
): StreamTransport
```

One connection of a stream over a WebSocket of JSON messages; `readFrame` answers null for a message to ignore.

<a id="interface-openEventSource"></a>

**`openEventSource`** · `src/frontend/lib/client/streams/transports.ts:66-73` · function · ×2 files · ×2 uses

```ts
export function openEventSource(url: string, listeners: Record<string, (event: Event) => void>): EventSource
```

An EventSource whose events go to `listeners` by their name. One added to it later is missing from the performance records.

<a id="interface-openWebSocket"></a>

**`openWebSocket`** · `src/frontend/lib/client/streams/transports.ts:7-15` · function · ×2 files · ×2 uses

```ts
export function openWebSocket(url: string, onMessage: (data: string | ArrayBuffer) => void): WebSocket
```

A WebSocket whose messages go to `onMessage`; binary ones arrive as `ArrayBuffer`.

<a id="interface-parseMessage"></a>

**`parseMessage`** · `src/frontend/lib/client/streams/transports.ts:18-25` · function · ×2 files · ×2 uses

```ts
export function parseMessage<Message>(data: unknown): Message | null
```

The JSON of a backend message. One that is no JSON is reported on the console and answers null: the connection goes on.
