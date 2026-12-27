# `src/frontend/lib/client/streams/transports.ts`

The only place a stream client opens a WebSocket or an EventSource: every message is reported to the platform…

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)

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
| [`openWebSocket`](#interface-openWebSocket) | function | ×6 | ×6 | A WebSocket whose messages go to `onMessage`; binary ones arrive as `ArrayBuffer`. | `src/frontend/lib/client/streams/transports.ts:8-16` |
| [`openEventSource`](#interface-openEventSource) | function | ×2 | ×2 | An EventSource whose named events go to `listeners`, keyed by event name. | `src/frontend/lib/client/streams/transports.ts:23-30` |

<a id="interface-openWebSocket"></a>

**`openWebSocket`** · `src/frontend/lib/client/streams/transports.ts:8-16` · function · ×6 files · ×6 uses

```ts
export function openWebSocket(url: string, onMessage: (data: string | ArrayBuffer) => void): WebSocket
```

A WebSocket whose messages go to `onMessage`; binary ones arrive as `ArrayBuffer`.

<a id="interface-openEventSource"></a>

**`openEventSource`** · `src/frontend/lib/client/streams/transports.ts:23-30` · function · ×2 files · ×2 uses

```ts
export function openEventSource(url: string, listeners: Record<string, (event: Event) => void>): EventSource
```

An EventSource whose named events go to `listeners`, keyed by event name.
