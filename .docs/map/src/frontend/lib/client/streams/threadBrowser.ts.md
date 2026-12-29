# `src/frontend/lib/client/streams/threadBrowser.ts`

Streams the web browser an agent uses as live images and sends the user's mouse and keyboard input to it.

The user can watch the agent's Chrome and take over control. The backend relays the socket to genai-host, which relays the screencast of the agent-browser tool.

Consumes:
- The thread's browser socket, with agent-browser's frame, input, ack and config messages and genai-host's `gigachad.*` messages
- From the data layer's platform: whether the app is hidden and when it returns to the foreground

Provides:
- Frames, open pages, who holds control, whether a browser runs, and the connection state
- Input, control, viewport and start requests
- A frame-rate cap of 15 frames per second while this socket does not hold control, and a paused picture while the app is hidden

Invariants:
- Each frame is acknowledged once the listener has drawn it, or, if the app is hidden then, once it is visible again: the sender paces its frames on the acknowledgements
- A held acknowledgement is sent at most once and dropped with its socket
- Input is sent only while the last status says this socket holds control

Facts:
- It is no stream of the shared reconnect core and takes only the retry wait from it, so that a browser that fails to start does not mark the whole app as offline
- Close codes 1008 and 4404 are final; every other close is retried with backoff up to 30 s
- A frame is acknowledged even when drawing it failed
- The viewport size is remembered and sent again on every reconnect, control is not
- The frame-rate cap is sent on every open and on every control change (`maxFps` 0 lifts it); it is not sent again when a browser starts later, because genai-host holds client messages until the browser's stream is open
- Watching starts no browser; `start()` asks for one

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)
- [`src/frontend/lib/client/streams/connection.ts`](connection.ts.md)
- [`src/frontend/lib/client/streams/transports.ts`](transports.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrowserPage`](#interface-BrowserPage) | interface | ×2 | ×3 | A page the agent has open in its browser; the stream shows the active one. | `src/frontend/lib/client/streams/threadBrowser.ts:32-37` |
| [`BrowserStatus`](#interface-BrowserStatus) | interface | ×2 | ×4 | Whether a browser runs and who controls it. | `src/frontend/lib/client/streams/threadBrowser.ts:11-21` |
| [`BrowserConnection`](#interface-BrowserConnection) | interface | ×1 | ×3 |  | `src/frontend/lib/client/streams/threadBrowser.ts:58-62` |
| [`BrowserFrame`](#interface-BrowserFrame) | interface | ×1 | ×1 | One screencast frame: a base64 JPEG of the page at its device size in CSS pixels. | `src/frontend/lib/client/streams/threadBrowser.ts:24-29` |
| [`BrowserInput`](#interface-BrowserInput) | type | ×1 | ×2 | Owner input in page coordinates. | `src/frontend/lib/client/streams/threadBrowser.ts:48-53` |
| [`BrowserPageCopy`](#interface-BrowserPageCopy) | interface | ×1 | ×1 | The shown page's address and `sessionStorage`: what a copy of it in another browser starts from. | `src/frontend/lib/client/streams/threadBrowser.ts:40-43` |
| [`MouseButton`](#interface-MouseButton) | type | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:45` |
| [`ThreadBrowserSession`](#interface-ThreadBrowserSession) | interface | ×1 | ×1 |  | `src/frontend/lib/client/streams/threadBrowser.ts:74-86` |
| [`openThreadBrowser`](#interface-openThreadBrowser) | function | ×1 | ×1 | Follow the browser of `threadId`, reconnecting until `close()` or a refusal. | `src/frontend/lib/client/streams/threadBrowser.ts:132-300` |
| [`BrowserConnectionState`](#interface-BrowserConnectionState) | type | ×0 | ×0 | `refused`: the backend will not serve this thread's browser to this login; no retry. | `src/frontend/lib/client/streams/threadBrowser.ts:56` |
| [`BrowserHolder`](#interface-BrowserHolder) | type | ×0 | ×0 |  | `src/frontend/lib/client/streams/threadBrowser.ts:8` |
| [`ThreadBrowserListener`](#interface-ThreadBrowserListener) | interface | ×0 | ×0 |  | `src/frontend/lib/client/streams/threadBrowser.ts:64-72` |

<a id="interface-BrowserPage"></a>

**`BrowserPage`** · `src/frontend/lib/client/streams/threadBrowser.ts:32-37` · interface · ×2 files · ×3 uses

```ts
export interface BrowserPage
```

A page the agent has open in its browser; the stream shows the active one.

<a id="interface-BrowserStatus"></a>

**`BrowserStatus`** · `src/frontend/lib/client/streams/threadBrowser.ts:11-21` · interface · ×2 files · ×4 uses

```ts
export interface BrowserStatus
```

Whether a browser runs and who controls it.

<a id="interface-BrowserConnection"></a>

**`BrowserConnection`** · `src/frontend/lib/client/streams/threadBrowser.ts:58-62` · interface · ×1 files · ×3 uses

```ts
export interface BrowserConnection
```

<a id="interface-BrowserFrame"></a>

**`BrowserFrame`** · `src/frontend/lib/client/streams/threadBrowser.ts:24-29` · interface · ×1 files · ×1 uses

```ts
export interface BrowserFrame
```

One screencast frame: a base64 JPEG of the page at its device size in CSS pixels.

<a id="interface-BrowserInput"></a>

**`BrowserInput`** · `src/frontend/lib/client/streams/threadBrowser.ts:48-53` · type · ×1 files · ×2 uses

```ts
export type BrowserInput
```

Owner input in page coordinates.

<a id="interface-BrowserPageCopy"></a>

**`BrowserPageCopy`** · `src/frontend/lib/client/streams/threadBrowser.ts:40-43` · interface · ×1 files · ×1 uses

```ts
export interface BrowserPageCopy
```

The shown page's address and `sessionStorage`: what a copy of it in another browser starts from.

<a id="interface-MouseButton"></a>

**`MouseButton`** · `src/frontend/lib/client/streams/threadBrowser.ts:45` · type · ×1 files · ×1 uses

```ts
export type MouseButton
```

<a id="interface-ThreadBrowserSession"></a>

**`ThreadBrowserSession`** · `src/frontend/lib/client/streams/threadBrowser.ts:74-86` · interface · ×1 files · ×1 uses

```ts
export interface ThreadBrowserSession
```

<a id="interface-openThreadBrowser"></a>

**`openThreadBrowser`** · `src/frontend/lib/client/streams/threadBrowser.ts:132-300` · function · ×1 files · ×1 uses

```ts
export function openThreadBrowser(threadId: string, listener: ThreadBrowserListener): ThreadBrowserSession
```

Follow the browser of `threadId`, reconnecting until `close()` or a refusal.

<a id="interface-BrowserConnectionState"></a>

**`BrowserConnectionState`** · `src/frontend/lib/client/streams/threadBrowser.ts:56` · type · ×0 files · ×0 uses

```ts
export type BrowserConnectionState
```

`refused`: the backend will not serve this thread's browser to this login; no retry.

<a id="interface-BrowserHolder"></a>

**`BrowserHolder`** · `src/frontend/lib/client/streams/threadBrowser.ts:8` · type · ×0 files · ×0 uses

```ts
export type BrowserHolder
```

<a id="interface-ThreadBrowserListener"></a>

**`ThreadBrowserListener`** · `src/frontend/lib/client/streams/threadBrowser.ts:64-72` · interface · ×0 files · ×0 uses

```ts
export interface ThreadBrowserListener
```
